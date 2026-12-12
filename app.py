"""Real-time facial-expression-to-emoji demo.

Examples:
    python app.py                          # webcam 0
    python app.py --webcam 1 --mode side   # second camera, emoji beside the face
    python app.py --video clip.mp4 --save results/clip_emoji.mp4
    python app.py --image photo.jpg group.png --save results/demo
    python app.py --avatar                         # 3D avatar overlay (see 3D_OVERLAY_SETUP.md)
    python app.py --avatar --avatar-mode cartoon   # Memoji-style cartoon head drawn over your face
    python app.py --avatar --avatar-mode mesh      # live 3D face mesh in its own window
    python app.py --texting                        # F8 types your current emoji into any chat app

Keys (live window):
    q / Esc   quit
    m         cycle overlay mode: mask (emoji over face) -> side -> off
    + / -     raise / lower the confidence threshold
    p         toggle the side panel (emoji, confidence, probabilities)
    s         save a snapshot to results/snapshots/
    e         copy the emoji for your current (steady) expression to the clipboard
    c / h / n cartoon avatar: customise menu / next hairstyle / re-capture the person
With --texting, F8 (or --emoji-hotkey) works from any app, even while the window is in the background.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import time
from pathlib import Path

import cv2

from emoji_converter.config import DEFAULT_CHECKPOINT, EMOJI_DIR, RESULTS_DIR
from emoji_converter.emoji_assets import EmojiLibrary
from emoji_converter.pipeline import ExpressionPipeline
from emoji_converter.texting import EmojiSuggester, TextingHotkey, set_clipboard
from emoji_converter.visualize import OVERLAY_MODES, build_sidebar, draw_hud, draw_texting, render

WINDOW = "Face to Emoji"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--webcam", type=int, default=0, help="camera index (default 0)")
    src.add_argument("--video", type=Path, help="video file to process")
    src.add_argument("--image", type=Path, nargs="+", help="one or more still images")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--detector", choices=["mediapipe", "haar", "yunet"], default="mediapipe",
                   help="mediapipe (default): landmark-based, finds more faces and crops them like FER2013; "
                        "falls back to haar if mediapipe or its model is missing")
    p.add_argument("--no-calibration", action="store_true",
                   help="ignore <checkpoint>.calibration.json (per-class bias from calibrate.py)")
    p.add_argument("--normalize-light", action="store_true",
                   help="rescale each face crop's brightness/contrast to FER2013's average")
    p.add_argument("--threshold", type=float, default=0.4, help="below this confidence show the 'uncertain' emoji")
    p.add_argument("--smoothing", type=float, default=0.6,
                   help="weight of the newest frame in the probability moving average (1 = no smoothing)")
    p.add_argument("--mode", choices=OVERLAY_MODES, default="mask")
    p.add_argument("--emoji-dir", type=Path, default=EMOJI_DIR, help="folder of <expression>.png emoji images")
    p.add_argument("--tta", action="store_true", help="also classify the mirrored face (slower, more accurate)")
    p.add_argument("--width", type=int, default=960, help="requested webcam width")
    p.add_argument("--save", type=Path, help="output video file (video mode) or folder (image mode)")
    p.add_argument("--no-display", action="store_true", help="process without opening a window")
    p.add_argument("--avatar", action="store_true", help="draw an avatar driven by the face (see --avatar-mode)")
    p.add_argument("--avatar-mode", choices=["3d", "mesh", "cartoon"], default="3d",
                   help="3d (default): 3D avatar overlaid on the webcam face (DECA/FLAME or landmark generator); "
                        "mesh: live 3D face mesh textured from the webcam, in its own window; "
                        "cartoon: personalised Memoji-style head drawn over the face, with a customise menu "
                        "(mesh and cartoon need mediapipe)")
    p.add_argument("--avatar-obj", type=Path, help="use a CPU-generated OBJ from assets/3d_face (requires --avatar)")
    p.add_argument("--avatar-scale", type=float, default=1.0, help="3D avatar size factor (default 1.0)")
    p.add_argument("--avatar-x-offset", type=float, default=0., help="horizontal offset in face-box widths; positive moves right")
    p.add_argument("--avatar-y-offset", type=float, default=0.0, help="vertical offset in face-box heights; negative moves up")
    p.add_argument("--avatar-no-tilt", action="store_true", help="disable eye-based head-tilt tracking")
    p.add_argument("--avatar-reset", action="store_true", help="regenerate saved avatar appearance from the selected photo or webcam")
    p.add_argument("--avatar-photo", type=Path, help="optional single image to personalize the avatar")
    p.add_argument("--avatar-source", choices=("webcam", "photo", "generic"), default="webcam",
                   help="webcam: show generic avatar first, personalize automatically (default); photo: use --avatar-photo; generic: no personalization")
    p.add_argument("--avatar-config", type=Path, default=RESULTS_DIR / "avatar.json",
                   help="path for saved avatar appearance JSON (reused if already present)")
    p.add_argument("--avatar-reconstructor", choices=("landmarks", "deca"), default="landmarks",
                   help="landmarks: existing generator; deca: pretrained FLAME model via separate Python")
    p.add_argument("--deca-root", type=Path, default=Path("third_party/DECA"),
                   help="official DECA checkout containing demos/ and data/")
    p.add_argument("--deca-python", type=Path, default=Path(".venv-deca/Scripts/python.exe"),
                   help="Python executable in DECA's separate environment")
    p.add_argument("--deca-device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--deca-timeout", type=int, default=600)
    p.add_argument("--texting", action="store_true",
                   help="emoji suggestions for texting: a global hotkey types the emoji for your current "
                        "expression into whatever app has the cursor (needs pynput)")
    p.add_argument("--emoji-hotkey", default="<f8>", help="global hotkey for --texting, in pynput format")
    return p.parse_args()


def _face_bbox(result, frame):
    """Use the classifier's detected box if available; otherwise Haar fallback."""
    for key in ("bbox", "box", "xywh", "rect"):
        box = getattr(result, key, None)
        if box is not None:
            if hasattr(box, "tolist"):
                box = box.tolist()
            if hasattr(box, "x") and hasattr(box, "width"):
                box = (box.x, box.y, box.width, box.height)
            if len(box) >= 4:
                x, y, w, h = (float(v) for v in box[:4])
                if w > 0 and h > 0:
                    return (int(x), int(y), int(w), int(h))
    # For compatibility with different versions of emoji_converter.pipeline.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60))
    return tuple(int(v) for v in max(faces, key=lambda b: b[2]*b[3])) if len(faces) else None



def _obj_avatar_config(args):
    """Create a viewer configuration for a previously reconstructed geometry-only OBJ."""
    mesh = args.avatar_obj.expanduser().resolve()
    if not mesh.is_file() or mesh.suffix.lower() != ".obj":
        raise ValueError(f"--avatar-obj must reference an existing .obj file: {mesh}")
    config_path = RESULTS_DIR / "avatar_cpu_obj.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps({
        "generator": "cpu_deca_obj",
        "obj_mesh_file": str(mesh),
        "skin_rgb": [196, 148, 118]
    }, indent=2), encoding="utf-8")
    return config_path


def _open_avatar(config_path, args):
    from avatar_overlay import AvatarOverlay
    return AvatarOverlay(config_path, scale=args.avatar_scale,
                         x_offset=args.avatar_x_offset, y_offset=args.avatar_y_offset,
                         track_tilt=not args.avatar_no_tilt)


def _saved_avatar_matches_backend(args):
    if not args.avatar_config.is_file():
        return False
    try:
        config = json.loads(args.avatar_config.read_text(encoding="utf-8"))
        if args.avatar_reconstructor == "deca":
            return (config.get("generator") == "deca" and
                    (args.avatar_config.parent / config["deca_mesh_obj"]).is_file() and
                    (args.avatar_config.parent / config["deca_texture_png"]).is_file())
        return config.get("generator") != "deca"
    except (KeyError, ValueError, OSError, TypeError):
        return False


def _generic_avatar_path(args):
    return args.avatar_config.with_name(args.avatar_config.stem + "_generic.json")


def _generate_personalized(args, image):
    """Use selected reconstruction backend; never silently substitute a fake DECA result."""
    if args.avatar_reconstructor == "deca":
        from deca_bridge import reconstruct_deca
        return reconstruct_deca(image, args.avatar_config,
                                deca_root=args.deca_root, deca_python=args.deca_python,
                                device=args.deca_device, timeout=args.deca_timeout)
    from avatar_bootstrap import generate_from_image
    return generate_from_image(image, args.avatar_config)


def _initialize_avatar(args):
    """Create immediately available neutral avatar, or reuse saved appearance."""
    from avatar_bootstrap import write_generic_avatar, get_photo

    if args.avatar_obj is not None:
        return _open_avatar(_obj_avatar_config(args), args), True

    if args.avatar_source == "photo":
        if args.avatar_photo is None:
            raise ValueError("--avatar-source photo requires --avatar-photo path/to/photo.jpg")
        if args.avatar_reset or not _saved_avatar_matches_backend(args):
            _generate_personalized(args, get_photo(args.avatar_photo))
            print(f"Created avatar from photo: {args.avatar_config}")
        else:
            print(f"Reusing avatar: {args.avatar_config} (use --avatar-reset to rebuild)")
        return _open_avatar(args.avatar_config, args), True

    # Convenience: --avatar-photo implies photo personalization unless explicitly generic.
    if args.avatar_photo is not None and args.avatar_source != "generic":
        if args.avatar_reset or not _saved_avatar_matches_backend(args):
            _generate_personalized(args, get_photo(args.avatar_photo))
            print(f"Created avatar from photo: {args.avatar_config}")
        return _open_avatar(args.avatar_config, args), True

    if args.avatar_source == "webcam" and _saved_avatar_matches_backend(args) and not args.avatar_reset:
        print(f"Reusing saved personalized avatar: {args.avatar_config}")
        return _open_avatar(args.avatar_config, args), True

    generic_path = write_generic_avatar(_generic_avatar_path(args))
    print("Showing generic 3D avatar while webcam detects a suitable face")
    return _open_avatar(generic_path, args), args.avatar_source == "generic"


def _personalize_from_webcam(args, frame, avatar):
    """Write personalized config and swap renderers, preserving generic on failure."""
    try:
        # The existing generator handles both dense MediaPipe data and simpler
        # procedural fallbacks depending on what is installed.
        _generate_personalized(args, frame)
        print(f"Personalized avatar saved to {args.avatar_config}")
        # Shut down the old Panda3D instance before creating the new one.
        avatar.close()
        return _open_avatar(args.avatar_config, args), True
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Webcam personalization skipped: {exc}")
        return avatar, False


def _apply_avatar(frame, results, pipe, avatar):
    from avatar_animator import get_avatar_expression
    # MediaPipe tracking works even if the FER classifier misses a frame.
    # Its landmarks are responsible for independent blinking and jaw motion.
    bbox = None
    if results:
        best = max(results, key=lambda r: float(getattr(r, "confidence", 0)))
        label = best.label if best.confidence >= pipe.threshold and best.label != "uncertain" else "neutral"
        avatar.update_expression(get_avatar_expression(label))
        bbox = _face_bbox(best, frame)
    else:
        avatar.update_expression({})
    avatar.overlay(frame, bbox)
    return frame


def run_images(pipe, emojis, args):
    out_dir = args.save or RESULTS_DIR / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    avatar = None
    try:
        for path in args.image:
            frame = cv2.imread(str(path))
            if frame is None:
                print(f"Could not read {path}", file=sys.stderr)
                continue
            results, t = pipe.process(frame, track=False)
            print(f"{path.name}: {len(results)} face(s), {t.total_ms:.1f} ms")
            for i, r in enumerate(results):
                top = sorted(zip(pipe.classes, r.probs), key=lambda kv: -kv[1])[:3]
                print(f"  face {i}: {r.label:<9s} {r.emoji}  conf {r.confidence:.2f}  "
                      f"(top-3: {', '.join(f'{c} {p:.2f}' for c, p in top)})")
            if args.avatar and results:
                if avatar is None:
                    from avatar_bootstrap import write_generic_avatar
                    if args.avatar_obj is not None:
                        config = _obj_avatar_config(args)
                    elif args.avatar_source == "generic":
                        config = write_generic_avatar(_generic_avatar_path(args))
                    else:
                        if args.avatar_source == "photo" and args.avatar_photo is None:
                            raise ValueError("--avatar-source photo requires --avatar-photo")
                        config = args.avatar_config
                        if args.avatar_reset or not _saved_avatar_matches_backend(args):
                            _generate_personalized(args, args.avatar_photo if args.avatar_photo else frame)
                    avatar = _open_avatar(config, args)
                frame = _apply_avatar(frame, results, pipe, avatar)
            elif not args.avatar:
                frame = render(frame, results, emojis, pipe.classes, args.mode)
            if args.avatar:
                # Keep the avatar and show all seven classifier probabilities.
                # The source video remains unchanged; this adds a separate right panel.
                primary = max(results, key=lambda r: r.box[2] * r.box[3]) if results else None
                frame = cv2.hconcat([frame, build_sidebar(frame.shape[0], primary, pipe.classes, emojis)])
            out = out_dir / f"{path.stem}_emoji.png"
            cv2.imwrite(str(out), frame)
            print(f"  -> {out}")
            if not args.no_display:
                cv2.imshow(WINDOW, frame)
                if cv2.waitKey(0) & 0xFF in (ord("q"), 27):
                    break
    finally:
        if avatar is not None:
            avatar.close()
        cv2.destroyAllWindows()


def run_stream(pipe, emojis, args):
    if args.video:
        cap = cv2.VideoCapture(str(args.video))
    else:
        cap = cv2.VideoCapture(args.webcam, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(args.webcam)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {'video ' + str(args.video) if args.video else f'webcam {args.webcam}'}")

    writer = None
    mode, show_panel, fps = args.mode, True, 0.0
    snap_dir = RESULTS_DIR / "snapshots"
    last = time.perf_counter()

    overlay_3d = args.avatar and args.avatar_mode == "3d"      # 3D avatar overlay (DECA/FLAME or landmarks)
    mesh_avatar = args.avatar and args.avatar_mode == "mesh"   # live textured mesh, own window
    cartoon = args.avatar and args.avatar_mode == "cartoon"    # stylised head drawn over the face
    if mesh_avatar and args.no_display:
        raise SystemExit("--avatar-mode mesh opens its own window; remove --no-display")

    viewer = None            # the 3D overlay
    live = None              # the mesh window or the cartoon overlay
    personalized = False
    frames_seen = 0
    retry_at_frame = 0
    deca_executor = ThreadPoolExecutor(max_workers=1) if overlay_3d and args.avatar_obj is None and args.avatar_reconstructor == "deca" and args.avatar_source == "webcam" else None
    deca_future = None
    if overlay_3d:
        viewer, personalized = _initialize_avatar(args)
    elif mesh_avatar:
        from avatar_mesh import MeshAvatarViewer
        live = MeshAvatarViewer()
    elif cartoon:
        from avatar_cartoon import CartoonAvatarOverlay
        live = CartoonAvatarOverlay()
        if mode == "mask":                      # the avatar replaces the emoji mask
            mode = "off"
        if not args.no_display:                 # clicks drive the avatar's customise menu
            cv2.namedWindow(WINDOW)
            cv2.setMouseCallback(WINDOW, live.on_mouse)

    suggester, hotkey, flash, hint = EmojiSuggester(), None, None, ""
    if args.texting:
        try:
            hotkey = TextingHotkey(suggester, args.emoji_hotkey)
            hint = f"{args.emoji_hotkey.strip('<>').upper()} types this in any chat app"
            print(f"Texting mode: press {args.emoji_hotkey} in any app to type the emoji for your expression")
        except ImportError:
            print("--texting needs pynput: pip install pynput  (the 'e' copy key still works)")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if not args.video:
                frame = cv2.flip(frame, 1)  # mirror view feels natural for a webcam

            results, timings = pipe.process(frame)
            suggester.update(results)
            if overlay_3d:
                frames_seen += 1
                if deca_future is not None and deca_future.done():
                    try:
                        config = deca_future.result()
                        print(f"DECA reconstruction complete: {config}")
                        # Only the main GUI thread owns Panda3D.
                        viewer.close()
                        viewer = _open_avatar(args.avatar_config, args)
                        personalized = True
                    except Exception as exc:
                        print(f"DECA reconstruction failed: {exc}")
                        retry_at_frame = frames_seen + 900
                    finally:
                        deca_future = None
                if not personalized and args.avatar_source == "webcam" and frames_seen >= retry_at_frame and deca_future is None:
                    from avatar_bootstrap import suitable_bbox
                    if results:
                        candidate = max(results, key=lambda r: float(getattr(r, "confidence", 0)))
                        bbox = _face_bbox(candidate, frame)
                        if suitable_bbox(bbox, frame):
                            if deca_executor is not None:
                                deca_future = deca_executor.submit(_generate_personalized, args, frame.copy())
                                print("DECA reconstructing selected webcam frame; generic avatar remains active")
                            else:
                                viewer, personalized = _personalize_from_webcam(args, frame, viewer)
                            retry_at_frame = frames_seen + 60
                if viewer is not None:
                    frame = _apply_avatar(frame, results, pipe, viewer)
            elif cartoon:
                best = max(results, key=lambda r: r.confidence, default=None)
                frame = live.overlay(frame, best.label if best else "neutral", best.confidence if best else 0.0)
            elif mesh_avatar:
                if live.should_close():
                    break
                best = max(results, key=lambda r: r.confidence, default=None)
                live.update_frame(frame, best.label if best else "neutral", best.confidence if best else 0.0)
                live.update()
            if not overlay_3d:
                frame = render(frame, results, emojis, pipe.classes, mode, show_panel)
            elif show_panel:
                # The normal render() sidebar is bypassed in avatar mode.
                # Restore it here so FER2013's smoothed probabilities are
                # visible beside the 3D avatar, not drawn over the face.
                primary = max(results, key=lambda r: r.box[2] * r.box[3]) if results else None
                sidebar = build_sidebar(frame.shape[0], primary, pipe.classes, emojis)
                frame = cv2.hconcat([frame, sidebar])
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6)) if fps else 1.0 / max(now - last, 1e-6)
            last = now
            draw_hud(frame, fps, timings, pipe.threshold, mode)
            if hotkey is not None and hotkey.last_sent and now - hotkey.last_sent[1] < 1.5:
                flash = (f"Typed: {suggester.label}", now + 0.01)
            if hotkey is not None or (flash and now < flash[1]):
                draw_texting(frame, suggester.label, emojis, hint,
                             flash[0] if flash and now < flash[1] else None)

            if args.save:
                if writer is None:
                    args.save.parent.mkdir(parents=True, exist_ok=True)
                    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
                    writer_size = (frame.shape[1], frame.shape[0])
                    writer = cv2.VideoWriter(str(args.save), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, writer_size)
                # Toggling the side panel changes the width; keep the output size fixed.
                writer.write(frame if frame.shape[1::-1] == writer_size else cv2.resize(frame, writer_size))
            if args.no_display:
                continue

            if cartoon:
                live.draw_menu(frame)         # on screen only, not in the saved video
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("m"):
                mode = OVERLAY_MODES[(OVERLAY_MODES.index(mode) + 1) % len(OVERLAY_MODES)]
            elif key in (ord("+"), ord("=")):
                pipe.threshold = min(pipe.threshold + 0.05, 0.95)
            elif key in (ord("-"), ord("_")):
                pipe.threshold = max(pipe.threshold - 0.05, 0.0)
            elif key == ord("p"):
                show_panel = not show_panel
            elif cartoon and key in (ord("c"), ord("h"), ord("n")):
                live.handle_key(chr(key))     # c: customise menu, h: hairstyle, n: re-capture
            elif key == ord("e"):
                if suggester.emoji and set_clipboard(suggester.emoji):
                    flash = (f"Copied: {suggester.label} (paste into any chat)", time.perf_counter() + 1.5)
                else:
                    flash = ("No steady expression yet", time.perf_counter() + 1.5)
            elif key == ord("s"):
                snap_dir.mkdir(parents=True, exist_ok=True)
                path = snap_dir / f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(str(path), frame)
                print(f"Saved {path}")

    finally:
        cap.release()
        if hotkey is not None:
            hotkey.stop()
        if writer is not None:
            writer.release()
            print(f"Saved {args.save}")
        if viewer is not None:
            viewer.close()
        if live is not None:
            live.destroy()
        if deca_executor is not None:
            # Avoid a pending reconstruction keeping the application stuck on exit.
            deca_executor.shutdown(wait=False, cancel_futures=True)
        cv2.destroyAllWindows()


def main():
    # Windows consoles default to cp1252, which cannot print emoji characters.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    args = parse_args()
    if args.avatar_obj is not None and not args.avatar:
        raise SystemExit("--avatar-obj requires --avatar")
    if args.avatar_source == "photo" and args.avatar_photo is None and args.avatar:
        raise SystemExit("--avatar-source photo requires --avatar-photo path/to/image.jpg")
    if not (0.7 <= args.avatar_scale <= 2.5):
        raise SystemExit("--avatar-scale must be between 0.7 and 2.5")
    if not args.checkpoint.exists():
        raise SystemExit(f"Checkpoint {args.checkpoint} not found. Train one first:\n"
                         f"  python train.py --data data/fer2013.csv")
    options = dict(threshold=args.threshold, smoothing=args.smoothing, tta=args.tta,
                   calibration=not args.no_calibration, normalize_light=args.normalize_light)
    try:
        pipe = ExpressionPipeline(args.checkpoint, detector=args.detector, **options)
    except (ImportError, FileNotFoundError) as exc:
        if args.detector != "mediapipe":
            raise
        print(f"MediaPipe face finder unavailable ({exc}); falling back to --detector haar")
        args.detector = "haar"
        pipe = ExpressionPipeline(args.checkpoint, detector="haar", **options)
    emojis = EmojiLibrary(args.emoji_dir)
    print(f"Loaded {args.checkpoint} | classes {pipe.classes} | device {pipe.device} | "
          f"detector {args.detector} | calibration {'on' if pipe.bias is not None else 'off'}")
    if args.image:
        run_images(pipe, emojis, args)
    else:
        run_stream(pipe, emojis, args)


if __name__ == "__main__":
    main()
