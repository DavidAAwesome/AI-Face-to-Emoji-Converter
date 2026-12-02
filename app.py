"""Real-time facial-expression-to-emoji demo.

Examples:
    python app.py                          # webcam 0
    python app.py --webcam 1 --mode side   # second camera, emoji beside the face
    python app.py --video clip.mp4 --save results/clip_emoji.mp4
    python app.py --image photo.jpg group.png --save results/demo
    python app.py --avatar --avatar-mode cartoon   # cartoon head drawn over your face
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
import sys
import time
from pathlib import Path

import cv2

from emoji_converter.config import DEFAULT_CHECKPOINT, EMOJI_DIR, RESULTS_DIR
from emoji_converter.emoji_assets import EmojiLibrary
from emoji_converter.pipeline import ExpressionPipeline
from emoji_converter.texting import EmojiSuggester, TextingHotkey, set_clipboard
from emoji_converter.visualize import OVERLAY_MODES, draw_hud, draw_texting, render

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
    p.add_argument("--avatar", action="store_true", help="open a separate animated 3D avatar desktop window")
    p.add_argument("--avatar-mode", choices=["classic", "mesh", "cartoon"], default="classic",
                   help="classic: procedural cartoon head; mesh: live 3D face mesh textured from the webcam; "
                        "cartoon: personalised Memoji-style head drawn over the face in the video "
                        "(mesh and cartoon are prototypes and need mediapipe)")
    p.add_argument("--avatar-photo", type=Path, help="single image used to initialize the avatar's appearance")
    p.add_argument("--avatar-config", type=Path, default=RESULTS_DIR / "avatar.json",
                   help="path for saved avatar appearance JSON (reused if already present)")
    p.add_argument("--texting", action="store_true",
                   help="emoji suggestions for texting: a global hotkey types the emoji for your current "
                        "expression into whatever app has the cursor (needs pynput)")
    p.add_argument("--emoji-hotkey", default="<f8>", help="global hotkey for --texting, in pynput format")
    return p.parse_args()


def run_images(pipe, emojis, args):
    out_dir = args.save or RESULTS_DIR / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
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
        frame = render(frame, results, emojis, pipe.classes, args.mode)
        out = out_dir / f"{path.stem}_emoji.png"
        cv2.imwrite(str(out), frame)
        print(f"  -> {out}")
        if not args.no_display:
            cv2.imshow(WINDOW, frame)
            if cv2.waitKey(0) & 0xFF in (ord("q"), 27):
                break
    cv2.destroyAllWindows()


def load_avatar_or_none(args, initial_frame):
    """Create/reuse the appearance JSON and load the optional Panda3D viewer."""
    from avatar_generator import create_avatar
    from avatar_viewer import AvatarViewer

    config_path = args.avatar_config
    if not config_path.is_file():
        if args.avatar_photo is not None:
            photo = cv2.imread(str(args.avatar_photo))
            if photo is None:
                raise RuntimeError(f"Cannot read avatar photo: {args.avatar_photo}")
            source = photo
        else:
            source = initial_frame
        create_avatar(source, config_path)
        print(f"Created appearance config at {config_path}")
    else:
        print(f"Reusing avatar appearance config at {config_path}")
    return AvatarViewer(config_path)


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
    viewer = None
    if args.avatar and args.no_display and args.avatar_mode != "cartoon":
        raise SystemExit("--avatar requires a desktop display; remove --no-display")
    mesh_avatar = args.avatar and args.avatar_mode == "mesh"
    cartoon = args.avatar and args.avatar_mode == "cartoon"
    if args.avatar and args.video and not (mesh_avatar or cartoon):
        print("Avatar appearance will be initialized from the first detected video face unless --avatar-photo is supplied")
    if args.avatar and args.avatar_mode == "mesh":
        from avatar_mesh import MeshAvatarViewer
        viewer = MeshAvatarViewer()
    elif cartoon:
        from avatar_cartoon import CartoonAvatarOverlay
        viewer = CartoonAvatarOverlay()
        if mode == "mask":                      # the avatar replaces the emoji mask
            mode = "off"
        if not args.no_display:                 # clicks drive the avatar's customise menu
            cv2.namedWindow(WINDOW)
            cv2.setMouseCallback(WINDOW, viewer.on_mouse)
    suggester, hotkey, flash = EmojiSuggester(), None, None
    if args.texting:
        try:
            hotkey = TextingHotkey(suggester, args.emoji_hotkey)
            hint = f"{args.emoji_hotkey.strip('<>').upper()} types this in any chat app"
            print(f"Texting mode: press {args.emoji_hotkey} in any app to type the emoji for your expression")
        except ImportError:
            print("--texting needs pynput: pip install pynput  (the 'e' copy key still works)")
    from avatar_animator import get_avatar_expression
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if not args.video:
                frame = cv2.flip(frame, 1)  # mirror view feels natural for a webcam

            results, timings = pipe.process(frame)
            suggester.update(results)
            if cartoon:
                best = max(results, key=lambda r: r.confidence, default=None)
                frame = viewer.overlay(frame, best.label if best else "neutral", best.confidence if best else 0.0)
            elif mesh_avatar:
                if viewer.should_close():
                    break
                best = max(results, key=lambda r: r.confidence, default=None)
                viewer.update_frame(frame, best.label if best else "neutral", best.confidence if best else 0.0)
                viewer.update()
            elif args.avatar:
                if viewer is None and (args.avatar_config.is_file() or results or args.avatar_photo):
                    try:
                        viewer = load_avatar_or_none(args, frame)
                    except (ValueError, RuntimeError) as exc:
                        print(f"Avatar initialization: {exc}")
                        # Avoid retrying a missing/invalid photo on every frame.
                        if args.avatar_photo:
                            raise
                if viewer is not None:
                    if viewer.should_close():
                        break
                    # Use the main recognized face's predicted expression.
                    # Keep neutral when no confident face was classified.
                    best = max(results, key=lambda r: r.confidence, default=None)
                    label = (best.label if best is not None and
                             best.confidence >= pipe.threshold and
                             best.label != "uncertain" else "neutral")
                    viewer.update_expression(get_avatar_expression(label))
                    viewer.update()
            frame = render(frame, results, emojis, pipe.classes, mode, show_panel)
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6)) if fps else 1.0 / max(now - last, 1e-6)
            last = now
            draw_hud(frame, fps, timings, pipe.threshold, mode)
            if hotkey is not None and hotkey.last_sent and now - hotkey.last_sent[1] < 1.5:
                flash = (f"Typed: {suggester.label}", now + 0.01)
            if hotkey is not None or (flash and now < flash[1]):
                draw_texting(frame, suggester.label, emojis, hint if hotkey else "",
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
                viewer.draw_menu(frame)       # on screen only, not in the saved video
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
                viewer.handle_key(chr(key))   # c: customise menu, h: hairstyle, n: re-capture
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
            viewer.destroy()
        cv2.destroyAllWindows()


def main():
    # Windows consoles default to cp1252, which cannot print emoji characters.
    sys.stdout.reconfigure(errors="replace")
    args = parse_args()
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
