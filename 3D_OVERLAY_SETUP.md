# 3D avatar overlay for AI-Face-to-Emoji-Converter

This patch makes the **3D avatar appear over the face in the existing OpenCV webcam preview**, instead of opening a second Panda3D window. The normal 2D emoji mode still works when `--avatar` is omitted.

## Replace/add these files in the project root

- `app.py` (replace the integrated version; back up your existing copy)
- `avatar_viewer.py` (replace)
- `avatar_overlay.py` (NEW)

Keep the following files **unchanged**:

- `avatar_generator.py` (use the newest version linked to `face_reconstruction/`)
- `avatar_animator.py`
- `face_reconstruction/` directory
- `emoji_converter/` directory
- `checkpoints/best_model.pt`
- `assets/emojis/`, `train.py`, `evaluate.py`, etc.

## Install

Open VS Code terminal in the project root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install panda3d mediapipe
```

## Run: initial webcam frame used for the avatar

```powershell
.\.venv\Scripts\python.exe app.py --avatar --avatar-reset --mode off
```

The first face identified is used to save the avatar configuration at `results/avatar.json` (or the path from `--avatar-config`). Subsequent runs reuse this JSON unless `--avatar-reset` is supplied. Only the **primary** classified face is overlaid.

## Run: use one photo for identity + live webcam for emotion

```powershell
.\.venv\Scripts\python.exe app.py --avatar --avatar-photo "person.jpg" --avatar-reset --mode off
```

## Adjust avatar size

```powershell
.\.venv\Scripts\python.exe app.py --avatar --avatar-scale 1.6 --mode off
```

Use smaller scales such as 1.15 if the avatar covers too much of the person's head. Valid values are 0.7 to 2.5.

## Single photo mode

```powershell
.\.venv\Scripts\python.exe app.py --image "person.jpg" --avatar --avatar-reset --no-display
```

This saves `results/demo/person_emoji.png`.

## Record video

```powershell
.\.venv\Scripts\python.exe app.py --video "clip.mp4" --avatar --save "results/clip_avatar.mp4" --no-display
```

## Controls

- `q` or `Esc`: quit
- `s`: save screenshot
- `+` / `-`: change confidence threshold
- `--avatar-reset`: regenerate saved avatar appearance

## Implementation details and limitations

- Panda3D draws the existing 3D model into an offscreen render buffer. OpenCV composites it over the detected face. No browser or second avatar window is needed.
- The 3D head follows the face center and size using a smoothed face bounding box; it is **not** yet precise full 3D pose tracking (turning head pitch/yaw/roll accurately requires a separate landmark/pose pipeline).
- Emotion classification drives expression presets. In the current avatar, blinking and lip movements are not individually tracked in real time.
- The model is a procedurally stylized approximation. It is **not** a guaranteed accurate reconstruction of the person's identity or hairstyle.
- The code relies on the `emoji_converter` modules already in your existing project. Those modules and your trained checkpoint were not available in this patch's container, so end-to-end validation was not possible.
- Panda3D framebuffer alpha behavior can vary by GPU/driver. The renderer includes a magenta-background fallback to recover transparency if an alpha channel is not available; minor pink edge artifacts can occur.
- The overlay currently replaces only the **highest-confidence face**. The normal 2D pipeline can still process multiple faces.
