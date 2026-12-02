# AI-Face-to-Emoji-Converter

A real-time computer-vision project that detects facial expressions using a CNN trained on FER2013. It can **overlay PNG emojis** on faces or display a **personalized animated 3D avatar** with real-time facial tracking, estimated emotion probabilities, eyes, eyebrows, mouth, skin-tone adaptation, and a stylized hairstyle.

**CSI 571 — University at Albany**  
**Project authors:** David Aduku and DeAndre Lawson  
Originally proposed as *Facial Expression to Emoji Conversion Using Deep Learning*.

> **Start here:** If you only want the emoji converter, follow **Quick start A**. To run the personalized 3D avatar, follow **Quick start B** and the **3D avatar first-time setup**. These are separate modes of the same application. Run commands from the project root unless a section explicitly says to use the `third_party/DECA` directory.

## Contents

1. [Features](#features)
2. [Requirements and files you need](#requirements-and-files-you-need)
3. [Quick start A — emoji converter](#quick-start-a--emoji-converter)
4. [Quick start B — existing 3D avatar](#quick-start-b--existing-3d-avatar)
5. [3D avatar first-time setup](#3d-avatar-first-time-setup)
6. [How the avatar works](#how-the-avatar-works)
7. [Live avatar modes: mesh and cartoon](#live-avatar-modes-mesh-and-cartoon)
8. [Emoji for texting](#emoji-for-texting)
9. [Live emotion percentages and controls](#live-emotion-percentages-and-controls)
10. [Optional hairstyle configuration](#optional-hairstyle-configuration)
11. [Training and evaluation](#training-and-evaluation)
12. [Benchmarking and experiments](#benchmarking-and-experiments)
13. [Project layout](#project-layout)
14. [Troubleshooting](#troubleshooting)
15. [Limitations, privacy, and attribution](#limitations-privacy-and-attribution)

## Features

### Standard emoji mode

- Webcam, still-image, and video inputs.
- MediaPipe face finding (default), cropping each face the way FER2013 images are framed; Haar or YuNet as alternatives.
- FER2013 CNN classification of **angry, disgust, fear, happy, sad, surprise, neutral**.
- Face tracking and probability smoothing to reduce flicker.
- PNG emoji overlays, an optional side panel, snapshots, and an FPS/latency display.
- An **uncertain** fallback when confidence is below the chosen threshold.
- Per-class **calibration** (`calibrate.py`) so the under-predicted *sad* and *fear* classes are easier to trigger.
- **Emoji for texting:** press F8 in any chat app to type the emoji for your current expression (`--texting`).

| Expression | Emoji | Expression | Emoji |
|---|---|---|---|
| Happy | 😀 | Fear | 😨 |
| Sad | 🙁 | Disgust | 🤢 |
| Angry | 😠 | Neutral | 😐 |
| Surprise | 😮 | Uncertain | 🤔 |

PNG assets are loaded from `assets/emojis/`, keeping their appearance consistent across supported systems.

### 3D avatar mode (Options A + B)

- Personalized face geometry from **DECA / FLAME**, saved as `deca_face.obj`.
- **MediaPipe Face Mesh** tracks head position, eye blinking/gaze, lip movement, and eyebrow changes.
- **Panda3D** renders an avatar over the webcam image.
- **Option A** supplies visible procedural eyes, eyelids, eyebrows, teeth, and mouth components; the user's webcam eyes and mouth are not intentionally shown as cutouts.
- **Option B** blends precomputed FLAME expression offsets into the face surface, plus jaw movement. This is not a full neural reconstruction on every frame.
- Camera-based skin and hair **appearance/color** adjustment and a stylized, close-fitting procedural hair shape.
- Optional captured hair image overlay, if the relevant capture helper and assets are installed.
- Live emotion side panel with the highest predicted expression, confidence, and all seven class probabilities.

**Scope:** The current avatar is an approximation. Its hair is not strand-by-strand reconstruction; eyes and teeth remain procedural; and expressions depend on tracking and classifier quality. A 3D avatar overlay is **not a privacy/anonymization guarantee** (for example, if tracking fails, the underlying camera image may be visible).

### Live avatar modes (mesh and cartoon)

Two further avatar designs run live from MediaPipe Face Landmarker, with no offline reconstruction step:

- **`--avatar-mode mesh`:** the user's own face as a 3D mesh, textured from the webcam every frame, in a separate Panda3D window.
- **`--avatar-mode cartoon`:** a personalised, Memoji-style head drawn over the face in the video. Skin, hair and eye colour, hairstyle, facial hair, glasses and hats are detected automatically, and an on-screen menu (`c`) lets you change them live.

## Requirements and files you need

### Hardware / platform

- **Windows 10/11** is the documented and tested workflow in this project. A working webcam is needed for live mode; still images can be processed without one.
- **CPU is sufficient** for the working geometry-only DECA reconstruction and runtime avatar. An NVIDIA GPU is optional, not required for this documented path.
- Python **3.12.x** in the *main* `.venv` (the working project used Python 3.12.6).
- **MediaPipe 0.10.21** in the main `.venv`. It provides both the legacy `mp.solutions` API used by the 3D avatar and the Tasks API (Face Landmarker, selfie segmenter) used by the MediaPipe detector and the mesh/cartoon avatars. MediaPipe 1.x (the only version for Python 3.13) drops `mp.solutions`: everything except the 3D avatar still runs there.
- **Anaconda/Miniconda** with a separate Python **3.8** `deca-env` for the older DECA code and one-time model generation.
- Additional disk space for package environments, trained weights, and outputs. Exact requirements depend on installed packages and checkpoint files.

### Files that must be present

This README describes the **combined final project**, not the original emoji-only repository. Ensure the current project includes the later avatar additions (`avatar_face_rig.py`, `flame_runtime.py`, the updated `avatar_viewer.py`, `avatar_overlay.py`, and `app.py`). The original README and original `requirements.txt` do **not** on their own install all avatar components.

**For ordinary inference:**

- `checkpoints/best_model.pt` — a previously trained classifier checkpoint, or a checkpoint you train yourself.
- `assets/emojis/` — PNG emoji assets for emoji mode.
- `assets/models/face_landmarker.task` — for the default MediaPipe detector and the mesh/cartoon avatars (without it the app falls back to Haar). `assets/models/selfie_multiclass_256x256.tflite` adds hairstyle and accessory detection to the cartoon avatar. Download commands are in [Live avatar modes](#live-avatar-modes-mesh-and-cartoon).
- `assets/3d_face/deca_face.obj` — a personalized mesh for `--avatar-obj` mode.
- Matching `deca_face.landmarks.json` and `deca_face.jaw.npz` improve alignment and jaw motion.
- Matching `deca_face.flame.npz` enables Option B mesh expressions. Without it, the application falls back to Option A. Its `.flame.report.json` is a generation report.

**For creating a new person's 3D avatar:**

- The DECA repository at `third_party/DECA/` with its licensed FLAME assets and DECA pretrained checkpoint (`data/deca_model.tar`, `data/generic_model.pkl`, and the other files DECA needs).
- `capture_deca_face.py` in the main project directory.
- `demo_cpu_mesh_neutral.py` and `export_flame_expressions.py` in `third_party/DECA/`.
- Compatible DECA modifications for CPU-only geometry export, as described below.

The FER2013 **training dataset is not necessary to run inference with an existing checkpoint**. Likewise, a functioning avatar with an existing matching OBJ/FLAME archive does **not** need to rerun DECA on startup.

## Quick start A — emoji converter

### 1. Open PowerShell in the project root

```powershell
cd "C:\path\to\AI-Project"
```

### 2. Create the main environment (first time only)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

You do **not** have to activate the virtual environment. Using `\.venv\Scripts\python.exe` directly avoids PowerShell's script execution-policy restriction.

> If the project includes both `opencv-python` and `opencv-contrib-python`, **do not install multiple OpenCV wheel variants into the same environment**. The working MediaPipe setup may install `opencv-contrib-python`; both provide the `cv2` module. See [Troubleshooting](#troubleshooting).

### 3. Check the classifier checkpoint

Ensure `checkpoints/best_model.pt` exists. Otherwise, train the model as explained in [Training and evaluation](#training-and-evaluation), or pass another valid checkpoint with `--checkpoint`.

### 4. Launch

```powershell
.\.venv\Scripts\python.exe app.py
```

Other inputs:

```powershell
.\.venv\Scripts\python.exe app.py --webcam 1
.\.venv\Scripts\python.exe app.py --image me.jpg friends.png
.\.venv\Scripts\python.exe app.py --video clip.mp4 --save results/clip_emoji.mp4
.\.venv\Scripts\python.exe app.py --texting                       # F8 types your emoji into any chat app
.\.venv\Scripts\python.exe app.py --avatar --avatar-mode cartoon  # cartoon head over your face
```

## Quick start B — existing 3D avatar

This is the shortest path **when `deca_face.obj`, its supporting files, and the updated avatar code are already available**.

### 1. Install avatar runtime dependencies in the main `.venv`

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install "mediapipe==0.10.21" panda3d
```

MediaPipe 0.10.21 is used because the supplied tracking code expects `mediapipe.solutions.face_mesh`. Keep NumPy, pandas, OpenCV, and MediaPipe versions mutually compatible. A known working combination for this project's Windows/Python 3.12 setup used **NumPy 1.26.4** and **pandas 2.2.3**; newer pandas releases may require NumPy 2.x. If pip reports that conflict, run:

```powershell
.\.venv\Scripts\python.exe -m pip install "numpy==1.26.4" "pandas==2.2.3"
.\.venv\Scripts\python.exe -m pip check
```

Check imports:

```powershell
.\.venv\Scripts\python.exe -c "import cv2, mediapipe, panda3d, torch; print('Avatar dependencies import successfully')"
```

### 2. Verify the personalized files

Typical contents:

```text
assets/3d_face/
  deca_face.obj
  deca_face.landmarks.json
  deca_face.jaw.npz
  deca_face.flame.npz
  deca_face.flame.report.json
  source_crop.jpg                  # needed for regenerating Option B data
  source_crop.validated.json      # needed for regenerating Option B data
```

The `.flame.npz` file must correspond to the **same neutral OBJ**. Do not copy expression archives from another person's model.

If `check_flame_setup.py` is available, run:

```powershell
.\.venv\Scripts\python.exe check_flame_setup.py
```

### 3. Launch the 3D avatar with the emotion panel

```powershell
.\.venv\Scripts\python.exe app.py --avatar --avatar-obj "assets/3d_face/deca_face.obj"
```

With a valid FLAME archive, the terminal should report a message similar to:

```text
Option B FLAME expression animation enabled: smile, frown, brow_raise, brow_down, surprise, disgust
```

If the archive is missing, the app should report **Option A fallback**. The procedural facial features can still work, but the Option B deformations are unavailable.

## 3D avatar first-time setup

Follow this section **only when you need to generate a new personalized face**. It uses **two isolated Python environments**; do not install DECA's legacy requirements into your main Python 3.12 `.venv`.

### Step 1 — Install the main capture and rendering modules

Install the main `.venv` dependencies under **Quick start B**. Confirm these newer project scripts exist in `AI-Project/`:

- `capture_deca_face.py`
- `avatar_viewer.py`, `avatar_overlay.py`, `avatar_face_rig.py`
- `flame_runtime.py`, `avatar_animator.py`
- `app.py`, `check_flame_setup.py` (if supplied)

### Step 2 — Prepare the separate DECA environment (Anaconda Prompt)

Install **Anaconda or Miniconda** and open **Anaconda Prompt** (not the legacy `install_conda.sh` script under Windows).

```bat
conda create -n deca-env python=3.8 pip -y
conda activate deca-env
python --version
```

Navigate to the checkout:

```bat
cd /d "C:\path\to\AI-Project\third_party\DECA"
```

The DECA repository and pretrained assets must be obtained from the official project and any necessary FLAME distribution under their respective license terms: [DECA](https://github.com/yfeng95/DECA) and [FLAME](https://flame.is.tue.mpg.de/). These weights are **not automatically supplied by this README**.

The Windows CPU-only version of this project was brought up using compatible legacy libraries, notably **PyTorch 1.7.1**, **torchvision 0.8.2**, **Kornia 0.5.0**, **Chumpy 0.70**, and **NumPy 1.23.5**. DECA's original `requirements.txt` may pin mutually incompatible versions (`torch==1.6.0`, `torchvision==0.7.0`, `kornia==0.4.0`). If using the provided CPU-compatible project code, keep its tested versions aligned rather than blindly installing those original pins.

For example, in `deca-env` (with compatible PyTorch / torchvision already installed):

```bat
python -m pip install "pip<24" "setuptools<60" wheel "numpy==1.23.5" "scipy==1.10.1"
python -m pip install chumpy==0.70 --no-build-isolation
```

A previously working installation used the following PyTorch installation through Conda:

```bat
conda install pytorch==1.7.1 torchvision==0.8.2 cpuonly -c pytorch
```

Confirm that the DECA `requirements.txt` uses compatible PyTorch, torchvision, and Kornia versions before proceeding. If installing Pillow or other imaging packages triggers a Conda JPEG solver conflict, keep the existing working environment; use a compatible binary wheel or reconcile package versions rather than indiscriminately upgrading dependencies.

```bat
python -m pip install -r requirements.txt
python -c "import torch, torchvision, kornia, chumpy; print('DECA imports successfully')"
```

**Legacy DECA code compatibility (CPU-only):** The version of DECA used in this project required:

- In `decalib/datasets/detectors.py`, newer `face-alignment` versions require `face_alignment.LandmarksType.TWO_D` rather than `_2D` (and the detector was set to CPU).
- Some versions of `face-alignment` pass `weights_only=True` to `torch.load`, which **PyTorch 1.7.1 does not accept**. Adjust the incompatible call in the installed `face_alignment/api.py`, or use a matching library version. Only load trusted checkpoint files.
- In `decalib/deca.py`, checkpoint loading needed `torch.load(model_path, map_location=self.device)` to load CUDA-saved weights on a CPU.
- The standard DECA renderer attempts to compile a CUDA rasterizer, even for CPU reconstruction. For the provided **geometry-only exporter**, `self._setup_renderer(self.cfg.model)` was disabled in `DECA.__init__`. Consequently, the standard full rendering demo is **not** the supported path in this setup.

Do not change an existing working DECA checkout simply because you are reading this section. These are **reproducibility notes**, not commands to reapply if your installation already works.

### Step 3 — Capture and validate a frontal face image (main PowerShell / `.venv`)

Close programs using the webcam. From the **main project directory**, run:

```powershell
.\.venv\Scripts\python.exe capture_deca_face.py --output "assets/3d_face/source_crop.jpg"
```

Face the camera with good light and a neutral expression. Press **Space** when the green **FACE READY** message appears; press **Q** to cancel. The capture helper rejects an unsuitable face rather than silently reconstructing an unrecognized image.

Expected files:

```text
assets/3d_face/source_crop.jpg
assets/3d_face/source_crop.validated.json
```

The `.validated.json` file records a hash of the approved 224×224 crop. **Do not modify the crop afterward**; if it changes, recapture.

Alternatively, when supported by the helper, use `--image path/to/photo.jpg` to validate a supplied frontal photo.

### Step 4 — Export the neutral OBJ and jaw data (DECA Anaconda Prompt)

In **Anaconda Prompt**, activate `deca-env`, change into `third_party/DECA`, and run:

```bat
python demo_cpu_mesh_neutral.py --image "..\..\assets\3d_face\source_crop.jpg" --pre-cropped --output "..\..\assets\3d_face\deca_face.obj"
```

This produces the mesh and matching metadata:

```text
assets/3d_face/deca_face.obj
assets/3d_face/deca_face.landmarks.json
assets/3d_face/deca_face.jaw.npz
```

If the model checkpoint is missing, DECA cannot generate a new mesh. If the validation marker is missing or fails its hash check, run Step 3 again rather than bypassing validation.

### Step 5 — Generate Option B FLAME expression shapes (same DECA prompt)

```bat
python export_flame_expressions.py --image "..\..\assets\3d_face\source_crop.jpg" --obj "..\..\assets\3d_face\deca_face.obj"
```

Expected outputs:

```text
assets/3d_face/deca_face.flame.npz
assets/3d_face/deca_face.flame.report.json
```

The expression generator checks that the archive matches the neutral OBJ and source image. **Do not ignore mismatch errors** or copy an unrelated archive to make it pass.

### Step 6 — Verify and launch (main PowerShell / `.venv`)

```powershell
.\.venv\Scripts\python.exe check_flame_setup.py
.\.venv\Scripts\python.exe app.py --avatar --avatar-obj "assets/3d_face/deca_face.obj"
```

To return to Option A without changing the rest of the avatar, temporarily rename `deca_face.flame.npz` to something such as `deca_face.flame.disabled.npz`, then restart the application.

## How the avatar works

```text
Webcam / Image
     |
     +--> Face detection / FER2013 CNN --> 7 emotion probabilities --> emoji or panel
     |
     +--> MediaPipe facial landmarks --> blinks, gaze, mouth, brows, pose
                                                |
                       FLAME neutral OBJ + jaw + expression offsets
                                                |
                      Panda3D face / procedural eyes, teeth, eyebrows, hair
                                                |
                                 Tracked 3D avatar composited on webcam
```

**Option A** is a procedural facial rig: it supplies the visible eyelids, eyeballs, brows, and mouth/teeth. **Option B** uses *precomputed* FLAME facial-expression displacements and jaw motion on the same personalized mesh. The FER2013 CNN supplies a probabilistic expression class; landmark measurements can modify blinking, smiling, eyebrow movement, and mouth opening each frame. Camera illumination affects skin/hair color sampling.

No fresh FLAME/DECA inference is required each webcam frame after the OBJ and expression archive have been generated.

## Live avatar modes: mesh and cartoon

Both modes need `mediapipe` and `panda3d` plus the Face Landmarker model; the cartoon's hairstyle and accessory detection also uses the selfie segmenter:

```powershell
curl.exe -L -o assets/models/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task
curl.exe -L -o assets/models/selfie_multiclass_256x256.tflite https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite

.\.venv\Scripts\python.exe app.py --avatar --avatar-mode cartoon
.\.venv\Scripts\python.exe app.py --avatar --avatar-mode mesh
```

- **Cartoon** (`avatar_cartoon.py`): rendered offscreen and composited over the head. During the first second it captures the person's look and neutral expression; when a new person appears (after about 2.5 s without a face) it re-captures automatically. MediaPipe's 52 expression scores drive blinks, gaze, brows and mouth, and a confident CNN label adds a little extra to the matching expression. Keys: `c` customise menu (click `<` `>`), `h` next hairstyle, `n` re-capture.
- **Mesh** (`avatar_mesh.py`): the 478 tracked landmarks become a textured mesh, so it shows the user's own face and expressions exactly. Arrow keys orbit, `f` toggles head-pose following, `r` resets the view.

## Emoji for texting

The app keeps track of your latest *steady* expression (held for about half a second). Press `e` in the video window to copy its emoji to the clipboard, or start with `--texting` and press **F8** in any chat app (Discord, WhatsApp Web, Teams, Notepad…) to type the emoji where your cursor is. It keeps the last steady expression while you look down at the keyboard, and your previous clipboard text is restored afterwards. Change the key with `--emoji-hotkey "<f9>"`. Needs `pip install pynput`.

```powershell
.\.venv\Scripts\python.exe app.py --texting
```

## Live emotion percentages and controls

In the latest avatar-capable `app.py`, the **right panel** is available in both emoji mode and avatar mode. It displays the **dominant emotion**, its estimated confidence, and percentages/bars for all model classes. The numbers are classifier probabilities; they are **not objective measurements of a person's feelings** and may be unstable under difficult lighting.

| Key | Action |
|---|---|
| `p` | Show / hide the emotion probability side panel |
| `s` | Save a snapshot to `results/snapshots/` |
| `q` / `Esc` | Quit |
| `+` / `-` | Increase / decrease the confidence threshold |
| `m` | Cycle emoji overlay **mask → side → off** (standard emoji mode); avatar mode remains avatar-focused |
| `e` | Copy the emoji for your current steady expression to the clipboard |
| `c` / `h` / `n` | Cartoon avatar: customise menu / next hairstyle / re-capture the person |
| `F8` (any app) | With `--texting`: type the emoji for your current expression where the cursor is |

Examples:

```powershell
# Plain emoji mode with the default webcam
.\.venv\Scripts\python.exe app.py

# Main 3D avatar with seven-probability panel
.\.venv\Scripts\python.exe app.py --avatar --avatar-obj "assets/3d_face/deca_face.obj"

# Different webcam, smaller avatar, and minor horizontal offset
.\.venv\Scripts\python.exe app.py --webcam 1 --avatar --avatar-obj "assets/3d_face/deca_face.obj" --avatar-scale 0.95 --avatar-x-offset 0.02

# Save a processed video
.\.venv\Scripts\python.exe app.py --video clip.mp4 --avatar --avatar-obj "assets/3d_face/deca_face.obj" --save results/avatar_clip.mp4
```

Other useful command-line options include `--threshold`, `--smoothing`, `--tta`, `--detector {mediapipe,haar,yunet}`, `--no-calibration`, `--normalize-light`, `--avatar-mode {3d,mesh,cartoon}`, `--texting`, `--emoji-hotkey`, `--avatar-y-offset`, `--avatar-no-tilt`, `--width`, and `--no-display` (check `python app.py --help` for the exact active version).

**Custom emoji assets:** put `happy.png`, `sad.png`, and other emotion-named RGBA files in a folder and pass `--emoji-dir path/to/folder`; the system uses its fallback for missing files.

## Optional hairstyle configuration

The latest avatar uses **procedural short textured hair** attached to the head root. Hair color can be sampled from the live camera. It does not reproduce every strand of the user's hairstyle.

For the current viewer, the hair-height setting is an optional environment variable (PowerShell):

```powershell
$env:AVATAR_HAIR_HEIGHT = '0.18'   # shorter; default 0.23
.\.venv\Scripts\python.exe app.py --avatar --avatar-obj "assets/3d_face/deca_face.obj"
```

Try `0.28` for taller hair. The supported range in the supplied hair-upgrade viewer is **0.14–0.38**. Restart the program after changing the value.

If `capture_avatar_hair.py` was included in your project's optional hair-layer upgrade, it can create:

```text
assets/3d_face/avatar_hair.png
assets/3d_face/avatar_hair.json
```

Run it from the main `.venv`:

```powershell
.\.venv\Scripts\python.exe capture_avatar_hair.py
```

**Note:** This is an optional **2.5D image layer** in versions of `avatar_overlay.py` that support it, not a true 3D hair reconstruction. If it produces rectangular artifacts, rename or remove the PNG and JSON together and use the procedural hairstyle. Some later hair-upgrade instructions specifically recommend disabling the captured image layer during initial testing.

## Training and evaluation

### FER2013 dataset

Download either supported format into `data/`:

- **Image folders:** [Kaggle `msambare/fer2013`](https://www.kaggle.com/datasets/msambare/fer2013), extracted into `data/fer2013/train/<class>/*.png` and `data/fer2013/test/<class>/*.png`; training data is further split for validation.
- **CSV:** [FER challenge dataset](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data) saved as `data/fer2013.csv`; the `Training`, `PublicTest`, and `PrivateTest` partitions are used as train/validation/test.

The test partition is not used for fitting the model or selecting checkpoints.

### Train the classifier

```powershell
.\.venv\Scripts\python.exe train.py --data data/fer2013.csv
.\.venv\Scripts\python.exe train.py --data data/fer2013 --arch resnet18 --lr 3e-4 --out checkpoints/resnet18.pt
```

The baseline writes `checkpoints/best_model.pt`. Optional flags include `--no-augment`, `--balance weights`, `--balance sampler`, `--balance none`, `--merge disgust=angry`, `--epochs 30`, `--patience 8`, and `--limit 1000`. A merged class set changes the checkpoint's labels and available emoji probabilities, so use an appropriate compatible checkpoint if the UI requires seven emotions.

### Evaluate a checkpoint

```powershell
.\.venv\Scripts\python.exe evaluate.py --data data/fer2013.csv --checkpoint checkpoints/best_model.pt
.\.venv\Scripts\python.exe evaluate.py --data data/fer2013.csv --checkpoint checkpoints/best_model.pt --tta
```

Results are saved under `results/<checkpoint-name>/` and can include:

- `metrics.json`: accuracy, class precision/recall/F1, and summary statistics.
- `confusion_matrix.png`: counts and row-normalized confusion matrix.
- `threshold_sweep.png` / `.json`: confidence threshold coverage versus accuracy.
- `robustness.png` / `.json`: performance under synthetic changes in lighting, contrast, blur, noise, rotations, occlusion, low resolution, and mirroring.
- `training_curves.png`: learning curves, when training history exists.

`--tta` averages predictions for the original image and its mirrored counterpart.

### Calibrate the classes (optional, recommended)

```powershell
.\.venv\Scripts\python.exe calibrate.py --data data/fer2013
```

The model under-predicts *sad* and *fear*. `calibrate.py` adds a small per-class bias to the scores, tuned on the validation split to maximise macro-F1, and saves it as `checkpoints/best_model.calibration.json`, which `app.py` then loads automatically (`--no-calibration` turns it off). By default *sad*, *fear* and *disgust* may only be made easier to trigger (`--boost`). On the test set this raised sad recall from 0.47 to 0.57 and fear from 0.40 to 0.47, kept disgust at 0.71, and left accuracy unchanged at 65.6%. Re-run it after retraining.

## Benchmarking and experiments

```powershell
.\.venv\Scripts\python.exe benchmark.py --frames 300
.\.venv\Scripts\python.exe benchmark.py --video clip.mp4 --detector mediapipe
.\.venv\Scripts\python.exe benchmark.py --model-only checkpoints/best_model.pt
```

The original experiments command is:

```powershell
.\.venv\Scripts\python.exe run_experiments.py --data data/fer2013.csv --epochs 30
```

Experimental configurations include:

| Experiment | Goal |
|---|---|
| `baseline` | VGG-style CNN |
| `small_cnn` | Smaller/faster architecture |
| `resnet18_transfer` / `resnet18_scratch` | Transfer learning versus training from scratch |
| `no_augment` | Effect of data augmentation |
| `balanced_sampler` | Sampling instead of weighted loss |
| `merge_disgust` | Six-class classification after merging disgust into angry |

The experiment runner writes a comparison report to `results/experiments.md`.

## Project layout

The **combined** version resembles the following (some optional helper modules may be absent in a reduced checkout):

```text
AI-Project/
├── README.md
├── requirements.txt
├── app.py                         # webcam/image/video app + avatar + emotion panel
├── train.py
├── evaluate.py
├── benchmark.py
├── run_experiments.py
├── calibrate.py                   # per-class score calibration for the classifier
├── face_tracker.py                # MediaPipe Face Landmarker wrapper (mesh/cartoon avatars)
├── avatar_mesh.py                 # --avatar-mode mesh: live textured face mesh
├── avatar_cartoon.py              # --avatar-mode cartoon: Memoji-style overlay + customise menu
├── avatar_viewer.py               # Panda3D geometry, procedural hair, FLAME blend
├── avatar_overlay.py              # MediaPipe tracking and avatar compositing
├── avatar_face_rig.py             # eyes, lids, eyebrows, mouth, teeth
├── avatar_animator.py             # FER2013 emotion presets
├── flame_runtime.py               # loads FLAME expression offsets
├── capture_deca_face.py          # validated image crop for DECA
├── capture_avatar_hair.py         # optional hairstyle image layer
├── check_flame_setup.py           # optional integrity check
├── assets/
│   ├── emojis/
│   ├── models/                     # MediaPipe .task/.tflite files (downloaded, not in git)
│   └── 3d_face/
│       ├── deca_face.obj
│       ├── deca_face.landmarks.json
│       ├── deca_face.jaw.npz
│       ├── deca_face.flame.npz
│       ├── deca_face.flame.report.json
│       ├── source_crop.jpg
│       ├── source_crop.validated.json
│       └── avatar_hair.png / avatar_hair.json    # optional
├── checkpoints/
│   └── best_model.pt
├── emoji_converter/
│   ├── config.py                   # paths and class names
│   ├── data.py                     # FER2013 input and preprocessing
│   ├── model.py                    # CNN model architectures/checkpoints
│   ├── face_detector.py            # Haar/YuNet detectors
│   ├── align.py                    # MediaPipe face finding + FER2013-style crops
│   ├── texting.py                  # emoji suggestions for texting (F8 / clipboard)
│   ├── pipeline.py                 # classifier, calibration and frame tracking
│   ├── emoji_assets.py             # emoji assets
│   └── visualize.py                # emoji overlays/HUD
├── third_party/
│   └── DECA/
│       ├── demo_cpu_mesh_neutral.py
│       ├── export_flame_expressions.py
│       ├── decalib/
│       └── data/                    # official third-party assets (licenses apply)
├── results/                        # runtime-generated outputs
└── tests/
    └── test_pipeline.py           # optional smoke tests
```

## Troubleshooting

| Symptom | Likely cause / action |
|---|---|
| PowerShell says `Activate.ps1 cannot be loaded` | Use `\.venv\Scripts\python.exe` directly. Activation is not required. |
| `OpenCV ... has no Haar cascades` | Ensure a compatible **OpenCV 4.x** install in the environment actually running `app.py`; check `cv2.__version__` and `cv2.data.haarcascades`. Avoid mixing multiple OpenCV wheel variants. |
| MediaPipe imports but `mp.solutions` is missing | The tracking code expects the legacy FaceMesh API; use the tested MediaPipe 0.10.21 setup in the main `.venv`. |
| NumPy/pandas dependency conflict | Use a compatible pair, such as NumPy 1.26.4 with pandas 2.2.3, then `python -m pip check`. |
| `Checkpoint ... not found` | Put the trained `.pt` checkpoint under `checkpoints/` or pass `--checkpoint path/to/model.pt`; train first if no checkpoint exists. |
| `--avatar-obj` reports a missing file | Check that `assets/3d_face/deca_face.obj` exists and run from the project root. |
| `No faces were detected` during DECA capture | Use `capture_deca_face.py` with bright frontal lighting; avoid exporting from an unvalidated input. |
| `AttributeError: _2D` in DECA | Old `face-alignment` API name; use `LandmarksType.TWO_D` with an appropriate version. |
| `weights_only is an invalid keyword argument` | Newer `face-alignment` code calling older PyTorch; use compatible API or remove unsupported `weights_only` in that trusted load call. |
| Chumpy `cannot import name 'bool' from numpy` | Legacy Chumpy needs an older compatible NumPy; the working DECA environment used NumPy 1.23.5. |
| PyTorch tries to load a CUDA checkpoint on CPU | Load with `map_location=self.device` in DECA checkpoint-loading code. |
| `CUDA_HOME environment variable is not set` | DECA's original renderer is attempting CUDA compilation. Use the provided **CPU geometry-only exporter** and skip renderer setup; do not install CUDA just for this path. |
| Missing / mismatched `.flame.npz` | Rerun `export_flame_expressions.py` with the **same validated crop and neutral OBJ**; do not override the integrity check. |
| Black blocks, floating hair, or bowl-shaped hair | Use the most recent compatible viewer; disable optional `avatar_hair.png` and `.json` together if they cause artifacts; adjust `AVATAR_HAIR_HEIGHT`. |
| Emotion panel not visible | Press `p` or check that `app.py` includes the avatar-compatible sidebar update. |
| Avatar looks neutral when you are angry/sad | Classifier confidence, landmark measurement, and emotion mapping may disagree; check probability bars and lighting. |
| Low FPS | Close other webcam apps; reduce frame resolution with `--width 640`; disable `--tta`; try CPU-friendly settings. |
| Camera doesn't open | Close other camera programs, verify Windows camera permissions, or try `--webcam 1`. |
| `MediaPipe face finder unavailable ... falling back to --detector haar` | Download `assets/models/face_landmarker.task` (see [Live avatar modes](#live-avatar-modes-mesh-and-cartoon)) and install `mediapipe`. |
| F8 does nothing with `--texting` | Install `pynput`, start the app with `--texting`, and press the real key: programs cannot trigger the global hotkey by simulating it. |

For diagnostic checks, from PowerShell in the main project:

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import cv2, mediapipe as mp; print(cv2.__version__, mp.__version__, hasattr(mp, 'solutions'))"
.\.venv\Scripts\python.exe app.py --help
```

## Limitations, privacy, and attribution

- **Emotion labels are model predictions, not verified emotional or psychological states.** FER2013 is a small, 48×48 grayscale facial-expression dataset with labeling and domain limitations. Lighting, angle, makeup, and occlusion can affect results.
- **Avatar completeness:** This version uses a neutral 3D FLAME face plus procedural facial details and precomputed FLAME expression offsets. It is not a photorealistic full-head capture, full inverse-rendering pipeline, or production-quality facial rig.
- **Hair:** The procedural short textured hairstyle is an approximation; the optional `avatar_hair.png` overlay is an image-based hair layer, not a 3D strand reconstruction.
- **Face concealment:** The underlying webcam feed can still appear outside the overlay, at edges, or when face tracking fails. Do not rely on this program to hide someone's identity, for privacy-sensitive recording, or for security applications.
- **User data:** Captured photos, facial meshes, model-specific JSON/NPZ files, and saved screenshots/videos may be personally identifying. Obtain consent, store them securely, and do not commit personal assets or large model weights to a public repository without permission.
- **Dependency and model licensing:** DECA and FLAME have their own terms; check the official repositories before sharing pretrained files or distributing a bundled version. Other library/package licenses also apply.
- **Provenance:** This documentation combines the original emoji-classifier README with the project's subsequently developed avatar modules and the CPU-only Windows configuration used for them. If you share the repository, ensure every documented script and dependency is actually included; this README alone does not install missing source files or pretrained checkpoints.
