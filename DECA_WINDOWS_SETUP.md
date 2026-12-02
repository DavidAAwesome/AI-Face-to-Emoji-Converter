# DECA integration for AI-Face-to-Emoji-Converter (Windows / VS Code)

## What was changed

- `app.py`: retains original FER2013/PyTorch expression recognition, 2D emojis, image and video modes, and webcam overlay; adds `--avatar-reconstructor deca`, `--deca-root`, `--deca-python`, `--deca-device`, `--deca-timeout`.
- `deca_bridge.py`: runs official pretrained DECA reconstruction **in a separate Python environment**, saves a UV-textured OBJ and PNG to `results/`, writes `results/avatar.json`.
- `deca_obj.py`: imports the UV-textured OBJ directly into Panda3D without Blender, trimesh or a web browser.
- `avatar_viewer.py`: renders the DECA mesh instead of the procedural head when the configuration contains DECA paths.

**Important**: the uploaded Project_Code.zip contained NO DECA repository, DECA pretrained checkpoint, FLAME model files, or NVIDIA GPU details. These remain separate prerequisites. We have not tested the official DECA model end-to-end on your Windows GPU.

DECA is licensed for **noncommercial scientific research**. FLAME has its own license. Review those licenses and use authorized model downloads. Do not redistribute their weights in your project's ZIP.

## 1. Preserve your working project

Make a backup of your project. Unzip this package into a NEW folder first. It contains your original project and modified files, not just a small patch.

Your existing FER2013 checkpoint remains at `checkpoints/best_model.pt` (it was not included in the uploaded ZIP and has **not** been created by this package). Training and evaluation are unchanged.

## 2. Verify normal project environment

From VS Code PowerShell in the project folder:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install panda3d mediapipe
.\.venv\Scripts\python.exe app.py
```

If `.venv` does not exist yet, create it with `py -m venv .venv` first. There is no requirement to activate PowerShell scripts; run the interpreter directly as above.

## 3. Get the official DECA source

```powershell
mkdir third_party
 git clone https://github.com/yfeng95/DECA.git third_party/DECA
```

Git source: https://github.com/yfeng95/DECA

Do not move the DECA code into `emoji_converter/`. Keep `third_party/DECA/` separate.

## 4. Get the DECA/FLAME pretrained assets (required)

Follow the **official** DECA README's `fetch_data.sh` instructions. This is a Unix shell script; on Windows you may use Git Bash, WSL, or manually obtain files using the official links. Downloads may require separate registration/license acceptance.

At minimum, verify these exist:

```text
third_party/DECA/data/deca_model.tar
third_party/DECA/data/generic_model.pkl
```

Additional files from DECA's data preparation are also required: `head_template.obj`, `texture_data_256.npy`, `fixed_displacement_256.npy`, `landmark_embedding.npy`, `uv_face_mask.png`, `uv_face_eye_mask.png`, `mean_texture.jpg`. The bridge checks two essential files initially; DECA itself checks the others when run.

The implementation sets `--useTex False --extractTex True`: it extracts color from the input image. The optional `FLAME_albedo_from_BFM.npz` model is **not required for this initial integration**. It will not reconstruct unseen skin, hair, or the back of the head.

## 5. Create a separate DECA Python environment

**Use a different Python environment from your FER2013 `.venv`.** The official DECA repository targets legacy Python/PyTorch dependencies, including a JIT-built rasterizer. Current Windows + latest PyTorch installations are not guaranteed to work.

The official README lists Python 3.7 and PyTorch >= 1.6; matching dependency versions may require a compatible older interpreter, CUDA toolkit, compiler, or WSL2/Linux. Do not overwrite your working FER2013 installation.

For example, with Miniconda:

```powershell
conda create -n deca python=3.8 -y
conda activate deca
cd third_party/DECA
python -m pip install -r requirements.txt
python demos/demo_reconstruct.py --help
```

**Note:** The lines above are an initial environment setup, NOT a guarantee of compatibility. You may need to follow the official pinned environment or use WSL2 (recommended if native Windows rasterizer compilation fails). Check that PyTorch, torchvision, CUDA (optional), and DECA's rasterizer install correctly before integrating.

Discover the actual DECA Python executable by running in that environment:

```powershell
python -c "import sys; print(sys.executable)"
```

Copy that absolute path to the `--deca-python` argument, using quotes if it contains spaces.

## 6. TEST THE OFFICIAL DECA DEMO BEFORE THE APP

Inside the DECA environment and in the DECA repository directory:

```powershell
python demos/demo_reconstruct.py -i TestSamples/examples -s TestSamples/examples/results --device cpu --saveObj True --useTex False --extractTex True --render_orig False
```

If this fails, fix DECA dependencies, FLAME files, or rasterizer first. If you have CUDA set up, use `--device cuda` instead of `cpu`.

The demo should create a UV-textured `.obj`, `.mtl` and `.png` (and optionally a detailed mesh) for each example.

## 7. RUN THE UPDATED APP

From the **main project directory**, using your original `.venv` interpreter. Replace the DECA Python path below with your real result from Step 5.

### Webcam: start with generic avatar, build DECA face automatically

```powershell
.\.venv\Scripts\python.exe app.py --avatar --avatar-reconstructor deca --deca-root third_party/DECA --deca-python "C:\path\to\miniconda3\envs\deca\python.exe" --deca-device cpu --avatar-reset --mode off
```

DECA reconstructs a selected webcam frame in a worker thread/process (not every frame). Generic avatar stays visible until reconstruction finishes. Expression recognition remains active in the main app.

### Optional uploaded photograph + live webcam

```powershell
.\.venv\Scripts\python.exe app.py --avatar --avatar-source photo --avatar-photo "person.jpg" --avatar-reconstructor deca --deca-root third_party/DECA --deca-python "C:\path\to\miniconda3\envs\deca\python.exe" --deca-device cpu --avatar-reset --mode off
```

Photo-based initialization is synchronous and therefore may take time before the webcam opens.

### Reuse an already generated DECA model

```powershell
.\.venv\Scripts\python.exe app.py --avatar --avatar-reconstructor deca --mode off
```

This works without rerunning DECA as long as `results/avatar.json`, `results/avatar_deca.obj`, and `results/avatar_deca.png` still exist (and the app checkpoint is present).

### Keep existing basic avatar mode

```powershell
.\.venv\Scripts\python.exe app.py --avatar --avatar-reconstructor landmarks --mode off
```

## 8. Result files

```text
results/avatar.json          # generator: deca; paths of geometry/texture
results/avatar_deca.obj      # reconstructed FLAME face geometry
results/avatar_deca.png      # input-derived UV facial texture
```

These are personal face assets; do not commit or publicly share them without permission.

## 9. Known limitations (important)

- FER2013 trains an **expression classifier**, not a face identity or 3D generation model. Nothing from FER2013 is used as DECA identity training here.
- DECA produces a realistic **front-face mesh**, not a complete hair/ear/head model. The current Panda3D renderer uses the coarse textured OBJ, not the separate detailed vertex-colored mesh or displacement normal maps.
- The existing CNN drives **approximate** face-deformation zones; this is not yet true DECA FLAME coefficient expression retargeting. The rebuilt mesh may not open the mouth convincingly in all poses.
- Offscreen rendering and model orientation/scale still need live Windows testing. The OBJ axes have been adapted to Panda3D's coordinate system but front/back may depend on your camera orientation.
- DECA processing is expensive and can be slow on CPU; a compatible CUDA environment is preferable when available.
- A face/photo that is blurred or severely angled may fail cropping/detection. Use a reasonably front-facing, evenly lit view for initialization.
- If the DECA model throws a rasterizer compilation error, first validate official demo. WSL2/Linux may be easier than native Windows.

## 10. Error diagnosis

- `DECA demo not found`: wrong `--deca-root` path.
- `deca_model.tar / generic_model.pkl missing`: official downloads were not installed under DECA/data.
- `DECA Python interpreter not found`: wrong `--deca-python` path.
- `DECA failed`: read the appended trace; run the official demo outside the application first.
- `Checkpoint ... not found`: the original FER2013-trained `best_model.pt` is missing. Train it with the old `train.py` workflow.
- `Photo-textured face renderer unavailable`: missing older MediaPipe mesh dependencies; DECA mode bypasses that older renderer.
- Blank/inside-out face: this version's renderer has not been hardware-tested; send screenshot + terminal error for geometry orientation debugging.
