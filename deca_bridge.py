"""Run the official DECA single-image demo in a SEPARATE Python environment.

No changes to the FER2013 CNN or its PyTorch environment are required.
DECA and FLAME model files are NOT redistributed with this integration.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np


def reconstruct_deca(image, config_path, *, deca_root, deca_python, device="cpu", timeout=600):
    root = Path(deca_root).expanduser().resolve()
    python = Path(deca_python).expanduser().resolve()
    output = Path(config_path).expanduser().resolve()
    demo = root / "demos" / "demo_reconstruct.py"
    weights = root / "data" / "deca_model.tar"
    flame = root / "data" / "generic_model.pkl"
    if not demo.is_file():
        raise FileNotFoundError(f"DECA demo not found: {demo}. Clone official DECA into this folder.")
    if not weights.is_file() or not flame.is_file():
        raise FileNotFoundError(
            "DECA model assets missing. Need data/deca_model.tar and "
            "data/generic_model.pkl under the DECA repository. "
            "Follow the official README and licensing instructions."
        )
    if not python.is_file():
        raise FileNotFoundError(f"DECA Python interpreter not found: {python}")

    output.parent.mkdir(parents=True, exist_ok=True)
    # A new temporary workspace avoids clobbering prior reconstructions.
    import tempfile
    with tempfile.TemporaryDirectory(prefix="deca_", dir=str(output.parent)) as temp:
        workspace = Path(temp)
        source = workspace / "avatar_input.png"
        if isinstance(image, (str, Path)):
            frame = cv2.imread(str(image))
        else:
            frame = np.asarray(image)
        if frame is None or frame.ndim != 3 or frame.shape[2] < 3:
            raise ValueError("DECA input must be a readable BGR photo or webcam frame")
        if not cv2.imwrite(str(source), frame[:, :, :3]):
            raise OSError("Could not save temporary DECA input frame")
        results = workspace / "reconstruction"
        cmd = [str(python), str(demo),
               "-i", str(source), "-s", str(results),
               "--device", device,
               "--saveObj", "True", "--saveVis", "False",
               "--render_orig", "False", "--useTex", "False",
               "--extractTex", "True", "--rasterizer_type", "standard"]
        try:
            completed = subprocess.run(cmd, cwd=str(root), capture_output=True,
                                       text=True, errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"DECA reconstruction exceeded {timeout} seconds") from exc
        if completed.returncode != 0:
            tail = (completed.stdout + "\n" + completed.stderr)[-3500:]
            raise RuntimeError("DECA failed in the separate environment:\n" + tail)
        mesh = results / "avatar_input" / "avatar_input.obj"
        texture = mesh.with_suffix(".png")
        if not mesh.is_file() or not texture.is_file():
            raise RuntimeError("DECA finished but did not export both the textured OBJ and PNG.\n"
                               + (completed.stdout + completed.stderr)[-2000:])
        # Save assets alongside JSON so they can be relocated together.
        target_mesh = output.with_name(output.stem + "_deca.obj")
        target_tex = output.with_name(output.stem + "_deca.png")
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mesh, target_mesh)
        shutil.copy2(texture, target_tex)
        cfg = {
            "version": 4,
            "generator": "deca",
            "deca_mesh_obj": target_mesh.name,
            "deca_texture_png": target_tex.name,
            "note": "DECA pretrained single-image FLAME reconstruction with photo-extracted UV texture. Not a complete hair/head model; animation approximated by existing renderer.",
        }
        output.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return output
