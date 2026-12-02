"""Simple DECA asset verification, no DECA import or GPU required."""
from pathlib import Path
import argparse
import subprocess

FILES = ["deca_model.tar", "generic_model.pkl", "head_template.obj", "texture_data_256.npy",
         "fixed_displacement_256.npy", "landmark_embedding.npy", "uv_face_mask.png",
         "uv_face_eye_mask.png", "mean_texture.jpg"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--deca-root", type=Path, default=Path("third_party/DECA"))
    p.add_argument("--deca-python", type=Path)
    args = p.parse_args()
    root = args.deca_root.resolve()
    ok = True
    print(f"DECA repository: {root}")
    for name in ["demos/demo_reconstruct.py", *["data/"+x for x in FILES]]:
        exists = (root / name).is_file()
        print(f"{'OK' if exists else 'MISSING':7} {name}")
        ok &= exists
    if args.deca_python:
        python = args.deca_python.resolve()
        print(f"DECA Python: {python} ({'exists' if python.is_file() else 'MISSING'})")
        ok &= python.is_file()
        if python.is_file():
            proc = subprocess.run([str(python), "-c", "import torch; print('PyTorch',torch.__version__,'CUDA',torch.cuda.is_available())"],
                                  capture_output=True, text=True, errors="replace")
            print((proc.stdout + proc.stderr).strip())
            ok &= proc.returncode == 0
    print("\nPreflight:", "READY TO TEST OFFICIAL DECA DEMO" if ok else "INCOMPLETE - see missing entries")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
