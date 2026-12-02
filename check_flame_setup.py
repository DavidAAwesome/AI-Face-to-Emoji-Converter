"""Quick Option B check from the normal AI-Project .venv, before opening webcam."""
from pathlib import Path
import sys
import numpy as np
from flame_runtime import FlameExpressionDriver


def main():
    p = Path('assets/3d_face/deca_face.obj')
    if not p.is_file():
        sys.exit('Missing assets/3d_face/deca_face.obj')
    vertices=[]
    for line in p.read_text(encoding='utf-8', errors='replace').splitlines():
        if line.startswith('v '):
            vertices.append([float(x) for x in line.split()[1:4]])
    native = np.asarray(vertices, dtype=np.float32)
    if len(native) == 0:
        sys.exit('OBJ contains no vertices.')
    converted = np.column_stack((native[:, 0], -native[:, 2], native[:, 1]))
    h = np.ptp(converted[:, 2])
    if h <= 0:
        sys.exit('OBJ has zero height.')
    converted = (converted - (converted.min(axis=0)+converted.max(axis=0))*.5) * (2.5/h)
    jaw_path=p.with_suffix('.jaw.npz')
    jaw=None
    if jaw_path.is_file():
        with np.load(jaw_path) as f:
            d = f['jaw_delta']
        jaw = np.column_stack((d[:, 0], -d[:, 2], d[:, 1])) * (2.5/h)
    try:
        driver = FlameExpressionDriver(p, converted, 2.5/h, jaw)
    except (OSError, ValueError, KeyError) as e:
        sys.exit('FLAME setup validation failed: '+str(e))
    for name in driver.names:
        v = driver.deform({name: 1.0})
        if not np.isfinite(v).all() or v.shape != converted.shape:
            sys.exit('Invalid runtime geometry for: '+name)
        print(name, 'max vertex displacement', round(float(np.linalg.norm(v-converted, axis=1).max()), 5))
    print('Option B expression archive is valid and matches the current OBJ.')


if __name__ == '__main__':
    main()
