"""CPU-only FLAME expression blending for the existing Panda3D OBJ.

The offline exporter (running in deca-env) produces a small set of actual
FLAME expression-PCA-derived vertex offsets. This module applies them cheaply
inside the normal Python 3.12 application; no torch/DECA dependency here.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


class FlameExpressionDriver:
    def __init__(self, neutral_obj: str | Path, converted_neutral, mesh_scale: float, jaw_delta=None):
        self.obj = Path(neutral_obj).expanduser().resolve()
        archive = self.obj.with_suffix('.flame.npz')
        if not archive.is_file():
            raise FileNotFoundError(f'No FLAME expression archive found: {archive}')
        with np.load(archive, allow_pickle=False) as source:
            schema = str(source['schema'].item())
            if schema != 'flame_expression_deltas_v1':
                raise ValueError(f'Unexpected FLAME expression format: {schema}')
            expected_hash = str(source['obj_sha256'].item())
            if hashlib.sha256(self.obj.read_bytes()).hexdigest() != expected_hash:
                raise ValueError('FLAME expression archive was exported for a different OBJ. '
                                 'Regenerate expressions for this neutral face.')
            names = [str(v) for v in source['channel_names'].tolist()]
            delta_native = np.asarray(source['deltas'], dtype=np.float32)
        neutral = np.asarray(converted_neutral, dtype=np.float32)
        if delta_native.ndim != 3 or delta_native.shape[1:] != neutral.shape or delta_native.shape[2] != 3:
            raise ValueError('FLAME expression vertex count does not match the loaded OBJ')
        if not np.isfinite(delta_native).all():
            raise ValueError('FLAME expression array contains invalid numbers')
        if len(set(names)) != len(names) or len(names) != len(delta_native):
            raise ValueError('FLAME expression channel names are invalid')
        # FLAME native XYZ -> Panda3D X,-Z,Y, with same model scale.
        self.deltas = {
            name: np.column_stack((d[:, 0], -d[:, 2], d[:, 1])).astype(np.float32) * float(mesh_scale)
            for name, d in zip(names, delta_native)
        }
        self.neutral = neutral
        self.jaw = None if jaw_delta is None else np.asarray(jaw_delta, dtype=np.float32)
        if self.jaw is not None and self.jaw.shape != neutral.shape:
            raise ValueError('FLAME jaw delta has incorrect shape')
        self.names = tuple(names)

    def deform(self, controls):
        def control(name):
            return float(np.clip(controls.get(name, 0.0), 0.0, 1.0))
        smile = control('smile')
        frown = control('frown')
        # The classified emotion may be uncertain. Prevent contradictory
        # smile/frown channels from pushing against each other.
        if smile > frown:
            frown *= (1.0 - 0.70 * smile)
        else:
            smile *= (1.0 - 0.70 * frown)
        brow_raise = control('brow_raise')
        brow_down = control('brow_down')
        if brow_raise > brow_down:
            brow_down *= (1.0 - 0.50 * brow_raise)
        else:
            brow_raise *= (1.0 - 0.50 * brow_down)
        amounts = {
            'smile': smile,
            'frown': frown,
            'brow_raise': brow_raise,
            'brow_down': brow_down,
            'surprise': min(1.0, .55 * brow_raise + .40 * control('mouth_open')),
            'disgust': min(1.0, .25 * brow_down + .25 * frown),
        }
        out = self.neutral.copy()
        for channel, amount in amounts.items():
            if amount > 1e-5 and channel in self.deltas:
                out += amount * self.deltas[channel]
        if self.jaw is not None:
            # The jaw delta is already a true FLAME pose displacement exported
            # from the user's neutral identity.
            out += control('mouth_open') * self.jaw
        return out
