"""MediaPipe Face Landmarker wrapper shared by the live avatar prototypes.

Requires: pip install mediapipe, plus the model at assets/models/face_landmarker.task.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "assets" / "models" / "face_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/latest/face_landmarker.task")


def ensure_model(path: Path = MODEL_PATH) -> Path:
    if not path.is_file():
        raise FileNotFoundError(
            f"Face Landmarker model not found at {path}.\nDownload it with:\n"
            f'  curl -L -o "{path}" {MODEL_URL}')
    return path


class FaceMeshTracker:
    """MediaPipe Face Landmarker in video mode (one face).

    detect() returns (landmarks[478, 3] normalised to the image, 4x4 pose matrix
    or None), or None when no face is found. With blendshapes=True the 52
    ARKit-style expression scores of the last detection are in .blendshapes.
    """

    def __init__(self, model_path: Path = MODEL_PATH, blendshapes: bool = False):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model(model_path))),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=blendshapes,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ts = -1
        self.blendshapes: dict[str, float] = {}

    def detect(self, frame_bgr: np.ndarray):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = max(int(time.perf_counter() * 1000), self._last_ts + 1)
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)
        if not result.face_landmarks:
            return None
        if result.face_blendshapes:
            self.blendshapes = {c.category_name: c.score for c in result.face_blendshapes[0]}
        lm = np.array([(p.x, p.y, p.z) for p in result.face_landmarks[0]], dtype=np.float32)
        mats = result.facial_transformation_matrixes
        return lm, (np.asarray(mats[0], dtype=np.float32) if mats else None)

    def close(self):
        self._landmarker.close()
