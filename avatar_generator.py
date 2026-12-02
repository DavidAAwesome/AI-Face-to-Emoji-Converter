"""Create an editable 3D cartoon-avatar *configuration* from one photograph.

This estimates rough colors and face dimensions; it is NOT a photogrammetric
3D reconstruction or a guaranteed identity-preserving likeness model.
The avatar_viewer builds 3D geometry from the saved JSON at runtime.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Union

import cv2
import numpy as np

ImageInput = Union[str, Path, np.ndarray]


def _rgb_median(pixels: np.ndarray, default: list[int]) -> list[int]:
    if pixels.size == 0:
        return default
    rgb = np.median(pixels.reshape(-1, 3), axis=0)[::-1]  # OpenCV BGR -> RGB
    return [int(np.clip(v, 0, 255)) for v in rgb]


def _face_crop(image: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError("OpenCV face-detector data could not be loaded")
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                      minSize=(70, 70))
    if len(faces) == 0:
        # A webcam can have enough landmarks for a mesh even when OpenCV's
        # strict frontal Haar detector misses the person.
        try:
            from face_reconstruction.face_mesh import _mp_landmarks
            coords, _ = _mp_landmarks(image)
            xs, ys = coords[:, 0] * image.shape[1], coords[:, 1] * image.shape[0]
            left, top = max(0, int(xs.min())), max(0, int(ys.min()))
            right, bottom = min(image.shape[1], int(xs.max())), min(image.shape[0], int(ys.max()))
            if right > left + 30 and bottom > top + 30:
                return image[top:bottom, left:right], (left, top, right-left, bottom-top)
        except (RuntimeError, ValueError):
            pass
        raise ValueError("No frontal face found. Try a clear, front-facing photo.")
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    return image[y:y + h, x:x + w], (int(x), int(y), int(w), int(h))


def create_avatar(image: ImageInput, save_path: str | Path = "output/avatar.json") -> str:
    """Infer simple avatar parameters, save JSON, and return its path."""
    if isinstance(image, (str, Path)):
        frame = cv2.imread(str(image))
    else:
        frame = np.asarray(image)
    if frame is None or frame.ndim != 3 or frame.shape[2] < 3:
        raise ValueError("Provide a readable BGR image (such as cv2.imread output)")
    frame = frame[:, :, :3]
    face, bbox = _face_crop(frame)
    h, w = face.shape[:2]

    def region(x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
        return face[int(h*y1):int(h*y2), int(w*x1):int(w*x2)]

    # Cheek regions are less likely to contain brows, eyes, and mouth.
    cheeks = np.concatenate([
        region(.13, .51, .31, .67).reshape(-1, 3),
        region(.69, .51, .87, .67).reshape(-1, 3),
    ], axis=0)
    skin = _rgb_median(cheeks, [195, 143, 115])
    # Estimate a hair tone from the upper edge. This may be wrong if hair is
    # not visible; users can edit the JSON to improve the result.
    hair = _rgb_median(region(.18, .015, .82, .11), [52, 37, 31])
    # Prevent extremely bright forehead pixels creating a white "hair" cap.
    if float(np.mean(hair)) > 190:
        hair = [65, 48, 40]

    config = {
        "version": 1,
        "skin_rgb": skin,
        "hair_rgb": hair,
        "eye_rgb": [58, 77, 92],
        "face_width": 1.0,
        "face_height": 1.0,
        "eye_spacing": 1.0,
        "nose_size": 1.0,
        "mouth_width": 1.0,
        "source_face_box_xywh": list(bbox),
        "note": "Approximate stylized avatar, not a precise 3D likeness reconstruction"
    }
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Optional dense front-face reconstruction from MediaPipe.  Retain the
    # procedural fallback if MediaPipe is absent or cannot detect a face.
    try:
        from face_reconstruction import build_textured_face
        config.update(build_textured_face(frame, path))
        config["version"] = 3
        config["note"] = ("Photo-textured approximate 2.5D face mesh; "
                          "not full 3D/head or a precise photogrammetric model")
    except (RuntimeError, ValueError) as exc:
        print(f"Detailed landmark reconstruction unavailable: {exc}")
        print("Using procedural head configuration instead.")
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return str(path)
