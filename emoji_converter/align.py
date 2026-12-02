"""Find faces reliably and crop them the way FER2013 images are framed.

The Haar detector misses many webcam faces (on the demo clip it found a face in
only 21 of 42 sampled frames where MediaPipe found one), especially turned or
downcast faces, which are common in sad and fearful expressions. This module:

* finds faces and 478 landmarks with MediaPipe Face Landmarker;
* crops each face so its landmarks land where they sit, on average, in FER2013
  images (``FER_TEMPLATE``), matching the framing the classifier was trained on;
* optionally rescales brightness and contrast to FER2013's average
  (``normalize_lighting``; it made little difference on the test set, because
  training already used brightness/contrast augmentation).

FER_TEMPLATE was measured by running Face Landmarker on 3,000 FER2013 training
images (landmarks found on 2,744; median spread about 1.8 px). Requires
``pip install mediapipe`` and assets/models/face_landmarker.task.
"""

import time
from pathlib import Path

import cv2
import numpy as np

from .config import ASSETS_DIR

LANDMARKER_PATH = ASSETS_DIR / "models" / "face_landmarker.task"
LANDMARKER_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                  "face_landmarker/float16/latest/face_landmarker.task")

# MediaPipe landmark ids: eye corners, pupils, nose, mouth corners/centre, chin, brows.
ANCHOR_IDS = [33, 133, 362, 263, 468, 473, 1, 4, 61, 291, 13, 14, 152, 105, 334, 70, 300]
# Where those landmarks sit in a 48x48 FER2013 crop (median over 2,744 images).
FER_TEMPLATE = np.array([
    [11.55, 18.84], [18.97, 19.40], [29.00, 19.42], [36.37, 18.59], [15.03, 18.58],
    [32.88, 18.52], [24.06, 29.69], [24.04, 28.13], [16.91, 37.07], [31.35, 37.03],
    [24.17, 36.56], [24.19, 38.78], [24.36, 47.87], [12.00, 12.29], [35.65, 12.13],
    [8.20, 14.36], [39.71, 14.10],
], dtype=np.float32)
FER_SIZE = 48
FER_PIXEL_MEAN, FER_PIXEL_STD = 128.3, 54.2   # average per-image mean / std in FER2013


def _similarity(src, dst):
    """Least-squares 2D similarity transform (scale, rotation, shift) mapping src to dst."""
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    s, d = src - ms, dst - md
    denom = float((s ** 2).sum()) or 1.0
    a = float((s * d).sum()) / denom
    b = float((s[:, 0] * d[:, 1] - s[:, 1] * d[:, 0]).sum()) / denom
    rot = np.array([[a, -b], [b, a]], dtype=np.float32)
    return np.hstack([rot, (md - rot @ ms)[:, None]]).astype(np.float32)


def _scale_shift(src, dst):
    """Least-squares scale + shift (no rotation) mapping src to dst."""
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    s = float(np.sqrt(((dst - md) ** 2).sum() / max(((src - ms) ** 2).sum(), 1e-9)))
    return np.array([[s, 0, md[0] - s * ms[0]], [0, s, md[1] - s * ms[1]]], dtype=np.float32)


def align_face(gray, landmarks_px, size=FER_SIZE, oversample=4, rotate=False):
    """Crop a face with FER2013's framing. Returns a (size, size) uint8 crop.

    `landmarks_px` is the (478, 2) array of landmark pixel positions in `gray`.
    The face is scaled and centred so its landmarks best match ``FER_TEMPLATE``.
    With ``rotate=True`` the eyes are also levelled; that is off by default
    because on the FER2013 test set it lowered sad recall (0.46 -> 0.33): the
    model uses head tilt as a cue. The face is warped at `oversample` times the
    output size and then shrunk with area averaging, which also smooths webcam noise.
    """
    big = size * oversample
    template = FER_TEMPLATE * (big / FER_SIZE)
    fit = _similarity if rotate else _scale_shift
    m = fit(np.asarray(landmarks_px, np.float32)[ANCHOR_IDS], template)
    warped = cv2.warpAffine(gray, m, (big, big), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(warped, (size, size), interpolation=cv2.INTER_AREA)


def normalize_lighting(crop, mean=FER_PIXEL_MEAN, std=FER_PIXEL_STD):
    """Rescale a grayscale crop's brightness and contrast to FER2013's average."""
    c = crop.astype(np.float32)
    cur_std = float(c.std())
    if cur_std < 1e-3:
        return crop
    out = (c - float(c.mean())) * (std / cur_std) + mean
    return np.clip(out, 0, 255).astype(np.uint8)


def face_box(landmarks_px):
    """(x, y, w, h) box around the face's landmarks (used for drawing and tracking)."""
    pts = np.asarray(landmarks_px)
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


class LandmarkFaceFinder:
    """MediaPipe Face Landmarker: up to `max_faces` faces with 478 landmarks each.

    Video mode (track=True) tracks faces between frames and is faster; image mode
    treats every call independently (for unrelated still images).
    """

    def __init__(self, max_faces=5, model_path=LANDMARKER_PATH):
        if not Path(model_path).is_file():
            raise FileNotFoundError(
                f"Face Landmarker model not found at {model_path}. Download it with:\n"
                f'  curl -L -o "{model_path}" {LANDMARKER_URL}\nor use --detector haar / yunet.')
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp

        def make(mode):
            return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=mode, num_faces=max_faces,
                min_face_detection_confidence=0.5, min_face_presence_confidence=0.5))

        self._video = make(vision.RunningMode.VIDEO)
        self._image = make(vision.RunningMode.IMAGE)
        self._last_ts = -1

    def find(self, frame_bgr, track=True):
        """Return a list of (478, 2) landmark pixel arrays, largest face first."""
        h, w = frame_bgr.shape[:2]
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        if track:
            ts = max(int(time.perf_counter() * 1000), self._last_ts + 1)
            self._last_ts = ts
            result = self._video.detect_for_video(image, ts)
        else:
            result = self._image.detect(image)
        faces = [np.array([(p.x * w, p.y * h) for p in lm], dtype=np.float32)
                 for lm in result.face_landmarks]
        return sorted(faces, key=lambda f: -np.ptp(f[:, 0]) * np.ptp(f[:, 1]))
