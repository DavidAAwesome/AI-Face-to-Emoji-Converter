"""Map emotion-model output to a compact set of avatar controls.

These presets are intentionally stronger for a stylized 3D avatar so the
expression reads clearly when combined with live MediaPipe features.
"""

EMOTION_PRESETS = {
    "neutral": {"smile": 0.0, "frown": 0.0, "mouth_open": 0.0, "brow_raise": 0.0, "brow_down": 0.0},
    "happy": {"smile": 1.0, "mouth_open": 0.18, "brow_raise": 0.12},
    "sad": {"frown": 0.95, "brow_raise": 0.38, "mouth_open": 0.0},
    "angry": {"frown": 0.72, "brow_down": 1.0, "mouth_open": 0.0},
    "surprise": {"mouth_open": 1.0, "brow_raise": 1.0},
    "surprised": {"mouth_open": 1.0, "brow_raise": 1.0},
    "fear": {"mouth_open": 0.55, "brow_raise": 0.80, "frown": 0.18},
    "disgust": {"frown": 0.68, "brow_down": 0.58, "mouth_open": 0.05},
}


def get_avatar_expression(emotion: str) -> dict[str, float]:
    """Return normalized, renderer-independent animation controls."""
    values = dict(EMOTION_PRESETS["neutral"])
    values.update(EMOTION_PRESETS.get(str(emotion).strip().lower(), {}))
    return values
