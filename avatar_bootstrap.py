"""Generic-first avatar setup for the OpenCV + Panda3D desktop program.

FER2013 is for expression recognition, not identity reconstruction. A generic
avatar can be shown immediately; a webcam frame or optional image can then
customize appearance. No additional model training is necessary.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2


GENERIC_PARAMETERS = {
    "version": 1,
    "generator": "generic_avatar_template",
    "skin_rgb": [160, 119, 98],
    "hair_rgb": [42, 35, 33],
    "eye_rgb": [70, 63, 58],
    "face_width": 1.0,
    "face_height": 1.0,
    "eye_spacing": 1.0,
    "nose_size": 1.0,
    "mouth_width": 1.0,
    "note": "Neutral generic preset; not inferred from the user's identity or the FER2013 dataset.",
}


def write_generic_avatar(path: str | Path) -> Path:
    """Write neutral fallback parameters understood by AvatarViewer."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(GENERIC_PARAMETERS, indent=2), encoding="utf-8")
    return output


def generate_from_image(image, config_path: str | Path) -> Path:
    """Use existing reconstruction code with a BGR frame or image filename."""
    from avatar_generator import create_avatar

    output = Path(config_path)
    create_avatar(image, output)
    if not output.is_file():
        raise RuntimeError(f"Avatar generator did not create {output}")
    return output


def get_photo(path: str | Path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read avatar photo: {path}")
    return image


def suitable_bbox(bbox, frame, min_face_px: int = 90) -> bool:
    """Only attempt first-time personalization with a reasonably large face."""
    if bbox is None:
        return False
    x, y, w, h = (int(value) for value in bbox)
    height, width = frame.shape[:2]
    return (w >= min_face_px and h >= min_face_px and x < width and y < height
            and x + w > 0 and y + h > 0)
