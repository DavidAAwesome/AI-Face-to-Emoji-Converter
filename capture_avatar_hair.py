"""Capture or extract a simple user-hair layer for the avatar overlay.

Saves:
  assets/3d_face/avatar_hair.png
  assets/3d_face/avatar_hair.json

The PNG is an RGBA hairstyle crop; the JSON stores the left-eye, right-eye,
and chin anchors in the cropped image so the runtime can warp the hairstyle
onto the live webcam face.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def _dist(a, b):
    return float(np.linalg.norm(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)))


def _capture_webcam(camera_index: int = 0):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError('Could not open webcam')
    best = None
    best_score = -1.0
    print('Camera preview: face the webcam, then press SPACE to capture or Q to cancel.')
    print('If you do not press SPACE, the sharpest frame after about 12 seconds is used.')
    for _ in range(360):
        ok, frame = cap.read()
        if not ok:
            continue
        preview = frame.copy()
        cv2.putText(preview, 'SPACE = capture | Q = cancel', (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.imshow('capture_avatar_hair', preview)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        score = cv2.Laplacian(gray, cv2.CV_32F).var()
        if score > best_score:
            best_score = score
            best = frame.copy()
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            raise RuntimeError('Cancelled by user')
        if key == 32:
            best = frame.copy()
            break
    cap.release()
    cv2.destroyAllWindows()
    if best is None:
        raise RuntimeError('Failed to capture a webcam image')
    return best


def _find_landmarks(image_bgr):
    import mediapipe as mp
    mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                           refine_landmarks=True,
                                           min_detection_confidence=0.5)
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    result = mesh.process(rgb)
    mesh.close()
    if not result.multi_face_landmarks:
        raise RuntimeError('No face detected in the source image')
    h, w = image_bgr.shape[:2]
    pts = np.asarray([(lm.x * w, lm.y * h) for lm in result.multi_face_landmarks[0].landmark], dtype=np.float32)
    return pts


def _person_mask(image_bgr):
    import mediapipe as mp
    seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    result = seg.process(rgb)
    seg.close()
    mask = result.segmentation_mask.astype(np.float32)
    return np.clip(mask, 0.0, 1.0)


def _make_hair_rgba(image_bgr, points):
    h, w = image_bgr.shape[:2]
    person = _person_mask(image_bgr)
    face_w = max(_dist(points[234], points[454]), 1.0)
    face_h = max(_dist(points[10], points[152]), 1.0)
    top = points[10]
    left_eye = (points[33] + points[133]) * 0.5
    right_eye = (points[362] + points[263]) * 0.5
    chin = points[152]

    poly = np.array([
        (top[0] - 0.62 * face_w, top[1] - 0.04 * face_h),
        (top[0] - 0.56 * face_w, top[1] - 0.28 * face_h),
        (top[0] - 0.40 * face_w, top[1] - 0.56 * face_h),
        (top[0] - 0.18 * face_w, top[1] - 0.70 * face_h),
        (top[0],                 top[1] - 0.76 * face_h),
        (top[0] + 0.18 * face_w, top[1] - 0.70 * face_h),
        (top[0] + 0.40 * face_w, top[1] - 0.56 * face_h),
        (top[0] + 0.56 * face_w, top[1] - 0.28 * face_h),
        (top[0] + 0.62 * face_w, top[1] - 0.04 * face_h),
        (top[0] + 0.56 * face_w, top[1] + 0.08 * face_h),
        (top[0] + 0.42 * face_w, top[1] + 0.18 * face_h),
        (top[0] - 0.42 * face_w, top[1] + 0.18 * face_h),
        (top[0] - 0.56 * face_w, top[1] + 0.08 * face_h),
    ], dtype=np.int32)
    region = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(region, poly, 255, cv2.LINE_AA)

    # Remove the central facial skin area while leaving the hairline / side hair.
    face_mask = np.zeros((h, w), dtype=np.uint8)
    oval = [10, 338, 297, 332, 284, 251, 389, 356, 454,
            323, 361, 288, 397, 365, 379, 378, 400, 377,
            152, 148, 176, 149, 150, 136, 172, 58, 132,
            93, 234, 127, 162, 21, 54, 103, 67, 109]
    cv2.fillPoly(face_mask, [np.rint(points[oval]).astype(np.int32)], 255, cv2.LINE_AA)
    face_mask = cv2.erode(face_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))

    alpha = np.minimum(region.astype(np.float32) / 255.0, person)
    alpha *= (1.0 - (face_mask.astype(np.float32) / 255.0))
    alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=4.0, sigmaY=4.0)
    alpha = np.clip(alpha, 0.0, 1.0)
    # Keep the asset only where it has meaningful opacity.
    ys, xs = np.where(alpha > 0.03)
    if len(xs) < 30:
        raise RuntimeError('Could not extract a usable hair region; try a clearer frontal image')
    x0, x1 = max(0, xs.min() - 6), min(w, xs.max() + 7)
    y0, y1 = max(0, ys.min() - 6), min(h, ys.max() + 7)
    crop = image_bgr[y0:y1, x0:x1].copy()
    crop_alpha = (alpha[y0:y1, x0:x1] * 255.0).astype(np.uint8)
    rgba = np.dstack([crop, crop_alpha])
    meta = {
        'left_eye': [float(left_eye[0] - x0), float(left_eye[1] - y0)],
        'right_eye': [float(right_eye[0] - x0), float(right_eye[1] - y0)],
        'chin': [float(chin[0] - x0), float(chin[1] - y0)],
    }
    return rgba, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=Path, help='optional source image instead of webcam')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--output', type=Path, default=Path('assets/3d_face/avatar_hair.png'))
    parser.add_argument('--metadata', type=Path, default=Path('assets/3d_face/avatar_hair.json'))
    args = parser.parse_args()

    image = cv2.imread(str(args.image)) if args.image else _capture_webcam(args.camera)
    if image is None:
        raise RuntimeError('Could not load the source image')
    points = _find_landmarks(image)
    rgba, meta = _make_hair_rgba(image, points)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.metadata.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), rgba):
        raise RuntimeError(f'Failed to save {args.output}')
    args.metadata.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f'Saved hairstyle asset: {args.output}')
    print(f'Saved hairstyle metadata: {args.metadata}')


if __name__ == '__main__':
    main()
