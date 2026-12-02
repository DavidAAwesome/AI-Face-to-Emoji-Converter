"""Validated face-capture for DECA. Run in the project's MAIN Python .venv.

Writes a centered, square 224px crop and exits with an error if FaceMesh
cannot detect facial landmarks. The DECA exporter must use --pre-cropped.
"""
import argparse
import json
import hashlib
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp


def crop_face(frame, mesh):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = mesh.process(rgb)
    if not result.multi_face_landmarks:
        return None
    h, w = frame.shape[:2]
    p = np.array([(v.x*w, v.y*h) for v in result.multi_face_landmarks[0].landmark], dtype=np.float32)
    face = p[[10, 152, 234, 454, 33, 263, 1]]
    if not np.isfinite(face).all():
        return None
    top, chin, left, right = p[10], p[152], p[234], p[454]
    height = np.linalg.norm(top - chin)
    width = np.linalg.norm(left - right)
    if height < 110 or width < 85:
        return None
    # Reject strong rotation and uncertain detections before saving a mesh.
    eye_l = (p[33] + p[133]) * .5
    eye_r = (p[362] + p[263]) * .5
    eye_dist = np.linalg.norm(eye_l - eye_r)
    if eye_dist < 35 or abs(eye_r[1]-eye_l[1]) > eye_dist*.34:
        return None
    mouth = (p[13]+p[14])*.5
    if np.linalg.norm(mouth-(eye_l+eye_r)*.5) < 15:
        return None
    # Follow DECA's centered input convention: face occupies ~75% of crop.
    center = .5 * (top + chin)
    size = max(height*1.42, width*1.75)
    # Warp with padded borders instead of hard crop to avoid cutting cheeks.
    a = size / 224.0
    matrix = np.array([[a,0,center[0]-112*a], [0,a,center[1]-112*a]], dtype=np.float32)
    crop = cv2.warpAffine(frame, matrix, (224,224), flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT_101)
    return crop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--camera',type=int,default=0)
    ap.add_argument('--image',type=Path)
    ap.add_argument('--output',type=Path,default=Path('assets/3d_face/source_crop.jpg'))
    args=ap.parse_args()
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=bool(args.image), max_num_faces=1,
                refine_landmarks=True, min_detection_confidence=.55, min_tracking_confidence=.5) as mesh:
        if args.image:
            frame=cv2.imread(str(args.image))
            if frame is None: raise SystemExit('Cannot read input image')
            crop=crop_face(frame,mesh)
            if crop is None: raise SystemExit('No suitable frontal face detected. Nothing was overwritten.')
        else:
            cap=cv2.VideoCapture(args.camera,cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release(); cap=cv2.VideoCapture(args.camera)
            if not cap.isOpened(): raise SystemExit('Could not open webcam')
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,960)
            crop=None
            try:
                print('Look straight ahead in good light; press SPACE when a GREEN box appears. Q cancels.')
                while True:
                    ok,frame=cap.read()
                    if not ok: continue
                    candidate=crop_face(frame,mesh)
                    display=frame.copy()
                    text='FACE READY: SPACE' if candidate is not None else 'Face not found: adjust lighting/angle'
                    color=(0,220,0) if candidate is not None else (0,0,255)
                    cv2.putText(display,text,(12,32),cv2.FONT_HERSHEY_SIMPLEX,.7,color,2)
                    cv2.imshow('Verified DECA capture',display)
                    key=cv2.waitKey(1)&255
                    if key in (27,ord('q')): raise SystemExit('Cancelled. No mesh overwritten.')
                    if key==32 and candidate is not None:
                        crop=candidate
                        break
            finally:
                cap.release(); cv2.destroyAllWindows()
        args.output.parent.mkdir(parents=True,exist_ok=True)
        if not cv2.imwrite(str(args.output),crop): raise SystemExit('Could not save crop')
        marker = args.output.with_suffix('.validated.json')
        marker.write_text(json.dumps({'sha256': hashlib.sha256(args.output.read_bytes()).hexdigest(), 'crop_size':224}), encoding='utf-8')
        print(f'Validated face crop saved: {args.output.resolve()}')

if __name__=='__main__': main()
