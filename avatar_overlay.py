"""Three-point landmark-warped webcam overlay with live eye/mouth controls.

Uses MediaPipe's legacy FaceMesh API (0.10.21) when available, otherwise the
Face Landmarker tasks API (assets/models/face_landmarker.task). Runs in the main .venv,
not in the DECA Conda environment. This is approximate 2D pose/geometry tracking.
"""
from __future__ import annotations
import math
import json
from pathlib import Path
import cv2
import numpy as np
from avatar_viewer import AvatarViewer


def _dist(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def _range01(value, start, end):
    return float(np.clip((value - start) / max(end - start, 1e-5), 0.0, 1.0))


class AvatarOverlay:
    def __init__(self, avatar_config, render_size=512, scale=1.0,
                 smoothing=0.42, x_offset=0.0, y_offset=0.0, track_tilt=True):
        import mediapipe as mp
        if hasattr(mp, 'solutions'):  # legacy FaceMesh (mediapipe <= 0.10.21)
            self._mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False, max_num_faces=1, refine_landmarks=True,
                min_detection_confidence=0.55, min_tracking_confidence=0.5)
            self._tracker = None
        else:  # newer mediapipe: Face Landmarker tasks API, same 478 landmark indices
            from face_tracker import FaceMeshTracker
            self._mesh = None
            self._tracker = FaceMeshTracker()
        self.viewer = AvatarViewer(avatar_config, offscreen=True, render_size=render_size)
        self.scale = float(scale)
        self.smoothing = float(smoothing)
        self.x_offset, self.y_offset = float(x_offset), float(y_offset)
        self.track_tilt = bool(track_tilt)
        self._transform = None
        self._expression = None
        self._emotion = {}
        self._missing = 0
        self._debug = False
        self._skin_rgb = None
        self._skin_frame_counter = 0
        # Reference landmark positions within the tightly cropped DECA render.
        # Configurable to handle different reconstructed meshes.
        self._source_eye_left = (.30, .36)
        self._source_eye_right = (.70, .36)
        self._source_chin = (.50, .82)
        self._warned_missing_calibration = False
        self._hair_rgba = None
        self._hair_src_anchors = None
        self._hair_rgb = None
        self._hair_frame_counter = 0
        self._load_hair_asset(avatar_config)

    def update_expression(self, values):
        self._emotion = dict(values)

    def close(self):
        (self._mesh or self._tracker).close()
        self.viewer.destroy()

    def _load_hair_asset(self, avatar_config):
        """Optional user hairstyle layer.

        Looks for avatar_hair.png/json next to the reconstructed OBJ or inside
        assets/3d_face. If not found, the avatar still uses its generic 3D
        hair cap, recolored from the webcam.
        """
        cfg = Path(avatar_config)
        search_dirs = [cfg.parent, Path.cwd() / 'assets' / '3d_face']
        try:
            payload = json.loads(cfg.read_text(encoding='utf-8'))
            obj = payload.get('obj_mesh_file')
            if obj:
                search_dirs.insert(0, Path(obj).expanduser().resolve().parent)
        except Exception:
            pass
        seen = set()
        for folder in search_dirs:
            folder = Path(folder).resolve()
            if folder in seen:
                continue
            seen.add(folder)
            for stem in ('avatar_hair', 'source_hair'):
                png = folder / f'{stem}.png'
                js = folder / f'{stem}.json'
                if png.is_file() and js.is_file():
                    rgba = cv2.imread(str(png), cv2.IMREAD_UNCHANGED)
                    if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
                        continue
                    meta = json.loads(js.read_text(encoding='utf-8'))
                    anchors = np.asarray([meta['left_eye'], meta['right_eye'], meta['chin']], dtype=np.float32)
                    if anchors.shape != (3, 2):
                        continue
                    self._hair_rgba = rgba
                    self._hair_src_anchors = anchors
                    return

    def _landmarks(self, frame):
        h, w = frame.shape[:2]
        if self._tracker is not None:
            found = self._tracker.detect(frame)
            if found is None:
                return None
            return (found[0][:, :2] * np.array([w, h], dtype=np.float32)).astype(np.float32)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._mesh.process(rgb)
        if not result.multi_face_landmarks:
            return None
        h, w = frame.shape[:2]
        return np.asarray([(p.x * w, p.y * h) for p in
                           result.multi_face_landmarks[0].landmark], dtype=np.float32)

    def _measure(self, p):
        # MediaPipe canonical FaceMesh indices. EAR is normalized to eye width.
        def ear(a, b, c, d, e, f):
            return (_dist(p[b], p[f]) + _dist(p[c], p[e])) / max(2 * _dist(p[a], p[d]), 1e-4)
        ear_a = ear(33, 160, 158, 133, 153, 144)
        ear_b = ear(362, 385, 387, 263, 373, 380)
        blink_a = 1.0 - _range01(ear_a, .12, .27)
        blink_b = 1.0 - _range01(ear_b, .12, .27)

        mouth_w = max(_dist(p[61], p[291]), 1.)
        mar = _dist(p[13], p[14]) / mouth_w
        mouth_open = _range01(mar, .035, .43)

        lip_y = float((p[13, 1] + p[14, 1]) / 2.)
        corners_y = float((p[61, 1] + p[291, 1]) / 2.)
        smile_metric = (lip_y - corners_y) / mouth_w
        frown_metric = (corners_y - lip_y) / mouth_w
        smile = _range01(smile_metric, -.005, .12)
        frown = _range01(frown_metric, .005, .11)

        # Eyebrow movement relative to the eye line.
        left_eye = (p[33] + p[133]) * 0.5
        right_eye = (p[362] + p[263]) * 0.5
        brow_left = np.mean(p[[70, 63, 105, 66, 107]], axis=0)
        brow_right = np.mean(p[[300, 293, 334, 296, 336]], axis=0)
        eye_width = max(_dist(left_eye, right_eye) * 0.5, 1.0)
        brow_gap = (((left_eye[1] - brow_left[1]) + (right_eye[1] - brow_right[1])) * 0.5) / eye_width
        brow_raise = _range01(brow_gap, .18, .34)
        brow_down = 1.0 - _range01(brow_gap, .10, .22)
        brow_down = float(np.clip(brow_down, 0.0, 1.0))

        # Refined FaceMesh includes iris landmarks.
        gaze_x, gaze_y = .5, .5
        if len(p) >= 478:
            eye_pairs = [(468, 33, 133, 159, 145),
                         (473, 362, 263, 386, 374)]
            gazes = []
            for iris, l, r, upper, lower in eye_pairs:
                start, end = p[l], p[r]
                horizontal = float((p[iris, 0]-min(start[0], end[0])) /
                                   max(abs(end[0]-start[0]), 1e-4))
                vertical = float((p[iris, 1]-p[upper, 1]) /
                                 max(abs(p[lower, 1]-p[upper, 1]), 1e-4))
                gazes.append((horizontal, vertical))
            gaze_x = float(np.clip(np.mean([q[0] for q in gazes]), 0., 1.))
            gaze_y = float(np.clip(np.mean([q[1] for q in gazes]), 0., 1.))
        return dict(
            blink_left=blink_a, blink_right=blink_b,
            mouth_open=mouth_open, smile=smile, frown=frown,
            brow_raise=brow_raise, brow_down=brow_down,
            gaze_x=gaze_x, gaze_y=gaze_y
        )

    def _target(self, p):
        eye_left = (p[33] + p[133]) * 0.5
        eye_right = (p[362] + p[263]) * 0.5
        eyes = (eye_left + eye_right) / 2.
        inter_eye = _dist(eye_left, eye_right)
        top = p[10]
        chin = p[152]
        cheek_width = _dist(p[234], p[454])
        head_h = _dist(top, chin)
        # Default OBJ sprite should occupy forehead->chin, NOT forehead->neck.
        target_h = max(36., head_h * self.scale)
        target_w = max(35., cheek_width * self.scale * 1.12)
        # Align rendered eye line (~38% from top) to detected eye centers.
        cx = float(eyes[0] + self.x_offset * cheek_width)
        cy = float(eyes[1] + (0.5 - .38) * target_h + self.y_offset * head_h)
        angle = math.degrees(math.atan2(float(eye_right[1] - eye_left[1]),
                                        float(eye_right[0] - eye_left[0])))
        if not self.track_tilt:
            angle = 0.0
        angle = float(np.clip(angle, -35., 35.))
        return np.array([cx, cy, target_w, target_h, angle], dtype=np.float32)

    def _smooth(self, target):
        if self._transform is None:
            self._transform = target.copy()
        else:
            self._transform += self.smoothing * (target - self._transform)
        return self._transform

    @staticmethod
    def _rotate(sprite, angle):
        if abs(float(angle)) < 0.25:
            return sprite
        h, w = sprite.shape[:2]
        rad = math.radians(float(angle))
        nw = int(math.ceil(abs(w*math.cos(rad))+abs(h*math.sin(rad))))+2
        nh = int(math.ceil(abs(h*math.cos(rad))+abs(w*math.sin(rad))))+2
        m = cv2.getRotationMatrix2D((w/2., h/2.), -float(angle), 1.0)
        m[0,2] += (nw-w)/2.
        m[1,2] += (nh-h)/2.
        return cv2.warpAffine(sprite, m, (nw,nh), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0))

    @staticmethod
    def _blend(frame, sprite, cx, cy):
        sh, sw = sprite.shape[:2]
        x1, y1 = int(round(cx - sw/2.)), int(round(cy - sh/2.))
        H, W = frame.shape[:2]
        dx1, dy1, dx2, dy2 = max(0,x1), max(0,y1), min(W,x1+sw), min(H,y1+sh)
        if dx1 >= dx2 or dy1 >= dy2:
            return frame
        patch = sprite[dy1-y1:dy2-y1,dx1-x1:dx2-x1]
        alpha = patch[:,:,3:4].astype(np.float32)/255.
        src = patch[:,:,:3][:,:,::-1].astype(np.float32)
        dst = frame[dy1:dy2,dx1:dx2].astype(np.float32)
        frame[dy1:dy2,dx1:dx2] = (src*alpha + dst*(1.-alpha)).clip(0,255).astype(np.uint8)
        return frame

    @staticmethod
    def _avatar_cover_mask(frame_shape, points):
        """Soft head-shaped mask that covers the face, forehead, and upper
        scalp area instead of clipping at the facial oval."""
        h, w = frame_shape[:2]
        face_w = max(_dist(points[234], points[454]), 1.0)
        face_h = max(_dist(points[10], points[152]), 1.0)
        eye_left = (points[33] + points[133]) * 0.5
        eye_right = (points[362] + points[263]) * 0.5
        angle = math.degrees(math.atan2(float(eye_right[1]-eye_left[1]),
                                        float(eye_right[0]-eye_left[0])))
        center_x = int(round((points[234,0] + points[454,0]) * 0.5))
        center_y = int(round((points[10,1] + points[152,1]) * 0.5 - 0.12 * face_h))
        axes = (max(8, int(round(face_w * 0.74))),
                max(8, int(round(face_h * 1.02))))
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(mask, (center_x, center_y), axes, angle, 0, 360, 255, -1, cv2.LINE_AA)
        # Extra top band makes sure the real forehead and hairline disappear
        # behind the avatar head / hair.
        crown = np.array([
            [center_x - axes[0], center_y - int(axes[1] * 0.48)],
            [center_x - int(axes[0] * 0.55), center_y - int(axes[1] * 1.03)],
            [center_x + int(axes[0] * 0.55), center_y - int(axes[1] * 1.03)],
            [center_x + axes[0], center_y - int(axes[1] * 0.48)],
        ], dtype=np.int32)
        cv2.fillConvexPoly(mask, crown, 255, cv2.LINE_AA)
        sigma = max(3.0, min(20.0, face_w * 0.045))
        mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma)
        return np.clip(mask.astype(np.float32) / 255.0, 0.0, 1.0)

    def _landmark_anchors(self, points):
        """Positions of two eyes and the chin in the webcam frame."""
        left = (points[33] + points[133]) * .5
        right = (points[362] + points[263]) * .5
        if left[0] > right[0]:
            left, right = right, left
        chin = points[152]
        anchors = np.asarray([left, right, chin], dtype=np.float32)
        # The earlier default 1.16 overshot the tracked face. Treat that
        # historical default as calibrated 1.0, retaining CLI adjustments.
        effective_scale = float(np.clip(self.scale, .60, 1.8))
        eye_mid = .5 * (left + right)
        anchors = eye_mid + effective_scale * (anchors - eye_mid)
        face_width = max(_dist(points[234], points[454]), 1.0)
        face_height = max(_dist(points[10], chin), 1.0)
        anchors[:, 0] += self.x_offset * face_width
        anchors[:, 1] += self.y_offset * face_height
        return anchors

    @staticmethod
    def _live_features_passthrough(frame_shape, p):
        """Keep camera eyes and lips with contours, not broad hard ellipses.

        Returns the multiplier of the rendered avatar alpha. A generous soft
        transition includes eyelids/lashes and the entire outer lip outline.
        """
        h, w = frame_shape[:2]
        keep_camera = np.zeros((h, w), dtype=np.uint8)
        eye_a = [33, 160, 158, 133, 153, 144]
        eye_b = [362, 385, 387, 263, 373, 380]
        lips = [61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91]
        for eye in (eye_a, eye_b):
            cv2.fillConvexPoly(keep_camera, np.rint(p[eye]).astype(np.int32), 255, cv2.LINE_AA)
        cv2.fillPoly(keep_camera, [np.rint(p[lips]).astype(np.int32)], 255, cv2.LINE_AA)

        eye_width = max(_dist(p[33], p[133]), _dist(p[362], p[263]), 5.)
        mouth_width = max(_dist(p[61], p[291]), 5.)
        # Dilate to include skin immediately around the eyes/lips. Blur the
        # result to prevent the dark circular patches seen in the prior render.
        eye_region = np.zeros((h, w), dtype=np.uint8)
        mouth_region = np.zeros((h, w), dtype=np.uint8)
        for eye in (eye_a, eye_b):
            cv2.fillConvexPoly(eye_region, np.rint(p[eye]).astype(np.int32), 255, cv2.LINE_AA)
        cv2.fillPoly(mouth_region, [np.rint(p[lips]).astype(np.int32)], 255, cv2.LINE_AA)
        radius_eye = max(3, int(round(eye_width * .17)))
        radius_mouth = max(3, int(round(mouth_width * .12)))
        def expand_and_feather(binary, radius):
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                               (radius * 2 + 1, radius * 2 + 1))
            expanded = cv2.dilate(binary, kernel)
            sigma = max(2., radius * .9)
            blurred = cv2.GaussianBlur(expanded, (0, 0), sigmaX=sigma, sigmaY=sigma)
            return blurred.astype(np.float32) / 255.
        reveal = np.maximum(expand_and_feather(eye_region, radius_eye),
                            expand_and_feather(mouth_region, radius_mouth))
        return np.clip(1. - reveal, 0., 1.)

    @staticmethod
    def _match_mesh_skin(warped_bgr, frame_bgr, points, mesh_alpha, feature_keep):
        """Subtly match rendered mesh brightness and color to camera skin.

        Use central cheek regions only; exclude eyes/lips/hair. Use robust
        median Lab color and capped adjustments to retain 3D facial shading.
        """
        h, w = frame_bgr.shape[:2]
        cheeks = np.zeros((h, w), dtype=np.uint8)
        eye_width = max(_dist(points[33], points[133]), 6.)
        for idx in (50, 280, 101, 330):
            x, y = np.rint(points[idx]).astype(int)
            cv2.circle(cheeks, (x, y), max(2, int(eye_width * .30)), 255, -1)
        sample = (cheeks > 0) & (mesh_alpha > .82) & (feature_keep > .97)
        if np.count_nonzero(sample) < 45:
            return warped_bgr
        # Lab is more stable for matching both lighting and skin tint than RGB.
        camera_lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        mesh_lab = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        delta = np.median(camera_lab[sample], axis=0) - np.median(mesh_lab[sample], axis=0)
        delta = np.clip(delta, [-14., -7., -7.], [14., 7., 7.])
        # Avoid harsh flicker: the mesh still keeps its face-model highlights.
        mesh_lab += delta.reshape(1, 1, 3) * .4
        return cv2.cvtColor(np.clip(mesh_lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

    @staticmethod
    def _sample_skin_rgb(frame_bgr, points):
        """Estimate surface color from small webcam cheek regions.

        This is an appearance measurement, not an ethnicity classification.
        Excludes visible eyes, lips and background by using interior cheek
        landmark locations and filtering near-black/highlights.
        """
        height, width = frame_bgr.shape[:2]
        cheek_width = _dist(points[234], points[454])
        radius = max(2, min(16, round(cheek_width * .038)))
        regions = []
        for idx in (116, 345, 205, 425):
            cx, cy = np.rint(points[idx]).astype(int)
            x0, x1 = max(0, cx-radius), min(width, cx+radius+1)
            y0, y1 = max(0, cy-radius), min(height, cy+radius+1)
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.ogrid[y0:y1, x0:x1]
            within = (xx-cx)**2 + (yy-cy)**2 <= radius**2
            pixels = frame_bgr[y0:y1, x0:x1][within]
            if len(pixels):
                # Reject blown highlights and shadowed/black pixels only.
                value = pixels.astype(np.float32).max(axis=1)
                valid = (value > 35) & (value < 248)
                if np.count_nonzero(valid) >= 8:
                    regions.append(np.median(pixels[valid], axis=0))
        if len(regions) < 2:
            return None
        # Convert camera BGR to the RGB order expected by the Panda3D viewer.
        return np.median(np.asarray(regions, dtype=np.float32), axis=0)[::-1].copy()

    def _update_skin_from_webcam(self, frame_bgr, points):
        if not self.viewer.is_obj_face:
            return
        self._skin_frame_counter += 1
        # Retain the previous estimate through bad detections and avoid a
        # color change on every video frame.
        if self._skin_frame_counter % 8:
            return
        sample = self._sample_skin_rgb(frame_bgr, points)
        if sample is None:
            return
        if self._skin_rgb is None:
            self._skin_rgb = sample
        else:
            # Smooth changes in illumination to avoid flickering. Limit large
            # one-off changes from accidental makeup/shadow samples.
            distance = float(np.linalg.norm(sample - self._skin_rgb))
            if distance > 95.0:
                return
            self._skin_rgb = .82 * self._skin_rgb + .18 * sample
        self.viewer.set_skin_color(self._skin_rgb)

    @staticmethod
    def _sample_hair_rgb(frame_bgr, points):
        """Estimate hair color from points above the forehead / temples."""
        height, width = frame_bgr.shape[:2]
        face_w = max(_dist(points[234], points[454]), 1.0)
        face_h = max(_dist(points[10], points[152]), 1.0)
        centers = []
        top = points[10]
        centers.append((top[0], top[1] - 0.18 * face_h))
        centers.append((top[0] - 0.22 * face_w, top[1] - 0.10 * face_h))
        centers.append((top[0] + 0.22 * face_w, top[1] - 0.10 * face_h))
        centers.append((points[127,0] - 0.04 * face_w, points[127,1] - 0.10 * face_h))
        centers.append((points[356,0] + 0.04 * face_w, points[356,1] - 0.10 * face_h))
        radius = max(2, min(14, round(face_w * 0.045)))
        samples = []
        for cx_f, cy_f in centers:
            cx, cy = int(round(cx_f)), int(round(cy_f))
            x0, x1 = max(0, cx-radius), min(width, cx+radius+1)
            y0, y1 = max(0, cy-radius), min(height, cy+radius+1)
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.ogrid[y0:y1, x0:x1]
            within = (xx-cx)**2 + (yy-cy)**2 <= radius**2
            pixels = frame_bgr[y0:y1, x0:x1][within]
            if len(pixels):
                value = pixels.astype(np.float32).max(axis=1)
                valid = (value > 8) & (value < 245)
                if np.count_nonzero(valid) >= 6:
                    samples.append(np.median(pixels[valid], axis=0))
        if len(samples) < 2:
            return None
        return np.median(np.asarray(samples, dtype=np.float32), axis=0)[::-1].copy()

    def _update_hair_from_webcam(self, frame_bgr, points):
        if not self.viewer.is_obj_face:
            return
        self._hair_frame_counter += 1
        if self._hair_frame_counter % 10:
            return
        sample = self._sample_hair_rgb(frame_bgr, points)
        if sample is None:
            return
        if self._hair_rgb is None:
            self._hair_rgb = sample
        else:
            distance = float(np.linalg.norm(sample - self._hair_rgb))
            if distance > 110.0:
                return
            self._hair_rgb = 0.84 * self._hair_rgb + 0.16 * sample
        if hasattr(self.viewer, 'set_hair_color'):
            self.viewer.set_hair_color(self._hair_rgb)

    def _overlay_hair_asset(self, frame_bgr, desired_anchors):
        if self._hair_rgba is None or self._hair_src_anchors is None:
            return frame_bgr
        h, w = frame_bgr.shape[:2]
        matrix = cv2.getAffineTransform(self._hair_src_anchors.astype(np.float32),
                                        desired_anchors.astype(np.float32))
        warped = cv2.warpAffine(self._hair_rgba, matrix, (w, h),
                                flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT,
                                borderValue=(0, 0, 0, 0))
        alpha = warped[:, :, 3].astype(np.float32) / 255.0
        if not np.any(alpha > 0.01):
            return frame_bgr
        # Never paint a captured photo strip across the avatar's eyes or
        # forehead. Restrict the 2D hairstyle to above its eye anchor line.
        eye_y = float((desired_anchors[0, 1] + desired_anchors[1, 1]) * .5)
        eye_span = max(float(np.linalg.norm(desired_anchors[1] - desired_anchors[0])), 1.0)
        cutoff = eye_y - 0.47 * eye_span
        yy = np.arange(h, dtype=np.float32)[:, None]
        upper_gate = np.clip((cutoff - yy) / max(3., eye_span*.20), 0.0, 1.0)
        alpha *= upper_gate
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=2.2, sigmaY=2.2)[:, :, None]
        src = warped[:, :, :3].astype(np.float32)
        dst = frame_bgr.astype(np.float32)
        frame_bgr[:] = np.clip(src * alpha + dst * (1.0 - alpha), 0, 255).astype(np.uint8)
        return frame_bgr

    def overlay(self, frame_bgr, bbox=None):
        points = self._landmarks(frame_bgr)
        if points is None:
            self._missing += 1
            if self._missing > 6:
                self._transform = None
            return frame_bgr
        self._missing = 0
        self._update_skin_from_webcam(frame_bgr, points)
        self._update_hair_from_webcam(frame_bgr, points)

        # Reuse the established live eye and mouth measurements. Landmark
        # geometry takes precedence over a coarse expression classification.
        measured = self._measure(points)
        if self._expression is None:
            self._expression = measured
        else:
            self._expression = {k: self._expression[k] * .55 + v * .45
                                for k, v in measured.items()}
        controls = dict(self._emotion)
        controls.update(blink_left=self._expression['blink_left'],
                        blink_right=self._expression['blink_right'],
                        mouth_open=self._expression['mouth_open'],
                        gaze_x=self._expression['gaze_x'],
                        gaze_y=self._expression['gaze_y'])
        # Blend classifier emotion with live facial measurements.
        controls['smile'] = max(float(controls.get('smile', 0.0)) * .70,
                                float(self._expression.get('smile', 0.0)))
        controls['frown'] = max(float(controls.get('frown', 0.0)) * .75,
                                float(self._expression.get('frown', 0.0)))
        controls['brow_raise'] = max(float(controls.get('brow_raise', 0.0)) * .75,
                                     float(self._expression.get('brow_raise', 0.0)))
        controls['brow_down'] = max(float(controls.get('brow_down', 0.0)) * .80,
                                    float(self._expression.get('brow_down', 0.0)))
        # Smiling is represented primarily by mouth corner lift; do not
        # manufacture jaw opening when the user smiles with closed lips.
        # Sad / angry expressions should bias toward a closed mouth unless the
        # user is clearly opening it.
        if controls['frown'] > 0.40 and controls['mouth_open'] < 0.20:
            controls['mouth_open'] *= 0.65
        self.viewer.update_expression(controls)

        rgba = self.viewer.capture_rgba()
        yy, xx = np.where(rgba[:, :, 3] > 16)
        if not len(xx):
            return frame_bgr
        cropped = rgba[max(0, int(yy.min())-2):min(rgba.shape[0], int(yy.max())+3),
                       max(0, int(xx.min())-2):min(rgba.shape[1], int(xx.max())+3)]
        sh, sw = cropped.shape[:2]

        # Three face anchors avoid the old 'eye-line + guessed vertical offset'
        # positioning. The approximate reference coordinates describe the
        # neutral FLAME/DECA sprite: eyes around 38% of the crop, chin near 83%.
        # They can be calibrated for a different OBJ without modifying code.
        # Reference points are projected from the SAME FLAME model and Panda3D
        # camera used to render this screenshot, rather than guessed ratios.
        sprite_points = self.viewer.projected_face_anchors(rgba.shape[1], rgba.shape[0])
        if sprite_points is not None:
            sprite_points -= np.array([max(0, int(xx.min())-2), max(0, int(yy.min())-2)], dtype=np.float32)
            # The FLAME 68-pt eye order can differ across imported models.
            if sprite_points[0, 0] > sprite_points[1, 0]:
                sprite_points[[0,1]] = sprite_points[[1,0]]
        else:
            if not self._warned_missing_calibration:
                print('WARNING: no model landmark metadata. Re-export face with the included DECA script for accurate alignment.')
                self._warned_missing_calibration = True
            sprite_points = np.array([
                [self._source_eye_left[0] * sw, self._source_eye_left[1] * sh],
                [self._source_eye_right[0] * sw, self._source_eye_right[1] * sh],
                [self._source_chin[0] * sw, self._source_chin[1] * sh],
            ], dtype=np.float32)
        desired = self._landmark_anchors(points)
        if self._transform is None or self._transform.shape != desired.shape:
            self._transform = desired.copy()
        else:
            self._transform += self.smoothing * (desired - self._transform)
        matrix = cv2.getAffineTransform(sprite_points, self._transform)
        h, w = frame_bgr.shape[:2]
        warped = cv2.warpAffine(cropped, matrix, (w, h),
                                flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT,
                                borderValue=(0, 0, 0, 0))
        # Rendered scalp and hair have their own silhouette. Clipping them to
        # the detected facial oval created rectangular gaps at the crown and
        # exposed the webcam forehead. Keep the complete avatar alpha instead.
        # The 3D geometry is already limited to the head/hair region.
        raw_alpha = warped[:, :, 3].astype(np.float32) / 255.0
        base_alpha = np.clip(raw_alpha, 0.0, 1.0)
        # Preserve the webcam's real eyelids and lips while fading their edge
        # into the reconstructed face. This preserves actual eye/lip movements.
        # Option A: all visible eye and mouth pixels come from the rendered
        # avatar, NEVER from live-video eye/mouth cutouts.
        feature_keep = np.ones_like(base_alpha, dtype=np.float32)
        alpha = base_alpha
        if not np.any(alpha > .01):
            return frame_bgr
        mesh_bgr = warped[:, :, :3][:, :, ::-1]
        mesh_bgr = self._match_mesh_skin(mesh_bgr, frame_bgr, points,
                                         base_alpha, feature_keep)
        alpha = alpha[:, :, None]
        frame_bgr[:] = np.clip(mesh_bgr.astype(np.float32) * alpha +
                               frame_bgr.astype(np.float32) * (1. - alpha),
                               0, 255).astype(np.uint8)
        # Optional user hairstyle layer from a captured frontal image. If not
        # present, the recolored 3D hair cap still hides the real hairline.
        frame_bgr = self._overlay_hair_asset(frame_bgr, self._transform)
        return frame_bgr
