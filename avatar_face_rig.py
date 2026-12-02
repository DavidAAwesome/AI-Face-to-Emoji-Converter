"""Procedural facial features for the neutral DECA/FLAME OBJ.

This rig fully replaces camera eye/mouth passthrough with avatar features.
It adds eyebrows and stronger mouth shaping so tracked expressions and
classifier emotion labels are more visible on the avatar.
"""
from __future__ import annotations
import numpy as np


def _average(v, indices):
    return np.mean(v[list(indices)], axis=0)


class ProceduralFaceRig:
    def __init__(self, viewer, sphere, curve, shade):
        self.viewer = viewer
        self._sphere, self._curve, self._shade = sphere, curve, shade
        self.root = viewer.root.attachNewNode('procedural_face_rig')
        self.skin = list(viewer.skin)
        self.hair = list(getattr(viewer, 'hair', [52, 40, 36]))
        self.iris = viewer.iris
        self.eyes = []
        self._skin_nodes = []
        self._brow_nodes = []
        self.lips = None
        self.brows = None
        self.face = viewer._neutral_vertices
        landmarks = viewer._flame_landmarks
        if landmarks is not None:
            left = _average(landmarks, (36, 39))
            right = _average(landmarks, (42, 45))
            mouth_l = landmarks[48]
            mouth_r = landmarks[54]
            mouth_upper = landmarks[51]
            mouth_lower = landmarks[57]
            self.eye_width = float(np.linalg.norm(landmarks[36] - landmarks[39]))
            other_width = float(np.linalg.norm(landmarks[42] - landmarks[45]))
            self.eye_width = (self.eye_width + other_width) * .5
            self.mouth_width = float(np.linalg.norm(mouth_r - mouth_l))
            mouth_center = .5 * (mouth_upper + mouth_lower)
        else:
            low, high = self.face.min(axis=0), self.face.max(axis=0)
            cx = .5 * (low[0] + high[0])
            z0, h = low[2], high[2] - low[2]
            width = high[0] - low[0]
            left = np.array([cx-width*.19, 0., z0+h*.64])
            right = np.array([cx+width*.19, 0., z0+h*.64])
            mouth_center = np.array([cx, 0., z0+h*.32])
            self.eye_width = width * .22
            self.mouth_width = width * .43
        self.eye_width = float(np.clip(self.eye_width, .19, .56))
        self.mouth_width = float(np.clip(self.mouth_width, .38, 1.10))
        self.eye_height = self.eye_width * .38
        self.brow_height = self.eye_height * 1.7
        self.brow_span = self.eye_width * 1.18
        for i, center in enumerate((left, right)):
            self._create_eye(i, center)
        self._brow_left_center = np.array([float(left[0]), 0., float(left[2] + self.brow_height)], dtype=np.float32)
        self._brow_right_center = np.array([float(right[0]), 0., float(right[2] + self.brow_height)], dtype=np.float32)
        self._create_brows()
        self._create_mouth(mouth_center)
        self.update({})

    def _front_y(self, center):
        v = self.face
        close = (np.abs(v[:, 0]-center[0]) < .11) & (np.abs(v[:, 2]-center[2]) < .11)
        if int(close.sum()) >= 4:
            return float(np.percentile(v[close, 1], 8))
        d = (v[:,0]-center[0])**2 + (v[:,2]-center[2])**2
        near = np.argpartition(d, min(20,len(d)-1))[:min(20,len(d))]
        return float(np.min(v[near,1]))

    def _create_eye(self, index, location):
        x, z = float(location[0]), float(location[2])
        y = self._front_y(location)
        width, height = self.eye_width, self.eye_height
        holder = self.root.attachNewNode('avatar_eye_'+str(index))
        holder.setPos(x, y-.10, z)
        socket = self._sphere(holder, 'skin_eye_socket', (width*.68, .10, height*.87),
                              (0, .045, 0), self.skin, lat_steps=18, lon_steps=26)
        self._skin_nodes.append(socket)
        self._sphere(holder, 'eye_white', (width*.49, .068, height*.55),
                     (0, -.041, 0), [233, 231, 225], lat_steps=18, lon_steps=30)
        gaze = holder.attachNewNode('gaze')
        gaze.setPos(0, -.11, 0)
        self._sphere(gaze, 'iris_outer', (width*.19, .019, height*.41),
                     (0, 0, 0), self._shade(self.iris,.70), lat_steps=16, lon_steps=22)
        self._sphere(gaze, 'iris_inner', (width*.155, .021, height*.345),
                     (0, -.015, 0), self.iris, lat_steps=16, lon_steps=22)
        self._sphere(gaze, 'pupil', (width*.075, .019, height*.20),
                     (0, -.037, 0), [16, 18, 22], lat_steps=16, lon_steps=22)
        self._sphere(gaze, 'glint', (width*.033, .014, height*.072),
                     (-width*.055, -.053, height*.11), [248,248,249],
                     lat_steps=12, lon_steps=14)
        upper = self._sphere(holder, 'upper_eyelid',
                             (width*.53, .061, height*.39),
                             (0, -.118, height*.69), self.skin, lat_steps=15, lon_steps=26)
        lower = self._sphere(holder, 'lower_eyelid',
                             (width*.53, .063, height*.27),
                             (0, -.120, -height*.73), self.skin, lat_steps=15, lon_steps=26)
        self._skin_nodes.extend((upper, lower))
        self.eyes.append((gaze, upper, lower, height))

    def _create_brows(self):
        self.brows = self.root.attachNewNode('avatar_brows')
        self._draw_brows(0.0, 0.0, 0.0)

    def _draw_one_brow(self, parent, center, side, brow_raise, brow_down, frown):
        width = self.brow_span
        # Angry brow_down lowers the inner brow more than the outer edge.
        # Brow raise lifts the full brow; frown adds a small inward slant.
        base_z = float(center[2]) + .018*brow_raise - .020*brow_down
        y = self._front_y(center) - .15
        points = []
        for i in range(11):
            t = -1.0 + 2.0*i/10.0
            # inner portion is towards face center
            inner = (1+t)*0.5 if side < 0 else (1-t)*0.5
            outer = 1.0 - inner
            arch = max(0.0, 1.0 - t*t)
            x = float(center[0] + t*width*.52)
            z = (base_z + .028*arch + .055*brow_raise
                 - .012*brow_down*outer - .100*brow_down*inner
                 + .035*frown*inner - .016*frown*outer)
            points.append((x, y + .018*abs(t), z))
        self._curve(parent, 'brow_main', points, self._shade(self.hair, .78), thickness=4.4)
        lower = [(x, y + .007, z-.014) for (x, y, z) in points[1:-1]]
        self._curve(parent, 'brow_shadow', lower, self._shade(self.hair, .58), thickness=2.1)

    def _draw_brows(self, brow_raise, brow_down, frown):
        if self.brows is not None:
            self.brows.removeNode()
        self.brows = self.root.attachNewNode('avatar_brows')
        left_node = self.brows.attachNewNode('brow_left')
        right_node = self.brows.attachNewNode('brow_right')
        self._draw_one_brow(left_node, self._brow_left_center, -1, brow_raise, brow_down, frown)
        self._draw_one_brow(right_node, self._brow_right_center, 1, brow_raise, brow_down, frown)

    def _create_mouth(self, center):
        self.mouth_center = np.array(center, dtype=np.float32)
        self.mouth_y = self._front_y(center) - .12
        self.mouth_width = float(self.mouth_width)
        x, z = float(center[0]), float(center[2])
        self.mouth_root = self.root.attachNewNode('avatar_mouth')
        self.mouth_root.setPos(x, self.mouth_y, z)
        w = self.mouth_width
        cover = self._sphere(self.mouth_root, 'neutral_lip_cover',
                             (w*.66, .077, w*.19), (0,.060,0), self.skin,
                             lat_steps=18, lon_steps=32)
        self._skin_nodes.append(cover)
        self.opening = self._sphere(self.mouth_root, 'mouth_cavity',
                                   (w*.48, .029, .07), (0,-.031,0),
                                   [55, 25, 32], lat_steps=16, lon_steps=32)
        self.teeth = self._sphere(self.mouth_root,'teeth',
                                  (w*.34,.015,.025),(0,-.066,.012),
                                  [235,229,215],lat_steps=12,lon_steps=24)
        self.lips = self.mouth_root.attachNewNode('lip_curves')

    def set_skin_color(self, rgb):
        from panda3d.core import Vec4
        self.skin = [float(x) for x in rgb]
        color = Vec4(*(x / 255.0 for x in self.skin), 1.0)
        for node in self._skin_nodes:
            if not node.isEmpty():
                node.setColor(color)
        self.update(self.viewer.controls)

    def set_hair_color(self, rgb):
        self.hair = [float(x) for x in rgb]
        self.update(self.viewer.controls)

    def update(self, controls):
        def val(key, default=0):
            return float(np.clip(controls.get(key, default), 0, 1))
        brow_raise = val('brow_raise')
        brow_down = val('brow_down')
        frown = val('frown')
        for index, (gaze, upper, lower, h) in enumerate(self.eyes):
            blink = val('blink_left' if index == 0 else 'blink_right')
            upper.setZ(h * (.69 - .65 * blink) + .02*brow_raise)
            lower.setZ(-h * (.73 - .25 * blink))
            gaze.setX((val('gaze_x', .5)-.5) * self.eye_width * .27)
            gaze.setZ((val('gaze_y', .5)-.5) * h * .32)
        self._draw_brows(brow_raise, brow_down, frown)

        opening = val('mouth_open')
        smile = val('smile')
        angry = val('brow_down')
        frown_total = float(np.clip(frown + .18 * angry, 0.0, 1.0))

        # Smiling should mostly lift and widen the mouth. Only let the dark
        # cavity appear when the user is actually opening their mouth.
        smile_teeth = float(np.clip((smile - .36) / .52, 0.0, 1.0))
        effective_open = opening
        if smile > .42 and opening < .22:
            effective_open *= (1.0 - .72 * smile)

        width_factor = 1.0 + .20 * smile - .11 * frown_total - .05 * angry
        w = self.mouth_width * width_factor

        # Show the mouth cavity only for real jaw opening, not for a smile.
        if effective_open < .10:
            self.opening.hide()
        else:
            self.opening.show()
            self.opening.setSx(max(.58, width_factor * .94))
            self.opening.setSz(max(.16, effective_open * 2.25))
            self.opening.setZ(-.034 * effective_open)

        # Teeth can show from a smile even with a mostly closed jaw.
        show_teeth = (smile_teeth > .18) or (effective_open > .24)
        if show_teeth:
            self.teeth.show()
        else:
            self.teeth.hide()
        self.teeth.setSx(0.94 + .16 * smile_teeth)
        self.teeth.setSz(0.92 + .10 * smile_teeth)
        # In a smile, keep the teeth high and subtle; in a true mouth-open
        # pose, let them drop slightly.
        self.teeth.setZ(.020 + .012 * smile_teeth - .010 * effective_open)

        if self.lips is not None:
            self.lips.removeNode()
        self.lips = self.mouth_root.attachNewNode('animated_lips')

        upper_color = self._shade(self.skin, .73)
        lower_color = self._shade(self.skin, .79)
        top, bottom = [], []
        for j in range(25):
            t = -1.0 + 2.0 * j / 24.0
            bell = max(0.0, 1.0 - t * t)
            corner = abs(t) ** 1.55
            corner_lift = (.086 * smile - .070 * frown_total - .018 * angry) * corner
            center_drop = .010 * frown_total + .006 * angry
            x = t * w * .48
            # More natural lips: soft central bow, no seam line, and modest
            # separation for smiles so teeth can show without a gaping mouth.
            upper_z = corner_lift + .018 * bell - .003 * center_drop + .050 * effective_open * bell
            lower_z = corner_lift - .016 * bell - .016 * center_drop - .070 * effective_open * bell
            # For smiles, separate the lips slightly in the center to reveal
            # the teeth, but avoid a dark inner cavity unless the jaw is open.
            upper_z += .020 * smile_teeth * bell
            lower_z -= .015 * smile_teeth * bell
            top.append((x, -.091, upper_z))
            bottom.append((x, -.094, lower_z))
        self._curve(self.lips, 'upper_lip', top, upper_color, thickness=2.6)
        self._curve(self.lips, 'lower_lip', bottom, lower_color, thickness=2.6)
