"""Live 3D face-mesh avatar (prototype).

Each webcam frame goes through MediaPipe Face Landmarker, which returns 478 3D
points for the face plus a head-pose matrix. The points become a triangle mesh,
textured with the same webcam frame, so the avatar:

* has the shape and look of whoever is in front of the camera, and switches
  automatically when a different person sits down (nothing is cached);
* copies real expressions, blinks and head turns, not fixed presets.

The expression CNN still matters: its label drives the emoji shown above the
head and the background mood colour.

Panda3D window keys:
    arrow keys   orbit the camera around the head
    f            toggle "follow head pose" / "always face forward"
    r            reset the view
    Esc          close

Requires: pip install mediapipe panda3d, plus the Face Landmarker model
(see face_tracker.py).
"""
from __future__ import annotations

import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from face_tracker import FaceMeshTracker

ROOT = Path(__file__).resolve().parent
EMOJI_DIR = ROOT / "assets" / "emojis"

# Closed loops around the holes in MediaPipe's face mesh (eyes and mouth).
RIGHT_EYE_LOOP = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_EYE_LOOP = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
INNER_LIPS_LOOP = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
RIGHT_IRIS, LEFT_IRIS = 468, 473
MOUTH_HUB = 478                      # extra vertex we add at the centre of the mouth
NUM_VERTS = 479
FOREHEAD, CHIN = 10, 152

FACE_HEIGHT = 4.2                   # forehead-to-chin size of the avatar in scene units

# Dark background mood per expression (RGB 0-1).
MOOD_COLORS = {
    "happy": (0.30, 0.24, 0.10), "sad": (0.10, 0.15, 0.30), "angry": (0.32, 0.09, 0.09),
    "surprise": (0.24, 0.12, 0.30), "fear": (0.08, 0.22, 0.22), "disgust": (0.13, 0.24, 0.10),
    "neutral": (0.13, 0.16, 0.23), "uncertain": (0.17, 0.17, 0.19),
}


def build_triangles() -> np.ndarray:
    """Triangles of the face mesh, plus fans that close the eye and mouth holes."""
    from mediapipe.tasks.python import vision

    edges = [(c.start, c.end) for c in vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION]
    adj = defaultdict(set)
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    tris = {tuple(sorted((a, b, c))) for a, b in edges for c in adj[a] & adj[b]}
    tris = [list(t) for t in tris]
    for hub, loop in ((RIGHT_IRIS, RIGHT_EYE_LOOP), (LEFT_IRIS, LEFT_EYE_LOOP),
                      (MOUTH_HUB, INNER_LIPS_LOOP)):
        tris += [[hub, loop[i], loop[(i + 1) % len(loop)]] for i in range(len(loop))]
    return np.asarray(tris, dtype=np.int32)


class MeshAvatarViewer:
    """Panda3D window that shows the live, webcam-textured face mesh."""

    def __init__(self, window_type: str = "onscreen", smoothing: float = 0.55,
                 emoji_dir: Path = EMOJI_DIR):
        from panda3d.core import loadPrcFileData
        loadPrcFileData("", "textures-power-2 none\n"
                            "sync-video 0\n"
                            "win-size 720 720\n"
                            "window-title Live 3D Face Avatar\n")
        from direct.gui.OnscreenImage import OnscreenImage
        from direct.gui.OnscreenText import OnscreenText
        from direct.showbase.ShowBase import ShowBase
        from panda3d.core import AmbientLight, DirectionalLight, Filename, TextNode

        self.tracker = FaceMeshTracker()
        self.triangles = build_triangles()
        self.smoothing = smoothing            # weight of the newest frame (1 = no smoothing)

        self.base = ShowBase(windowType=window_type)
        self.base.disableMouse()
        self.closed = False
        self._bg = np.array(MOOD_COLORS["neutral"], dtype=np.float32)
        self.base.setBackgroundColor(*self._bg, 1)

        # Orbiting camera.
        self.pivot = self.base.render.attachNewNode("camera-pivot")
        self.base.camera.reparentTo(self.pivot)
        self.base.camera.setPos(0, -13, 0)
        self.base.camLens.setFov(30)
        self._heading, self._pitch = 0.0, 0.0
        self.follow_pose = True

        # Gentle lighting on top of the light already baked into the webcam texture.
        amb = AmbientLight("ambient")
        amb.setColor((0.72, 0.72, 0.72, 1))
        key = DirectionalLight("key")
        key.setColor((0.38, 0.36, 0.34, 1))
        key_np = self.base.render.attachNewNode(key)
        key_np.setHpr(-30, -25, 0)
        self.base.render.setLight(self.base.render.attachNewNode(amb))
        self.base.render.setLight(key_np)

        self.mesh_np = None                    # built on the first detected face
        self.vdata = None
        self.texture = None
        self._positions = None
        self._scale = None
        self._twin = None                      # left/right twin of each vertex
        self._last_seen = -1e9

        # Emotion read-out from the CNN.
        self._emoji_textures = {}
        for path in sorted(Path(emoji_dir).glob("*.png")):
            self._emoji_textures[path.stem] = self.base.loader.loadTexture(Filename.fromOsSpecific(str(path)))
        self.emoji = OnscreenImage(image=self._emoji_textures.get("neutral"), pos=(0, 0, 0.8), scale=0.13)
        self._set_alpha(self.emoji)
        self._label, self._label_changed = "neutral", -1e9
        self.caption = OnscreenText(text="", pos=(0, -0.9), scale=0.065, fg=(1, 1, 1, 1),
                                    shadow=(0, 0, 0, 0.6), align=TextNode.ACenter)
        self.status = OnscreenText(text="Looking for a face...", pos=(0, 0), scale=0.07,
                                   fg=(1, 1, 1, 0.85), align=TextNode.ACenter)
        self.help = OnscreenText(text="", pos=(0, -0.97), scale=0.04, fg=(1, 1, 1, 0.5),
                                 align=TextNode.ACenter)

        for key_name, dh, dp in (("arrow_left", -8, 0), ("arrow_right", 8, 0),
                                 ("arrow_up", 0, -6), ("arrow_down", 0, 6)):
            self.base.accept(key_name, self._orbit, [dh, dp])
            self.base.accept(key_name + "-repeat", self._orbit, [dh, dp])
        self.base.accept("f", self._toggle_follow)
        self.base.accept("r", self._reset_view)
        self.base.accept("escape", self.close)
        self.base.accept("window-event", self._window_event)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _set_alpha(node):
        from panda3d.core import TransparencyAttrib
        node.setTransparency(TransparencyAttrib.MAlpha)

    def _orbit(self, dh, dp):
        self._heading = (self._heading + dh) % 360
        self._pitch = float(np.clip(self._pitch + dp, -60, 60))
        self.pivot.setHpr(self._heading, self._pitch, 0)

    def _reset_view(self):
        self._heading = self._pitch = 0.0
        self.pivot.setHpr(0, 0, 0)

    def _toggle_follow(self):
        self.follow_pose = not self.follow_pose

    def _window_event(self, window):
        if window is not None and not window.getProperties().getOpen():
            self.closed = True

    # --------------------------------------------------------------- geometry
    def _create_mesh(self, first_positions: np.ndarray):
        from mediapipe.tasks.python import vision
        from panda3d.core import (Geom, GeomNode, GeomTriangles, GeomVertexArrayFormat,
                                  GeomVertexData, GeomVertexFormat, InternalName, TransparencyAttrib)

        # How many mesh "rings" each vertex sits inside the face outline.
        neighbours = defaultdict(set)
        for a, b, c in self.triangles:
            neighbours[a] |= {b, c}
            neighbours[b] |= {a, c}
            neighbours[c] |= {a, b}
        ring = np.full(NUM_VERTS, 99)
        frontier = {c.start for c in vision.FaceLandmarksConnections.FACE_LANDMARKS_FACE_OVAL}
        for depth in range(6):
            ring[list(frontier)] = depth
            frontier = {n for v in frontier for n in neighbours[v] if ring[n] == 99}
        self._edge_alpha = np.clip(ring / 2.0, 0, 1).astype(np.float32)   # soft outline
        self._near_edge = ring <= 4            # only here may edge-on parts fade out

        # Wind every triangle so its front faces the camera (-Y in Panda3D).
        a, b, c = (first_positions[self.triangles[:, i]] for i in range(3))
        facing_away = np.cross(b - a, c - a)[:, 1] > 0
        self.triangles[facing_away] = self.triangles[facing_away][:, [0, 2, 1]]

        # float32 position, normal, RGBA colour (alpha fades the edges) and UV.
        array = GeomVertexArrayFormat()
        array.addColumn(InternalName.getVertex(), 3, Geom.NT_float32, Geom.C_point)
        array.addColumn(InternalName.getNormal(), 3, Geom.NT_float32, Geom.C_normal)
        array.addColumn(InternalName.getColor(), 4, Geom.NT_float32, Geom.C_color)
        array.addColumn(InternalName.getTexcoord(), 2, Geom.NT_float32, Geom.C_texcoord)
        fmt = GeomVertexFormat.registerFormat(GeomVertexFormat(array))

        # Unshared vertices (3 per triangle) so each triangle can pick its own texture side.
        n_rows = 3 * len(self.triangles)
        self.vdata = GeomVertexData("face", fmt, Geom.UHDynamic)
        self.vdata.setNumRows(n_rows)
        prim = GeomTriangles(Geom.UHStatic)
        prim.addConsecutiveVertices(0, n_rows)
        geom = Geom(self.vdata)
        geom.addPrimitive(prim)
        node = GeomNode("face-mesh")
        node.addGeom(geom)
        self.mesh_np = self.base.render.attachNewNode(node)
        self.mesh_np.setTwoSided(True)
        self.mesh_np.setTransparency(TransparencyAttrib.MAlpha)

    def _vertex_normals(self, pos: np.ndarray) -> np.ndarray:
        tri = self.triangles
        face_n = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
        normals = np.zeros_like(pos)
        for i in range(3):
            np.add.at(normals, tri[:, i], face_n)
        return normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-8)

    def _build_mirror_map(self, frontal: np.ndarray):
        """For each vertex, the index of its left/right twin (from a pose-free face)."""
        mirrored = frontal[:468] * np.array([-1, 1, 1], dtype=np.float32)
        d = np.linalg.norm(frontal[:468, None, :] - mirrored[None, :, :], axis=2)
        twin = np.arange(NUM_VERTS)
        twin[:468] = d.argmin(axis=0)
        twin[RIGHT_IRIS], twin[LEFT_IRIS] = LEFT_IRIS, RIGHT_IRIS
        self._twin = twin

    def _scene_positions(self, lm: np.ndarray, pose: np.ndarray | None, w: int, h: int):
        """Return (positions as seen by the webcam, positions to display), in Panda3D axes."""
        # Pixel-space points with y up and z toward the viewer.
        p = np.empty((NUM_VERTS, 3), dtype=np.float32)
        p[:478, 0] = (lm[:, 0] - 0.5) * w
        p[:478, 1] = -(lm[:, 1] - 0.5) * h
        p[:478, 2] = -lm[:, 2] * w
        p[MOUTH_HUB] = p[INNER_LIPS_LOOP].mean(axis=0)
        p -= p[:468].mean(axis=0)

        size = float(np.linalg.norm(p[FOREHEAD] - p[CHIN])) or 1.0
        self._scale = size if self._scale is None else 0.8 * self._scale + 0.2 * size
        p *= FACE_HEIGHT / self._scale

        # Panda3D axes: X right, Y into the screen, Z up.
        to_panda = lambda q: np.stack([q[:, 0], -q[:, 2], q[:, 1]], axis=1)
        seen = to_panda(p)
        if pose is None:
            return seen, seen
        u, _, vt = np.linalg.svd(pose[:3, :3])
        frontal = p @ (u @ vt)                 # rows times R == R^T applied: undo head rotation
        if self._twin is None:
            self._build_mirror_map(frontal)
        return seen, (seen if self.follow_pose else to_panda(frontal))

    def _update_mesh(self, frame_bgr: np.ndarray, lm: np.ndarray, pose):
        from panda3d.core import Texture

        h, w = frame_bgr.shape[:2]
        seen, target = self._scene_positions(lm, pose, w, h)
        if self._positions is None:
            self._positions = target
        else:
            self._positions += self.smoothing * (target - self._positions)
        pos = self._positions
        if self.mesh_np is None:
            self._create_mesh(seen)
        normals = self._vertex_normals(pos)

        uv = np.empty((NUM_VERTS, 2), dtype=np.float32)
        uv[:478] = lm[:, :2]
        uv[MOUTH_HUB] = uv[INNER_LIPS_LOOP].mean(axis=0)
        np.clip(uv, 0, 1, out=uv)
        uv[:, 1] = 1.0 - uv[:, 1]             # Panda3D textures start at the bottom row

        tri = self.triangles
        tri_uv = uv[tri]                       # (T, 3, 2)
        facing = -self._vertex_normals(seen)[:, 1]
        tri_facing = facing[tri]               # how directly the webcam saw each corner
        if self._twin is not None:
            # Triangles turned away from the webcam would sample the background;
            # give them the texture of their mirror-image triangle instead.
            twin_tri = self._twin[tri]
            own = tri_facing.mean(axis=1)
            hidden = (own < 0.3) & (facing[twin_tri].mean(axis=1) > own + 0.2)
            tri_uv[hidden] = uv[twin_tri[hidden]]
            tri_facing[hidden] = facing[twin_tri[hidden]]
        # Fade out the face outline and anything the webcam only saw edge-on.
        fade = np.clip((tri_facing - 0.05) / 0.3, 0, 1)
        alpha = np.where(self._near_edge[tri], fade, 1.0) * self._edge_alpha[tri]

        buf = np.empty((len(tri), 3, 12), dtype=np.float32)
        buf[:, :, 0:3], buf[:, :, 3:6] = pos[tri], normals[tri]
        buf[:, :, 6:9], buf[:, :, 9] = 1.0, alpha
        buf[:, :, 10:12] = tri_uv
        memoryview(self.vdata.modifyArray(0)).cast("B")[:] = buf.tobytes()

        if self.texture is None or (self.texture.getXSize(), self.texture.getYSize()) != (w, h):
            self.texture = Texture("webcam")
            self.texture.setup2dTexture(w, h, Texture.T_unsigned_byte, Texture.F_rgb8)
            self.texture.setMinfilter(Texture.FT_linear)
            self.texture.setMagfilter(Texture.FT_linear)
            self.texture.setWrapU(Texture.WM_clamp)
            self.texture.setWrapV(Texture.WM_clamp)
            self.mesh_np.setTexture(self.texture, 1)
        # Panda3D keeps RGB textures as BGR, bottom row first.
        self.texture.setRamImage(np.ascontiguousarray(frame_bgr[::-1]).tobytes())

    # ---------------------------------------------------------------- public
    def update_frame(self, frame_bgr: np.ndarray, label: str = "neutral", confidence: float = 0.0):
        """Track the face in this frame, refresh the mesh, and show the CNN's emotion."""
        now = time.perf_counter()
        det = self.tracker.detect(frame_bgr)
        if det is not None:
            self._last_seen = now
            self._update_mesh(frame_bgr, *det)
            self.mesh_np.show()
            self.status.hide()
        elif now - self._last_seen > 0.6:
            if self.mesh_np is not None:
                self.mesh_np.hide()
            self._positions, self._scale = None, None   # a new person may step in
            self.status.show()

        if label != self._label and label in self._emoji_textures:
            self._label, self._label_changed = label, now
            self.emoji.setImage(self._emoji_textures[label])
            self._set_alpha(self.emoji)
            self.emoji.setPos(0, 0, 0.8)
        pop = 1.0 + 0.35 * np.exp(-(now - self._label_changed) * 7.0)
        self.emoji.setScale(0.13 * pop)
        self.caption.setText(f"{self._label}  {confidence:.0%}" if confidence else self._label)
        mode = "following head pose" if self.follow_pose else "facing forward"
        self.help.setText(f"arrows: orbit   f: toggle ({mode})   r: reset view")

        target = np.array(MOOD_COLORS.get(self._label, MOOD_COLORS["neutral"]), dtype=np.float32)
        self._bg += 0.08 * (target - self._bg)
        self.base.setBackgroundColor(*self._bg, 1)

    def update(self):
        if not self.closed:
            self.base.taskMgr.step()

    def should_close(self):
        return self.closed or self.base.win is None

    def close(self):
        self.closed = True

    def destroy(self):
        self.tracker.close()
        self.base.destroy()
