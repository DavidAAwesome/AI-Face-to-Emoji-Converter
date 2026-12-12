"""Memoji-style cartoon head overlaid on the face in the video (prototype).

A procedural, glossy cartoon head (no 3D asset files) is rendered offscreen
with a transparent background and composited over the person's head in each
video frame, so it follows their position, size, head turns and expressions.

* Personalised: skin, hair and eye colours are sampled from the face; the
  hairstyle (short / long / volume / buzz / bald) is guessed from the pixels
  around the head; face width, jaw, mouth, nose and brow proportions come from
  the landmarks. All of this is re-captured whenever a new person appears.
* Animated: MediaPipe's 52 expression scores drive blinks, gaze, brows and the
  mouth; its pose matrix turns the head. The first second of each person is
  used as their "neutral" so resting faces don't look sleepy or frowning.
* The expression CNN's label adds a little extra to the matching expression.

Customisable: press c in the video window for a menu (click < >) to change
hairstyle, hair / skin / eye colour, facial hair, glasses, hat and headphones.
Every option starts on "auto", i.e. what was detected on the person (the
selfie segmenter also guesses facial hair, glasses and a hat).

Keys (in the video window): c = customise menu, h = next hairstyle,
n = re-capture the person.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from face_tracker import FaceMeshTracker

HAIR_STYLES = ["short", "long", "volume", "buzz", "bald"]

# Extra expression added when the CNN is confident, scaled by its confidence.
LABEL_BOOST = {
    "happy": {"smile": 0.35},
    "sad": {"frown": 0.45, "brow_inner": 0.45},
    "angry": {"brow_down": 0.6, "frown": 0.2},
    "surprise": {"brow_inner": 0.5, "brow_outer": 0.5, "wide": 0.6, "jaw": 0.25},
    "fear": {"brow_inner": 0.6, "wide": 0.5, "stretch": 0.4},
    "disgust": {"frown": 0.35, "brow_down": 0.3, "sneer": 0.5},
}

# Typical landmark ratios (divided by the distance between the pupils).
NORMS = {"face_w": 2.05, "face_h": 2.51, "jaw_w": 1.63, "mouth_w": 0.86, "nose_w": 0.74, "brow": 0.48}

# Head layout in head-local units (the head is about 2 wide and 2.25 tall).
EYE_Z, EYE_X, EYE_R = -0.02, 0.36, 0.175
BROW_Z, NOSE_Z, MOUTH_Z = 0.27, -0.30, -0.60
NECK_PIVOT = -0.9

RENDER_SIZE = 640                     # offscreen render resolution (square)
OVERLAY_SCALE = 1.12                  # avatar size relative to the fitted face
CAPTURE_FRAMES = 30
PERSON_GONE_FRAMES = 75               # ~2.5 s without a face = treat the next face as someone new

# Material presets for the shader: (specular, glossiness, subsurface glow, rim).
SKIN = (0.10, 16.0, 1.0, 0.22)
HAIR = (0.16, 22.0, 0.0, 0.12)
EYE_WHITE = (0.55, 70.0, 0.0, 0.0)
IRIS = (0.9, 110.0, 0.0, 0.0)
LIPS = (0.35, 32.0, 0.6, 0.08)
UNLIT = (0.0, 1.0, -1.0, 0.0)
GLOSSY = (0.6, 60.0, 0.0, 0.15)
FABRIC = (0.05, 8.0, 0.3, 0.12)

# Preset colours (RGB 0-255, as displayed) offered by the customise menu.
SKIN_TONES = {"porcelain": (250, 222, 200), "fair": (238, 196, 164), "medium": (218, 166, 122),
              "olive": (190, 142, 96), "tan": (165, 112, 74), "brown": (124, 78, 50), "deep": (82, 52, 36)}
HAIR_COLOURS = {"black": (30, 26, 26), "dark brown": (62, 42, 30), "brown": (112, 74, 46),
                "auburn": (140, 62, 36), "blonde": (226, 190, 122), "grey": (168, 168, 172),
                "white": (235, 232, 228), "blue": (60, 105, 210), "pink": (236, 122, 176), "green": (70, 160, 100)}
EYE_COLOURS = {"brown": (96, 58, 32), "hazel": (136, 104, 54), "green": (72, 132, 84),
               "blue": (72, 124, 196), "grey": (128, 140, 152)}
ACCESSORY_COLOURS = {"black": (34, 34, 38), "white": (236, 236, 240), "red": (205, 48, 48),
                     "navy": (40, 60, 120), "green": (50, 140, 80), "yellow": (240, 196, 60),
                     "pink": (236, 120, 170), "purple": (130, 80, 190)}
FACIAL_HAIR = ["none", "stubble", "mustache", "beard"]
GLASSES = ["none", "round", "square", "sunglasses"]
HATS = ["none", "beanie", "cap", "top hat"]

# (option key, label, choices). "auto" means "use what was detected on the person".
MENU_ROWS = [
    ("hair", "Hairstyle", ["auto"] + HAIR_STYLES),
    ("hair_colour", "Hair colour", ["auto"] + list(HAIR_COLOURS)),
    ("skin", "Skin tone", ["auto"] + list(SKIN_TONES)),
    ("eyes", "Eye colour", ["auto"] + list(EYE_COLOURS)),
    ("facial_hair", "Facial hair", ["auto"] + FACIAL_HAIR),
    ("glasses", "Glasses", ["auto"] + GLASSES),
    ("hat", "Hat", ["auto"] + HATS),
    ("hat_colour", "Hat colour", ["auto"] + list(ACCESSORY_COLOURS)),
    ("headphones", "Headphones", ["none"] + list(ACCESSORY_COLOURS)),
]

VERTEX_SHADER = """
#version 150
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelViewMatrix;
uniform mat3 p3d_NormalMatrix;
in vec4 p3d_Vertex;
in vec3 p3d_Normal;
in vec4 p3d_Color;
out vec3 v_normal;
out vec3 v_pos;
out vec4 v_color;
void main() {
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
    v_pos = (p3d_ModelViewMatrix * p3d_Vertex).xyz;
    v_normal = normalize(p3d_NormalMatrix * p3d_Normal);
    v_color = p3d_Color;
}
"""

# Soft "toy-like" shading: wrap-around diffuse, warm glow where light fades
# (fake subsurface scattering), a glossy highlight and a cool rim light.
FRAGMENT_SHADER = """
#version 150
uniform vec4 p3d_ColorScale;
uniform vec4 shade;
uniform vec3 key_dir;
uniform vec3 fill_dir;
uniform vec3 rim_dir;
in vec3 v_normal;
in vec3 v_pos;
in vec4 v_color;
out vec4 frag;
void main() {
    vec4 base = v_color * p3d_ColorScale;
    if (shade.z < 0.0) { frag = base; return; }
    vec3 n = normalize(v_normal);
    if (!gl_FrontFacing) n = -n;
    vec3 v = normalize(-v_pos);
    float k = dot(n, key_dir);
    float wrap = clamp((k + 0.5) / 1.5, 0.0, 1.0);
    float fill = clamp(dot(n, fill_dir) * 0.5 + 0.5, 0.0, 1.0);
    vec3 glow = vec3(1.0, 0.42, 0.30) * shade.z * 0.22 * clamp(1.0 - abs(k) * 1.4, 0.0, 1.0);
    vec3 col = base.rgb * (0.32 + 0.78 * wrap + 0.22 * fill) + base.rgb * glow;
    vec3 h = normalize(key_dir + v);
    col += vec3(1.0, 0.98, 0.95) * pow(max(dot(n, h), 0.0), shade.y) * shade.x;
    float fres = pow(1.0 - max(dot(n, v), 0.0), 3.0);
    col += vec3(0.85, 0.9, 1.0) * fres * shade.w * (0.4 + 0.6 * max(dot(n, rim_dir), 0.0));
    frag = vec4(col, base.a);
}
"""


def _smoothstep(e0, e1, x):
    t = np.clip((np.asarray(x, dtype=np.float32) - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


# ----------------------------------------------------------------- geometry
_FORMAT = None


def _vertex_format():
    """float32 position, normal and RGBA colour, written straight from numpy."""
    global _FORMAT
    if _FORMAT is None:
        from panda3d.core import Geom, GeomVertexArrayFormat, GeomVertexFormat, InternalName
        arr = GeomVertexArrayFormat()
        arr.addColumn(InternalName.getVertex(), 3, Geom.NT_float32, Geom.C_point)
        arr.addColumn(InternalName.getNormal(), 3, Geom.NT_float32, Geom.C_normal)
        arr.addColumn(InternalName.getColor(), 4, Geom.NT_float32, Geom.C_color)
        _FORMAT = GeomVertexFormat.registerFormat(GeomVertexFormat(arr))
    return _FORMAT


class MeshPart:
    """A Panda3D mesh whose vertices are (re)written from numpy arrays."""

    def __init__(self, parent, name, n_verts, tris):
        from panda3d.core import Geom, GeomNode, GeomTriangles, GeomVertexData
        self.n = n_verts
        self.vdata = GeomVertexData(name, _vertex_format(), Geom.UHDynamic)
        self.vdata.setNumRows(n_verts)
        prim = GeomTriangles(Geom.UHStatic)
        prim.setIndexType(Geom.NT_uint32)
        for a, b, c in np.asarray(tris, dtype=np.int64):
            prim.addVertices(int(a), int(b), int(c))
        geom = Geom(self.vdata)
        geom.addPrimitive(prim)
        node = GeomNode(name)
        node.addGeom(geom)
        self.np = parent.attachNewNode(node)

    def write(self, verts, normals, colors=None):
        buf = np.empty((self.n, 10), dtype=np.float32)
        buf[:, 0:3], buf[:, 3:6] = verts, normals
        buf[:, 6:10] = 1.0 if colors is None else colors
        memoryview(self.vdata.modifyArray(0)).cast("B")[:] = buf.tobytes()


def _grid_tris(rows, cols):
    """Triangles for a (rows x cols) grid that wraps around in the column direction."""
    tris = []
    for j in range(rows - 1):
        for i in range(cols):
            a, b = j * cols + i, j * cols + (i + 1) % cols
            c, d = a + cols, b + cols
            tris += [(a, c, b), (b, c, d)]
    return np.array(tris)


def _strip_tris(rows, cols, start=0):
    """Triangles for a (rows x cols) grid that does not wrap."""
    tris = []
    for j in range(rows - 1):
        for i in range(cols - 1):
            a = start + j * cols + i
            tris += [(a, a + cols, a + 1), (a + 1, a + cols, a + cols + 1)]
    return tris


def _grid_normals(points, rows, cols, center):
    g = points.reshape(rows, cols, 3)
    d_col = np.roll(g, -1, axis=1) - np.roll(g, 1, axis=1)
    d_row = np.empty_like(g)
    d_row[1:-1] = g[2:] - g[:-2]
    d_row[0], d_row[-1] = g[1] - g[0], g[-1] - g[-2]
    n = np.cross(d_row, d_col).reshape(-1, 3)
    outward = points - center
    weak = np.linalg.norm(n, axis=1) < 1e-9
    n[weak] = outward[weak]
    n[np.einsum("ij,ij->i", n, outward) < 0] *= -1
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)


def _sphere_dirs(rows, cols, theta_max=math.pi):
    th = np.linspace(0, theta_max, rows)[:, None]
    ph = np.linspace(0, 2 * math.pi, cols, endpoint=False)[None, :]
    return np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph),
                     np.cos(th) * np.ones_like(ph)], axis=-1).reshape(-1, 3)


def make_ellipsoid(parent, name, scale, pos=(0, 0, 0), shade=SKIN, rows=24, cols=36,
                   theta_max=math.pi, colors=None):
    """Ellipsoid mesh; `colors` may be a function of the unit-sphere directions."""
    u = _sphere_dirs(rows, cols, theta_max)
    s = np.asarray(scale, dtype=np.float32)
    n = u / s
    part = MeshPart(parent, name, len(u), _grid_tris(rows, cols))
    part.write(u * s, n / np.linalg.norm(n, axis=1, keepdims=True),
               colors(u) if callable(colors) else colors)
    part.np.setPos(*pos)
    part.np.setShaderInput("shade", shade)
    return part.np


def make_tube(parent, name, centre, radius, up=(0, 0, 1), shade=GLOSSY, k=14, closed=False, squash=1.0):
    """A tube swept along a polyline (glasses frames, headphone band, moustache...).

    `radius` may vary along the curve; `squash` scales the cross-section in the
    direction of cross(normal, tangent), to make flat bands or tall moustaches.
    """
    c = np.asarray(centre, np.float32)
    if closed:
        c = np.vstack([c, c[:1]])
    n = len(c)
    r = np.broadcast_to(np.asarray(radius, np.float32), (n,)).astype(np.float32)
    t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    n1 = np.cross(t, np.asarray(up, np.float32))
    weak = np.linalg.norm(n1, axis=1) < 1e-6
    n1[weak] = np.cross(t[weak], np.array([1, 0, 0], np.float32))
    n1 /= np.linalg.norm(n1, axis=1, keepdims=True) + 1e-9
    n2 = np.cross(n1, t)
    a = np.linspace(0, 2 * math.pi, k, endpoint=False, dtype=np.float32)
    ca, sa = np.cos(a)[None, :, None], np.sin(a)[None, :, None]
    ring = ca * n1[:, None, :] + sa * n2[:, None, :] * squash
    pts = (c[:, None, :] + ring * r[:, None, None]).reshape(-1, 3)
    normals = (ca * n1[:, None, :] + sa * n2[:, None, :] / max(squash, 1e-3)).reshape(-1, 3)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-9
    part = MeshPart(parent, name, n * k, _grid_tris(n, k))
    part.write(pts.astype(np.float32), normals.astype(np.float32))
    part.np.setShaderInput("shade", shade)
    part.np.setTwoSided(True)
    return part.np


def make_disc(parent, name, rim, centre, normal, rgba=None, shade=GLOSSY):
    """A flat fan from `centre` to the points of `rim` (lenses, hat tops)."""
    rim = np.asarray(rim, np.float32)
    m = len(rim)
    pts = np.vstack([np.asarray(centre, np.float32)[None], rim])
    tris = [(0, i + 1, (i + 1) % m + 1) for i in range(m)]
    part = MeshPart(parent, name, m + 1, tris)
    colours = None if rgba is None else np.tile(np.asarray(rgba, np.float32), (m + 1, 1))
    part.write(pts, np.tile(np.asarray(normal, np.float32), (m + 1, 1)), colours)
    part.np.setShaderInput("shade", shade)
    part.np.setTwoSided(True)
    return part.np


class HeadShape:
    """A rounded, slightly chubby head: big cranium, full cheeks, soft jaw."""

    def __init__(self, width=1.0, depth=0.95, height=1.12, jaw=0.86):
        self.width, self.depth, self.height, self.jaw = width, depth, height, jaw

    def width_at(self, zn):
        cheeks = 1 + 0.06 * np.exp(-((np.asarray(zn) + 0.32) / 0.3) ** 2)
        return self.width * (self.jaw + (1 - self.jaw) * _smoothstep(-1.0, 0.0, zn)) * cheeks

    def depth_at(self, zn):
        return self.depth * (0.86 + 0.14 * _smoothstep(-1.0, 0.0, zn))

    def surface(self, th, ph):
        zn, st = np.cos(th), np.sin(th)
        back = 1 + 0.08 * np.clip(np.sin(ph), 0, None)
        return np.stack([self.width_at(zn) * st * np.cos(ph),
                         self.depth_at(zn) * st * np.sin(ph) * back,
                         self.height * zn], axis=-1)

    def front_y(self, x, z):
        zn = np.clip(np.asarray(z) / self.height, -0.999, 0.999)
        st = np.sqrt(1 - zn ** 2)
        cp = np.clip(np.asarray(x) / (self.width_at(zn) * st), -1, 1)
        return -self.depth_at(zn) * st * np.sqrt(1 - cp ** 2)

    def normal_at(self, p):
        n = p / np.array([self.width ** 2, self.depth ** 2, self.height ** 2], dtype=np.float32)
        return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)

    def push_out(self, p, factor=1.05):
        """Move points that are inside (or too close to) the head out to `factor` x its surface."""
        p = np.array(p, np.float32)
        zn = np.clip(p[:, 2] / self.height, -0.999, 0.999)
        st = np.sqrt(1 - zn ** 2)
        k = np.sqrt((p[:, 0] / (self.width_at(zn) * st)) ** 2 + (p[:, 1] / (self.depth_at(zn) * st)) ** 2)
        grow = np.maximum(factor / np.maximum(k, 1e-6), 1.0)
        p[:, :2] *= grow[:, None]
        return p


# ------------------------------------------------------------ appearance
def _patch_color(frame, cx, cy, r):
    h, w = frame.shape[:2]
    x1, x2 = int(max(0, cx - r)), int(min(w, cx + r))
    y1, y2 = int(max(0, cy - r)), int(min(h, cy + r))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return np.median(frame[y1:y2, x1:x2].reshape(-1, 3), axis=0)[::-1].astype(np.float32)  # RGB


SEGMENTER_PATH = Path(__file__).resolve().parent / "assets" / "models" / "selfie_multiclass_256x256.tflite"
SEGMENTER_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/"
                 "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite")


class HairSegmenter:
    """MediaPipe's multiclass selfie segmenter, used to find the hair (class 1)."""

    def __init__(self, path: Path = SEGMENTER_PATH):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        if not path.is_file():
            raise FileNotFoundError(f"Selfie segmenter not found at {path}.\nDownload it with:\n"
                                    f'  curl -L -o "{path}" {SEGMENTER_URL}')
        self._mp = mp
        self._seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.IMAGE, output_category_mask=True))

    # Landmark polygons (MediaPipe ids) for the regions checked below.
    CHIN = [61, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 291]
    LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
    UPPER_LIP = [98, 97, 2, 326, 327, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 61]
    EYE_BAND = [127, 70, 63, 105, 66, 107, 336, 296, 334, 293, 300, 356, 345, 346, 347, 348, 349,
                120, 119, 118, 117, 116]

    def analyse(self, frame, lm):
        """Guess hairstyle, hair colour, facial hair, glasses and hat for the face `lm`.

        Uses the segmenter's classes: 1 hair, 3 face skin, 4 clothes, 5 accessories.
        """
        h, w = frame.shape[:2]
        k = min(1.0, 512 / max(h, w))
        small = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else frame
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB,
                               data=cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
        cat = self._seg.segment(image).category_mask.numpy_view().squeeze()
        p = lm[:, :2] * np.array([small.shape[1], small.shape[0]], np.float32)
        face_h = float(np.linalg.norm(p[10] - p[152])) or 1.0
        up = (p[10] - p[152]) / face_h
        side = np.array([-up[1], up[0]], np.float32)

        def region(points, minus=None):
            mask = np.zeros(cat.shape, np.uint8)
            cv2.fillPoly(mask, [np.round(points).astype(np.int32)], 1)
            if minus is not None:
                cv2.fillPoly(mask, [np.round(minus).astype(np.int32)], 0)
            return mask.astype(bool)

        def share(mask, classes):
            n = int(mask.sum())
            return float(np.isin(cat[mask], classes).sum()) / n if n else 0.0

        out = {"style": "bald", "hair": None}
        # Facial hair is labelled as hair by the segmenter.
        chin = share(region(p[self.CHIN], p[self.LIPS]), [1])
        lip = share(region(p[self.UPPER_LIP], p[self.LIPS]), [1])
        out["facial_hair"] = ("beard" if chin > 0.45 else "mustache" if lip > 0.45 else
                              "stubble" if max(chin, lip) > 0.18 else "none")
        out["glasses"] = "square" if share(region(p[self.EYE_BAND]), [5]) > 0.08 else "none"
        if out["glasses"] != "none":
            lens = np.mean([_patch_color(small, *p[i], 0.05 * face_h).mean() for i in (468, 473)])
            if lens < 0.45 * _patch_color(small, *p[151], 0.05 * face_h).mean():
                out["glasses"] = "sunglasses"
        crown = np.array([p[54], p[284], p[284] + up * 0.35 * face_h, p[54] + up * 0.35 * face_h])
        crown_mask = region(crown)
        out["hat"] = "beanie" if share(crown_mask, [4, 5]) > 0.45 else "none"
        if out["hat"] != "none":
            hat_px = small[crown_mask & np.isin(cat, [4, 5])]
            out["hat_colour"] = np.median(hat_px, axis=0)[::-1].astype(np.float32)

        hair = cat == 1
        ys, xs = np.nonzero(hair)
        if len(xs) < 0.05 * face_h ** 2:
            return out
        rel = np.stack([xs, ys], axis=1).astype(np.float32) - p[10]
        u, v = rel @ side / face_h, rel @ up / face_h        # across / up the face, in face heights
        head = v > -0.45                                     # ignore beards when judging the hairstyle
        area = int(head.sum()) / face_h ** 2
        hanging = np.sum((v < -0.55) & (np.abs(u) > 0.42)) / face_h ** 2
        pixels = small[hair].astype(np.float32)
        luma = pixels @ np.array([0.11, 0.59, 0.3], np.float32)
        out["hair"] = np.median(pixels[luma <= np.median(luma)], axis=0)[::-1]   # skip lit/backlit strands
        if area < 0.05:
            out["style"] = "bald"
        elif hanging > 0.04:
            out["style"] = "long"
        elif area > 0.36 or v.max() > 0.45 or np.abs(u[head]).max() > 0.62:
            out["style"] = "volume"
        elif area < 0.12 and v.max() < 0.22:
            out["style"] = "buzz"
        else:
            out["style"] = "short"
        return out

    def close(self):
        self._seg.close()


def _lab_distance(a, b):
    if a is None or b is None:
        return 999.0
    lab = cv2.cvtColor(np.array([[a, b]], dtype=np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    return float(np.linalg.norm(lab[0, 0] - lab[0, 1]))


def _brighten(rgb, gamma=0.8, saturation=1.0):
    """Webcams usually under-expose faces; lift (and optionally saturate) the colour."""
    out = 255.0 * (np.clip(rgb, 0, 255) / 255.0) ** gamma
    if saturation != 1.0:
        hsv = cv2.cvtColor(np.array([[out]], np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[0, 0, 1] = min(255.0, hsv[0, 0, 1] * saturation)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)[0, 0].astype(np.float32)
    return out


def sample_appearance(frame, lm):
    """Colours, hairstyle vote and proportions from one frame of one face."""
    h, w = frame.shape[:2]
    p = lm[:, :2] * np.array([w, h], dtype=np.float32)
    ipd = float(np.linalg.norm(p[468] - p[473])) or 1.0
    face_h = float(np.linalg.norm(p[10] - p[152]))
    up = (p[10] - p[152]) / (face_h or 1.0)                   # image direction "up the face"
    side = np.array([-up[1], up[0]], dtype=np.float32)        # towards image right
    r = 0.045 * face_h

    skin_parts = [_patch_color(frame, *p[i], r) for i in (50, 280, 151)]
    skin_parts = [s for s in skin_parts if s is not None]
    skin = np.median(skin_parts, axis=0) if skin_parts else np.array([200, 150, 120], np.float32)

    # Rough hair colour from just above the hairline; the selfie segmenter
    # (HairSegmenter below) refines colour and decides the hairstyle.
    hair_rgb = _patch_color(frame, *(p[10] + up * 0.42 * face_h), r)
    if hair_rgb is None:
        hair_rgb = skin * 0.45
    style = None

    iris_r = max(2.0, float(np.linalg.norm(p[468] - p[469])) * 0.7)
    eyes = [_patch_color(frame, *p[i], iris_r) for i in (468, 473)]
    eyes = [e for e in eyes if e is not None]
    eye = np.median(eyes, axis=0) if eyes else np.array([60, 45, 35], np.float32)

    d = lambda a, b: float(np.linalg.norm(p[a] - p[b])) / ipd
    props = {"face_w": d(234, 454), "face_h": d(10, 152), "jaw_w": d(172, 397),
             "mouth_w": d(61, 291), "nose_w": d(129, 358),
             "brow": (d(105, 33) + d(334, 263)) / 2}
    return {"skin": skin, "hair": hair_rgb, "eye": eye, "style": style, "props": props}


def shape_from_props(props):
    """Turn measured ratios into avatar dimensions, slightly exaggerated (caricature)."""
    rel = lambda k, power=1.4: (props[k] / NORMS[k]) ** power
    aspect = (props["face_w"] / props["face_h"]) / (NORMS["face_w"] / NORMS["face_h"])
    return {
        "width": float(np.clip(aspect ** 1.5, 0.88, 1.12)),
        "jaw": float(np.clip(0.86 * ((props["jaw_w"] / props["face_w"]) /
                                     (NORMS["jaw_w"] / NORMS["face_w"])) ** 2.0, 0.78, 0.95)),
        "mouth": float(np.clip(rel("mouth_w"), 0.8, 1.25)),
        "nose": float(np.clip(rel("nose_w"), 0.8, 1.3)),
        "brow": float(np.clip(rel("brow", 1.2), 0.85, 1.2)),
    }


def _similarity(src, dst):
    """Least-squares 2D similarity transform (scale, rotation, shift) mapping src to dst."""
    ms, md = src.mean(axis=0), dst.mean(axis=0)
    s, d = src - ms, dst - md
    denom = float((s ** 2).sum()) or 1.0
    a = float((s * d).sum()) / denom
    b = float((s[:, 0] * d[:, 1] - s[:, 1] * d[:, 0]).sum()) / denom
    rot = np.array([[a, -b], [b, a]], dtype=np.float32)
    return np.hstack([rot, (md - rot @ ms)[:, None]]).astype(np.float32)


# --------------------------------------------------------------- overlay
class CartoonAvatarOverlay:
    """Renders the personalised cartoon head and composites it over the face."""

    def __init__(self):
        from panda3d.core import loadPrcFileData
        loadPrcFileData("", f"win-size {RENDER_SIZE} {RENDER_SIZE}\nframebuffer-alpha 1\n"
                            "sync-video 0\naudio-library-name null\n")
        from direct.showbase.ShowBase import ShowBase
        from panda3d.core import GraphicsOutput, Shader, Texture

        self.tracker = FaceMeshTracker(blendshapes=True)
        try:
            self.segmenter = HairSegmenter()
        except FileNotFoundError as exc:          # still works, just without hairstyle detection
            print(exc)
            self.segmenter = None
        self.base = ShowBase(windowType="offscreen")
        self.base.disableMouse()
        self.base.setBackgroundColor(0, 0, 0, 0)
        self.base.camera.setPos(0, -12, -0.2)
        self.base.camLens.setFov(24)
        self.frame_tex = Texture("avatar-frame")
        self.base.win.addRenderTexture(self.frame_tex, GraphicsOutput.RTMCopyRam)

        r = self.base.render
        r.setShader(Shader.make(Shader.SL_GLSL, VERTEX_SHADER, FRAGMENT_SHADER))
        r.setShaderInput("shade", SKIN)
        r.setShaderInput("key_dir", tuple(map(float, _unit([-0.45, -0.7, 0.55]))))
        r.setShaderInput("fill_dir", tuple(map(float, _unit([0.7, -0.6, -0.1]))))
        r.setShaderInput("rim_dir", tuple(map(float, _unit([0.3, 0.6, 0.6]))))

        self.skin = np.array([205, 160, 130], np.float32)
        self.hair = np.array([55, 40, 32], np.float32)
        self.eye = np.array([70, 50, 38], np.float32)
        self.style = "short"                   # detected hairstyle
        self.auto_acc = {"facial_hair": "none", "glasses": "none", "hat": "none", "hat_colour": None}
        self.custom = {}                       # menu choices that override the detected look
        self.menu_visible = False
        self._menu_rects = []
        self.shape = {"width": 1.0, "jaw": 0.86, "mouth": 1.0, "nose": 1.0, "brow": 1.0}
        self._capture, self._capture_bs, self._baseline = [], [], None
        self._bs = {}
        self._rot = np.eye(3, dtype=np.float32)
        self._fit = None                       # smoothed render -> frame transform
        self._missing = 999
        self._label, self._confidence = "neutral", 0.0

        self.avatar = r.attachNewNode("avatar")
        self._build()

    # ------------------------------------------------------------- building
    @staticmethod
    def _soft_blend(node):
        """Alpha blending that keeps the framebuffer's alpha usable for compositing."""
        from panda3d.core import ColorBlendAttrib as CB
        node.setAttrib(CB.make(CB.M_add, CB.O_incoming_alpha, CB.O_one_minus_incoming_alpha,
                               CB.M_add, CB.O_one, CB.O_one))
        node.setBin("transparent", 0)
        node.setDepthWrite(False)

    def _build(self):
        self.avatar.getChildren().detach()
        s = self.shape
        self.head = hd = HeadShape(width=s["width"], jaw=s["jaw"])

        # Neck that fades out, so the real body shows below it.
        u = _sphere_dirs(24, 36)
        neck_scale = np.array([0.42, 0.40, 0.62], np.float32)
        pts = u * neck_scale + np.array([0, 0.1, -1.25], np.float32)
        col = np.ones((len(u), 4), np.float32)
        col[:, :3] = 0.82
        col[:, 3] = _smoothstep(-1.75, -1.35, pts[:, 2])
        nrm = u / neck_scale
        neck = MeshPart(self.avatar, "neck", len(u), _grid_tris(24, 36))
        neck.write(pts, nrm / np.linalg.norm(nrm, axis=1, keepdims=True), col)
        self._soft_blend(neck.np)
        self.skin_nodes = [neck.np]

        self.head_root = self.avatar.attachNewNode("head-root")
        self.head_root.setPos(0, 0, NECK_PIVOT)
        head_np = self.head_root.attachNewNode("head")
        head_np.setZ(-NECK_PIVOT)
        self.head_np = head_np

        rows, cols = 60, 88
        th = np.linspace(0, math.pi, rows)[:, None] * np.ones((1, cols))
        ph = np.linspace(0, 2 * math.pi, cols, endpoint=False)[None, :] * np.ones((rows, 1))
        pts = hd.surface(th, ph).reshape(-1, 3).astype(np.float32)
        skin = MeshPart(head_np, "skin", len(pts), _grid_tris(rows, cols))
        skin.write(pts, _grid_normals(pts, rows, cols, np.zeros(3, np.float32)))
        self.skin_nodes.append(skin.np)

        ear_x = float(hd.width_at(-0.08)) - 0.04
        for side in (-1, 1):
            ear = make_ellipsoid(head_np, "ear", (0.11, 0.17, 0.25), (side * ear_x, 0.08, -0.1))
            ear.setR(side * -8)
            inner = make_ellipsoid(ear, "ear-inner", (0.05, 0.11, 0.16), (side * 0.07, -0.01, 0),
                                   colors=np.array([0.8, 0.72, 0.72, 1], np.float32))
            self.skin_nodes += [ear, inner]

        nz = NOSE_Z
        ny = float(hd.front_y(0, nz))
        nose = make_ellipsoid(head_np, "nose", (0.12 * s["nose"], 0.1, 0.11), (0, ny + 0.045, nz))
        bridge = make_ellipsoid(head_np, "bridge", (0.06, 0.06, 0.16), (0, float(hd.front_y(0, nz + 0.13)) + 0.035, nz + 0.13))
        self.skin_nodes += [nose, bridge]

        self.blush = []
        for side in (-1, 1):
            x, z = side * 0.52, -0.34
            y = float(hd.front_y(x, z))
            b = make_ellipsoid(head_np, "blush", (0.16, 0.025, 0.1), (x, y + 0.012, z), shade=UNLIT)
            nrm = hd.normal_at(np.array([x, y, z], np.float32))
            b.setH(math.degrees(math.atan2(nrm[0], -nrm[1])))
            self._soft_blend(b)
            self.blush.append(b)

        self._build_eyes(head_np)
        self._build_brows(head_np)
        self._build_mouth(head_np)
        self._build_hair(head_np)
        self._build_accessories(head_np)
        self._apply_colors()

    def _build_eyes(self, head_np):
        hd = self.head
        self.eyes, self.upper_lids, self.lower_lids, self.glints = [], [], [], []

        def iris_colors(u):
            radial = np.sqrt(u[:, 0] ** 2 + u[:, 2] ** 2)
            c = np.clip(1.3 - 0.7 * radial ** 2, 0.5, 1.3)
            c[radial > 0.88] *= 0.45                       # dark ring around the iris
            out = np.ones((len(u), 4), np.float32)
            out[:, :3] = c[:, None]
            return out

        for side in (-1, 1):
            x = side * EYE_X * (0.96 + 0.04 * self.shape["width"])
            y = float(hd.front_y(x, EYE_Z)) + EYE_R - 0.075
            socket = head_np.attachNewNode("socket")
            socket.setPos(x, y, EYE_Z)
            socket.setH(side * 8)
            ball = make_ellipsoid(socket, "eyeball", (EYE_R,) * 3, shade=EYE_WHITE,
                                  colors=np.array([0.97, 0.96, 0.95, 1], np.float32))
            iris = make_ellipsoid(ball, "iris", (0.136, 0.03, 0.136), (0, -(EYE_R - 0.014), 0),
                                  shade=IRIS, colors=iris_colors, rows=20, cols=40)
            make_ellipsoid(ball, "pupil", (0.064, 0.022, 0.064), (0, -EYE_R - 0.002, 0), shade=IRIS,
                           colors=np.array([0.02, 0.02, 0.03, 1], np.float32))
            glints = socket.attachNewNode("glints")
            make_ellipsoid(glints, "glint", (0.03, 0.01, 0.03), (-0.05, -EYE_R - 0.02, 0.06), shade=UNLIT,
                           rows=10, cols=14)
            make_ellipsoid(glints, "glint2", (0.013, 0.01, 0.013), (0.045, -EYE_R - 0.02, -0.045),
                           shade=UNLIT, rows=8, cols=12)

            upper = socket.attachNewNode("upper-lid")
            lid = make_ellipsoid(upper, "lid", (EYE_R * 1.13,) * 3, theta_max=math.pi / 2, rows=16, cols=40)
            lid.setTwoSided(True)
            make_ellipsoid(upper, "lash", (EYE_R * 1.16, EYE_R * 1.16, 0.022), shade=HAIR, rows=6, cols=40,
                           colors=np.array([0.07, 0.05, 0.05, 1], np.float32))
            lower = socket.attachNewNode("lower-lid")
            low = make_ellipsoid(lower, "lid", (EYE_R * 1.11,) * 3, theta_max=math.pi / 2, rows=16, cols=40)
            low.setR(180)
            low.setTwoSided(True)

            self.eyes.append((socket, ball))
            self.upper_lids.append(upper)
            self.lower_lids.append(lower)
            self.glints.append(glints)
            self.skin_nodes += [lid, low]

    def _build_brows(self, head_np):
        """Tapered, arched eyebrow shapes that sit on the forehead."""
        hd = self.head
        self.brows = []
        n, k = 20, 12
        t = np.linspace(0, 1, n, dtype=np.float32)
        a = np.linspace(0, 2 * math.pi, k, endpoint=False, dtype=np.float32)
        for side in (-1, 1):
            cx = side * 0.33
            node = head_np.attachNewNode("brow")
            cz = BROW_Z * self.shape["brow"]
            node.setPos(cx, float(hd.front_y(cx, cz)), cz)
            xs = side * (0.12 + 0.36 * t)
            zs = cz + 0.06 * np.sin(np.pi * np.clip(t * 1.05, 0, 1)) - 0.045 * t
            ys = hd.front_y(xs, zs) - 0.012
            centre = np.stack([xs, ys, zs], axis=1)
            thick = 0.1 * (1 - 0.6 * t) * _smoothstep(-0.05, 0.12, t) * _smoothstep(1.02, 0.8, t)
            thick = np.maximum(thick, 0.006)
            nrm = hd.normal_at(centre)
            upv = np.array([0, 0, 1], np.float32) - nrm * nrm[:, 2:3]
            upv /= np.linalg.norm(upv, axis=1, keepdims=True)
            ca, sa = np.cos(a)[None, :, None], np.sin(a)[None, :, None]
            ring = ca * upv[:, None, :] * (thick[:, None, None] / 2) + sa * nrm[:, None, :] * 0.03
            pts = (centre[:, None, :] + ring).reshape(-1, 3) - np.array(node.getPos(), np.float32)
            normals = (ca * upv[:, None, :] + sa * nrm[:, None, :]).reshape(-1, 3)
            part = MeshPart(node, "browshape", n * k, _grid_tris(n, k))
            part.write(pts.astype(np.float32), normals.astype(np.float32))
            part.np.setShaderInput("shade", HAIR)
            part.np.setTwoSided(True)
            self.brows.append((node, part.np, cz))

    HAIR_SHAPES = {   # front hairline, back hairline (radians from the crown), blend angles, size
        "short": (0.84, 2.0, 30, 150, 1.06), "buzz": (0.92, 1.95, 30, 150, 1.014),
        "long": (0.84, 2.75, 48, 82, 1.06), "volume": (1.0, 2.1, 30, 150, 1.24)}

    def _hair_scale(self):
        """How far the hair sticks out from the head (hats and headphones sit outside it)."""
        style = self._opt("hair")
        return 1.0 if style == "bald" else self.HAIR_SHAPES[style][4] + (0.08 if style == "volume" else 0.05)

    def _build_hair(self, head_np):
        style = self._opt("hair")
        self.hair_np = None
        if style == "bald":
            return
        front, back, a0, a1, base_scale = self.HAIR_SHAPES[style]
        # Under a hat only the hair below the hat's rim is drawn.
        start = {"none": 0.0, "beanie": 1.18, "cap": 1.12, "top hat": 0.85}[self._opt("hat")]
        rows, cols = 44, 110
        s = np.linspace(0, 1, rows)[:, None]
        ph = np.linspace(0, 2 * math.pi, cols, endpoint=False)[None, :]
        alpha = np.degrees(np.arccos(np.clip(-np.sin(ph), -1, 1)))     # angle from the face direction
        limit = front + (back - front) * _smoothstep(a0, a1, alpha)
        th = start * np.minimum(limit, 1.0) + s * (limit - start * np.minimum(limit, 1.0))
        p = self.head.surface(th, ph * np.ones_like(s))
        scale = base_scale + np.zeros_like(th)
        if style == "short":
            scale += 0.07 * _smoothstep(1.3, 0.0, th) + 0.012 * np.sin(13 * ph) * _smoothstep(0.2, 0.9, th)
        elif style == "long":
            scale += 0.16 * _smoothstep(1.5, 2.7, th) + 0.01 * np.sin(17 * ph)
            p[..., 2] -= 0.7 * _smoothstep(2.1, 2.75, th)
        elif style == "volume":
            curls = np.sin(15 * ph) * np.sin(19 * th) + 0.6 * np.sin(27 * ph + 2.0) * np.sin(31 * th + 1.0)
            scale += 0.04 * curls + 0.08 * _smoothstep(1.4, 0.0, th)
            if start == 0:                     # a hat flattens the top of the hair
                p[..., 2] += 0.12
        p = (p * scale[..., None]).reshape(-1, 3).astype(np.float32)
        n = _grid_normals(p, rows, cols, np.array([0, 0, -0.2], np.float32))
        shade = 0.9 + 0.1 * np.sin(ph * 41 + 3 * np.sin(ph * 5)) * np.ones_like(s)   # strand variation
        colors = np.ones((len(p), 4), np.float32)
        colors[:, :3] = shade.reshape(-1, 1)
        part = MeshPart(head_np, "hair", len(p), _grid_tris(rows, cols))
        part.write(p, n, colors)
        part.np.setTwoSided(True)
        part.np.setShaderInput("shade", HAIR)
        self.hair_np = part.np

    # ----------------------------------------------------------- accessories
    def _build_accessories(self, head_np):
        self.facial_hair_nodes = []
        builders = (("facial_hair", self._build_facial_hair), ("glasses", self._build_glasses),
                    ("hat", self._build_hat), ("headphones", self._build_headphones))
        for key, build in builders:
            choice = self._opt(key)
            if choice != "none":
                build(head_np, choice)

    def _build_facial_hair(self, head_np, kind):
        hd = self.head
        if kind in ("stubble", "beard"):
            rows, cols = 72, 160
            th = np.linspace(1.45, math.pi * 0.985, rows)[:, None] * np.ones((1, cols))
            ph = np.linspace(-math.pi / 2 - 1.95, -math.pi / 2 + 1.95, cols)[None, :] * np.ones((rows, 1))
            p = hd.surface(th, ph)
            z = p[..., 2]
            ang = np.abs(ph + math.pi / 2)                    # radians away from the face's centre line
            top = (NOSE_Z - 0.1) + (0.02 - (NOSE_Z - 0.1)) * _smoothstep(0.85, 1.45, ang)   # sideburns
            inside = (z < top) & (ang < 1.85)
            if kind == "beard":
                p *= (1.015 + 0.06 * _smoothstep(-0.5, -1.0, z / hd.height))[..., None]
                mouth = (p[..., 0] / 0.31) ** 2 + ((z - (MOUTH_Z - 0.03)) / 0.17) ** 2 < 1
                keep = (inside & ~mouth).reshape(-1)
                tris = [t for t in _strip_tris(rows, cols) if keep[list(t)].all()]
                pts = p.reshape(-1, 3).astype(np.float32)
                part = MeshPart(head_np, "beard", len(pts), tris)
                bumps = 0.92 + 0.08 * np.sin(ph * 60) * np.sin(th * 45)
                col = np.ones((len(pts), 4), np.float32)
                col[:, :3] = bumps.reshape(-1, 1)
                part.write(pts, hd.normal_at(pts), col)
                part.np.setShaderInput("shade", HAIR)
                self.facial_hair_nodes.append(part.np)
            else:
                p *= 1.006
                fade = _smoothstep(top, top - 0.1, z) * _smoothstep(1.85, 1.6, ang)
                speckle = 0.75 + 0.25 * np.sin(ph * 97) * np.sin(th * 83)
                pts = p.reshape(-1, 3).astype(np.float32)
                col = np.zeros((len(pts), 4), np.float32)
                col[:, :3] = 0.7
                col[:, 3] = (0.42 * fade * speckle).reshape(-1)
                part = MeshPart(head_np, "stubble", len(pts), _strip_tris(rows, cols))
                part.write(pts, hd.normal_at(pts), col)
                part.np.setShaderInput("shade", HAIR)
                self._soft_blend(part.np)
                self.facial_hair_nodes.append(part.np)
        if kind in ("mustache", "beard"):
            t = np.linspace(-1, 1, 28, dtype=np.float32)
            x = t * 0.26
            z = MOUTH_Z + 0.085 - 0.05 * t ** 4
            y = hd.front_y(x, z) - 0.04
            radius = 0.03 * (1 - 0.6 * np.abs(t) ** 1.5) + 0.006
            node = make_tube(head_np, "mustache", np.stack([x, y, z], axis=1), radius,
                             up=(0, 1, 0), shade=HAIR, squash=1.5)
            self.facial_hair_nodes.append(node)

    def _build_glasses(self, head_np, kind):
        hd = self.head
        frame_rgb = {"round": (0.42, 0.24, 0.14), "square": (0.07, 0.07, 0.08),
                     "sunglasses": (0.05, 0.05, 0.06)}[kind]
        lens_rgba = (0.05, 0.06, 0.09, 0.88) if kind == "sunglasses" else (0.85, 0.93, 1.0, 0.13)
        rx, rz, power, thick = {"round": (0.2, 0.2, 2, 0.022), "square": (0.235, 0.18, 4, 0.03),
                                "sunglasses": (0.25, 0.2, 4, 0.032)}[kind]
        a = np.linspace(0, 2 * math.pi, 56, endpoint=False, dtype=np.float32)
        ex = rx * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** (2 / power)
        ez = rz * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** (2 / power)
        node = head_np.attachNewNode("glasses")
        lens_y, inner, outer = [], [], []
        for (socket, _), side in zip(self.eyes, (-1, 1)):
            sx, sy, sz = socket.getPos()
            cy = sy - EYE_R * 1.25 - 0.06
            cz = sz + 0.01
            rim = np.stack([sx + ex, np.full_like(ex, cy), cz + ez], axis=1)
            tube = make_tube(node, "rim", rim, thick, up=(0, 1, 0), closed=True)
            tube.setColorScale(*frame_rgb, 1)
            lens = make_disc(node, "lens", rim, (sx, cy + 0.005, cz), (0, -1, 0), rgba=lens_rgba,
                             shade=(0.9, 90.0, 0.0, 0.3))
            self._soft_blend(lens)
            lens_y.append(cy)
            inner.append((sx - side * rx, cy, cz + 0.03))
            outer.append((sx + side * rx, cy, cz + 0.03))
        # Bridge over the nose, and arms back to the ears.
        bridge_y = min(min(lens_y), float(hd.front_y(0, NOSE_Z + 0.13)) - 0.03)
        t = np.linspace(0, 1, 16, dtype=np.float32)
        bridge = np.stack([inner[0][0] + (inner[1][0] - inner[0][0]) * t, np.full_like(t, bridge_y),
                           inner[0][2] + 0.03 + 0.04 * np.sin(np.pi * t)], axis=1)
        make_tube(node, "bridge", bridge, thick * 0.8, up=(0, 1, 0)).setColorScale(*frame_rgb, 1)
        for (ox, oy, oz), side in zip(outer, (-1, 1)):
            ear = (side * (float(hd.width_at(-0.05)) + 0.02), 0.12, oz - 0.06)
            path = np.array([(ox, oy, oz), *[(ox + (ear[0] - ox) * u, oy + (ear[1] - oy) * u,
                                               oz + (ear[2] - oz) * u) for u in np.linspace(0.1, 1, 14)]])
            path[1:] = hd.push_out(path[1:], 1.04)
            make_tube(node, "arm", path, thick * 0.7, up=(0, 0, 1)).setColorScale(*frame_rgb, 1)

    def _build_hat(self, head_np, kind):
        hd = self.head
        hs = self._hair_scale() + 0.02
        node = head_np.attachNewNode("hat")
        rows, cols = 30, 96
        ph = np.linspace(0, 2 * math.pi, cols, endpoint=False)[None, :] * np.ones((rows, 1))
        parts = []

        def dome(theta_max, scale, ribs=0.0, lift=0.0):
            th = np.linspace(0, theta_max, rows)[:, None] * np.ones((1, cols))
            p = hd.surface(th, ph) * (scale + ribs * np.sin(36 * ph))[..., None]
            p[..., 2] += lift
            p = p.reshape(-1, 3).astype(np.float32)
            part = MeshPart(node, "dome", len(p), _grid_tris(rows, cols))
            part.write(p, _grid_normals(p, rows, cols, np.zeros(3, np.float32)))
            part.np.setTwoSided(True)
            part.np.setShaderInput("shade", FABRIC)
            return part.np

        if kind == "beanie":
            parts.append(dome(1.12, hs + 0.01, ribs=0.008, lift=0.06))
            th = np.linspace(0.95, 1.3, 8)[:, None] * np.ones((1, cols))
            p = (hd.surface(th, ph[:8]) * (hs + 0.06)).reshape(-1, 3).astype(np.float32)
            cuff = MeshPart(node, "cuff", len(p), _grid_tris(8, cols))
            cuff.write(p, _grid_normals(p, 8, cols, np.zeros(3, np.float32)))
            cuff.np.setShaderInput("shade", FABRIC)
            cuff.np.setTwoSided(True)
            cuff.np.setColorScale(0.85, 0.85, 0.85, 1)
            parts.append(cuff.np)
            parts.append(make_ellipsoid(node, "pompom", (0.17, 0.17, 0.15), (0, 0, hd.height * hs + 0.2),
                                        shade=FABRIC))
        elif kind == "cap":
            parts.append(dome(1.22, hs + 0.01))
            # Curved brim at the front.
            br, bc = 10, 40
            phi = np.linspace(-math.pi / 2 - 1.15, -math.pi / 2 + 1.15, bc)[None, :]
            reach = (np.linspace(0, 1, br)[:, None]) * 0.62 * np.cos((phi + math.pi / 2) / 1.15 * math.pi / 2) ** 0.7
            base = hd.surface(np.full_like(phi, 1.22), phi) * (hs + 0.01)
            droop = 0.3 * reach + 0.12 * reach * np.abs(np.sin(phi + math.pi / 2)) / 0.91  # curved bill
            p = base + np.stack([np.cos(phi) * reach, np.sin(phi) * reach, -droop], axis=-1)
            p[..., 0] *= 1 + 0.1 * reach                       # brim curves round the sides
            parts.append(make_tube(node, "brim-edge", p[-1], 0.022, up=(0, 0, 1), shade=FABRIC))
            p = p.reshape(-1, 3).astype(np.float32)
            brim = MeshPart(node, "brim", len(p), _strip_tris(br, bc))
            brim.write(p, np.tile(np.array([0, -0.2, 1], np.float32) / np.linalg.norm([0, -0.2, 1]), (len(p), 1)))
            brim.np.setTwoSided(True)
            brim.np.setShaderInput("shade", FABRIC)
            parts.append(brim.np)
            parts.append(make_ellipsoid(node, "button", (0.06, 0.06, 0.035), (0, 0, hd.height * (hs + 0.01)),
                                        shade=FABRIC))
        else:  # top hat
            radius = hd.width * hs * 0.8
            z0, height = hd.height * hs * 0.58, 1.05
            a = np.linspace(0, 2 * math.pi, 64, endpoint=False, dtype=np.float32)
            body = np.stack([np.zeros(12), np.zeros(12), np.linspace(z0, z0 + height, 12)], axis=1)
            parts.append(make_tube(node, "crown", body, np.linspace(radius, radius * 1.06, 12),
                                   up=(1, 0, 0), k=64, shade=FABRIC))
            top = np.stack([radius * 1.06 * np.cos(a), radius * 1.06 * np.sin(a), np.full_like(a, z0 + height)], 1)
            parts.append(make_disc(node, "top", top, (0, 0, z0 + height), (0, 0, 1), shade=FABRIC))
            band = make_tube(node, "band", body[:3] * [1, 1, 1] + [0, 0, 0.02], radius * 1.02,
                             up=(1, 0, 0), k=64, shade=GLOSSY)
            band.setColorScale(0.12, 0.12, 0.14, 1)
            br, bc = 6, 64
            rr = np.linspace(radius * 0.98, radius * 1.55, br)[:, None]
            curl = 0.12 * ((rr - radius) / (radius * 0.55)) ** 2 * np.cos(a)[None, :] ** 2
            p = np.stack([rr * np.cos(a)[None, :], rr * np.sin(a)[None, :], z0 + curl], axis=-1)
            p = p.reshape(-1, 3).astype(np.float32)
            brim = MeshPart(node, "brim", len(p), _grid_tris(br, bc))
            brim.write(p, np.tile(np.array([0, 0, 1], np.float32), (len(p), 1)))
            brim.np.setTwoSided(True)
            brim.np.setShaderInput("shade", FABRIC)
            parts.append(brim.np)
            node.setR(-7)
        colour = self._colour("hat")
        for part in parts:
            part.setColorScale(*(colour * np.array(part.getColorScale())[:3]), 1)

    def _build_headphones(self, head_np, colour_name):
        hd = self.head
        colour = np.array(ACCESSORY_COLOURS[colour_name], np.float32) / 255.0
        hs = self._hair_scale()
        cup_z = -0.08
        cup_x = float(hd.width_at(cup_z / hd.height)) * max(hs, 1.0) + 0.1
        node = head_np.attachNewNode("headphones")
        for side in (-1, 1):
            cup = make_ellipsoid(node, "cup", (0.12, 0.27, 0.32), (side * cup_x, 0.04, cup_z), shade=GLOSSY)
            cup.setColorScale(*colour, 1)
            pad = make_ellipsoid(node, "pad", (0.07, 0.24, 0.29), (side * (cup_x - 0.09), 0.04, cup_z), shade=FABRIC)
            pad.setColorScale(0.12, 0.12, 0.13, 1)
        top = hd.height * hs + (0.16 if self._opt("hair") == "volume" else 0.06)
        if self._opt("hat") != "none":
            top += 0.12
        t = np.linspace(0, math.pi, 40, dtype=np.float32)
        zc = cup_z + 0.25
        band = np.stack([cup_x * np.cos(t), np.full_like(t, 0.04), zc + (top - zc) * np.sin(t)], axis=1)
        make_tube(node, "band", band, 0.035, up=(0, 1, 0), shade=GLOSSY, squash=2.2).setColorScale(*colour, 1)

    MOUTH_COLS = 27
    MOUTH_PARTS =(("inside", 5, 0.010), ("tongue", 2, 0.014), ("teeth", 2, 0.017),
                   ("upper", 3, 0.026), ("lower", 3, 0.026))

    def _build_mouth(self, head_np):
        tris, start = [], 0
        for _, rows, _ in self.MOUTH_PARTS:
            tris += _strip_tris(rows, self.MOUTH_COLS, start)
            start += rows * self.MOUTH_COLS
        self.mouth = MeshPart(head_np, "mouth", start, tris)
        self.mouth.np.setTwoSided(True)
        self.mouth.np.setShaderInput("shade", LIPS)

    def _update_mouth(self, c):
        n = self.MOUTH_COLS
        t = np.linspace(-1, 1, n, dtype=np.float32)
        env = np.sqrt(np.clip(1 - t ** 2, 0, 1))
        right = t > 0                                     # the avatar's left side (+X)
        lift = np.where(right, c["smile_l"] - c["frown_l"], c["smile_r"] - c["frown_r"])
        hw = 0.25 * self.shape["mouth"] * (1 + 0.24 * c["smile"] + 0.25 * c["stretch"] - 0.38 * c["pucker"])
        gap = 0.3 * c["jaw"] + 0.05 * c["smile"] + 0.07 * c["funnel"]
        x = t * hw
        corner = 0.12 * lift * t ** 2 - 0.03 * c["sneer"] * env
        z_u = MOUTH_Z + 0.25 * gap * env + corner + 0.004 * env + 0.03 * c["sneer"] * env
        z_l = MOUTH_Z - 0.75 * gap * env + corner - 0.004 * env
        th_u = (0.04 + 0.02 * c["pucker"]) * env ** 0.6
        th_l = (0.058 + 0.02 * c["pucker"]) * env ** 0.6
        teeth_h = np.minimum(0.05 * env, z_u - z_l)
        tongue_h = 0.35 * (z_u - z_l)

        skin = self._colour("skin")
        lip = np.clip(skin * 0.8 + np.array([0.13, 0.02, 0.04]), 0, 1)
        colors = {"inside": (0.22, 0.06, 0.08), "tongue": (0.85, 0.42, 0.45),
                  "teeth": (0.98, 0.97, 0.94), "upper": lip * 0.95, "lower": lip * 1.05}
        bands = {
            "inside": [z_u + (z_l - z_u) * f for f in np.linspace(0, 1, 5)],
            "tongue": [z_l, z_l + tongue_h],
            "teeth": [z_u, z_u - teeth_h],
            "upper": [z_u, z_u + 0.55 * th_u, z_u + th_u],
            "lower": [z_l, z_l - 0.55 * th_l, z_l - th_l],
        }
        pos, col = [], []
        for name, rows, offset in self.MOUTH_PARTS:
            is_lip = name in ("upper", "lower")
            for k, z in enumerate(bands[name]):
                bulge = 0.024 * env if (is_lip and k == 1) else 0.0
                pout = 0.045 * c["pucker"] * env if is_lip else 0.0
                y = self.head.front_y(x, z) - offset - bulge - pout
                pos.append(np.stack([x, y, z], axis=1))
                col.append(np.tile([*np.clip(colors[name], 0, 1), 1.0], (n, 1)))
        pos = np.concatenate(pos).astype(np.float32)
        self.mouth.write(pos, self.head.normal_at(pos), np.concatenate(col).astype(np.float32))

    # ------------------------------------------------------ options & colours
    def _opt(self, key):
        """The menu choice for `key`, or what was detected when it is on auto."""
        if key in self.custom:
            return self.custom[key]
        if key == "hair":
            return self.style
        return self.auto_acc.get(key, "none")

    def _colour(self, key):
        """Display colour (RGB 0-1) for skin / hair / eyes / hat, preset or sampled."""
        choice = self.custom.get({"skin": "skin", "hair": "hair_colour", "eyes": "eyes",
                                  "hat": "hat_colour"}[key])
        presets = {"skin": SKIN_TONES, "hair": HAIR_COLOURS, "eyes": EYE_COLOURS, "hat": ACCESSORY_COLOURS}[key]
        if choice:
            return np.array(presets[choice], np.float32) / 255.0
        if key == "skin":
            return _brighten(self.skin, 0.68, 1.45) / 255.0
        if key == "hair":
            return _brighten(self.hair, 1.0, 1.25) / 255.0
        if key == "eyes":
            return np.clip(_brighten(self.eye, 0.85) / 255.0 * 1.15, 0, 1)
        detected = self.auto_acc.get("hat_colour")
        return (_brighten(detected, 0.9, 1.2) / 255.0 if detected is not None
                else np.array(ACCESSORY_COLOURS["navy"], np.float32) / 255.0)

    def _apply_colors(self):
        skin = tuple(map(float, self._colour("skin")))
        for node in self.skin_nodes:
            node.setColorScale(*skin, 1)
        hair = self._colour("hair")
        if self.hair_np is not None:
            self.hair_np.setColorScale(*hair, 1)
        for node in self.facial_hair_nodes:
            node.setColorScale(*(hair * 0.85), 1)
        brow = hair * 0.6 if self._opt("hair") not in ("bald", "buzz") else np.array(skin) * 0.3
        for _, part, _ in self.brows:
            part.setColorScale(*brow, 1)
        eye = self._colour("eyes")
        for socket, ball in self.eyes:
            ball.find("iris").setColorScale(*eye, 1)

    # ----------------------------------------------------------- appearance
    def _update_appearance(self, frame, lm):
        """Collect samples for about a second, then lock in this person's look."""
        if len(self._capture) >= CAPTURE_FRAMES:
            return
        sample = sample_appearance(frame, lm)
        if self.segmenter is not None and len(self._capture) % 6 == 0:
            found = self.segmenter.analyse(frame, lm)
            sample["style"] = found["style"]
            if found["hair"] is not None:
                sample["hair"] = found["hair"]
            sample["acc"] = found
        self._capture.append(sample)
        self._capture_bs.append(dict(self.tracker.blendshapes))
        n = len(self._capture)
        if n not in (5, CAPTURE_FRAMES):
            return
        med = lambda key: np.median([c[key] for c in self._capture], axis=0)
        self.skin, self.hair, self.eye = med("skin"), med("hair"), med("eye")
        votes = [c["style"] for c in self._capture if c["style"] is not None]
        if votes:
            self.style = max(set(votes), key=votes.count)
        found = [c["acc"] for c in self._capture if "acc" in c]
        for key in ("facial_hair", "glasses", "hat"):
            if found:
                vals = [f[key] for f in found]
                self.auto_acc[key] = max(set(vals), key=vals.count)
        hats = [f["hat_colour"] for f in found if f.get("hat_colour") is not None]
        self.auto_acc["hat_colour"] = np.median(hats, axis=0) if hats else None
        props = {k: float(np.median([c["props"][k] for c in self._capture])) for k in NORMS}
        self.shape = shape_from_props(props)
        names = self._capture_bs[0].keys()
        self._baseline = {k: float(np.percentile([b.get(k, 0) for b in self._capture_bs], 30)) for k in names}
        self._build()

    def _reset_person(self):
        """Forget the current person: re-detect their look and clear menu choices."""
        self._capture, self._capture_bs, self._baseline = [], [], None
        self.custom = {}
        self.auto_acc = {"facial_hair": "none", "glasses": "none", "hat": "none", "hat_colour": None}
        self._fit = None

    def handle_key(self, key: str):
        """c: show/hide the customise menu, h: next hairstyle, n: re-capture the person."""
        if key == "c":
            self.menu_visible = not self.menu_visible
        elif key == "h":
            self._step_option("hair", +1)
        elif key == "n":
            self._reset_person()

    # ------------------------------------------------------------ customise menu
    MENU_X, MENU_Y, MENU_W, ROW_H, SPLIT = 16, 44, 430, 34, 170

    def _step_option(self, key, direction):
        choices = next(c for k, _, c in MENU_ROWS if k == key)
        current = self.custom.get(key, choices[0])
        if current == "auto" or current not in choices:
            # Start from what is currently shown, so the first click moves away from it.
            shown = self._opt(key)
            current = shown if shown in choices else choices[0]
        new = choices[(choices.index(current) + direction) % len(choices)]
        if new == "auto":
            self.custom.pop(key, None)
        else:
            self.custom[key] = new
        self._build()

    def _value_text(self, key):
        if key not in self.custom:
            detected = {"hair": self.style, "facial_hair": self.auto_acc["facial_hair"],
                        "glasses": self.auto_acc["glasses"], "hat": self.auto_acc["hat"]}.get(key)
            if key == "headphones":
                return "none"
            return f"auto ({detected})" if detected else "auto"
        return self.custom[key]

    def draw_menu(self, img):
        """Draw the customise menu (or a hint) onto the displayed frame, in place."""
        x0, y0, w, rh = self.MENU_X, self.MENU_Y, self.MENU_W, self.ROW_H
        font = cv2.FONT_HERSHEY_SIMPLEX
        self._menu_rects = []
        if not self.menu_visible:
            for colour, thick in (((0, 0, 0), 4), ((255, 255, 255), 1)):
                cv2.putText(img, "c: customise avatar", (x0, y0 + 14), font, 0.55, colour, thick, cv2.LINE_AA)
            return
        rows = MENU_ROWS + [("reset", "Reset all to auto", None)]
        h = rh * (len(rows) + 1) + 8
        y1, x1 = min(y0 + h, img.shape[0]), min(x0 + w, img.shape[1])
        roi = img[y0:y1, x0:x1]
        roi[:] = (roi * 0.25 + np.array([40, 30, 25]) * 0.75).astype(np.uint8)
        cv2.putText(img, "Customise avatar   (click < >,  c: close)", (x0 + 12, y0 + 23), font, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
        colour_keys = {"hair_colour": "hair", "skin": "skin", "eyes": "eyes", "hat_colour": "hat"}
        for i, (key, label, choices) in enumerate(rows):
            top = y0 + rh * (i + 1)
            mid_y = top + rh // 2 + 5
            if key == "reset":
                cv2.rectangle(img, (x0 + 110, top + 4), (x0 + w - 110, top + rh - 4), (90, 90, 200), -1)
                cv2.putText(img, label, (x0 + 140, mid_y), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                self._menu_rects.append((key, (x0 + 110, top, x0 + w - 110, top + rh), None))
                continue
            cv2.putText(img, label, (x0 + 12, mid_y), font, 0.5, (210, 210, 210), 1, cv2.LINE_AA)
            vx0, vx1 = x0 + self.SPLIT, x0 + w - 10
            cv2.rectangle(img, (vx0, top + 4), (vx1, top + rh - 4), (70, 60, 55), -1)
            cv2.putText(img, "<", (vx0 + 8, mid_y), font, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(img, ">", (vx1 - 20, mid_y), font, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            text = self._value_text(key)
            tx = vx0 + 32
            if key in colour_keys:
                rgb = self._colour(colour_keys[key])
                cv2.rectangle(img, (tx, top + 10), (tx + 14, top + rh - 10),
                              tuple(int(v) for v in (rgb[::-1] * 255)), -1)
                tx += 22
            elif key == "headphones" and key in self.custom:
                rgb = np.array(ACCESSORY_COLOURS[self.custom[key]]) / 255.0
                cv2.rectangle(img, (tx, top + 10), (tx + 14, top + rh - 10),
                              tuple(int(v) for v in (rgb[::-1] * 255)), -1)
                tx += 22
            cv2.putText(img, text, (tx, mid_y), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            self._menu_rects.append((key, (vx0, top, vx1, top + rh), (vx0 + vx1) // 2))

    def on_mouse(self, event, x, y, flags=None, param=None):
        """OpenCV mouse callback: clicks on the menu's < > change an option."""
        if event != cv2.EVENT_LBUTTONDOWN or not self.menu_visible:
            return
        for key, (rx0, ry0, rx1, ry1), mid in self._menu_rects:
            if rx0 <= x <= rx1 and ry0 <= y <= ry1:
                if key == "reset":
                    self.custom = {}
                    self._build()
                else:
                    self._step_option(key, -1 if x < mid else +1)
                return

    # ------------------------------------------------------------ animation
    def _controls(self, bs):
        """MediaPipe blendshapes -> avatar controls, relative to the person's neutral face."""
        base = self._baseline or {}

        def v(name, gain=1.0):
            raw, b = bs.get(name, 0.0), min(base.get(name, 0.0), 0.7)
            return float(np.clip((raw - b) / (1 - b) * gain, 0, 1))

        c = {
            "blink_l": float(_smoothstep(0.12, 0.55, v("eyeBlinkLeft"))),
            "blink_r": float(_smoothstep(0.12, 0.55, v("eyeBlinkRight"))),
            "squint": max(v("eyeSquintLeft", 1.5), v("eyeSquintRight", 1.5)),
            "wide": max(v("eyeWideLeft", 2.5), v("eyeWideRight", 2.5)),
            "jaw": v("jawOpen", 1.8),
            "smile_l": v("mouthSmileLeft", 1.5), "smile_r": v("mouthSmileRight", 1.5),
            "frown_l": v("mouthFrownLeft", 2.5), "frown_r": v("mouthFrownRight", 2.5),
            "stretch": max(v("mouthStretchLeft", 2), v("mouthStretchRight", 2)),
            "pucker": v("mouthPucker", 1.3), "funnel": v("mouthFunnel", 1.5),
            "sneer": max(v("noseSneerLeft", 2), v("noseSneerRight", 2)),
            "brow_inner": v("browInnerUp", 1.6),
            "brow_outer": max(v("browOuterUpLeft", 1.8), v("browOuterUpRight", 1.8)),
            "brow_down_l": v("browDownLeft", 2.0), "brow_down_r": v("browDownRight", 2.0),
            "look_x": (bs.get("eyeLookOutLeft", 0) - bs.get("eyeLookInLeft", 0)
                       + bs.get("eyeLookInRight", 0) - bs.get("eyeLookOutRight", 0)) / 2,
            "look_y": (bs.get("eyeLookUpLeft", 0) + bs.get("eyeLookUpRight", 0)
                       - bs.get("eyeLookDownLeft", 0) - bs.get("eyeLookDownRight", 0)) / 2,
        }
        if self._confidence > 0.4:                 # a confident CNN nudges the expression
            for key, amount in LABEL_BOOST.get(self._label, {}).items():
                w = amount * min(1.0, self._confidence)
                pairs = {"smile": ("smile_l", "smile_r"), "frown": ("frown_l", "frown_r"),
                         "brow_down": ("brow_down_l", "brow_down_r")}.get(key, (key,))
                for k in pairs:
                    c[k] += w
        for k in c:
            if not k.startswith("look"):
                c[k] = float(np.clip(c[k], 0, 1))
        c["smile"] = (c["smile_l"] + c["smile_r"]) / 2
        return c

    def _animate(self, bs, pose):
        c = self._controls(bs)
        for side, upper, lower, glints in zip(("r", "l"), self.upper_lids, self.lower_lids, self.glints):
            blink = c["blink_" + side]
            upper.setP(-33 - 22 * c["wide"] + 124 * blink + 8 * c["squint"])
            lower.setP(52 - 16 * c["squint"] - 14 * c["smile"] - 18 * blink)
            glints.show() if blink < 0.45 else glints.hide()
        for socket, ball in self.eyes:
            ball.setHpr(26 * c["look_x"], -20 * c["look_y"], 0)
        for (node, _, cz), side in zip(self.brows, ("r", "l")):
            sgn = -1 if side == "r" else 1
            down = c["brow_down_" + side]
            node.setZ(cz + 0.075 * c["brow_inner"] + 0.06 * c["brow_outer"] - 0.06 * down)
            node.setR(sgn * (-14 * c["brow_inner"] + 8 * c["brow_outer"] + 16 * down))
        for b in self.blush:
            b.setColor(0.98, 0.45, 0.5, 0.12 + 0.3 * c["smile"] + (0.15 if self._label == "angry" else 0))
        self._update_mouth(c)

        if pose is not None:
            u, _, vt = np.linalg.svd(pose[:3, :3])
            m = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], np.float32)   # camera -> Panda3D axes
            target = m @ (u @ vt) @ m.T
            self._rot = self._rot + 0.6 * (target - self._rot)
            u, _, vt = np.linalg.svd(self._rot)
            from panda3d.core import LMatrix4f
            rt = (u @ vt).T
            self.head_root.setMat(LMatrix4f(rt[0, 0], rt[0, 1], rt[0, 2], 0,
                                            rt[1, 0], rt[1, 1], rt[1, 2], 0,
                                            rt[2, 0], rt[2, 1], rt[2, 2], 0,
                                            0, 0, NECK_PIVOT, 1))

    # ------------------------------------------------------------- overlay
    def _project(self, points):
        """Pixel positions in the offscreen render of points given in head coordinates."""
        from panda3d.core import Point2, Point3
        out = []
        for p in points:
            cam_pt = self.base.cam.getRelativePoint(self.head_np, Point3(*map(float, p)))
            p2 = Point2()
            self.base.camLens.project(cam_pt, p2)
            out.append(((p2.x + 1) / 2 * RENDER_SIZE, (1 - p2.y) / 2 * RENDER_SIZE))
        return np.array(out, np.float32)

    def _render_rgba(self):
        self.base.graphicsEngine.renderFrame()
        data = self.frame_tex.getRamImageAs("BGRA")
        img = np.frombuffer(bytes(data), np.uint8).reshape(self.frame_tex.getYSize(),
                                                            self.frame_tex.getXSize(), 4)
        return img[::-1]                               # Panda3D stores the bottom row first

    def overlay(self, frame_bgr: np.ndarray, label: str = "neutral", confidence: float = 0.0) -> np.ndarray:
        """Return a copy of the frame with the cartoon head drawn over the face."""
        self._label, self._confidence = label, confidence
        det = self.tracker.detect(frame_bgr)
        if det is None:
            self._missing += 1
            if self._missing > PERSON_GONE_FRAMES:   # the next face is a new person
                self._reset_person()
            return frame_bgr
        if self._missing > PERSON_GONE_FRAMES:
            self._reset_person()
        self._missing = 0
        lm, pose = det
        self._update_appearance(frame_bgr, lm)
        for k, val in self.tracker.blendshapes.items():
            self._bs[k] = self._bs.get(k, val) + 0.65 * (val - self._bs.get(k, val))
        self._animate(self._bs, pose)
        rgba = self._render_rgba()

        # Fit the render's eyes, nose and mouth onto the face's.
        h, w = frame_bgr.shape[:2]
        hd = self.head
        anchors = [(s.getX(), s.getY() - EYE_R, s.getZ()) for s, _ in self.eyes]
        anchors += [(0, float(hd.front_y(0, NOSE_Z)) - 0.06, NOSE_Z), (0, float(hd.front_y(0, MOUTH_Z)), MOUTH_Z)]
        src = self._project(anchors)
        px = lm[:, :2] * np.array([w, h], np.float32)
        dst = np.array([px[468], px[473], px[1], (px[13] + px[14]) / 2], np.float32)
        fit = _similarity(src, dst)
        centre = dst.mean(axis=0)
        fit[:, :2] *= OVERLAY_SCALE
        fit[:, 2] = centre + OVERLAY_SCALE * (fit[:, 2] - centre)
        self._fit = fit if self._fit is None else self._fit + 0.6 * (fit - self._fit)
        out = self._composite(frame_bgr, rgba, self._fit)
        if self.capturing:
            top = dst[:, 1].min() - 0.9 * np.linalg.norm(dst[0] - dst[1]) * 2.2
            text = "Capturing your look - hold still..."
            org = (int(dst[:, 0].mean() - 9 * len(text)), int(max(30, top)))
            cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        return out

    @staticmethod
    def _composite(frame, rgba, fit):
        scale = float(np.sqrt(abs(np.linalg.det(fit[:, :2]))))
        if scale < 1:                                  # shrink first for clean, anti-aliased edges
            rgba = cv2.resize(rgba, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            fit = fit.copy()
            fit[:, :2] /= scale
        h, w = frame.shape[:2]
        rh, rw = rgba.shape[:2]
        corners = np.array([[0, 0, 1], [rw, 0, 1], [0, rh, 1], [rw, rh, 1]], np.float32) @ fit.T
        x1, y1 = np.floor(corners.min(axis=0)).astype(int)
        x2, y2 = np.ceil(corners.max(axis=0)).astype(int)
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
        if x2 <= x1 or y2 <= y1:
            return frame
        shifted = fit.copy()
        shifted[:, 2] -= (x1, y1)
        warped = cv2.warpAffine(rgba, shifted, (x2 - x1, y2 - y1), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        out = frame.copy()
        roi = out[y1:y2, x1:x2]
        inv_alpha = cv2.cvtColor(255 - warped[:, :, 3], cv2.COLOR_GRAY2BGR)
        # The render is effectively premultiplied (transparent pixels are black).
        out[y1:y2, x1:x2] = cv2.add(cv2.multiply(roi, inv_alpha, scale=1 / 255), warped[:, :, :3])
        return out

    @property
    def capturing(self) -> bool:
        return len(self._capture) < CAPTURE_FRAMES

    def destroy(self):
        self.tracker.close()
        if self.segmenter is not None:
            self.segmenter.close()
        self.base.destroy()
