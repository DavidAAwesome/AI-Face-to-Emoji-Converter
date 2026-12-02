"""Panda3D desktop renderer for a procedural, stylized 3D head.

It reads the JSON created by avatar_generator.py. There is no GLB asset
requirement, but this is an illustrative 3D character, not a realistic scan.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
from pathlib import Path

from direct.showbase.ShowBase import ShowBase
from panda3d.core import (AmbientLight, DirectionalLight, Geom, GeomNode,
    GeomTriangles, GeomVertexData, GeomVertexFormat, GeomVertexWriter,
    LineSegs, NodePath, Vec4, WindowProperties, Texture, TransparencyAttrib, Point2, Point3)


def _rgba(rgb, alpha=1):
    return Vec4(*(max(0, min(255, float(c))) / 255 for c in rgb), alpha)


def _sphere(parent, name, scale, pos, color, lat_steps=22, lon_steps=32,
            theta_max=math.pi):
    """Generate actual 3D triangle geometry, including optional upper cap."""
    data = GeomVertexData(name, GeomVertexFormat.getV3n3(), Geom.UHStatic)
    vertex = GeomVertexWriter(data, 'vertex')
    normal = GeomVertexWriter(data, 'normal')
    sx, sy, sz = scale
    for j in range(lat_steps + 1):
        theta = theta_max * j / lat_steps
        for i in range(lon_steps + 1):
            phi = 2 * math.pi * i / lon_steps
            u, v, z = math.sin(theta)*math.cos(phi), math.sin(theta)*math.sin(phi), math.cos(theta)
            vertex.addData3(u*sx, v*sy, z*sz)
            n_x, n_y, n_z = u / sx, v / sy, z / sz
            norm = math.sqrt(n_x*n_x + n_y*n_y + n_z*n_z)
            normal.addData3(n_x/norm, n_y/norm, n_z/norm)
    tris = GeomTriangles(Geom.UHStatic)
    for j in range(lat_steps):
        for i in range(lon_steps):
            a = j * (lon_steps + 1) + i
            b = a + lon_steps + 1
            # Winding outwards for standard spherical coordinates.
            tris.addVertices(a, b, a+1)
            tris.addVertices(a+1, b, b+1)
    geom = Geom(data)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    np = parent.attachNewNode(node)
    np.setPos(*pos)
    np.setColor(_rgba(color))
    np.setTwoSided(True)
    return np


def _curve(parent, name, points, color, thickness=5):
    lines = LineSegs(name)
    lines.setThickness(thickness)
    lines.setColor(_rgba(color))
    for idx, p in enumerate(points):
        if idx == 0:
            lines.moveTo(*p)
        else:
            lines.drawTo(*p)
    return parent.attachNewNode(lines.create())


def _shade(rgb, factor):
    return [max(0, min(255, int(c * factor))) for c in rgb]


def _tube(parent, name, points, radius, color, sides=9):
    """Small smooth tapered-looking strand assembled from overlapping ellipsoids."""
    holder = parent.attachNewNode(name)
    for a, b in zip(points[:-1], points[1:]):
        p = np.array(a, dtype=float)
        q = np.array(b, dtype=float)
        delta = q - p
        length = float(np.linalg.norm(delta))
        if length < 1.e-5:
            continue
        # Panda3D ellipsoid long axis is Z; orient it between successive points.
        node = _sphere(holder, name + "_segment", (radius, radius, length * 0.57 + radius), tuple((p+q)/2), color,
                       lat_steps=10, lon_steps=max(12, sides))
        from panda3d.core import Vec3
        node.lookAt(Vec3(*q))
        # lookAt rotates the local Y direction, so position along the axis is sufficient
        # for subtle raised lines even if orientation differs slightly.
    return holder


def _head_mesh(parent, w, h, skin):
    """Organic 3D head mesh with forehead, cheek, jaw and chin transitions."""
    rings, columns = 45, 72
    data = GeomVertexData("face_surface", GeomVertexFormat.getV3n3(), Geom.UHStatic)
    vertex = GeomVertexWriter(data, "vertex")
    normal = GeomVertexWriter(data, "normal")
    for j in range(rings + 1):
        theta = math.pi * j / rings
        z_norm = math.cos(theta)
        # Wider temples and cheeks; narrower jaw and subtly tapered chin.
        width_shape = (1.0 + 0.035*math.exp(-((z_norm-0.35)/0.22)**2)
                       + 0.10*math.exp(-((z_norm+0.18)/0.27)**2)
                       - 0.22*math.exp(-((z_norm+0.71)/0.22)**2))
        for i in range(columns + 1):
            phi = 2*math.pi*i/columns
            cx, cy = math.cos(phi), math.sin(phi)
            x = w * math.sin(theta) * cx * width_shape
            y = .69 * math.sin(theta) * cy
            z = 1.29 * h * z_norm
            # Very subtle contour across lower front of face (negative y = forward).
            if cy < 0 and -0.4 < z_norm < 0.3:
                y -= .025 * math.exp(-((abs(cx)-.50)/.24)**2) * math.exp(-((z_norm+.1)/.3)**2)
            vertex.addData3(float(x), float(y), float(z))
            # Approximate normals are smoother than flat face normals.
            nx, ny, nz = cx / w, cy / .69, z_norm / (1.29*h)
            mag = math.sqrt(nx*nx + ny*ny + nz*nz)
            normal.addData3(nx/mag, ny/mag, nz/mag)
    tris = GeomTriangles(Geom.UHStatic)
    for j in range(rings):
        for i in range(columns):
            a = j*(columns+1)+i
            b = a+columns+1
            tris.addVertices(a, b, a+1)
            tris.addVertices(a+1, b, b+1)
    geom = Geom(data)
    geom.addPrimitive(tris)
    node = GeomNode("face_surface")
    node.addGeom(geom)
    out = parent.attachNewNode(node)
    out.setColor(_rgba(skin))
    out.setTwoSided(True)
    return out


def _load_plain_obj(parent, obj_path, color):
    """Load a vertex/triangle OBJ exported by the CPU FLAME reconstruction."""
    path = Path(obj_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"3D face OBJ not found: {path}")
    positions, triangles = [], []
    with path.open("r", encoding="utf-8", errors="replace") as source:
        for line in source:
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == "v" and len(parts) >= 4:
                positions.append([float(x) for x in parts[1:4]])
            elif parts[0] == "f" and len(parts) >= 4:
                inds = []
                for field in parts[1:]:
                    value = int(field.split("/")[0])
                    inds.append(value - 1 if value > 0 else len(positions) + value)
                for k in range(1, len(inds)-1):
                    triangles.append((inds[0], inds[k], inds[k+1]))
    if not positions or not triangles:
        raise ValueError(f"OBJ must contain vertices and triangle faces: {path}")
    pos = np.asarray(positions, dtype=np.float32)
    faces = np.asarray(triangles, dtype=np.int32)
    if faces.min() < 0 or faces.max() >= len(pos):
        raise ValueError(f"OBJ contains invalid face indices: {path}")
    # FLAME's coordinates: X right, Y up, Z toward the camera.
    # Panda3D: X right, Y away from the camera, Z up.
    converted = np.column_stack((pos[:, 0], -pos[:, 2], pos[:, 1]))
    center = (converted.min(axis=0) + converted.max(axis=0)) * 0.5
    converted -= center
    height = float(np.ptp(converted[:, 2]))
    if height < 1e-8:
        raise ValueError("OBJ has no usable vertical size")
    converted *= 2.5 / height
    # Compute smooth normals; two-sided rendering handles mesh winding.
    normals = np.zeros_like(converted)
    p0, p1, p2 = converted[faces[:, 0]], converted[faces[:, 1]], converted[faces[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    for index in range(3):
        np.add.at(normals, faces[:, index], fn)
    norm = np.linalg.norm(normals, axis=1)
    norm[norm < 1e-8] = 1
    normals /= norm[:, None]
    data = GeomVertexData("cpu_deca_face", GeomVertexFormat.getV3n3(), Geom.UHDynamic)
    data.setNumRows(len(converted))
    vw, nw = GeomVertexWriter(data, "vertex"), GeomVertexWriter(data, "normal")
    for xyz, n in zip(converted, normals):
        vw.addData3f(*map(float, xyz))
        nw.addData3f(*map(float, n))
    prim = GeomTriangles(Geom.UHStatic)
    for a, b, c in faces:
        prim.addVertices(int(a), int(b), int(c))
    prim.closePrimitive()
    geom = Geom(data)
    geom.addPrimitive(prim)
    node = GeomNode("cpu_deca_face")
    node.addGeom(geom)
    face_node = parent.attachNewNode(node)
    face_node.setTwoSided(True)
    face_node.setColor(_rgba(color))
    return face_node, data, converted, center, 2.5 / height


class AvatarViewer:
    """Panda3D viewer supporting the API used by demo.py and main.py.

    update_expression() changes facial controls; update() processes one
    application event-loop step. Call update() repeatedly from your loop.
    """

    def __init__(self, avatar_path: str | Path, offscreen=False, render_size=512):
        params = json.loads(Path(avatar_path).read_text(encoding="utf-8"))
        self.offscreen = bool(offscreen)
        self.base = ShowBase(windowType="offscreen" if self.offscreen else "onscreen")
        self.base.disableMouse()
        self.base.setBackgroundColor((1, 0, 1, 0) if self.offscreen else (0.13, 0.16, 0.23, 1))
        self.closed = False
        self.base.accept("escape", self.close)
        self.base.accept("window-event", self._window_event)
        self.base.win.setClearColor(Vec4(1, 0, 1, 0) if self.offscreen else Vec4(.13, .16, .23, 1))
        if not self.offscreen:
            props = WindowProperties()
            props.setTitle("Personalized 3D Emoji Avatar")
            props.setSize(800, 720)
            self.base.win.requestProperties(props)

        self.base.camera.setPos(0, -5.7 if self.offscreen else -7.2, 0.12)
        self.base.camera.lookAt(0, 0, 0)
        amb = AmbientLight("ambient")
        amb.setColor((.39, .40, .44, 1))
        self.base.render.setLight(self.base.render.attachNewNode(amb))
        sun = DirectionalLight("key")
        sun.setColor((.96, .90, .85, 1))
        light_np = self.base.render.attachNewNode(sun)
        light_np.setHpr(-25, -35, 0)
        self.base.render.setLight(light_np)
        fill = DirectionalLight("soft_fill")
        fill.setColor((.22, .27, .33, 1))
        fill_np = self.base.render.attachNewNode(fill)
        fill_np.setHpr(35, -15, 0)
        self.base.render.setLight(fill_np)

        self.root = self.base.render.attachNewNode('head')
        self.skin = params.get("skin_rgb", [196, 148, 118])
        self.hair = params.get("hair_rgb", [52, 37, 31])
        self.iris = params.get("eye_rgb", [58, 77, 92])
        self.face_width = max(.7, min(1.3, float(params.get("face_width", 1))))
        self.face_height = max(.8, min(1.2, float(params.get("face_height", 1))))
        self.eye_spacing = max(.7, min(1.4, float(params.get("eye_spacing", 1))))
        self.nose_size = max(.7, min(1.4, float(params.get("nose_size", 1))))
        self.mouth_width = max(.65, min(1.3, float(params.get("mouth_width", 1))))
        self.is_obj_face = bool(params.get("obj_mesh_file"))
        self.is_deca_face = bool(params.get("deca_mesh_obj") and params.get("deca_texture_png"))
        self.is_textured_face = bool(params.get("mesh_file") and params.get("texture_file"))
        self._face_mesh_data = None
        self._flame_landmarks = None
        self._jaw_delta = None
        self._procedural_rig = None
        self._flame_driver = None
        self._hair_nodes = []
        if self.is_obj_face:
            mesh_path = Path(params["obj_mesh_file"])
            if not mesh_path.is_absolute():
                mesh_path = Path(avatar_path).resolve().parent / mesh_path
            self._face_node, self._face_mesh_data, self._neutral_vertices, center, mesh_scale = _load_plain_obj(
                self.root, mesh_path, self.skin)
            meta = mesh_path.with_suffix('.landmarks.json')
            if meta.is_file():
                try:
                    landmarks = np.asarray(json.loads(meta.read_text(encoding='utf-8'))['landmarks68_xyz'], dtype=np.float32)
                    if landmarks.shape == (68, 3):
                        converted = np.column_stack((landmarks[:, 0], -landmarks[:, 2], landmarks[:, 1]))
                        self._flame_landmarks = (converted - center) * mesh_scale
                except (ValueError, KeyError, OSError, TypeError) as exc:
                    print(f'Ignoring invalid FLAME landmark metadata: {exc}')
            jaw_file = mesh_path.with_suffix('.jaw.npz')
            if jaw_file.is_file():
                with np.load(jaw_file) as payload:
                    delta = np.asarray(payload['jaw_delta'], dtype=np.float32)
                if delta.shape == self._neutral_vertices.shape:
                    self._jaw_delta = np.column_stack((delta[:, 0], -delta[:, 2], delta[:, 1])) * mesh_scale
            # Option B: load identity-matched, FLAME-generated expression offsets
            # when available. Without them the prior Option A behavior remains.
            if mesh_path.with_suffix('.flame.npz').is_file():
                try:
                    from flame_runtime import FlameExpressionDriver
                    self._flame_driver = FlameExpressionDriver(
                        mesh_path, self._neutral_vertices, mesh_scale, self._jaw_delta)
                    print('Option B FLAME expression animation enabled:',
                          ', '.join(self._flame_driver.names))
                except (OSError, ValueError, KeyError) as exc:
                    print(f'FLAME expression archive unusable; Option A fallback: {exc}')
            else:
                print('Option A mode: no .flame.npz archive; run export_flame_expressions.py in deca-env to enable Option B.')
            self.eyes, self.brows, self.mouth = [], [], None
            from avatar_face_rig import ProceduralFaceRig
            self._procedural_rig = ProceduralFaceRig(self, _sphere, _curve, _shade)
            self._make_obj_hair_cap()
        elif self.is_deca_face:
            from deca_obj import load_deca_node
            folder = Path(avatar_path).parent
            self._face_node, self._face_mesh_data, self._neutral_vertices = load_deca_node(
                self.root, folder / params["deca_mesh_obj"], folder / params["deca_texture_png"], self.base.loader)
            self.eyes, self.brows, self.mouth = [], [], None
        elif self.is_textured_face:
            try:
                self._make_textured_face(Path(avatar_path).parent, params)
            except Exception as exc:
                print(f"Photo-textured face renderer unavailable: {exc}. Using procedural fallback.")
                self.is_textured_face = False
                self._make_head()
        else:
            self._make_head()
        self.controls = {"smile":0, "frown":0, "mouth_open":0, "brow_raise":0,
                         "brow_down":0, "blink_left":0, "blink_right":0,
                         "gaze_x":.5, "gaze_y":.5}
        self._mouth_shape = None
        self.update_expression({})

    def set_skin_color(self, rgb):
        """Set the geometry-only avatar's skin color, including its facial rig.

        Takes measured RGB values from a camera frame.  Textured avatars are
        deliberately excluded so their original texture is not overwritten.
        """
        if not self.is_obj_face:
            return
        values = np.clip(np.asarray(rgb, dtype=np.float32), 0, 255)
        if values.shape != (3,) or not np.isfinite(values).all():
            return
        if np.max(np.abs(values - np.asarray(self.skin, dtype=np.float32))) < 1.0:
            return
        self.skin = values.tolist()
        self._face_node.setColor(_rgba(self.skin))
        if self._procedural_rig is not None:
            self._procedural_rig.set_skin_color(self.skin)

    def set_hair_color(self, rgb):
        """Retint the hairstyle without erasing variation between curls."""
        if not self.is_obj_face:
            return
        values = np.clip(np.asarray(rgb, dtype=np.float32), 0, 255)
        if values.shape != (3,) or not np.isfinite(values).all():
            return
        if np.max(np.abs(values - np.asarray(self.hair, dtype=np.float32))) < 1.0:
            return
        self.hair = values.tolist()
        for node in self._hair_nodes:
            if node.isEmpty():
                continue
            shade = float(node.getPythonTag('hair_shade')) if node.hasPythonTag('hair_shade') else 1.0
            color = np.clip(values * shade, 0, 255)
            node.setColor(_rgba(color))
        if self._procedural_rig is not None and hasattr(self._procedural_rig, 'set_hair_color'):
            self._procedural_rig.set_hair_color(self.hair)

    def _make_obj_hair_cap(self):
        """Short rounded curls fitted to the scalp, not a floating hair bowl.

        This is an approximate 3D hairstyle built from the existing neutral
        face bounds. No FLAME/rig/overlay geometry or animation is changed.
        Camera-aligned texture can still be added by avatar_overlay.py.
        """
        if not self.is_obj_face:
            return
        v = self._neutral_vertices
        xmin, xmax = float(v[:, 0].min()), float(v[:, 0].max())
        ymin, ymax = float(v[:, 1].min()), float(v[:, 1].max())
        zmin, zmax = float(v[:, 2].min()), float(v[:, 2].max())
        fw, fd, fh = max(xmax-xmin, 1e-5), max(ymax-ymin, 1e-5), max(zmax-zmin, 1e-5)
        cx, cy = .5*(xmin+xmax), .5*(ymin+ymax)

        # Hair dimensions relative to face size. Height can be fine-tuned in
        # Windows via AVATAR_HAIR_HEIGHT (0.14 to 0.38), without changing code.
        try:
            height_fraction = float(os.environ.get('AVATAR_HAIR_HEIGHT', '0.23'))
        except ValueError:
            height_fraction = 0.23
        height_fraction = float(np.clip(height_fraction, .14, .38))

        # Full soft ellipsoid whose lower hemisphere overlaps the scalp.
        # Unlike the previous shape, it is centered ON the head, not floating
        # above it. The forehead remains clear of eyes and brows.
        radius_x = fw * .535
        radius_y = max(.35, fd * .49)
        radius_z = fh * (height_fraction + .15)
        center_x = cx
        center_y = cy + fd*.12
        center_z = zmax - fh*.15
        base = _sphere(
            self.root, 'fitted_hair_sculpt',
            (radius_x, radius_y, radius_z),
            (center_x, center_y, center_z),
            _shade(self.hair, .86),
            lat_steps=32, lon_steps=52
        )
        base.setTwoSided(True)
        base.setPythonTag('hair_shade', .86)
        self._hair_nodes.append(base)

        # Small irregular curl clusters follow the ellipsoid surface. Their
        # layout is deterministic, giving consistent shapes each frame. The
        # variation in scale and color avoids a smooth helmet appearance.
        rng = np.random.default_rng(314159)
        n_curls = 164
        golden = math.pi * (3.0 - math.sqrt(5.0))
        for i in range(n_curls):
            # Upper ~78% of scalp. Concentrate visible clusters at the front,
            # leaving the lower hairline clean rather than creating bangs.
            u = (i + .5) / n_curls
            cos_theta = 1.0 - u * 1.47
            sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta*cos_theta))
            phi = i * golden
            nx = sin_theta * math.cos(phi)
            ny = sin_theta * math.sin(phi)
            nz = cos_theta
            # Compress curls around back, where they add little on webcam.
            if ny > .55 and (i % 2):
                continue
            curl_x = center_x + radius_x * nx * .965
            curl_y = center_y + radius_y * ny * .965
            curl_z = center_z + radius_z * nz * .965
            # Tight clustered texture, sized proportional to head width.
            random_scale = float(rng.uniform(.78, 1.18))
            size = fw * .037 * random_scale
            shade = float(rng.uniform(.76, 1.13))
            curl = _sphere(
                self.root, 'short_curl',
                (size, size*.86, size*.82),
                (curl_x, curl_y, curl_z),
                _shade(self.hair, shade),
                lat_steps=9, lon_steps=12
            )
            curl.setTwoSided(True)
            curl.setPythonTag('hair_shade', shade)
            self._hair_nodes.append(curl)

        # Shallow textured hairline over forehead; no hard rectangular strip.
        for j in range(21):
            t = -1.0 + 2.0*j/20.0
            x = center_x + radius_x*.88*t
            # Rounded irregular line below the upper scalp volume.
            z = zmax - fh*(.108 + .036*t*t) + fh*.008*math.sin(j*1.9)
            y = center_y - radius_y*.73*math.sqrt(max(.18, 1.0-t*t))
            size = fw * (.035 + .007*(1.0-abs(t)))
            shade = .80 + .11*(j % 3)/2.0
            curl = _sphere(self.root, 'hairline_curl',
                           (size, size*.66, size*.68),
                           (x, y, z), _shade(self.hair, shade),
                           lat_steps=10, lon_steps=12)
            curl.setTwoSided(True)
            curl.setPythonTag('hair_shade', shade)
            self._hair_nodes.append(curl)

    def projected_face_anchors(self, image_width, image_height):
        """Project FLAME 68-point landmarks into rendered image pixel coordinates.

        Uses the same Panda3D camera, model scaling, and coordinate conversion
        as the rendered OBJ: no guessed eye/chin source percentages.
        """
        if self._flame_landmarks is None:
            return None
        landmarks = self._flame_landmarks
        source_indices = ((36, 39), (42, 45), (8,))
        projected = []
        for indices in source_indices:
            point = landmarks[list(indices)].mean(axis=0)
            p_world = self.base.render.getRelativePoint(self.root, Point3(*map(float, point)))
            p_cam = self.base.camera.getRelativePoint(self.base.render, p_world)
            q = Point2()
            if not self.base.camLens.project(p_cam, q):
                return None
            projected.append([(.5 + .5*q.x) * image_width, (.5 - .5*q.y) * image_height])
        anchors = np.asarray(projected, dtype=np.float32)
        if not np.isfinite(anchors).all():
            return None
        return anchors

    def _make_textured_face(self, folder: Path, params: dict):
        """Render the photo-derived triangulated front face, not separate eyes/nose.

        Approximate shape comes from MediaPipe 3D landmarks. The user's photo
        provides detailed visual likeness; triangles remain a movable 3D mesh.
        """
        payload = np.load(folder / params["mesh_file"])
        verts = payload["vertices"].astype(np.float32)
        uv = payload["uv"].astype(np.float32)
        triangles = payload["triangles"].astype(np.int32)
        if len(verts) < 100 or len(triangles) < 100:
            raise ValueError("Invalid face mesh")
        data = GeomVertexData("identity_face", GeomVertexFormat.getV3n3t2(), Geom.UHDynamic)
        data.setNumRows(len(verts))
        vw = GeomVertexWriter(data, "vertex")
        nw = GeomVertexWriter(data, "normal")
        tw = GeomVertexWriter(data, "texcoord")
        for p, t in zip(verts, uv):
            vw.addData3f(*map(float,p))
            nw.addData3f(0., -1., 0.)
            tw.addData2f(*map(float,t))
        primitive = GeomTriangles(Geom.UHStatic)
        for a,b,c in triangles:
            primitive.addVertices(int(a),int(b),int(c))
        primitive.closePrimitive()
        geom = Geom(data)
        geom.addPrimitive(primitive)
        node = GeomNode("identity_face")
        node.addGeom(geom)
        face_node = self.root.attachNewNode(node)
        face_node.setTwoSided(True)
        texture = self.base.loader.loadTexture(str((folder / params["texture_file"]).resolve()))
        if texture is None:
            raise ValueError("Cannot load face texture")
        texture.setWrapU(Texture.WMClamp)
        texture.setWrapV(Texture.WMClamp)
        face_node.setTexture(texture, 1)
        face_node.setLightOff(1)  # preserve input face colors
        self._face_mesh_data = data
        self._neutral_vertices = verts.copy()
        self._face_node = face_node
        self.eyes, self.brows = [], []
        self.mouth = None

    def _update_photo_mesh(self):
        """Apply gentle expression changes to the photo-derived 3D surface.

        This is an approximation, not full facial motion retargeting.
        """
        from panda3d.core import GeomVertexRewriter
        if self._face_mesh_data is None:
            return
        c = self.controls
        if self.is_obj_face and self._flame_driver is not None:
            # Actual FLAME expression-PCA displacements and jaw pose; no hand-
            # stretched lips, which would double-deform the surface.
            v = self._flame_driver.deform(c)
            writer = GeomVertexRewriter(self._face_mesh_data, 'vertex')
            for point in v:
                writer.setData3f(*map(float, point))
            return
        v = self._neutral_vertices.copy()
        # Option A fallback when an expression archive is unavailable.
        # It does not replace FLAME blendshape animation but responds visibly
        # to detected live blink and lip separation parameters.
        x, y, z = v[:,0], v[:,1], v[:,2]
        if self.is_obj_face:
            # Normalize against actual OBJ bounds rather than assume procedural
            # face coordinates. FLAME eye line ~upper 35%, lips ~lower 65%.
            xmin, xmax = float(x.min()), float(x.max())
            zmin, zmax = float(z.min()), float(z.max())
            fw, fh = max(xmax-xmin, 1e-5), max(zmax-zmin, 1e-5)
            xn = (x - .5*(xmin+xmax)) / fw
            zn = (z-zmin) / fh
            mouth_region = np.exp(-((zn-.31)/.075)**2) * np.exp(-(xn/.24)**4)
            bottom_lip = np.clip((.32-zn)/.10,0,1)
            top_lip = np.clip((zn-.32)/.10,0,1)
            if self._jaw_delta is not None:
                v += np.clip(c['mouth_open'], 0., 1.) * self._jaw_delta
            else:
                # Legacy OBJ without jaw data: retain conservative fallback.
                v[:,2] -= .08 * fh * c['mouth_open'] * mouth_region * bottom_lip
                v[:,2] += .015 * fh * c['mouth_open'] * mouth_region * top_lip
            corner = np.clip(np.abs(xn)/.17,0,1)
            v[:,2] += .038 * fh * (c['smile']-c['frown']*.7) * mouth_region * corner
            # The new procedural eyelids animate independently; do not
            # also warp the neutral FLAME eye geometry.
        else:
            mouth_zone = np.exp(-((z + .54)/.25)**2) * np.exp(-(x/.53)**4)
            corners = np.clip(np.abs(x)/.40, 0, 1)
            v[:,2] += mouth_zone * corners * (.085*c['smile']-.075*c['frown'])
            v[:,2] -= mouth_zone * (.11*c['mouth_open']) * (z < -.53)
            blink = 0.5*(c['blink_left']+c['blink_right'])
            eye_zone = np.exp(-((z-.29)/.15)**2) * (np.exp(-((x-.38)/.18)**2)+np.exp(-((x+.38)/.18)**2))
            v[:,2] += eye_zone * (0.29-z) * blink * .6
        writer = GeomVertexRewriter(self._face_mesh_data, 'vertex')
        for point in v:
            writer.setData3f(*map(float,point))

    def _make_head(self):
        w, h = self.face_width, self.face_height
        _head_mesh(self.root, w, h, self.skin)
        # Ear interiors, cheek volumes, and natural proportions.
        for side in (-1, 1):
            _sphere(self.root, "ear", (.145, .11, .245), (side*.965*w, .005, -.13), self.skin)
            _sphere(self.root, "ear_inner", (.083, .029, .143), (side*1.06*w, -.084, -.135),
                    _shade(self.skin, .73))
            # Cheek volume is part of the continuous head mesh; standalone
            # cheek spheres looked like oversized round pads.

        # Scalp/short hairstyle: a closely fitting cap plus a slightly uneven hairline.
        _sphere(self.root, "hair_sculpt", (1.012*w, .713, 1.294*h), (0,.010,.068),
                self.hair, lat_steps=28, lon_steps=52, theta_max=1.04)
        # Deliberately no separate forehead hair-lock spheres: they projected
        # as two round bumps above the eyebrows in webcam output.

        # Nose: bridge and tip read as continuous anatomy rather than a ball.
        _sphere(self.root, "nose_bridge", (.105*self.nose_size, .145, .36),
                (0,-.668,.015), _shade(self.skin, 1.018), lat_steps=34, lon_steps=48)
        _sphere(self.root, "nose_tip", (.155*self.nose_size, .12, .11),
                (0,-.776,-.18), _shade(self.skin, 1.025))
        for side in (-1, 1):
            _sphere(self.root, "ala", (.08*self.nose_size, .075, .07),
                    (side*.132*self.nose_size, -.738, -.23), _shade(self.skin,.975))
            _sphere(self.root, "nostril", (.042, .018, .018),
                    (side*.105*self.nose_size, -.807, -.258), _shade(self.skin,.48),
                    lat_steps=14, lon_steps=24)

        self.eyes = []
        self.brows = []
        # Eye socket is small and horizontal; iris has concentric rings and glints.
        for side in (-1, 1):
            x = side*.36*self.eye_spacing*w
            _sphere(self.root, "socket", (.268, .073, .161),
                    (x,-.590,.32*h), _shade(self.skin, .78))
            eyeball = _sphere(self.root, "eyewhite", (.221, .078, .137),
                              (x,-.648,.318*h), [229, 225, 217], lat_steps=28, lon_steps=40)
            # _sphere() bakes dimensions into vertices: it does NOT scale
            # child coordinate systems. Keep all nested eye sizes in actual
            # head-model units, and place details just in front of the eye.
            _sphere(eyeball, "iris_rim", (.093, .012, .098),
                    (0, -.078, 0), _shade(self.iris, .62),
                    lat_steps=18, lon_steps=26)
            _sphere(eyeball, "iris", (.077, .012, .083),
                    (0, -.088, 0), self.iris,
                    lat_steps=18, lon_steps=26)
            _sphere(eyeball, "pupil", (.037, .009, .045),
                    (0, -.101, 0), [20, 19, 18],
                    lat_steps=16, lon_steps=24)
            _sphere(eyeball, "catchlight", (.014, .006, .017),
                    (-.026, -.110, .028), [250, 250, 250],
                    lat_steps=12, lon_steps=16)
            self.eyes.append(eyeball)
            # Raised eyelids follow the eye surface.
            for upper in (True, False):
                arc = []
                for i in range(15):
                    t = -1 + 2*i/14
                    z = (.32*h + ((.138 if upper else -.121)*math.sqrt(max(0,1-t*t))))
                    arc.append((x+.222*t, -.727 + .035*abs(t), z))
                _curve(self.root, "eyelid", arc, _shade(self.skin, .65 if upper else .83), 3.2)
            brow = self.root.attachNewNode("brow")
            line=[]
            for i in range(13):
                t=-1 + 2*i/12
                line.append((x+.20*t, -.690+.07*abs(t), .565*h+.034*(1-t*t)))
            _curve(brow,"brow_hair",line, _shade(self.hair,.72), 6)
            self.brows.append(brow)
        self.mouth = self.root.attachNewNode("mouth")

    def _draw_mouth(self, smile, frown, mouth_open):
        if self.mouth is not None:
            self.mouth.removeNode()
        self.mouth = self.root.attachNewNode("mouth")
        width = .37*self.mouth_width
        # Smile raises corners; frown lowers corners. Natural upper/lower lip curves.
        corner_shift = .13*smile - .10*frown
        center_z = -.52 - .018*mouth_open
        top, bottom, seam = [], [], []
        for i in range(25):
            t = -1+2*i/24
            arch = 1-t*t
            z = center_z + corner_shift*abs(t)
            seam.append((width*t,-.674-.065*arch,z))
            top.append((width*t,-.676-.070*arch,z+.052*arch))
            bottom.append((width*t,-.675-.068*arch,z-.060*arch-.15*mouth_open*arch))
        lip_color = _shade(self.skin,.74)
        _curve(self.mouth,"upper_lip",top,lip_color,4)
        _curve(self.mouth,"lower_lip",bottom,_shade(self.skin,.82),4)
        if mouth_open > .08:
            _sphere(self.mouth,"mouth_interior",(.29*self.mouth_width,.025,
                      .075+.19*mouth_open),(0,-.749,center_z-.065*mouth_open),[68,29,39])
            _sphere(self.mouth,"lower_teeth",(.225*self.mouth_width,.012,.036),
                    (0,-.777,center_z-.10*mouth_open),[222,219,207])
        else:
            _curve(self.mouth,"mouth_seam",seam,_shade(self.skin,.56),2.8)

    def update_expression(self, values: dict[str, float]):
        for key, val in values.items():
            if key in self.controls:
                self.controls[key] = max(0., min(1., float(val)))
        c = self.controls
        if self.is_textured_face or self.is_deca_face or self.is_obj_face:
            if self._procedural_rig is not None:
                self._procedural_rig.update(c)
            shape = tuple(round(c[k], 2) for k in ('smile','frown','mouth_open','blink_left','blink_right','brow_raise','brow_down'))
            if shape != self._mouth_shape:
                self._update_photo_mesh()
                self._mouth_shape = shape
            return
        for eye, blink in zip(self.eyes, (c['blink_left'], c['blink_right'])):
            eye.setSz(max(.07, 1.0-blink*.93))
        for brow in self.brows:
            brow.setZ(.15*c['brow_raise']-.11*c['brow_down'])
        shape = tuple(round(c[k],2) for k in ('smile','frown','mouth_open'))
        if shape != self._mouth_shape:
            self._draw_mouth(c['smile'],c['frown'],c['mouth_open'])
            self._mouth_shape = shape

    def set_head_rotation(self, heading=0, pitch=0, roll=0):
        self.root.setHpr(float(heading), float(pitch), float(roll))

    def capture_rgba(self):
        """Capture the 3D head with an alpha channel from an offscreen buffer."""
        if not self.offscreen:
            raise RuntimeError("capture_rgba requires offscreen=True")
        self.base.taskMgr.step()
        self.base.graphicsEngine.renderFrame()
        image = self.base.win.getScreenshot()
        if image is None:
            raise RuntimeError("Panda3D could not capture its offscreen buffer")
        w, h = image.getXSize(), image.getYSize()
        raw = bytes(image.getRamImageAs("RGBA"))
        pixels = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 4).copy()
        pixels = np.flipud(pixels)
        # Some drivers/screenshots discard framebuffer alpha. In that case,
        # use the bright magenta clear color as a chroma key instead.
        if pixels[:, :, 3].min() == 255:
            rgb = pixels[:, :, :3].astype(np.float32)
            # Green is ~0, red/blue are ~255 at the magenta background.
            magenta = np.minimum(rgb[:, :, 0], rgb[:, :, 2]) - rgb[:, :, 1]
            pixels[:, :, 3] = np.clip((235 - magenta) * 5.0, 0, 255).astype(np.uint8)
        return pixels

    def update(self):
        if not self.closed:
            self.base.taskMgr.step()

    def should_close(self):
        return self.closed or self.base.win is None

    def close(self):
        self.closed = True

    def _window_event(self, window):
        if not window or not window.getProperties().getOpen():
            self.closed = True

    def destroy(self):
        self.base.destroy()
