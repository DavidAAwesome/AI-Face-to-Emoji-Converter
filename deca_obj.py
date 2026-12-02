"""Read DECA's textured coarse Wavefront OBJ into Panda3D geometry.

DECA detailed mesh is also exported, but its coarse UV-textured mesh is the
most practical for the current real-time Panda3D compositor.
"""
from pathlib import Path
import numpy as np
from panda3d.core import (Geom, GeomNode, GeomTriangles, GeomVertexData,
                          GeomVertexFormat, GeomVertexWriter, Texture)


def _index(token, count):
    v = int(token)
    return v - 1 if v > 0 else count + v


def load_deca_node(parent, obj_path, texture_path, loader):
    vertices, uvs, triangles = [], [], []
    obj_path, texture_path = Path(obj_path), Path(texture_path)
    if not obj_path.is_file() or not texture_path.is_file():
        raise FileNotFoundError("Saved DECA OBJ or texture is missing; regenerate avatar with --avatar-reset")
    # Need vertex and UV *pairs*: OBJ can have UV seams with different indices.
    unique, mapped = {}, []
    with obj_path.open("r", encoding="utf-8", errors="replace") as source:
        for raw in source:
            if raw.startswith("v "):
                vals = raw.split()
                vertices.append(tuple(map(float, vals[1:4])))
            elif raw.startswith("vt "):
                vals = raw.split()
                uvs.append(tuple(map(float, vals[1:3])))
            elif raw.startswith("f "):
                corners = []
                for spec in raw.split()[1:]:
                    fields = spec.split("/")
                    vi = _index(fields[0], len(vertices))
                    ti = _index(fields[1], len(uvs)) if len(fields)>1 and fields[1] else -1
                    key = (vi, ti)
                    if key not in unique:
                        unique[key] = len(mapped)
                        mapped.append(key)
                    corners.append(unique[key])
                for i in range(1, len(corners)-1):
                    triangles.append((corners[0],corners[i],corners[i+1]))
    if not vertices or not triangles or not uvs:
        raise ValueError("OBJ has no usable 3D vertices / UVs / triangles")
    raw_verts = np.asarray(vertices, dtype=np.float32)
    # FLAME uses +Y upward, Z depth. Panda3D has +Z up, -Y toward camera.
    # Normalize identity dimensions and place center of face at origin.
    mid = (raw_verts.max(axis=0) + raw_verts.min(axis=0)) * 0.5
    extent = np.max(raw_verts, axis=0) - np.min(raw_verts, axis=0)
    factor = 2.5 / max(float(extent[1]), 1e-6)
    face_vertices = []
    face_uv = []
    for vi, ti in mapped:
        p = (raw_verts[vi] - mid) * factor
        face_vertices.append((float(p[0]), float(-p[2]), float(p[1])))
        face_uv.append(uvs[ti] if ti >= 0 else (0.5, 0.5))
    data = GeomVertexData("deca_face", GeomVertexFormat.getV3n3t2(), Geom.UHDynamic)
    data.setNumRows(len(face_vertices))
    vw = GeomVertexWriter(data, "vertex")
    nw = GeomVertexWriter(data, "normal")
    tw = GeomVertexWriter(data, "texcoord")
    for (x,y,z), (u,v) in zip(face_vertices, face_uv):
        vw.addData3f(x,y,z)
        nw.addData3f(0,-1,0)
        tw.addData2f(float(u),float(v))
    tri = GeomTriangles(Geom.UHStatic)
    for a,b,c in triangles:
        tri.addVertices(int(a),int(b),int(c))
    tri.closePrimitive()
    mesh = Geom(data)
    mesh.addPrimitive(tri)
    node = GeomNode("deca_face")
    node.addGeom(mesh)
    obj = parent.attachNewNode(node)
    obj.setTwoSided(True)
    texture = loader.loadTexture(str(texture_path.resolve()))
    if texture is None:
        raise RuntimeError(f"Cannot load DECA texture: {texture_path}")
    texture.setWrapU(Texture.WMClamp)
    texture.setWrapV(Texture.WMClamp)
    obj.setTexture(texture, 1)
    obj.setLightOff(1)  # Preserve colors from the photograph
    return obj, data, np.array(face_vertices, dtype=np.float32)
