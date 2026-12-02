"""Build a photo-textured, approximate 3D facial surface from one BGR image.

MediaPipe's face-mesh landmarks provide an estimated 2.5D facial surface, NOT a
metric/full-head 3D reconstruction. We preserve source-image appearance as a
stylized face texture and deform the front surface modestly for 3D rendering.
"""
from pathlib import Path
import cv2
import numpy as np


def _mp_landmarks(frame):
    try:
        import mediapipe as mp
        api = mp.solutions.face_mesh
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "The current MediaPipe installation does not expose mp.solutions.face_mesh. "
            "Install a compatible mediapipe release or use the existing procedural avatar."
        ) from exc
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    with api.FaceMesh(static_image_mode=True, max_num_faces=1,
                      refine_landmarks=False, min_detection_confidence=0.45) as mesh:
        result = mesh.process(rgb)
    if not result.multi_face_landmarks:
        raise ValueError("MediaPipe did not detect a suitable face; face the camera with even lighting.")
    landmarks = result.multi_face_landmarks[0].landmark
    coords = np.asarray([[p.x, p.y, p.z] for p in landmarks[:468]], dtype=np.float32)
    # Convert mesh tessellation edges into triangle cycles. Each FaceMesh
    # tessellation triangle has all three edges; do not invent triangulation.
    edges = list(api.FACEMESH_TESSELATION)
    graph = {i: set() for i in range(468)}
    for a, b in edges:
        if a < 468 and b < 468:
            graph[a].add(b)
            graph[b].add(a)
    triangles = set()
    for a, b in edges:
        if a >= 468 or b >= 468:
            continue
        for c in graph[a].intersection(graph[b]):
            tri = tuple(sorted((a, b, c)))
            if len(set(tri)) == 3:
                triangles.add(tri)
    return coords, np.asarray(sorted(triangles), dtype=np.int32)


def build_textured_face(frame_bgr, config_path, stylize=True):
    """Save 3D vertices, face triangles, uv coordinates and appearance texture.

    Returns paths relative to config JSON for portability.
    """
    if frame_bgr is None or frame_bgr.ndim != 3:
        raise ValueError("Expected a 3-channel webcam or photo image")
    config_path = Path(config_path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    coords, triangles = _mp_landmarks(frame_bgr)
    h, w = frame_bgr.shape[:2]
    px = coords[:, 0] * w
    py = coords[:, 1] * h
    left, right = float(np.min(px)), float(np.max(px))
    top, bottom = float(np.min(py)), float(np.max(py))
    fw = max(right-left, 1)
    fh = max(bottom-top, 1)
    cx, cy = (left+right)/2, (top+bottom)/2
    # Camera plane is X/Z. Small depth from FaceMesh makes a 2.5D front surface.
    x = (px-cx) / fw * 1.95
    z = (cy-py) / fh * 2.48
    depth = coords[:, 2] * (w/fw)  # negative z is toward camera
    y = -0.58 + np.clip(depth*1.35, -0.52, 0.30)
    vertices = np.stack([x,y,z], axis=1).astype(np.float32)
    uvs = np.stack([coords[:, 0], 1-coords[:, 1]], axis=1).astype(np.float32)
    # Ensure consistent triangles in X/Z projection. Camera is at negative Y.
    tri_xy = vertices[triangles][:, :, [0,2]]
    cross = ((tri_xy[:,1,0]-tri_xy[:,0,0])*(tri_xy[:,2,1]-tri_xy[:,0,1]) -
             (tri_xy[:,1,1]-tri_xy[:,0,1])*(tri_xy[:,2,0]-tri_xy[:,0,0]))
    triangles = triangles[np.abs(cross)>0.00002]

    # Subtle stylization retains identity-bearing photo details rather than
    # making flat cheek/nose spheres. Do not aggressively quantize skin tones.
    texture = frame_bgr.copy()
    if stylize:
        smoothed = cv2.bilateralFilter(texture, 7, 28, 28)
        texture = cv2.addWeighted(texture, 0.60, smoothed, 0.40, 0)
    texture_file = config_path.with_name(config_path.stem + '_face_texture.png')
    mesh_file = config_path.with_name(config_path.stem + '_face_mesh.npz')
    cv2.imwrite(str(texture_file), texture)
    np.savez_compressed(mesh_file, vertices=vertices, uv=uvs, triangles=triangles)
    return {"mesh_file": mesh_file.name, "texture_file": texture_file.name,
            "face_geometry_method": "mediapipe_single_image_2_5d",
            "landmark_count": len(coords), "triangle_count": int(len(triangles))}
