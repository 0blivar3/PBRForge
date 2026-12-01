from __future__ import annotations

import math
import numpy as np


def _surface(rows: int, columns: int, point):
    vertices = []
    indices = []
    for y in range(rows + 1):
        for x in range(columns + 1):
            u, v = x / columns, y / rows
            p, n = point(u, v)
            vertices.append((*p, *n, u, v))
    stride = columns + 1
    for y in range(rows):
        for x in range(columns):
            a = y * stride + x
            b, c, d = a + 1, a + stride, a + stride + 1
            indices.extend((a, c, b, b, c, d))
    return np.asarray(vertices, dtype=np.float32), np.asarray(indices, dtype=np.uint32)


def _finish(vertices, indices):
    pos, normal, uv = vertices[:, :3], vertices[:, 3:6], vertices[:, 6:8]
    tangents = np.zeros_like(pos)
    bitangents = np.zeros_like(pos)
    tri = indices.reshape(-1, 3)
    for i0, i1, i2 in tri:
        e1, e2 = pos[i1] - pos[i0], pos[i2] - pos[i0]
        duv1, duv2 = uv[i1] - uv[i0], uv[i2] - uv[i0]
        det = duv1[0] * duv2[1] - duv1[1] * duv2[0]
        if abs(float(det)) > 1e-8:
            tangent = (e1 * duv2[1] - e2 * duv1[1]) / det
            bitangent = (e2 * duv1[0] - e1 * duv2[0]) / det
            tangents[[i0, i1, i2]] += tangent
            bitangents[[i0, i1, i2]] += bitangent
    tangents -= normal * np.sum(tangents * normal, axis=1, keepdims=True)
    lengths = np.linalg.norm(tangents, axis=1, keepdims=True)
    missing = lengths[:, 0] < 1e-8
    if np.any(missing):
        normals = normal[missing]
        reference = np.zeros_like(normals)
        reference[np.abs(normals[:, 2]) < 0.9, 2] = 1.0
        reference[np.abs(normals[:, 2]) >= 0.9, 0] = 1.0
        fallback = np.cross(reference, normals)
        fallback /= np.maximum(np.linalg.norm(fallback, axis=1, keepdims=True), 1e-8)
        tangents[missing] = fallback
    lengths = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents /= np.maximum(lengths, 1e-8)
    handedness = np.ones((len(vertices), 1), dtype=np.float32)
    valid_bitangent = np.linalg.norm(bitangents, axis=1) > 1e-8
    orientation = np.sum(np.cross(normal, tangents) * bitangents, axis=1)
    handedness[valid_bitangent & (orientation < 0.0), 0] = -1.0
    # Tangent is a vec4: xyz is direction and w stores UV-space handedness.
    packed = np.concatenate((vertices, tangents, handedness), axis=1)
    return np.ascontiguousarray(packed[indices], dtype=np.float32)


def create_mesh(name: str, segments: int = 48) -> np.ndarray:
    name = name.lower()
    n = max(12, int(segments))
    if name == "plane":
        verts, idx = _surface(1, 1, lambda u, v: ((u - .5, 0, v - .5), (0, 1, 0)))
    elif name == "sphere":
        def sphere(u, v):
            theta, phi = u * 2 * math.pi, (v - .5) * math.pi
            normal = (math.cos(phi) * math.cos(theta), math.sin(phi), math.cos(phi) * math.sin(theta))
            return normal, normal
        verts, idx = _surface(n, n, sphere)
    elif name == "cylinder":
        def cylinder(u, v):
            a = u * 2 * math.pi
            return ((.5 * math.cos(a), v - .5, .5 * math.sin(a)),
                    (math.cos(a), 0, math.sin(a)))
        verts, idx = _surface(2, n, cylinder)
        cap_vertices, cap_indices = [verts], [idx]
        for top in (False, True):
            normal = (0.0, 1.0, 0.0) if top else (0.0, -1.0, 0.0)
            y = 0.5 if top else -0.5
            base = sum(len(part) for part in cap_vertices)
            cap_vertices.append(np.asarray([
                (0.0, y, 0.0, *normal, 0.5, 0.5),
                *[
                    (0.5 * math.cos(i * 2 * math.pi / n), y,
                     0.5 * math.sin(i * 2 * math.pi / n), *normal,
                     0.5 + 0.5 * math.cos(i * 2 * math.pi / n),
                     0.5 + 0.5 * math.sin(i * 2 * math.pi / n))
                    for i in range(n)
                ]
            ], dtype=np.float32))
            for i in range(n):
                current = base + 1 + i
                following = base + 1 + ((i + 1) % n)
                if top:
                    cap_indices.append(np.asarray((base, following, current), dtype=np.uint32))
                else:
                    cap_indices.append(np.asarray((base, current, following), dtype=np.uint32))
        verts = np.concatenate(cap_vertices, axis=0)
        idx = np.concatenate(cap_indices, axis=0)
    elif name == "torus":
        def torus(u, v):
            a, b = u * 2 * math.pi, v * 2 * math.pi
            r = .32 + .16 * math.cos(b)
            return ((r * math.cos(a), .16 * math.sin(b), r * math.sin(a)),
                    (math.cos(b) * math.cos(a), math.sin(b), math.cos(b) * math.sin(a)))
        verts, idx = _surface(n, max(12, n // 2), torus)
    elif name == "cube":
        verts_list, idx_list = [], []
        faces = [
            ((1,0,0), lambda u,v:(.5, v-.5, .5-u)),
            ((-1,0,0), lambda u,v:(-.5, v-.5, u-.5)),
            ((0,1,0), lambda u,v:(u-.5, .5, v-.5)),
            ((0,-1,0), lambda u,v:(u-.5, -.5, .5-v)),
            ((0,0,1), lambda u,v:(u-.5, v-.5, .5)),
            ((0,0,-1), lambda u,v:(.5-u, v-.5, -.5)),
        ]
        for normal, point in faces:
            base = len(verts_list)
            for v in (0, 1):
                for u in (0, 1):
                    verts_list.append((*point(u,v), *normal, u, v))
            triangles = [(base,base+2,base+1),(base+1,base+2,base+3)]
            p0, p1, p2 = (np.asarray(verts_list[index][:3]) for index in triangles[0])
            if np.dot(np.cross(p1-p0,p2-p0),np.asarray(normal)) < 0:
                triangles = [(a,c,b) for a,b,c in triangles]
            idx_list.extend(index for triangle in triangles for index in triangle)
        verts, idx = np.asarray(verts_list, np.float32), np.asarray(idx_list, np.uint32)
    else:
        raise ValueError(f"Unknown preview mesh: {name}")
    return _finish(verts, idx)
