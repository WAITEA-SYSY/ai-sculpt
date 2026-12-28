"""Canonical reference-sheet rasterizer (world mm, Z up, sheet pixel S=3.7 mm, height 1850 mm)."""
from __future__ import annotations

import numpy as np

S = 3.7
H = 1850.0
VIEW_SHAPES = {"front": (500, 254), "back": (500, 251), "left": (500, 136), "right": (500, 136)}


def project(view, pts):
    """World points (N,3) mm → pixel (col, row) float coordinates."""
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    row = (H - z) / S
    if view == "front":
        col = x / S + 127.0
    elif view == "back":
        col = 125.5 - x / S
    elif view == "left":
        col = y / S + 68.0
    elif view == "right":
        col = 68.0 - y / S
    else:
        raise ValueError(view)
    return np.stack([col, row], axis=1)


def depth_coord(view, pts):
    """Depth toward the camera (bigger = closer to the viewer)."""
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    if view == "front":
        return -y
    if view == "back":
        return y
    if view == "left":
        return x
    if view == "right":
        return -x
    raise ValueError(view)


def rasterize(verts, faces, view, shape=None, want_depth=True, face_colors=None):
    """Rasterize triangles. Returns dict(mask, depth, face_id) at the reference pixel grid.

    depth: near-clipping depth (bigger = closer), -inf where empty.
    """
    if shape is None:
        shape = VIEW_SHAPES[view]
    hh, ww = shape
    uv = project(view, verts)
    dep = depth_coord(view, verts)
    tri_uv = uv[faces]  # (F,3,2)
    tri_d = dep[faces]  # (F,3)
    F = len(faces)
    mask = np.zeros((hh, ww), dtype=bool)
    zbuf = np.full((hh, ww), -np.inf, dtype=np.float32)
    fid = np.full((hh, ww), -1, dtype=np.int32)
    c0 = tri_uv[:, 0]
    c1 = tri_uv[:, 1]
    c2 = tri_uv[:, 2]
    minx = np.floor(np.minimum(np.minimum(c0[:, 0], c1[:, 0]), c2[:, 0])).astype(np.int32)
    maxx = np.ceil(np.maximum(np.maximum(c0[:, 0], c1[:, 0]), c2[:, 0])).astype(np.int32)
    miny = np.floor(np.minimum(np.minimum(c0[:, 1], c1[:, 1]), c2[:, 1])).astype(np.int32)
    maxy = np.ceil(np.maximum(np.maximum(c0[:, 1], c1[:, 1]), c2[:, 1])).astype(np.int32)
    minx = np.clip(minx, 0, ww - 1)
    maxx = np.clip(maxx, 0, ww - 1)
    miny = np.clip(miny, 0, hh - 1)
    maxy = np.clip(maxy, 0, hh - 1)
    # pixel centers are (col + 0.5, row + 0.5)? Use integer coords = pixel centers at (col, row) for mask consistency.
    # We'll treat pixel (c, r) center at (c + 0.5, r + 0.5) in the continuous projection.
    x0, y0 = c0[:, 0], c0[:, 1]
    x1, y1 = c1[:, 0], c1[:, 1]
    x2, y2 = c2[:, 0], c2[:, 1]
    denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    valid = np.abs(denom) > 1e-12
    for f in range(F):
        if not valid[f]:
            continue
        xa, xb, ya, yb = minx[f], maxx[f], miny[f], maxy[f]
        if xa > xb or ya > yb:
            continue
        xs = np.arange(xa, xb + 1, dtype=np.float32) + 0.5
        ys = np.arange(ya, yb + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        d = denom[f]
        w0 = ((y1[f] - y2[f]) * (gx - x2[f]) + (x2[f] - x1[f]) * (gy - y2[f])) / d
        w1 = ((y2[f] - y0[f]) * (gx - x2[f]) + (x0[f] - x2[f]) * (gy - y2[f])) / d
        w2 = 1.0 - w0 - w1
        eps = -1e-4
        inside = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
        if not inside.any():
            continue
        region_mask = mask[ya:yb + 1, xa:xb + 1]
        region_mask |= inside
        if want_depth:
            dd = w0 * tri_d[f, 0] + w1 * tri_d[f, 1] + w2 * tri_d[f, 2]
            zb = zbuf[ya:yb + 1, xa:xb + 1]
            better = inside & (dd > zb)
            zb[better] = dd[better]
            fid[ya:yb + 1, xa:xb + 1][better] = f
    return {"mask": mask, "depth": zbuf, "face_id": fid}


def shade(verts, faces, view, shape=None, base_color=(0.75, 0.75, 0.78), light=(-0.35, -0.6, 0.72), face_colors=None):
    """Simple z-buffer lambert render → uint8 RGB image."""
    if shape is None:
        shape = VIEW_SHAPES[view]
    r = rasterize(verts, faces, view, shape, want_depth=True)
    fid = r["face_id"]
    hh, ww = shape
    img = np.full((hh, ww, 3), 24, dtype=np.float32)
    hit = fid >= 0
    if not hit.any():
        return img.astype(np.uint8)
    f = faces[fid[hit]]
    v0 = verts[f[:, 0]]
    n = np.cross(verts[f[:, 1]] - v0, verts[f[:, 2]] - v0)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.maximum(ln, 1e-9)
    # orient normals toward camera for double-sided shading
    cam = {"front": np.array([0, -1.0, 0]), "back": np.array([0, 1.0, 0]), "left": np.array([1.0, 0, 0]), "right": np.array([-1.0, 0, 0])}[view]
    flip = (n @ cam) < 0
    n[flip] *= -1
    # correct signed depth? (computed from vertex normals; good enough for previews)
    L = np.array(light, dtype=np.float32)
    L = L / np.linalg.norm(L)
    diff = np.clip(n @ L, 0, 1) * 0.8 + 0.22
    col = np.array(base_color, dtype=np.float32) * 255.0
    if face_colors is not None:
        fc = face_colors[fid[hit]].astype(np.float32) / 255.0
        img[hit] = fc * (diff[:, None] * 255.0)
    else:
        img[hit] = col[None, :] * diff[:, None]
    return np.clip(img, 0, 255).astype(np.uint8)


def load_mask(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("L")) > 127


def iou(a, b):
    return float((a & b).sum()) / float((a | b).sum())
