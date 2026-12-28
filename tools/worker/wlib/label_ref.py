"""Colour classes of the four reference views + per-surface-cell class sampling."""
from __future__ import annotations

import os

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.color import rgb2lab

from . import raster

VIEWS = ("front", "left", "right", "back")
FACING = {"front": np.array([0, -1, 0], np.float32), "back": np.array([0, 1, 0], np.float32),
          "left": np.array([1, 0, 0], np.float32), "right": np.array([-1, 0, 0], np.float32)}
# class codes
NONE, DARK, RED, SKIN, TEETH, OLIVE, GREY = 0, 1, 2, 3, 4, 5, 6
CLS_NAMES = {0: "none", 1: "dark", 2: "red", 3: "skin", 4: "teeth", 5: "olive", 6: "grey"}


def ref_classes(refs_dir, views=VIEWS):
    """Colour class maps (uint8, [rows, cols]) of the active reference views from median-filtered Lab."""
    out = {}
    for v in (v for v in VIEWS if v in views):
        ref = np.asarray(Image.open(os.path.join(refs_dir, v + ".png")).convert("RGB")).astype(np.float32) / 255.0
        msk = np.asarray(Image.open(os.path.join(refs_dir, v + "_mask.png")).convert("L")) > 127
        med = np.stack([ndimage.median_filter(ref[..., c], size=3) for c in range(3)], axis=-1)
        lab = rgb2lab(med)
        L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
        cls = np.zeros(L.shape, dtype=np.uint8)
        red = (a > 19) & (L >= 14) & (a > 0.9 * np.maximum(b, 0) + 6)
        skin = (L > 50) & (a > 7) & (a < 30) & (b > 4) & ~red
        teeth = (L > 76) & (a < 12) & (b < 14) & ~red
        olive = (b >= 7) & (a < 12) & (L >= 12) & ~red & ~skin & ~teeth
        dark = (L < 56) & (b < 7) & (a < 12) & ~red & ~skin & ~teeth & ~olive
        cls[msk & dark] = DARK
        cls[msk & olive] = OLIVE
        cls[msk & red] = RED
        cls[msk & skin] = SKIN
        cls[msk & teeth] = TEETH
        cls[msk & (cls == 0)] = GREY
        cls[~msk] = NONE
        out[v] = cls
    return out


def sample_classes(cls_maps, pts, n, h, tol_mm=3.0):
    """For each surface point pick the colour class from the best visible, normal-aligned reference view."""
    N = len(pts)
    # visibility: comparison against the first/last solid cell along the view axis
    xi = np.rint(pts[:, 0] / h).astype(np.int32)
    yi = np.rint(pts[:, 1] / h).astype(np.int32)
    zi = np.rint(pts[:, 2] / h).astype(np.int32)
    nx, ny, nz = (np.array(cls_maps["_shape"])).tolist()
    lo = np.asarray(cls_maps["_lo"], dtype=np.int32)
    ci = np.clip(xi - lo[0], 0, nx - 1)
    cj = np.clip(yi - lo[1], 0, ny - 1)
    ck = np.clip(zi - lo[2], 0, nz - 1)
    inside = cls_maps["_inside"]
    occ_x = inside.any(axis=0)  # (ny,nz)
    occ_y = inside.any(axis=1)  # (nx,nz)
    # first/last solid indices
    first_x = np.argmax(inside, axis=0); last_x = (nx - 1) - np.argmax(np.flip(inside, axis=0), axis=0)
    first_y = np.argmax(inside, axis=1); last_y = (ny - 1) - np.argmax(np.flip(inside, axis=1), axis=1)
    tol_c = int(np.ceil(tol_mm / h))
    vis = {}
    vis["front"] = pts[:, 1] <= (lo[1] + first_y[ci, ck]) * h + tol_mm + 0.5 * h
    vis["back"] = pts[:, 1] >= (lo[1] + last_y[ci, ck]) * h - tol_mm - 0.5 * h
    vis["left"] = pts[:, 0] >= (lo[0] + last_x[cj, ck]) * h - tol_mm - 0.5 * h
    vis["right"] = pts[:, 0] <= (lo[0] + first_x[cj, ck]) * h + tol_mm + 0.5 * h

    best_score = np.full(N, -2.0, dtype=np.float32)
    cls_out = np.zeros(N, dtype=np.uint8)
    view_out = np.full(N, -1, dtype=np.int8)
    for vi, v in enumerate(VIEWS):
        if v not in cls_maps:
            continue
        cm = cls_maps[v]
        hh, ww = cm.shape
        uv = raster.project(v, pts)
        col = np.floor(uv[:, 0]).astype(np.int32); row = np.floor(uv[:, 1]).astype(np.int32)
        ok = (col >= 1) & (col < ww - 1) & (row >= 1) & (row < hh - 1)
        cc = np.clip(col, 1, ww - 2); rr = np.clip(row, 1, hh - 2)
        # 5-sample majority among nonzero classes at the pixel and its 4 neighbours
        votes = np.zeros((5, N), dtype=np.uint8)
        votes[0] = cm[rr, cc]; votes[1] = cm[rr, cc - 1]; votes[2] = cm[rr, cc + 1]
        votes[3] = cm[rr - 1, cc]; votes[4] = cm[rr + 1, cc]
        cnt = np.zeros((7, N), dtype=np.int8)
        for k in range(1, 7):
            cnt[k] = (votes == k).sum(axis=0)
        has = cnt[1:].sum(axis=0) > 0
        # prefer the centre sample on ties: small bonus
        cnt[cm[rr, cc].clip(0, 6), np.arange(N)] += 0
        cls_s = np.where(has, cnt[1:].argmax(axis=0) + 1, 0).astype(np.uint8)
        center_cls = cm[rr, cc]
        cls_s = np.where(center_cls > 0, center_cls, cls_s)  # centre pixel wins if valid
        facing = n @ FACING[v]
        valid = ok & has & vis[v] & (facing > 0.05)
        score = np.where(valid, facing, -2.0).astype(np.float32)
        better = score > best_score
        best_score[better] = score[better]
        cls_out[better] = cls_s[better]
        view_out[better] = vi
    return cls_out, view_out
