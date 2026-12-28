"""Build mutually consistent target silhouettes from the (slightly inconsistent) 4 reference views."""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np
from PIL import Image

S = 3.7
H = 1850.0
SHAPES = {"front": (500, 254), "back": (500, 251), "left": (500, 136), "right": (500, 136)}


def fine_grid(axis):
    """Fine world grid for the x-plane (front/back) or y-plane (left/right)."""
    if axis == "x":
        hc = np.arange(-480.0, 480.0 + 0.25, 0.5)  # world x
    else:
        hc = np.arange(-256.0, 256.0 + 0.25, 0.5)  # world y
    z = np.arange(0.0, 1850.0 + 0.25, 0.5)
    return hc, z


def sample_fine(mask, view, hc, z):
    """Sample a view mask on the fine (hcoord, z) world grid; outside the image counts as outside."""
    hh, ww = mask.shape
    HC, Z = np.meshgrid(hc, z, indexing="ij")  # (nh, nz)
    row = (H - Z) / S
    if view == "front":
        col = HC / S + 127.0
    elif view == "back":
        col = 125.5 - HC / S
    elif view == "left":
        col = HC / S + 68.0
    else:
        col = 68.0 - HC / S
    r = np.floor(row + 1e-9).astype(int)
    c = np.floor(col + 1e-9).astype(int)
    ok = (r >= 0) & (r < hh) & (c >= 0) & (c < ww)
    out = np.zeros(HC.shape, dtype=bool)
    out[ok] = mask[r[ok], c[ok]]
    return out


def sample_view(fine, axis, view):
    """Sample a fine-plane silhouette at the pixel centers of a view."""
    hh, ww = SHAPES[view]
    cols = np.arange(ww) + 0.5
    rows = np.arange(hh) + 0.5
    z = H - rows * S
    if view == "front":
        hc = (cols - 127.0) * S
    elif view == "back":
        hc = (125.5 - cols) * S
    elif view == "left":
        hc = (cols - 68.0) * S
    else:
        hc = (68.0 - cols) * S
    hc0 = -480.0 if axis == "x" else -256.0
    ic = np.rint((hc - hc0) / 0.5).astype(int)
    iz = np.rint(z / 0.5).astype(int)
    okc = (ic >= 0) & (ic < fine.shape[0]); okz = (iz >= 0) & (iz < fine.shape[1])
    out = np.zeros((hh, ww), dtype=bool)
    rb = np.nonzero(okz)[0]; cb = np.nonzero(okc)[0]
    # fine[horizontal, z] → image [row(z), col(horizontal)]
    out[rb[:, None], cb[None, :]] = fine[ic[cb][None, :], iz[rb][:, None]]
    return out


def hash01(shape, seed):
    rng = np.random.default_rng(seed)
    return rng.random(shape, dtype=np.float32)


def build(masks, verbose=False):
    masks = {v: np.asarray(masks[v], dtype=bool) for v in SHAPES}
    # ---------- x plane: front vs back
    hc, z = fine_grid("x")
    F = sample_fine(masks["front"], "front", hc, z)
    B = sample_fine(masks["back"], "back", hc, z)
    common = F & B
    fonly = F & ~B
    bonly = B & ~F
    hf = hash01(F.shape, 11)
    hb = hash01(B.shape, 12)
    best = None
    for tf in (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0):
        for tb in (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0):
            Sx = common | (fonly & (hf < tf)) | (bonly & (hb < tb))
            Tf = sample_view(Sx, "x", "front")
            Tb = sample_view(Sx, "x", "back")
            Fm, Bm = masks["front"], masks["back"]
            iou_f = (Tf & Fm).sum() / (Tf | Fm).sum()
            iou_b = (Tb & Bm).sum() / (Tb | Bm).sum()
            score = min(iou_f, iou_b)
            if best is None or score > best[0]:
                best = (score, tf, tb, float(iou_f), float(iou_b), float((iou_f + iou_b) / 2))
    if verbose:
        print("x-plane best compromise (max min IoU):", best, flush=True)
    _, tf, tb, _, _, _ = best
    Sx = common | (fonly & (hf < tf)) | (bonly & (hb < tb))

    # ---------- y plane: left vs right
    hc, z = fine_grid("y")
    L = sample_fine(masks["left"], "left", hc, z)
    R = sample_fine(masks["right"], "right", hc, z)
    common_y = L & R
    lonly = L & ~R
    ronly = R & ~L
    hl = hash01(L.shape, 21)
    hr = hash01(L.shape, 22)
    besty = None
    for tl in (0.0, 0.25, 0.5, 0.75, 1.0):
        for tr in (0.0, 0.25, 0.5, 0.75, 1.0):
            Sy = common_y | (lonly & (hl < tl)) | (ronly & (hr < tr))
            Tl = sample_view(Sy, "y", "left")
            Tr = sample_view(Sy, "y", "right")
            Lm, Rm = masks["left"], masks["right"]
            iou_l = (Tl & Lm).sum() / (Tl | Lm).sum()
            iou_r = (Tr & Rm).sum() / (Tr | Rm).sum()
            score = min(iou_l, iou_r)
            if besty is None or score > besty[0]:
                besty = (score, tl, tr, float(iou_l), float(iou_r), float((iou_l + iou_r) / 2))
    if verbose:
        print("y-plane best compromise (max min IoU):", besty)
    _, tl, tr, _, _, _ = besty
    Sy = common_y | (lonly & (hl < tl)) | (ronly & (hr < tr))

    T = {
        "front": sample_view(Sx, "x", "front"),
        "back": sample_view(Sx, "x", "back"),
        "left": sample_view(Sy, "y", "left"),
        "right": sample_view(Sy, "y", "right"),
    }
    for v in T:
        iou = (T[v] & masks[v]).sum() / (T[v] | masks[v]).sum()
        if verbose:
            print(f"  T_{v}: px {int(T[v].sum())} vs raw ref IoU {iou:.4f} (miss {int((masks[v] & ~T[v]).sum())}, extra {int((T[v] & ~masks[v]).sum())})")
    # realizability check: every T pixel must have some inside depth in the other plane
    # (x-plane pixel at (x,z) needs row z of Sy non-empty; y-plane similar)
    return T, {"x": Sx, "y": Sy}, masks
