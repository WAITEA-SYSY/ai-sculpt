"""Build mutually consistent target silhouettes from the observed reference views.

Only views present in `masks` (optionally restricted by `views`) constrain the targets: a missing view
leaves its direction unconstrained instead of being filled with an invented silhouette. When both views
of a mirror pair (front/back or left/right) are observed the usual max-min IoU compromise is used; when
only one view of the pair is observed its fine-plane silhouette is taken directly.
"""
from __future__ import annotations

import numpy as np

S = 3.7
H = 1850.0
VIEWS = ("front", "left", "right", "back")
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


def _compromise_x(mf, mb):
    hc, z = fine_grid("x")
    F = sample_fine(mf, "front", hc, z)
    B = sample_fine(mb, "back", hc, z)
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
            iou_f = (Tf & mf).sum() / (Tf | mf).sum()
            iou_b = (Tb & mb).sum() / (Tb | mb).sum()
            score = min(iou_f, iou_b)
            if best is None or score > best[0]:
                best = (score, tf, tb, float(iou_f), float(iou_b), float((iou_f + iou_b) / 2))
    _, tf, tb, _, _, _ = best
    Sx = common | (fonly & (hf < tf)) | (bonly & (hb < tb))
    return Sx, best


def _compromise_y(ml, mr):
    hc, z = fine_grid("y")
    L = sample_fine(ml, "left", hc, z)
    R = sample_fine(mr, "right", hc, z)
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
            iou_l = (Tl & ml).sum() / (Tl | ml).sum()
            iou_r = (Tr & mr).sum() / (Tr | mr).sum()
            score = min(iou_l, iou_r)
            if besty is None or score > besty[0]:
                besty = (score, tl, tr, float(iou_l), float(iou_r), float((iou_l + iou_r) / 2))
    _, tl, tr, _, _, _ = besty
    Sy = common_y | (lonly & (hl < tl)) | (ronly & (hr < tr))
    return Sy, besty


def build(masks, verbose=False, views=None):
    """masks: view -> bool canonical mask. views: optional active subset (default: keys of masks).

    Returns (T, {"x": Sx or None, "y": Sy or None}, masks); T has entries only for active views.
    `x`/`y` are the fine-grid silhouettes (shared by front/back and left/right respectively).
    """
    masks = {v: np.asarray(masks[v], dtype=bool) for v in SHAPES if v in masks}
    active = tuple(v for v in VIEWS if v in masks) if views is None else tuple(v for v in VIEWS if v in views and v in masks)
    if not active:
        raise ValueError("targets.build: no active views")
    Sx = Sy = None
    if "front" in active and "back" in active:
        Sx, best = _compromise_x(masks["front"], masks["back"])
        if verbose:
            print("x-plane best compromise (max min IoU):", best, flush=True)
    elif "front" in active:
        Sx = sample_fine(masks["front"], "front", *fine_grid("x"))
    elif "back" in active:
        Sx = sample_fine(masks["back"], "back", *fine_grid("x"))

    if "left" in active and "right" in active:
        Sy, besty = _compromise_y(masks["left"], masks["right"])
        if verbose:
            print("y-plane best compromise (max min IoU):", besty, flush=True)
    elif "left" in active:
        Sy = sample_fine(masks["left"], "left", *fine_grid("y"))
    elif "right" in active:
        Sy = sample_fine(masks["right"], "right", *fine_grid("y"))

    T = {}
    if Sx is not None:
        for v in ("front", "back"):
            if v in active:
                T[v] = sample_view(Sx, "x", v)
    if Sy is not None:
        for v in ("left", "right"):
            if v in active:
                T[v] = sample_view(Sy, "y", v)
    if verbose:
        for v in active:
            iou = (T[v] & masks[v]).sum() / (T[v] | masks[v]).sum()
            print(f"  T_{v}: px {int(T[v].sum())} vs raw ref IoU {iou:.4f} "
                  f"(miss {int((masks[v] & ~T[v]).sum())}, extra {int((T[v] & ~masks[v]).sum())})")
    return T, {"x": Sx, "y": Sy}, masks
