"""Per-view silhouette residual diagnostics computed directly from a .field dense grid."""
from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image

from . import field_io

S = 3.7
H = 1850.0
VIEWS = ("front", "left", "right", "back")
SHAPES = {"front": (500, 254), "back": (500, 251), "left": (500, 136), "right": (500, 136)}


def model_mask(phi, lo, h, view):
    """Nearest-cell ray-occupancy silhouette at the reference pixel grid."""
    hh, ww = SHAPES[view]
    cols = np.arange(ww) + 0.5
    rows = np.arange(hh) + 0.5
    z = H - rows * S
    if view == "front":
        hcoord = (cols - 127.0) * S; axis = 0
    elif view == "back":
        hcoord = (125.5 - cols) * S; axis = 0
    elif view == "left":
        hcoord = (cols - 68.0) * S; axis = 1
    else:
        hcoord = (68.0 - cols) * S; axis = 1
    ih = np.rint(hcoord / h).astype(int) - lo[axis]
    iz = np.rint(z / h).astype(int) - lo[2]
    okh = (ih >= 0) & (ih < phi.shape[axis]); okz = (iz >= 0) & (iz < phi.shape[2])
    # occupancy projected along the remaining horizontal axis (y for front/back, x for left/right)
    occ = (phi < 0).any(axis=1 if axis == 0 else 0)  # (nh, nz)
    m = np.zeros((hh, ww), dtype=bool)
    ih_c = np.clip(ih, 0, occ.shape[0] - 1); iz_c = np.clip(iz, 0, occ.shape[1] - 1)
    rb = np.nonzero(okz)[0]; ca = np.nonzero(okh)[0]
    m[rb[:, None], ca[None, :]] = occ[ih_c[ca][None, :], iz_c[rb][:, None]]
    return m


def runs(row):
    out, s = [], None
    for i, v in enumerate(row):
        if v and s is None:
            s = i
        elif not v and s is not None:
            out.append((s, i - 1)); s = None
    if s is not None:
        out.append((s, len(row) - 1))
    return out


def to_mm(view, rr):
    res = []
    for a, b in rr:
        if view == "front":
            lo_, hi_ = (a - 127.0) * S, (b + 1 - 127.0) * S
        elif view == "back":
            lo_, hi_ = (125.5 - (b + 1)) * S, (125.5 - a) * S
        elif view == "left":
            lo_, hi_ = (a - 68.0) * S, (b + 1 - 68.0) * S
        else:
            lo_, hi_ = (68.0 - (b + 1)) * S, (68.0 - a) * S
        res.append((round(lo_), round(hi_)))
    return res


def fmt(rr):
    return " ".join(f"{a}..{b}" for a, b in rr) or "-"


def report(field_or_phi_lo, masks, views=VIEWS, step=6, top=10, verbose=False):
    if isinstance(field_or_phi_lo, str):
        fld = field_io.read_field(field_or_phi_lo)
        phi, _, lo = field_io.dense_from_field(fld, pad=0)
        h = fld["h"]
    else:
        phi, lo, h = field_or_phi_lo
    res = {}
    for v in views:
        mm = model_mask(phi, lo, h, v)
        rm = masks[v]
        iou = float((mm & rm).sum()) / float((mm | rm).sum())
        miss = rm & ~mm; extra = mm & ~rm
        res[v] = {"iou": iou, "miss": int(miss.sum()), "extra": int(extra.sum())}
        if verbose:
            print(f"== {v}: IoU {iou:.4f}  miss {int(miss.sum())}  extra {int(extra.sum())}")
            diff = mm ^ rm
            bands = {}
            for y in range(diff.shape[0]):
                n = int(diff[y].sum())
                if n:
                    b = y // step
                    e = bands.setdefault(b, [0, 0, 0])
                    e[0] += n; e[1] += int(miss[y].sum()); e[2] += int(extra[y].sum())
            for b, (tot, ms, ex) in sorted(sorted(bands.items(), key=lambda kv: -kv[1][0])[:top]):
                y = min(b * step + step // 2, diff.shape[0] - 1)
                z = H - (y + 1) * S
                print(f"  z={z:4.0f} (y={y:3d}) diff={tot:4d} miss={ms:4d} extra={ex:4d}")
                print(f"      ref: {fmt(to_mm(v, runs(rm[y])))}")
                print(f"      mod: {fmt(to_mm(v, runs(mm[y])))}")
    return res
