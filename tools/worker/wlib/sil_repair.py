"""Pixel-exact silhouette repair: fill cell columns of missed pixels when the other three reference views allow it.

Only the run ends of the neighbour column's solid runs are copied (silhouettes are defined by run ends),
never whole runs or [t0, t1] spans - those produced long rods and silhouette sheets through hollow gaps.
"""
from __future__ import annotations

import time

import numpy as np
from scipy import ndimage

from . import residuals

S = 3.7
H = 1850.0
VIEWS = ("front", "back", "left", "right")
# per view: depth axis (1 = y for front/back, 0 = x for left/right); horizontal axis of the cell grid
DEPTH_AXIS = {"front": 1, "back": 1, "left": 0, "right": 0}


def view_rc(view, pts):
    """World points → (row, col) float pixel coordinates per view (pixel centers at +0.5)."""
    x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]
    row = (H - z) / S
    if view == "front":
        col = x / S + 127.0
    elif view == "back":
        col = 125.5 - x / S
    elif view == "left":
        col = y / S + 68.0
    else:
        col = 68.0 - y / S
    return row, col


def inside_mask(view, pts, mask):
    """pts (..., 3) world mm → bool inside the 2D mask of `view` (nearest pixel)."""
    row, col = view_rc(view, pts)
    hh, ww = mask.shape
    r = np.floor(row).astype(np.int64)
    c = np.floor(col).astype(np.int64)
    ok = (r >= 0) & (r < hh) & (c >= 0) & (c < ww)
    out = np.zeros(row.shape, dtype=bool)
    out[ok] = mask[r[ok], c[ok]]
    return out


OPPOSITE = {"front": "back", "back": "front", "left": "right", "right": "left"}


def _active_views(masks, views):
    if views is None:
        return tuple(v for v in VIEWS if v in masks)
    return tuple(v for v in VIEWS if v in views and v in masks)


def sweep(phi, lo, h, masks, verbose=True, value=-1.2, relaxed=None, views=None):
    """One repair sweep over the active views. Returns number of added cells."""
    shape = phi.shape
    nx, ny, nz = shape
    if relaxed is None:
        relaxed = masks
    active = _active_views(masks, views)
    added_total = 0
    for view in active:
        axis = DEPTH_AXIS[view]  # depth axis
        nh_axis = 1 - axis  # the horizontal in-plane axis (x for front/back, y for left/right)
        mm = residuals.model_mask(phi, lo, h, view)
        rm = masks[view]
        miss = rm & ~mm
        if not miss.any():
            continue
        hh, ww = rm.shape
        rows, cols = np.nonzero(miss)
        z = H - (rows + 0.5) * S
        if view == "front":
            hc = (cols + 0.5 - 127.0) * S
        elif view == "back":
            hc = (125.5 - (cols + 0.5)) * S
        elif view == "left":
            hc = (cols + 0.5 - 68.0) * S
        else:
            hc = (68.0 - (cols + 0.5)) * S
        ih = np.rint(hc / h).astype(np.int64) - lo[nh_axis]
        iz = np.rint(z / h).astype(np.int64) - lo[2]
        ok = (ih >= 0) & (ih < shape[nh_axis]) & (iz >= 0) & (iz < nz)
        ih, iz = ih[ok], iz[ok]
        # unique columns
        cols_key = np.unique(ih * nz + iz)
        ih = cols_key // nz
        iz = cols_key % nz
        # model silhouette and depth extents (2D over the view plane)
        if axis == 1:
            m = phi.min(axis=1)  # (nx, nz)
        else:
            m = phi.min(axis=0)  # (ny, nz)
        occupied = m <= 0
        if not occupied.any():
            continue
        inside = phi < 0
        n_depth = shape[axis]
        # nearest occupied column (in the view plane) of every missed column
        _, (iy, ix) = ndimage.distance_transform_edt(~occupied, return_indices=True)
        nbr_ih = iy[ih, iz].astype(np.int64)
        nbr_iz = ix[ih, iz].astype(np.int64)
        # world coordinates of the candidate cells: columns × depth
        t = np.arange(n_depth, dtype=np.int64)
        if axis == 1:
            wx = ((lo[0] + ih) * h)[:, None].repeat(n_depth, axis=1)
            wy = ((lo[1] + t) * h)[None, :].repeat(len(ih), axis=0)
            wz = ((lo[2] + iz) * h)[:, None].repeat(n_depth, axis=1)
            nbr_solid = inside[nbr_ih[:, None], t[None, :], nbr_iz[:, None]]
        else:
            wx = ((lo[0] + t) * h)[None, :].repeat(len(ih), axis=0)
            wy = ((lo[1] + ih) * h)[:, None].repeat(n_depth, axis=1)
            wz = ((lo[2] + iz) * h)[:, None].repeat(n_depth, axis=1)
            nbr_solid = inside[t[None, :], nbr_ih[:, None], nbr_iz[:, None]]
        # copy only the RUN ENDS (cells within `edge_k` of a run boundary) of the neighbour column's solid
        # runs: silhouettes are defined by run ends, and copying whole runs/copied [t0,t1] spans produced
        # long rods and silhouette sheets through the hollow gaps (coat tails behind legs)
        edge_k = 2
        edge = nbr_solid.copy()
        edge[:, 1:] &= nbr_solid[:, :-1]
        edge[:, :-1] &= nbr_solid[:, 1:]
        nbr_dil = edge.copy()
        for _ in range(edge_k):
            nxt = nbr_dil.copy()
            nxt[:, 1:] |= nbr_dil[:, :-1]
            nxt[:, :-1] |= nbr_dil[:, 1:]
            nbr_dil = nxt & nbr_solid
        # also keep a 1-cell layer just outside the run ends (closes the surface against the neighbour)
        out_dil = np.zeros_like(nbr_solid)
        out_dil[:, 1:] |= nbr_dil[:, :-1]
        out_dil[:, :-1] |= nbr_dil[:, 1:]
        nbr_dil |= out_dil
        pts = np.stack([wx, wy, wz], axis=2)
        allowed = np.ones((len(ih), n_depth), dtype=bool)
        for other in active:
            if other == view:
                continue
            am = relaxed[other] if other == OPPOSITE[view] else masks[other]
            allowed &= inside_mask(other, pts, am)
        sel = allowed & nbr_dil
        strict_ok = sel.any(axis=1)

        # add cells
        if axis == 1:
            sub = phi[ih[:, None], np.arange(n_depth)[None, :], iz[:, None]]
            upd = sel & (sub > value)
            cnt = int(upd.sum())
            if cnt:
                phi[ih[:, None].repeat(n_depth, axis=1)[upd], np.arange(n_depth)[None, :].repeat(len(ih), axis=0)[upd], iz[:, None].repeat(n_depth, axis=1)[upd]] = value
        else:
            sub = phi[np.arange(n_depth)[None, :], ih[:, None], iz[:, None]]
            upd = sel & (sub > value)
            cnt = int(upd.sum())
            if cnt:
                phi[np.arange(n_depth)[None, :].repeat(len(ih), axis=0)[upd], ih[:, None].repeat(n_depth, axis=1)[upd], iz[:, None].repeat(n_depth, axis=1)[upd]] = value
        added_total += cnt
        if verbose:
            print(f"  {view}: miss cols {len(ih)} (px {int(miss.sum())}); added cells {cnt}; strict fallback cols {int((~strict_ok).sum())}", flush=True)
    return added_total


def drop_floating(phi, before_inside, added_value=-1.2, verbose=True):
    """Revert repair cells that ended up in a solid component not connected to the pre-repair body."""
    added = (phi < 0) & ~before_inside
    if not added.any():
        return 0
    lab, n = ndimage.label(phi < 0)
    if n <= 1:
        return 0
    labs = lab[before_inside]
    main = np.bincount(labs[labs > 0]).argmax() if (labs > 0).any() else 0
    bad = added & (lab != main)
    cnt = int(bad.sum())
    if cnt:
        phi[bad] = -added_value
    if verbose and cnt:
        print(f"  dropped {cnt} floating repair cells", flush=True)
    return cnt


def repair(phi, lo, h, masks, sweeps=6, verbose=True, relax_px=0, views=None):
    active = _active_views(masks, views)
    relaxed = {v: masks[v] for v in active}
    if relax_px > 0:
        for v in active:
            relaxed[v] = ndimage.binary_dilation(np.asarray(masks[v]), iterations=relax_px)
    for s in range(sweeps):
        t0 = time.time()
        before = phi < 0
        added = sweep(phi, lo, h, masks, verbose=verbose, relaxed=relaxed, views=active)
        added -= drop_floating(phi, before, verbose=verbose)
        r = residuals.report((phi, lo, h), masks, views=active)
        if verbose:
            print(f" sweep {s}: added {added}; " + " ".join(f"{v}={r[v]['iou']:.4f}(miss {r[v]['miss']}, extra {r[v]['extra']})" for v in active) + f"  [{time.time()-t0:.1f}s]", flush=True)
        if added == 0:
            break
    return phi
