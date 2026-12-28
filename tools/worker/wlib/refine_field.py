"""Silhouette-driven refinement of a dense SDF against consistent target silhouettes.

Carve with the visual hull of the targets, grow deficit columns where the 3D model is close
(3D-EDT constrained); smooth carving / growing keeps the surface rounded.
"""
from __future__ import annotations

import time

import numpy as np
from scipy import ndimage

from . import targets

S = 3.7
H = 1850.0
SHAPES = {"front": (500, 254), "back": (500, 251), "left": (500, 136), "right": (500, 136)}
FINE = 0.5
DEFAULT_BLUR = 3.0


def _mask_sdf_px(msk):
    """Signed distance in pixels at pixel centers: negative inside; zero level midway between pixels."""
    out = ndimage.distance_transform_edt(~msk).astype(np.float32)
    inn = ndimage.distance_transform_edt(msk).astype(np.float32)
    sdf = out - inn
    return sdf - np.sign(sdf) * 0.5


def _bilinear(img, y, x):
    h, w = img.shape
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
    fx = (x - x0).astype(np.float32); fy = (y - y0).astype(np.float32)
    a = img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx
    b = img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx
    return a * (1 - fy) + b * fy


def ref_sdfs_2d(phi_shape, lo, h, masks=None):
    """Per-view SDF (mm) of the silhouette masks sampled on the cell grid: front/back (nx,nz), left/right (ny,nz)."""
    nx, ny, nz = phi_shape
    xs = (lo[0] + np.arange(nx)) * h
    ys = (lo[1] + np.arange(ny)) * h
    zs = (lo[2] + np.arange(nz)) * h
    out = {}
    for view in ("front", "back", "left", "right"):
        if masks is None:
            msk = np.asarray(Image.open(os.path.join(D, "refs", view + "_mask.png")).convert("L")) > 127
        else:
            msk = masks[view]
        sdf = _mask_sdf_px(msk) * S  # mm, at pixel centers
        hh, ww = msk.shape
        rows = (H - zs) / S
        if view == "front":
            cols_u = xs / S + 127.0; axis = 0
        elif view == "back":
            cols_u = 125.5 - xs / S; axis = 0
        elif view == "left":
            cols_u = ys / S + 68.0; axis = 1
        else:
            cols_u = 68.0 - ys / S; axis = 1
        yy = (rows - 0.5)[:, None]
        xx = (cols_u - 0.5)[None, :]
        vals = _bilinear(sdf, np.broadcast_to(yy, (nz, len(cols_u))), np.broadcast_to(xx, (nz, len(cols_u))))
        rows_f = (H - zs) / S
        cols_f = cols_u
        z_ok = (rows_f >= 0.0) & (rows_f <= hh)
        h_ok = (cols_f >= 0.0) & (cols_f <= ww)
        vals[~z_ok, :] = 50.0
        vals[:, ~h_ok] = 50.0
        out[view] = vals.T.astype(np.float32).copy()  # (nh, nz)
    return out


def fine_sdfs(phi_shape, lo, h, masks, verbose=False, blur=3.0, views=None):
    """Smooth per-view SDFs (mm) from the fine-grid target silhouettes S_x (front/back) and S_y (left/right).

    Only active (evidence-backed) views get an entry; missing axes are left unconstrained.
    """
    T, fines, masks = targets.build(masks, verbose=verbose, views=views)
    active = [v for v in ("front", "left", "right", "back") if v in T]
    Sx, Sy = fines["x"], fines["y"]

    def sdf2d(fine):
        out = ndimage.distance_transform_edt(~fine).astype(np.float32)
        inn = ndimage.distance_transform_edt(fine).astype(np.float32)
        s = out - inn
        s -= np.sign(s) * 0.5
        s *= np.float32(FINE)
        # the masks are pixel-quantised (3.7 mm treads/risers): a light blur turns the staircase
        # silhouette edge into a smooth ramp so the carved 3D surface has no terraces
        s = ndimage.gaussian_filter(s, sigma=float(blur), mode="nearest")
        return s.astype(np.float32)

    sx = sdf2d(Sx).T if Sx is not None else None  # (nz, nx_fine)
    sy = sdf2d(Sy).T if Sy is not None else None  # (nz, ny_fine)
    nx, ny, nz = phi_shape
    xs = (lo[0] + np.arange(nx)) * h
    ys = (lo[1] + np.arange(ny)) * h
    zs = (lo[2] + np.arange(nz)) * h

    def sample(s_t, hv, h0):
        # s_t indexed [z, h]; values at h0 + i*FINE, z at 0 + k*FINE
        u = (hv - h0) / FINE - 0.5
        v = zs / FINE - 0.5
        Hm = np.broadcast_to(u[None, :], (len(zs), len(hv)))
        Vm = np.broadcast_to(v[:, None], (len(zs), len(hv)))
        val = _bilinear(s_t, Vm, Hm)  # (nz, nh)
        h_ok = (hv >= h0) & (hv <= h0 + (s_t.shape[1] - 1) * FINE)
        z_ok = (zs >= 0.0) & (zs <= (s_t.shape[0] - 1) * FINE)
        val[~z_ok, :] = 50.0
        val[:, ~h_ok] = 50.0
        return val.T.astype(np.float32).copy()

    fx = sample(sx, xs, -480.0) if sx is not None else None
    fy = sample(sy, ys, -256.0) if sy is not None else None
    out = {}
    for v in active:
        out[v] = fx if v in ("front", "back") else fy
    return out


def hull_volume(sdfs, shape):
    """Intersection (max) of the view SDF planes of the active views only."""
    views = [v for v in ("front", "back", "left", "right") if v in sdfs]
    if not views:
        raise ValueError("hull_volume: no view SDFs")

    def plane(v):
        arr = sdfs[v]
        return arr[:, None, :] if v in ("front", "back") else arr[None, :, :]

    hull = np.broadcast_to(plane(views[0]), shape).astype(np.float32).copy()
    for v in views[1:]:
        np.maximum(hull, plane(v), out=hull)
    return hull


def grow_view(phi, axis, Dv, h, d3=None, pad_mm=4.0):
    """Add material in deficit silhouette columns, limited in depth to where the 3D model is close."""
    m = phi.min(axis=axis)
    occupied = m <= 0
    deficit = (Dv < -0.2) & ~occupied
    n_def = int(deficit.sum())
    if n_def == 0:
        return 0, 0.0, d3
    if d3 is None:
        inside = phi < 0
        d3 = ndimage.distance_transform_edt(~inside, sampling=h).astype(np.float32)
    d2, (iy, ix) = ndimage.distance_transform_edt(~occupied, sampling=h, return_indices=True)
    d_in = d2.astype(np.float32)
    Dv_masked = np.where(deficit, Dv, np.float32(1e6))
    lim = (d_in + np.float32(pad_mm))
    if axis == 1:
        add = np.maximum(Dv_masked[:, None, :], d3 - lim[:, None, :])
    else:
        add = np.maximum(Dv_masked[None, :, :], d3 - lim[None, :, :])
    np.minimum(phi, add, out=phi)
    del add
    maxw = float((-Dv[deficit]).max())
    return n_def, maxw, d3


def keep_main(phi, verbose=False):
    """Drop every solid component except the largest one (grow/repair can leave detached blobs)."""
    lab, n = ndimage.label(phi < 0)
    if n <= 1:
        return 0
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    main = int(sizes.argmax())
    bad = (phi < 0) & (lab != main)
    cnt = int(bad.sum())
    if cnt:
        phi[bad] = np.maximum(np.abs(phi[bad]), np.float32(0.5))
        if verbose:
            print(f"  removed {cnt} detached cells in {n - 1} pieces", flush=True)
    return cnt


def _smax(a, b, k):
    """Smooth max of two SDF-like arrays: >= max(a, b), rounds the crease where they meet over ~k mm."""
    if k <= 0:
        return np.maximum(a, b)
    d = a - b
    return (0.5 * (a + b + np.sqrt(d * d + k * k))).astype(np.float32)


def refine(phi, lo, h, masks, rounds=4, carve_tol=0.0, pad_mm=4.0, verbose=False, grow=True, sdfs=None,
           smax_k=0.0, blur=3.0, views=None, edt_each_round=False, cache=None):
    """Iterative silhouette refinement against the target silhouettes (active views only). Returns (phi, log).

    `cache` (optional dict) carries the 3D distance field `d3` between calls when the caller loops
    `rounds=1` for progress reporting, so the expensive 3D EDT is computed at most once.
    """
    shape = phi.shape
    if sdfs is None:
        sdfs = fine_sdfs(shape, lo, h, masks, blur=blur, views=views)
    active = [v for v in ("front", "left", "right", "back") if v in sdfs]
    hull = hull_volume(sdfs, shape)
    logs = []
    d3_cached = cache.get("d3") if cache is not None else None
    for rnd in range(rounds):
        t0 = time.time()
        # 1) carve: intersect with the visual hull (+ tolerance), soft so no hard crease appears
        phi = _smax(phi, hull + np.float32(carve_tol), smax_k)
        # 2) grow deficits (3D-EDT constrained) toward the active views only
        if grow:
            d3 = None if edt_each_round else d3_cached
            for view in active:
                axis = 1 if view in ("front", "back") else 0
                n_def, maxw, d3 = grow_view(phi, axis, sdfs[view], h, d3=d3, pad_mm=pad_mm)
                if verbose and n_def:
                    print(f"  round {rnd} {view}: deficit cells {n_def} maxw {maxw:.1f}mm", flush=True)
            d3_cached = d3
        # 3) carve again: trim growth that violates the other views' silhouettes
        phi = _smax(phi, hull + np.float32(carve_tol), smax_k)
        keep_main(phi, verbose=verbose)
        logs.append(round(time.time() - t0, 1))
        if verbose:
            print(f"  round {rnd} done in {logs[-1]}s; phi range [{phi.min():.1f},{phi.max():.1f}]", flush=True)
    if cache is not None:
        cache["d3"] = d3_cached
    return phi, logs
