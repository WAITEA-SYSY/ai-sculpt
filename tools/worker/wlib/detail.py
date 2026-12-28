"""M4 close-up detail: head crop generation, alignment to the main model and a local h=1 patch.

A close-up photo (`role="detail"`, `group="closeup"`) is cropped to the head region (top share of
the subject bbox), generated with the same Hunyuan3D-2mv model in the same model load as the main
views, aligned to the main model in the canonical front sheet (silhouette IoU + head depth from the
main field) and voxelised into a local **h = 1 mm** field patch. The patch is grafted into the main
dense field with a smooth spatial weight (feather at the bottom and lateral edges) and written as a
separate local `.field` in the same region table/styles.
"""
from __future__ import annotations

import time

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from . import exact_sdf, mesh_fields, raster

# share of the subject bbox kept for the head crop (cap top .. chin/neck + a bit of collar)
HEAD_CROP_BAND = 0.42
# margin around the head bbox inside the square crop, as a share of the band height
HEAD_CROP_MARGIN = 0.08
# local patch cell size, mm
PATCH_H = 1.0
# minimum depth/height ratio of a generated head mesh; flatter ones are 2D reliefs and are rejected
MIN_DEPTH_RATIO = 0.12
# minimum side-sheet silhouette IoU after depth alignment (a real 3D head fits the side profile far better)
MIN_SIDE_IOU = 0.10
# voxelisation of the crop: orientation world = (x, -z, y) (single-view 2mv output convention)
ORIENT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])


def make_head_crop(cutout):
    """Square RGBA head crop of a waist-up close-up cutout (subject bbox top band + margin).

    Returns `(crop_image, info)`: the crop is square and the head is centred horizontally; the
    alpha channel is preserved. Raises ValueError when the cutout has too little alpha.
    """
    a = np.asarray(cutout)[..., 3] > 16 if cutout.mode == "RGBA" else np.asarray(cutout.convert("RGBA"))[..., 3] > 16
    ys, xs = np.where(a)
    if len(xs) < 100:
        raise ValueError("close-up cutout is empty")
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    subj_h = y1 - y0
    band_h = max(8, int(HEAD_CROP_BAND * subj_h))
    hb = y0 + band_h
    top_h = max(4, int(0.22 * subj_h))
    bys, bxs = np.where(a[y0:min(y1, y0 + top_h), :])
    if len(bxs) < 20:
        bxs = xs
    hx0, hx1 = int(bxs.min()), int(bxs.max()) + 1
    head_w = hx1 - hx0
    cx = (hx0 + hx1) // 2
    side = int(max(band_h, head_w) * (1.0 + 2.0 * HEAD_CROP_MARGIN))
    side = max(side, 32)
    bx0 = cx - side // 2
    by0 = y0 - int(HEAD_CROP_MARGIN * band_h)
    crop = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    src = cutout.crop((max(0, bx0), max(0, by0), min(cutout.width, bx0 + side), min(cutout.height, by0 + side)))
    crop.paste(src, (max(0, -bx0), max(0, -by0)), src)
    info = {"subject_bbox": [x0, y0, x1, y1], "head_band_px": band_h, "head_width_px": head_w,
            "crop_box": [bx0, by0, side, side], "crop_size": list(crop.size)}
    return crop, info


def _dilate(mask, it=1):
    m = mask.copy()
    for _ in range(it):
        d = m.copy()
        d[1:] |= m[:-1]
        d[:-1] |= m[1:]
        d[:, 1:] |= m[:, :-1]
        d[:, :-1] |= m[:, 1:]
        m = d
    return m


def _sheet_splat(P, shape, dilate=1):
    """Project world points into the canonical front sheet (pixel = floor(col), floor(row))."""
    hh, ww = shape
    x, z = P[:, 0], P[:, 2]
    col = np.floor(x / raster.S + ww * 0.5).astype(np.int32)
    row = np.floor((raster.H - z) / raster.S).astype(np.int32)
    m = np.zeros((hh, ww), dtype=bool)
    ok = (col >= 0) & (col < ww) & (row >= 0) & (row < hh)
    m[row[ok], col[ok]] = True
    return _dilate(m, dilate) if dilate else m


def align_head_mesh(V, F, phi_main, lo_main, h_main, front_mask, side_mask=None, workers=4, verbose=False):
    """Align a generated head/bust mesh to the main model.

    * orientation: single-view 2mv convention `world = (x, -z, y)`, then centred in x/y with the
      bottom at z = 0;
    * uniform scale and x/z shift: pattern search maximising the front-sheet silhouette IoU against
      the main model's front mask inside the row window covered by the mesh (top of the model);
    * depth (y): the mesh y-centre is placed on the main model's head-region y-centre; the y scale
      is fitted to the main head depth span (clamped 0.75..1.35) so the side silhouette stays close.

    Returns `(Vw, Fw, info)`.
    """
    t0 = time.time()
    V = np.asarray(V, dtype=np.float64)
    V0 = V @ ORIENT.T
    V0 = V0 - np.array([(V0[:, 0].min() + V0[:, 0].max()) / 2.0,
                        (V0[:, 1].min() + V0[:, 1].max()) / 2.0,
                        V0[:, 2].min()])
    ext = V0.max(axis=0) - V0.min(axis=0)
    hz = float(ext[2])
    if hz <= 1e-9:
        raise ValueError("head mesh has zero height")
    # a single-view 2mv generation of a near-square crop can collapse into a flat relief (almost no
    # depth). Such a patch would replace the 3D head with a thin plate — reject it before alignment.
    depth_ratio = float(ext[1]) / hz
    if depth_ratio < MIN_DEPTH_RATIO:
        raise ValueError(
            f"head mesh is too flat to graft: depth/height {depth_ratio:.3f} < {MIN_DEPTH_RATIO:.2f} "
            f"(2D-relief generation from the close-up crop); main model kept as is"
        )
    # main model front window and top
    rows = np.where(front_mask.any(axis=1))[0]
    if len(rows) == 0:
        raise ValueError("main front mask is empty")
    r_top = int(rows[0])
    z_top = raster.H - (r_top + 0.5) * raster.S
    model_h = (int(rows[-1]) - r_top + 1) * raster.S
    # main head region in 3D: top 24 % of the model, near its horizontal centre
    hh, ww = front_mask.shape
    top_rows = slice(r_top, r_top + max(4, int(0.20 * (rows[-1] - r_top + 1))))
    cols = np.where(front_mask[top_rows].any(axis=0))[0]
    x_c = (float(cols.mean()) + 0.5 - ww * 0.5) * raster.S
    lo_m = np.asarray(lo_main, dtype=np.int64)
    surf = np.abs(phi_main) <= 1.5 * h_main
    sidx = np.argwhere(surf)
    spts = (sidx + lo_m) * h_main
    reg = (spts[:, 2] > z_top - 0.30 * model_h) & (np.abs(spts[:, 0] - x_c) < 0.14 * model_h)
    if reg.sum() > 100:
        y_c = float(np.median(spts[reg, 1]))
        y_span = float(np.percentile(spts[reg, 1], 97) - np.percentile(spts[reg, 1], 3))
    else:
        y_c = 0.0
        y_span = 0.20 * model_h
    # sampled surface points for the silhouette objective
    mesh = mesh_fields.trimesh.Trimesh(V0, F, process=False)
    n_s = 70_000
    P, _ = mesh_fields.trimesh.sample.sample_surface(mesh, n_s, seed=5)
    P = np.asarray(P, dtype=np.float64)

    def score(s, tx, tz):
        zmin = tz
        zmax = tz + hz * s
        r0 = max(0, int(np.floor((raster.H - zmax) / raster.S)) - 2)
        r1 = min(front_mask.shape[0], int(np.ceil((raster.H - zmin) / raster.S)) + 3)
        if r1 - r0 < 4:
            return 0.0
        Q = P * s
        Q[:, 0] += tx
        Q[:, 2] += tz
        m = _sheet_splat(Q, front_mask.shape, dilate=1)
        a = m[r0:r1]
        b = front_mask[r0:r1]
        u = int((a | b).sum())
        return float((a & b).sum()) / u if u else 0.0

    best = (-1.0, 0.14 * model_h / hz, x_c, z_top - 0.14 * model_h)
    # scale initialisations: head/bust height as a share of the model height
    hz_norm = hz
    for frac in (0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24):
        height = frac * model_h
        s = height / hz_norm
        tz0 = z_top - height
        for dtx in (-16.0, -8.0, 0.0, 8.0, 16.0):
            for dtz in (-12.0, 0.0, 12.0):
                sc = score(s, x_c + dtx, tz0 + dtz)
                if sc > best[0]:
                    best = (sc, s, x_c + dtx, tz0 + dtz)
    sc_b, s_b, tx_b, tz_b = best
    # pattern search refinement (shifts then scale)
    for step in (6.0, 3.0, 1.5):
        improved = True
        it = 0
        while improved and it < 6:
            improved = False
            it += 1
            for dtx, dtz in ((step, 0), (-step, 0), (0, step), (0, -step), (step, step), (-step, -step), (step, -step), (-step, step)):
                sc = score(s_b, tx_b + dtx, tz_b + dtz)
                if sc > sc_b + 1e-5:
                    sc_b, tx_b, tz_b = sc, tx_b + dtx, tz_b + dtz
                    improved = True
        for rel in (0.03, -0.03, 0.015, -0.015):
            sc = score(s_b * (1.0 + rel), tx_b, tz_b)
            if sc > sc_b + 1e-5:
                sc_b, s_b = sc, s_b * (1.0 + rel)
    # depth (y): fit y scale + y shift to the main model's side silhouette (left sheet) in the
    # same row window; without a side mask fall back to the main head depth span / centre.
    ey = float(ext[1])
    sy = s_b
    if ey > 1e-6 and y_span > 1.0:
        sy = float(np.clip(y_span / (ey * s_b), 0.75, 1.35)) * s_b
    ty = y_c
    side_iou = None
    if side_mask is not None and ey > 1e-6:
        shh, sww = side_mask.shape
        zmin_b = tz_b
        zmax_b = tz_b + hz * s_b
        r0s = max(0, int(np.floor((raster.H - zmax_b) / raster.S)) - 2)
        r1s = min(shh, int(np.ceil((raster.H - zmin_b) / raster.S)) + 3)

        def sscore(sy_, ty_):
            if r1s - r0s < 4:
                return 0.0
            Q = P * np.array([s_b, sy_, s_b])
            Q[:, 0] += tx_b
            Q[:, 1] += ty_
            Q[:, 2] += tz_b
            col = np.floor(Q[:, 1] / raster.S + sww * 0.5).astype(np.int32)
            row = np.floor((raster.H - Q[:, 2]) / raster.S).astype(np.int32)
            m = np.zeros((shh, sww), dtype=bool)
            ok = (col >= 0) & (col < sww) & (row >= 0) & (row < shh)
            m[row[ok], col[ok]] = True
            m = _dilate(m, 1)
            a = m[r0s:r1s]
            b = side_mask[r0s:r1s]
            u = int((a | b).sum())
            return float((a & b).sum()) / u if u else 0.0

        # y scale is capped at 1.6 x the uniform scale (a single front photo under-estimates the
        # depth somewhat, but stretching further flattens the face profile); y shift is fitted
        # against the side sheet in the mesh row window
        sbest = (-1.0, sy, ty)
        for k in (0.9, 1.0, 1.15, 1.3, 1.45, 1.6):
            sy0 = s_b * k
            for dty in (-48.0, -32.0, -16.0, 0.0, 16.0, 32.0, 48.0):
                sc = sscore(sy0, y_c + dty)
                if sc > sbest[0]:
                    sbest = (sc, sy0, y_c + dty)
        sc_s, sy, ty = sbest
        for step_y in (8.0, 4.0, 2.0):
            improved = True
            it = 0
            while improved and it < 5:
                improved = False
                it += 1
                for dty in (step_y, -step_y):
                    sc = sscore(sy, ty + dty)
                    if sc > sc_s + 1e-5:
                        sc_s, ty = sc, ty + dty
                        improved = True
        side_iou = round(float(sc_s), 4)
        if sc_s < MIN_SIDE_IOU:
            raise ValueError(
                f"head alignment failed: side silhouette IoU {sc_s:.3f} < {MIN_SIDE_IOU:.2f} "
                f"(the generated head does not match the main model side profile); main model kept as is"
            )
    Vw = np.empty_like(V0)
    Vw[:, 0] = V0[:, 0] * s_b + tx_b
    Vw[:, 1] = V0[:, 1] * sy + ty
    Vw[:, 2] = V0[:, 2] * s_b + tz_b
    info = {
        "front_iou": round(float(sc_b), 4), "side_iou": side_iou, "scale": round(float(s_b), 6), "scale_y": round(float(sy), 6),
        "shift_mm": [round(float(tx_b), 2), round(float(ty), 2), round(float(tz_b), 2)],
        "mesh_bounds_mm": [np.round(Vw.min(axis=0), 1).tolist(), np.round(Vw.max(axis=0), 1).tolist()],
        "main_head": {"z_top": round(float(z_top), 1), "model_h": round(float(model_h), 1),
                      "x_c": round(float(x_c), 1), "y_c": round(float(y_c), 1), "y_span": round(float(y_span), 1)},
        "seconds": round(time.time() - t0, 2),
    }
    if verbose:
        print("detail align:", info, flush=True)
    return Vw, np.asarray(F, dtype=np.int64), info


def build_patch(Vw, Fw, pad_mm=10.0, band_mm=5.0, workers=8, emit=None):
    """Local h = PATCH_H dense SDF patch around the aligned head mesh (EDT + exact band)."""
    t0 = time.time()
    lo = np.floor((Vw.min(axis=0) - pad_mm) / PATCH_H).astype(np.int64)
    hi = np.ceil((Vw.max(axis=0) + pad_mm) / PATCH_H).astype(np.int64) + 1
    if emit:
        emit("detail", 0.1, f"local h={PATCH_H:g} patch {tuple((hi - lo).tolist())} cells")
    phi_p = mesh_fields.edt_field(Vw, Fw, PATCH_H, lo, hi)
    phi_p, einfo = exact_sdf.exact_band(phi_p, lo, PATCH_H, Vw, Fw, band_mm=band_mm, workers=workers, emit=None)
    info = {"h_mm": PATCH_H, "lo": lo.tolist(), "shape": [int(v) for v in phi_p.shape],
            "bounds_mm": [np.round(lo * PATCH_H, 1).tolist(), np.round(hi * PATCH_H, 1).tolist()],
            "seconds": round(time.time() - t0, 1), "exact": einfo}
    return phi_p, lo, info


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def graft_patch(phi, lo, h, phi_patch, lo_patch, Vw, lateral_fade_mm=22.0, bottom_fade_mm=34.0, bottom_share=0.42):
    """Graft the aligned head patch into a copy of the main dense field (h cells).

    The patch replaces the main field in the head region: alpha = 1 above
    `z_cut + bottom_fade_mm` (where `z_cut = mesh bottom + bottom_share * mesh height` is the neck
    line, so collar/shoulder geometry below it stays from the main model) and inside the lateral
    bbox, fading smoothly to 0 at the lateral bbox edges and at the neck line, so the SDF blends
    into the body without a seam. Returns `(phi_merged, info)`.
    """
    lo = np.asarray(lo, dtype=np.int64)
    lo_p = np.asarray(lo_patch, dtype=np.int64)
    bmin = Vw.min(axis=0)
    bmax = Vw.max(axis=0)
    x0 = max(float(bmin[0] - lateral_fade_mm), (lo[0]) * h)
    x1 = min(float(bmax[0] + lateral_fade_mm), (lo[0] + phi.shape[0]) * h)
    y0 = max(float(bmin[1] - lateral_fade_mm), (lo[1]) * h)
    y1 = min(float(bmax[1] + lateral_fade_mm), (lo[1] + phi.shape[1]) * h)
    z_cut = float(bmin[2] + bottom_share * (bmax[2] - bmin[2]))
    z0 = max(float(z_cut), (lo[2]) * h)
    z1 = min(float(bmax[2] + 2.0 * h), (lo[2] + phi.shape[2]) * h)
    ix0 = max(0, int(np.floor(x0 / h)) - lo[0])
    ix1 = min(phi.shape[0], int(np.ceil(x1 / h)) - lo[0] + 1)
    iy0 = max(0, int(np.floor(y0 / h)) - lo[1])
    iy1 = min(phi.shape[1], int(np.ceil(y1 / h)) - lo[1] + 1)
    iz0 = max(0, int(np.floor(z0 / h)) - lo[2])
    iz1 = min(phi.shape[2], int(np.ceil(z1 / h)) - lo[2] + 1)
    if ix1 <= ix0 or iy1 <= iy0 or iz1 <= iz0:
        return phi, {"applied": False, "reason": "patch bbox is outside the main field"}
    xs = ((np.arange(ix0, ix1) + lo[0]) * h).astype(np.float32)
    ys = ((np.arange(iy0, iy1) + lo[1]) * h).astype(np.float32)
    zs = ((np.arange(iz0, iz1) + lo[2]) * h).astype(np.float32)
    # spatial weight (separable)
    ax = _smoothstep((np.minimum(xs - (bmin[0] - lateral_fade_mm), (bmax[0] + lateral_fade_mm) - xs)) / lateral_fade_mm)
    ay = _smoothstep((np.minimum(ys - (bmin[1] - lateral_fade_mm), (bmax[1] + lateral_fade_mm) - ys)) / lateral_fade_mm)
    az = _smoothstep((zs - z_cut) / max(bottom_fade_mm, 1e-3))
    # world coords -> patch index coordinates: idx = p / PATCH_H - lo_p
    px = (xs / PATCH_H - lo_p[0]).astype(np.float32)
    py = (ys / PATCH_H - lo_p[1]).astype(np.float32)
    pz = (zs / PATCH_H - lo_p[2]).astype(np.float32)
    shape = (len(xs), len(ys), len(zs))
    coords = np.empty((3,) + shape, dtype=np.float32)
    coords[0] = px[:, None, None]
    coords[1] = py[None, :, None]
    coords[2] = pz[None, None, :]
    sample = ndimage.map_coordinates(phi_patch, coords, order=1, mode="nearest").astype(np.float32)
    alpha = (az[None, None, :] * (ay[None, :, None] * ax[:, None, None])).astype(np.float32)
    out = phi.copy()
    sub = out[ix0:ix1, iy0:iy1, iz0:iz1]
    out[ix0:ix1, iy0:iy1, iz0:iz1] = (1.0 - alpha) * sub + alpha * sample
    info = {
        "applied": True,
        "roi_cells": [int(ix0), int(iy0), int(iz0), int(ix1), int(iy1), int(iz1)],
        "roi_mm": [float(xs[0]), float(ys[0]), float(zs[0]), float(xs[-1]), float(ys[-1]), float(zs[-1])],
        "fade_mm": {"lateral": lateral_fade_mm, "bottom": bottom_fade_mm},
        "z_cut_mm": round(z_cut, 1),
        "cells_touched": int((alpha > 0).sum()),
        "cells_replaced": int((alpha >= 0.999).sum()),
    }
    return out, info
