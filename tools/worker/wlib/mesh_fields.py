"""Mesh -> world frame: orientation, anisotropic silhouette fit, voxelised EDT field."""
from __future__ import annotations

import itertools
import time

import numpy as np
import trimesh
from scipy import ndimage

from . import field_io, raster

VIEWS = ("front", "left", "right", "back")


def load_mesh(path):
    mesh = trimesh.load(path, force="mesh", process=False)
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    return V, F


def normalize_initial(V):
    """Center x/y, feet to z=0, height = 1850 (uniform scale)."""
    V = V - (V.min(axis=0) + V.max(axis=0)) / 2.0
    V[:, 2] -= V[:, 2].min()
    ext = V.max(axis=0) - V.min(axis=0)
    if ext[2] > 0:
        V = V * (1850.0 / ext[2])
    return V


def signed_permutations():
    """All 24 rotation matrices with det=+1 mapping axis permutations + signs."""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3), dtype=np.float64)
            for i, (p, s) in enumerate(zip(perm, signs)):
                M[i, p] = s
            if np.linalg.det(M) > 0.5:
                out.append(M)
    return out


def splat_iou(V, F, masks, scale=2, npts=120_000, pts=None):
    """Fast approximate silhouette IoU via point splats (scale=2 -> half res)."""
    if pts is None:
        pts, _ = trimesh.sample.sample_surface(trimesh.Trimesh(V, F, process=False), npts, seed=1)
    res = {}
    for view, ref in masks.items():
        hh, ww = ref.shape
        uv = raster.project(view, pts)
        c = (uv[:, 0] / scale).astype(np.int32)
        r = (uv[:, 1] / scale).astype(np.int32)
        rh, rw = hh // scale, ww // scale
        ref_s = ref[:rh * scale, :rw * scale].reshape(rh, scale, rw, scale).any(axis=(1, 3))
        m = np.zeros((rh, rw), dtype=bool)
        ok = (c >= 0) & (c < rw) & (r >= 0) & (r < rh)
        m[r[ok], c[ok]] = True
        d = m.copy()
        d[1:] |= m[:-1]; d[:-1] |= m[1:]; d[:, 1:] |= m[:, :-1]; d[:, :-1] |= m[:, 1:]
        res[view] = raster.iou(d, ref_s)
    return res


def align_orientation(V, F, masks, verbose=False, n_sample=80_000):
    """Pick the upright axis permutation + signs with the best mean splat IoU over the given views.

    Surface points are sampled ONCE and transformed with the normalisation for each candidate
    (the previous version resampled the mesh for every one of the 24 candidates).
    """
    mesh = trimesh.Trimesh(V, F, process=False)
    pts, _ = trimesh.sample.sample_surface(mesh, int(n_sample), seed=1)
    best = None
    for mi, M in enumerate(signed_permutations()):
        P = normalize_initial(pts @ M.T)
        ext2 = P.max(axis=0) - P.min(axis=0)
        if ext2[2] < 0.95 * max(ext2[0], ext2[1]):
            continue
        sc = splat_iou(None, None, masks, scale=2, pts=P)
        score = float(np.mean(list(sc.values())))
        if best is None or score > best[0]:
            best = (score, mi, M, sc)
            if verbose:
                print(f"  cand {mi}: mean={score:.4f} {sc}", flush=True)
    assert best is not None, "no upright orientation found"
    score, mi, M, sc = best
    return M, {"orientation_index": int(mi), "coarse_mean": round(score, 4),
               "coarse_views": {k: round(float(v), 4) for k, v in sc.items()}}


def fit_anisotropic(V0, F, masks, n_sample=700_000, verbose=False, emit=None, rounds=6, tol=2e-5,
                    max_iter=8):
    """Pattern search of anisotropic scale (sx, sy, sz) + shift (dx, dy, dz) to maximise mean splat IoU."""
    mesh = trimesh.Trimesh(V0, F, process=False)
    pts, fid = trimesh.sample.sample_surface(mesh, int(n_sample), seed=11)
    bary = np.clip(trimesh.triangles.points_to_barycentric(mesh.triangles[fid], pts), 0, 1).astype(np.float64)
    tri = F[fid].astype(np.int64)
    ref_flat = {view: (np.asarray(ref, dtype=bool).ravel(), ref.shape[0], ref.shape[1]) for view, ref in masks.items()}

    def points(p):
        sx, sy, sz, dx, dy, dz = p
        Vt = V0 * np.array([sx, sy, sz]) + np.array([dx, dy, dz])
        return Vt[tri[:, 0]] * bary[:, 0:1] + Vt[tri[:, 1]] * bary[:, 1:2] + Vt[tri[:, 2]] * bary[:, 2:3]

    def splat_obj(p):
        P = points(p)
        tot = 0.0
        for view, (rf, hh, ww) in ref_flat.items():
            uv = raster.project(view, P)
            c = np.floor(uv[:, 0]).astype(np.int32); r = np.floor(uv[:, 1]).astype(np.int32)
            ok = (c >= 0) & (c < ww) & (r >= 0) & (r < hh)
            m = np.zeros(hh * ww, dtype=bool)
            m[r[ok] * ww + c[ok]] = True
            inter = (m & rf).sum(); union = (m | rf).sum()
            tot += inter / union
        return tot / len(ref_flat)

    p = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    best = splat_obj(p)
    steps = np.array([0.02, 0.02, 0.02, 8.0, 8.0, 8.0])
    t0 = time.time()
    rounds = max(1, int(rounds))
    for rnd in range(rounds):
        improved = True
        it = 0
        while improved and it < max_iter:
            improved = False
            it += 1
            for i in range(6):
                for sgn in (1, -1):
                    q = p.copy(); q[i] += sgn * steps[i]
                    # Depth scale stays tight; shifts are wider so a cropped / dynamic-pose photo can
                    # still centre the figure in the canonical frame (the old +-30 mm dz cap was
                    # binding for the anime reference: dz wanted +86 mm; the field domain adapts to Vw).
                    if (q[2] < 0.9 or q[2] > 1.1 or abs(q[3]) > 90 or abs(q[4]) > 90
                            or abs(q[5]) > 120):
                        continue
                    val = splat_obj(q)
                    if val > best + tol:
                        best = val; p = q; improved = True
                        if verbose:
                            print(f"  rnd{rnd} it{it} p[{i}]={'+' if sgn > 0 else '-'}{steps[i]} -> {best:.4f}", flush=True)
                        break
        steps *= 0.5
        if emit:
            emit("align", 0.55 + 0.4 * (rnd + 1) / rounds, f"fit round {rnd}: splat {best:.4f}")
    Vw = (V0 * p[:3] + p[3:]).astype(np.float32)
    info = {"params": [round(float(x), 5) for x in p], "splat": round(float(best), 4),
            "seconds": round(time.time() - t0, 1), "n_sample": int(n_sample), "rounds": rounds}
    return Vw, F.astype(np.int32), info


def adaptive_field_bounds(V, h, base_lo=None, base_hi=None, margin_mm=24.0, min_cells=8, block=field_io.BS):
    """World-cell bounds [lo, hi) covering every vertex of `V` (mm) with a margin, at cell size `h`.

    Field cells are lattice points c*h (see `edt_field`), so `lo`/`hi` are cell indices; `hi` is
    exclusive. The canonical `base_lo`/`base_hi` bounds are kept as a lower bound. Bounds are
    aligned outward to `block` cells (the 16^3 `.field` block grid: `field_from_dense` places
    blocks at key = lo_full // BS, which is only exact when lo is a block multiple). Always
    returns two int64 numpy arrays.
    """
    h = float(h)
    V = np.asarray(V, dtype=np.float64)
    if V.size == 0:
        raise ValueError("cannot bound an empty mesh")
    pad = max(int(np.ceil(float(margin_mm) / h)), int(min_cells))
    lo = np.floor(V.min(axis=0) / h).astype(np.int64) - pad
    hi = np.ceil(V.max(axis=0) / h).astype(np.int64) + pad
    if base_lo is not None:
        lo = np.minimum(lo, np.asarray(base_lo, dtype=np.int64))
    if base_hi is not None:
        hi = np.maximum(hi, np.asarray(base_hi, dtype=np.int64))
    bs = int(block)
    if bs > 1:
        lo = (lo // bs) * bs
        hi = -((-hi) // bs) * bs
    return lo.astype(np.int64), hi.astype(np.int64)


def occupancy(mesh: trimesh.Trimesh, h: float, pad: int = 8):
    """Solid occupancy on voxel centres of mesh.voxelized(pitch=h) padded by `pad` outside cells."""
    vg = mesh.voxelized(pitch=h)
    vg.fill(method="holes")
    enc = vg.encoding
    M = np.asarray(enc.dense) if hasattr(enc, "dense") else np.asarray(enc.matrix)
    M = M.astype(bool)
    shape = tuple(int(s) for s in vg.shape)
    if M.shape != shape:
        M = np.asarray(vg.matrix, dtype=bool)
    idx = np.argwhere(M)
    if len(idx) == 0:
        raise RuntimeError("empty voxelization")
    pts = vg.indices_to_points(idx[:1])
    c0 = np.asarray(pts[0], dtype=np.float64) - idx[0].astype(np.float64) * h
    if pad > 0:
        M = np.pad(M, pad, mode="constant", constant_values=False)
        c0 = c0 - pad * h
    return M, c0


def _resample_trilinear(src, lo, off, shape):
    nx, ny, nz = shape
    sx, sy, sz = src.shape
    ix = lo[0] + np.arange(nx) + off[0]
    iy = lo[1] + np.arange(ny) + off[1]
    iz = lo[2] + np.arange(nz) + off[2]

    def prep(u, n):
        i0 = np.clip(np.floor(u).astype(np.int64), 0, n - 1)
        i1 = np.clip(i0 + 1, 0, n - 1)
        f = np.clip(u - np.floor(u), 0, 1).astype(np.float32)
        return i0, i1, f

    x0, x1, fx = prep(ix, sx)
    y0, y1, fy = prep(iy, sy)
    z0, z1, fz = prep(iz, sz)
    out = np.empty((nx, ny, nz), dtype=np.float32)
    chunk = 16
    for xs in range(0, nx, chunk):
        xe = min(nx, xs + chunk)
        fx_ = fx[xs:xe][:, None, None]
        fy_ = fy[None, :, None]

        def zinterp(arr):  # arr (cx, ny, sz)
            return arr[:, :, z0] * (1 - fz) + arr[:, :, z1] * fz

        p000 = zinterp(src[x0[xs:xe]][:, y0])
        p010 = zinterp(src[x0[xs:xe]][:, y1])
        p100 = zinterp(src[x1[xs:xe]][:, y0])
        p110 = zinterp(src[x1[xs:xe]][:, y1])
        q0 = p000 * (1 - fx_) + p100 * fx_
        q1 = p010 * (1 - fx_) + p110 * fx_
        out[xs:xe] = q0 * (1 - fy_) + q1 * fy_
    return out


def edt_field(V, F, h, lo, hi, emit=None):
    """EDT-based signed distance (mm) on the world lattice c*h for c in [lo, hi)."""
    t0 = time.time()
    mesh = trimesh.Trimesh(V, F, process=False)
    occ, c0 = occupancy(mesh, h)
    if emit:
        emit("field", 0.3, f"voxelized {occ.shape}")
    d_out = ndimage.distance_transform_edt(~occ).astype(np.float32) * h
    d_in = ndimage.distance_transform_edt(occ).astype(np.float32) * h
    phi_v = d_out - d_in
    del d_out, d_in
    # EDT measures centre-to-centre distance: pull the zero level back by half a cell
    phi_v -= np.sign(phi_v) * np.float32(h * 0.5)
    if emit:
        emit("field", 0.7, "edt done, resampling")
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    nx, ny, nz = (hi - lo).astype(int).tolist()
    off = -c0 / h
    out = _resample_trilinear(phi_v, lo, off, (nx, ny, nz))
    if emit:
        emit("field", 1.0, f"field {out.shape} in {time.time() - t0:.1f}s")
    return out
