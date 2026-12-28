"""Exact signed distance to the aligned mesh for the band cells (closest point on triangles), parallel.

The sign comes from the mesh geometry (outward face normal vs. the vector from the closest surface point
to the query point), not from the voxelised EDT: the EDT sign is offset by up to ~1 cell and flipped the
sign of cells touching the surface (pits/spikes in the reconstructed surface).
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

_w = {}


def _init(V, F):
    import trimesh

    _w["mesh"] = trimesh.Trimesh(V, F, process=False)


def _work(chunk):
    import trimesh

    mesh = _w["mesh"]
    cp, dist, fid = trimesh.proximity.closest_point(mesh, chunk)
    n = mesh.face_normals[fid]
    side = np.einsum("ij,ij->i", chunk - cp, n)
    signed = np.where(side >= 0.0, dist, -dist)
    return signed.astype(np.float32), (side < 0.0)


def exact_band(phi_edt, lo, h, V, F, band_mm=6.0, workers=10, chunk=25000, emit=None):
    """Replace the band cells (|phi_edt| <= band_mm) with exact signed distances to the mesh (V, F in mm)."""
    t0 = time.time()
    lo = np.asarray(lo, dtype=np.int64)
    V = np.ascontiguousarray(V, dtype=np.float64)
    F = np.ascontiguousarray(F, dtype=np.int64)
    band = np.abs(phi_edt) <= band_mm
    idx = np.argwhere(band).astype(np.int32)
    pts = (idx.astype(np.float32) + lo.astype(np.float32)) * np.float32(h)
    total = len(idx)
    if emit:
        emit("exact", 0.02, f"band cells {total}")
    chunks = [pts[i:i + chunk] for i in range(0, total, chunk)]
    signed = np.empty(total, dtype=np.float32)
    inside = np.empty(total, dtype=bool)
    t = time.time()
    done = 0
    workers = max(1, min(int(workers), len(chunks) or 1))
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(V, F)) as ex:
        for ci, (sd, ins) in enumerate(ex.map(_work, chunks, chunksize=1)):
            a = ci * chunk
            b = a + len(sd)
            signed[a:b] = sd
            inside[a:b] = ins
            done += len(sd)
            if emit and ci % 40 == 0:
                el = max(time.time() - t, 1e-6)
                emit("exact", 0.05 + 0.9 * done / max(total, 1), f"{done}/{total} ({done / el:.0f} pts/s)")
    edt_sign = np.sign(phi_edt[band])
    flips = int(((edt_sign > 0) != (~inside)).sum())
    phi = phi_edt.copy()
    phi[band] = signed
    if emit:
        emit("exact", 1.0, f"sign disagreements vs voxel EDT: {flips} of {total}")
    return phi, {"band_cells": int(total), "sign_flips": flips, "seconds": round(time.time() - t0, 1)}
