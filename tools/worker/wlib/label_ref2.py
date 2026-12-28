"""Colour-driven region labelling of a dense field from the four reference views."""
from __future__ import annotations

import os
import time

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.color import rgb2lab

from . import field_io, label_ref, raster

VIEWS = ("front", "left", "right", "back")
NONE, DARK, RED, SKIN, TEETH, OLIVE, GREY = 0, 1, 2, 3, 4, 5, 6


def sample_all(cls_maps, pts, n, h):
    cls_out, view_out = label_ref.sample_classes(cls_maps, pts, n, h)
    # Lab at the chosen view's pixel (centre pixel, median filtered)
    lab_out = np.zeros((len(pts), 3), dtype=np.float32)
    for vi, v in enumerate(VIEWS):
        if v not in cls_maps:
            continue
        m = view_out == vi
        if not m.any():
            continue
        cm = cls_maps[v + "_lab"]
        hh, ww = cm.shape[:2]
        uv = raster.project(v, pts[m])
        col = np.clip(np.floor(uv[:, 0]).astype(np.int32), 0, ww - 1)
        row = np.clip(np.floor(uv[:, 1]).astype(np.int32), 0, hh - 1)
        lab_out[m] = cm[row, col]
    return cls_out, view_out, lab_out


def map_regions(pts, cls, view, labs, R):
    """Map (class, position, source view) to region ids. R: name -> id."""
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    ax = np.abs(x)
    N = len(pts)
    out = np.zeros(N, dtype=np.uint16)  # 0 = unknown (sampled outside every silhouette) -> 3D fallback
    front = view == 0
    back = view == 3
    side = (view == 1) | (view == 2)

    core = np.interp(z, [600, 720, 780, 900, 1000, 1140, 1260, 1295], [300, 296, 278, 248, 237, 205, 204, 206]).astype(np.float32)
    arm = (ax > core + 6) & (z > 700) & (z < 1295)
    armtop = (ax > 310) & (z >= 1295) & (z < 1350)
    hand = arm & (z < 905)
    cuff = (arm | armtop) & (z >= 1115)
    face_zone = (z > 1565) & (z <= 1725) & (ax < 92) & (y < -45)
    hair_zone = (z > 1598) & (z <= 1725) & (ax < 108) & (y > -55) & (y < 62) & ~face_zone
    neck_zone = (z > 1530) & (z <= 1610) & (ax < 70) & (y < 10) & ~face_zone

    # ---------- RED ----------
    red = cls == RED
    # eyes / mouth on the face
    out[red & (z > 1655) & (ax < 55) & (y < -45) & (z <= 1730)] = R["eyes"]
    out[red & face_zone & (ax >= 55)] = R["coat_red"]
    out[red & face_zone & (ax < 55) & (z <= 1655)] = R["mouth"]
    # head-top collar (red behind the head above the face zone)
    r_other = red & ~face_zone & ~(arm | armtop)
    out[r_other & (z > 1100) & (z <= 1730) & (ax < 260)] = R["coat_red"]
    out[red & cuff] = R["coat_red"]
    out[red & arm & ~cuff & (z < 1115)] = R["skin_red"]
    out[red & arm & (z < 1115) & hand & (x > 0)] = R["glove_patch"]
    # knee tear (reddish) low on the legs
    out[red & (z > 480) & (z < 700) & (ax > 30) & (ax < 280) & ~arm] = R["knee_skin"]

    # ---------- SKIN ----------
    skin = cls == SKIN
    out[skin & face_zone] = R["face"]
    out[skin & neck_zone] = R["neck"]
    out[skin & (z > 480) & (z < 700) & ~arm & ~face_zone] = R["patch"]
    out[skin & (z > 480) & (z < 700) & (labs[:, 1] > 15) & ~arm] = R["knee_skin"]
    out[skin & arm] = R["skin_red"]
    out[skin & ~face_zone & ~neck_zone & ~arm & ~((z > 480) & (z < 700))] = np.where(z[skin & ~face_zone & ~neck_zone & ~arm & ~((z > 480) & (z < 700))] > 1500, R["neck"], R["patch"])

    # ---------- TEETH ----------
    teeth = cls == TEETH
    out[teeth & face_zone] = R["teeth"]
    out[teeth & ~face_zone] = R["patch_grey"]
    # bright highlights on the boots read as "teeth"; keep them boots
    out[teeth & ~face_zone & ~arm & (z >= 60) & (z < 320)] = R["boots"]
    out[teeth & ~face_zone & ~arm & (z < 60)] = R["boot_sole"]

    # front edge (y) of the coat tails as a function of |x|: trousers live in front of it
    tail_front = np.clip(150.0 - np.maximum(0.0, ax - 190.0) * 1.05, 40.0, 150.0) - 4.0

    # ---------- OLIVE ----------
    ol = cls == OLIVE
    out[ol & (z > 1698) & (ax < 130)] = R["cap"]
    cap_zone = (z > 1698) & (ax < 130)
    torso = ~arm & ~armtop & ~face_zone & ~hair_zone & ~cap_zone
    out[ol & torso & (z > 1580)] = R["coat"]
    out[ol & torso & (z > 1005) & (z <= 1580) & (ax < 88) & (y < 80)] = R["shirt"]
    out[ol & torso & (z > 905) & (z <= 1005) & (ax < 115) & (y < 80)] = R["belt"]
    # trousers: only on the legs (in front of the coat tails) seen from front / side views
    out[ol & torso & (z > 320) & (z <= 905) & ~back & (ax <= 295) & (y <= tail_front)] = R["pants"]
    out[ol & arm & (z >= 905)] = R["coat"]
    out[ol & arm & (z < 905) & (x > 0)] = R["glove"]
    out[ol & arm & (z < 905) & (x <= 0)] = R["skin_red"]
    out[ol & (z >= 60) & (z < 320)] = R["boots"]
    out[ol & (z < 60)] = R["boot_sole"]
    out[ol & (z > 1698) & (ax >= 130)] = R["coat"]

    # ---------- DARK / GREY ----------
    dk = (cls == DARK) | (cls == GREY)
    out[dk & (z > 1698) & (ax < 130)] = R["cap"]
    out[dk & face_zone] = R["hair"]
    out[dk & face_zone & (z < 1645) & (ax < 55)] = R["mouth"]
    out[dk & hair_zone] = R["hair"]
    out[dk & neck_zone] = R["neck"]
    out[dk & hand] = R["glove"]
    out[dk & hand & (x < 0)] = R["claws"]
    out[dk & hand & (x < 0) & (z >= 800)] = R["skin_red"]
    out[dk & arm & ~hand & (z < 1115)] = R["skin_red"]
    out[dk & arm & ~hand & (z < 1115) & (x > 0) & (z < 1010)] = R["glove"]
    out[dk & arm & (z >= 1115)] = R["coat"]
    out[dk & armtop] = R["coat"]
    out[dk & torso & (z > 905) & (z <= 1005) & (ax < 115) & (y < 80)] = R["belt"]
    pants_dk = dk & torso & (z > 320) & (z <= 905) & ~back & (ax <= 292) & (y <= tail_front)
    pants_dk &= ~((z >= 720) & (ax > 120))
    out[pants_dk] = R["pants"]
    out[dk & torso & (z < 60)] = R["boot_sole"]
    out[dk & torso & (z >= 60) & (z < 320)] = R["boots"]
    # light grey stain on the coat back
    out[dk & back & torso & (z >= 1250) & (z <= 1500) & (labs[:, 0] > 46) & (ax < 220)] = R["patch_grey"]
    # very dark lines on the boots
    out[dk & torso & (z >= 60) & (z < 320) & (labs[:, 0] < 12) & (ax > 120) & (front | side)] = R["boot_lace"]

    # face leftovers
    out[(cls == OLIVE) & face_zone] = R["face"]
    out[(cls == GREY) & face_zone] = R["face"]
    # the hanging coat tails sit behind the legs: side views show the trouser leg there, so anything
    # labelled trousers behind the tail front edge is really coat
    out[torso & (z > 320) & (z <= 905) & (y > tail_front) & (out == R["pants"])] = R["coat"]
    # any cell that got a colour class but matched no specific rule is coat
    out[(cls > 0) & (out == 0)] = R["coat"]
    return out


def compute_labels(phi, lo, h, refs_dir, regions, styles, verbose=True, views=None):
    """Label every surface cell, fill band + solid cells. Returns (labels dense, stats dict).

    Only the reference views in `views` (default: all 4 present in refs_dir) are sampled; cells that are
    only visible from unobserved sides get labels from the 3D nearest labelled surface cell fallback.
    """
    t0 = time.time()
    R = {r["name"]: r["id"] for r in regions}

    active = tuple(v for v in VIEWS if v in views) if views is not None else VIEWS
    cls_maps = label_ref.ref_classes(refs_dir, views=active)
    # 2D majority filter (3x3) on the class maps, and median-filtered Lab maps
    for v in list(cls_maps.keys()):
        cm = cls_maps[v]
        cnt = np.zeros((7,) + cm.shape, dtype=np.float32)
        for k in range(1, 7):
            cnt[k] = ndimage.uniform_filter((cm == k).astype(np.float32), size=3, mode="nearest") * 9.0
        cnt[:, cm == 0] = 0.0
        maj = cnt[1:].argmax(axis=0) + 1
        cm2 = np.where(cnt[1:].sum(axis=0) > 0, maj, 0).astype(np.uint8)
        cls_maps[v] = cm2
        ref = np.asarray(Image.open(os.path.join(refs_dir, v + ".png")).convert("RGB")).astype(np.float32) / 255.0
        med = np.stack([ndimage.median_filter(ref[..., c], size=3) for c in range(3)], axis=-1)
        cls_maps[v + "_lab"] = rgb2lab(med).astype(np.float32)

    inside = phi < 0
    surf = np.abs(phi) <= 1.5 * h
    idx = np.argwhere(surf)
    pts = (idx + lo) * h
    n = np.zeros((len(pts), 3), dtype=np.float32)
    for axis in range(3):
        g = np.gradient(phi, h, axis=axis)
        n[:, axis] = g[surf]
        del g
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)
    cls_maps["_shape"] = list(phi.shape)
    cls_maps["_lo"] = lo
    cls_maps["_inside"] = inside

    cls_out, view_out, lab_out = sample_all(cls_maps, pts, n, h)
    lab_out[view_out < 0] = 0
    reg = map_regions(pts, cls_out, view_out, lab_out, R)

    # unknown cells -> nearest labelled surface cell (3D)
    good = reg > 0
    if (~good).any():
        tree = cKDTree(pts[good])
        d, j = tree.query(pts[~good], k=1, workers=-1)
        reg[~good] = reg[good][j]
        if verbose:
            print(f"3D fallback for {int((~good).sum())} cells, max dist {float(d.max()):.1f} mm", flush=True)

    # 3D speck cleanup: k=8 nearest surface points, majority vote (1 pass)
    tree = cKDTree(pts)
    _, jj = tree.query(pts, k=8, workers=-1)
    neigh = reg[jj]
    cnt = np.zeros((len(pts), len(regions) + 1), dtype=np.uint8)
    for c in range(8):
        cnt[np.arange(len(pts)), neigh[:, c]] += 1
    reg = cnt.argmax(axis=1).astype(np.uint16)

    names = {r["id"]: r["name"] for r in regions}
    vals, cnts = np.unique(reg, return_counts=True)
    hist = [(names[int(a)], int(b)) for a, b in sorted(zip(vals, cnts), key=lambda t: -t[1])]
    if verbose:
        print("surface labels:", hist, flush=True)

    # fill band + solid cells with nearest labelled surface cell
    lab_dense = np.zeros(phi.shape, dtype=np.uint16)
    lab_dense[surf] = reg
    src_mask = np.ones(phi.shape, dtype=bool)
    src_mask[surf] = reg == 0
    ind = ndimage.distance_transform_edt(src_mask, return_distances=False, return_indices=True)
    filled = lab_dense[ind[0], ind[1], ind[2]]
    del ind
    stats = {"surface_labels": hist, "seconds": round(time.time() - t0, 1)}
    return filled, stats
