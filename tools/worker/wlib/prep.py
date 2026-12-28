"""Prepare canonical reference views (sheet frame: 3.7 mm/px, 1850 mm tall) and RGBA cutouts for the generator."""
from __future__ import annotations

import os

import numpy as np
from PIL import Image

from . import raster

VIEWS = ("front", "left", "right", "back")
SHAPES = {"front": (500, 254), "back": (500, 251), "left": (500, 136), "right": (500, 136)}
CENTER_COL = {"front": 127.0, "back": 125.5, "left": 68.0, "right": 68.0}
FIG_H = 494.0
FIG_BOTTOM = 497.0


def _has_alpha(im):
    return im.mode in ("RGBA", "LA") and int(np.asarray(im.getchannel("A")).min()) < 128


def _bbox(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        raise ValueError("empty mask")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def canonical_from_alpha(rgba, view):
    """Map an RGBA cutout (any size) into the canonical view mask + RGB by bbox normalisation."""
    a = np.asarray(rgba.getchannel("A"), dtype=np.float32) / 255.0
    rgb = np.asarray(rgba.convert("RGB"), dtype=np.float32)
    hh, ww = SHAPES[view]
    x0, y0, x1, y1 = _bbox(a > 0.5)
    scale = FIG_H / max(1.0, float(y1 - y0))
    cx = CENTER_COL[view]
    # canonical pixel centre (col+0.5, row+0.5) -> source pixel centre coordinates
    cols = np.arange(ww) + 0.5
    rows = np.arange(hh) + 0.5
    sx = (x0 + x1) / 2.0 + (cols - cx) / scale - 0.5
    sy = y0 + (rows - 0.5 - (FIG_BOTTOM - FIG_H)) / scale - 0.5
    SX, SY = np.meshgrid(sx, sy)  # (hh, ww)
    mask = _bilinear(a, SY, SX, 0.0) > 0.5
    out_rgb = np.stack([_bilinear(rgb[..., c], SY, SX, 255.0) for c in range(3)], axis=-1)
    return mask, np.clip(out_rgb, 0, 255).astype(np.uint8)


def _bilinear(img, y, x, outside):
    h, w = img.shape
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx = (x - x0).astype(np.float32)
    fy = (y - y0).astype(np.float32)
    ok00 = (x0 >= 0) & (x0 < w) & (y0 >= 0) & (y0 < h)
    ok10 = (x0 + 1 >= 0) & (x0 + 1 < w) & (y0 >= 0) & (y0 < h)
    ok01 = (x0 >= 0) & (x0 < w) & (y0 + 1 >= 0) & (y0 + 1 < h)
    ok11 = (x0 + 1 >= 0) & (x0 + 1 < w) & (y0 + 1 >= 0) & (y0 + 1 < h)
    c = lambda ok, dx, dy: np.where(ok, img[np.clip(y0 + dy, 0, h - 1), np.clip(x0 + dx, 0, w - 1)], outside)
    top = c(ok00, 0, 0) * (1 - fx) + c(ok10, 1, 0) * fx
    bot = c(ok01, 0, 1) * (1 - fx) + c(ok11, 1, 1) * fx
    return (top * (1 - fy) + bot * fy).astype(np.float32)


def _pad_square(rgba, target=1500, margin=0.12):
    """Crop a cutout to its alpha bbox, scale to `target` and pad to a square with a transparent margin."""
    a = np.asarray(rgba.getchannel("A"))
    ys, xs = np.nonzero(a > 127)
    if len(xs):
        rgba = rgba.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    scale = target / max(rgba.width, rgba.height)
    rgba = rgba.resize((max(1, int(round(rgba.width * scale))), max(1, int(round(rgba.height * scale)))), Image.LANCZOS)
    side = int(max(rgba.size) * (1.0 + 2.0 * margin))
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(rgba, ((side - rgba.width) // 2, (side - rgba.height) // 2))
    return canvas


def remove_background(im):
    from rembg import remove  # lazy: only imported when a photo has no alpha channel

    return remove(im.convert("RGB")).convert("RGBA")


def prepare(views, refs_dir, cut_dir):
    """Build canonical refs (refs_dir/<view>.png + <view>_mask.png) and RGBA cutouts (cut_dir/<view>.png).

    views: dict view -> {"image": path, "mask": optional path, "ref": optional path}
    Returns (present_views, cutouts dict view -> PIL RGBA, info dict).
    """
    os.makedirs(refs_dir, exist_ok=True)
    os.makedirs(cut_dir, exist_ok=True)
    present = []
    cutouts = {}
    info = {}
    for v in VIEWS:
        spec = views.get(v)
        if not spec or not spec.get("image"):
            continue
        img_path = spec["image"]
        if not os.path.exists(img_path):
            raise FileNotFoundError(img_path)
        im = Image.open(img_path)
        has_alpha = _has_alpha(im)
        if has_alpha:
            cutout = im.convert("RGBA")
        else:
            cutout = remove_background(im)
            if not _has_alpha(cutout):
                cutout = cutout.convert("RGBA")
        mask_path, ref_path = spec.get("mask"), spec.get("ref")
        hh, ww = SHAPES[v]
        if mask_path:
            m = Image.open(mask_path).convert("L")
            if m.size != (ww, hh):
                m = m.resize((ww, hh), Image.LANCZOS)
            mask = np.asarray(m) > 127
            r = Image.open(ref_path).convert("RGB") if ref_path else im.convert("RGB")
            if r.size != (ww, hh):
                r = r.resize((ww, hh), Image.LANCZOS)
            ref_rgb = np.asarray(r)
        elif has_alpha:
            mask, ref_rgb = canonical_from_alpha(cutout, v)
        else:
            # background freshly removed: canonical frame from the cutout alpha
            mask, ref_rgb = canonical_from_alpha(cutout, v)
            cutout = _pad_square(cutout)
        Image.fromarray(ref_rgb).save(os.path.join(refs_dir, v + ".png"))
        Image.fromarray((mask.astype(np.uint8)) * 255).save(os.path.join(refs_dir, v + "_mask.png"))
        cutout.save(os.path.join(cut_dir, v + ".png"))
        present.append(v)
        cutouts[v] = cutout
        info[v] = {"image": img_path, "mask_px": int(mask.sum()), "cutout_size": list(cutout.size),
                   "had_alpha": has_alpha, "explicit_mask": bool(mask_path)}
    if not present:
        raise ValueError("no view images supplied")
    return present, cutouts, info


def iou(mask_a, mask_b):
    return raster.iou(mask_a, mask_b)
