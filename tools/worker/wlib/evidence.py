"""Photo evidence analysis for the evidence-driven photo -> 3D pipeline (M2).

Every input photo becomes evidence:

* `assess` - silhouette geometry, sharpness, contrast, resolution, completeness, background
  uniformity, left-right symmetry and front-view cues; produces a `quality` score in [0, 1];
* `classify` - heuristic view guess: wide (front/back), narrow (left/right), closeup or other.
  Front/back is resolved in `assign` from `front_cue` (colour: face/chest vs back);
  left/right comes from `side_cue` (silhouette: toes protrude to the facing side, so the foot
  centroid shifts towards image-right for the canonical `right` view and image-left for `left`);
* `assign` - fills the four generator slots (`front`, `left`, `right`, `back`), picks the
  primary photo (manual override allowed) and gives the rest a role: `secondary`, `evidence`,
  `detail` (close-up / non-canonical) or `rejected` with reasons.

The view guess is a silhouette-shape heuristic: this machine has no trained pose classifier yet
(see docs/ROADMAP_PHOTO_TO_3D.md §2.1 / M2). Explicit `view` hints on photos and the `primary`
override take precedence, and every photo keeps its measured cues in the report so a wrong guess
is visible instead of silent.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image
from scipy import ndimage

VIEWS = ("front", "left", "right", "back")
NORM_H = 512  # subject height (px) of the normalised cutout used for texture cues
MIN_QUALITY = 0.30  # below this a photo is rejected (too blurry / low contrast / tiny)
FRONT_CUE_SPLIT = 0.50  # wide photos with front_cue >= split look like front views, below -> back
MIRROR_PAIRS = {"front": "back", "back": "front", "left": "right", "right": "left"}
SYMMETRY_MIN = 0.93  # primary silhouette symmetry needed to mirror a missing view
SIDE_CUE_MIN = 0.04  # |side_cue| (foot vs shin centroid shift / bbox width) for a left/right call


def _clamp(x, lo=0.0, hi=1.0):
    return float(min(hi, max(lo, x)))


def _lerp01(x, lo, hi):
    if hi <= lo:
        return 1.0 if x >= hi else 0.0
    return _clamp((x - lo) / (hi - lo))


def mask_of(cutout):
    return np.asarray(cutout.getchannel("A")) > 127


def normalised_cutout(cutout, target=NORM_H):
    """Crop the cutout to its alpha bbox and scale it to `target` px of subject height."""
    a = np.asarray(cutout.getchannel("A"))
    ys, xs = np.nonzero(a > 127)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    crop = cutout.crop((x0, y0, x1, y1))
    scale = target / max(1, y1 - y0)
    w = max(1, int(round((x1 - x0) * scale)))
    return crop.resize((w, target), Image.LANCZOS)


def side_cue(mask):
    """Side-view facing cue of a silhouette (2D bool, usually cropped to its bbox).

    Compares the horizontal centroid of the feet band (bottom 6% of the figure) with the shin
    band (76..92% from the top), divided by the silhouette width. Standing figures with feet:
    toes protrude towards the front, so the shift is positive for the canonical `right` view
    (figure faces image-right) and negative for `left` (figure faces image-left);
    front/back silhouettes give ~0.
    """
    m = np.asarray(mask, dtype=bool)
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return 0.0
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    mb = m[y0:y1, x0:x1]
    h, w = mb.shape
    if h < 20 or w < 5:
        return 0.0
    mids = []
    for f0, f1 in ((0.94, 1.0), (0.76, 0.92)):
        r0 = int(round(h * f0))
        r1 = max(r0 + 1, int(round(h * f1)))
        sub = mb[r0:r1]
        cols = np.nonzero(sub)[1]
        if len(cols) == 0:
            return 0.0
        mids.append(float(cols.mean()) / float(w))
    return float(mids[0] - mids[1])


def assess(cutout, raw_im=None):
    """Measure quality cues of a cutout (RGBA PIL). `raw_im` = the original photo when it had no
    alpha channel (used for the background uniformity cue). Returns a JSON-friendly dict."""
    a = np.asarray(cutout.getchannel("A"))
    m = a > 127
    H, W = m.shape
    out = {"width": int(W), "height": int(H), "mask_px": int(m.sum())}
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        out.update(empty=True, usable=False, quality=0.0, reject_reason="empty silhouette")
        return out
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    aspect = bh / max(1, bw)
    fill = float(m[y0:y1, x0:x1].mean())
    coverage = bh / float(H)
    width_share = bw / float(W)

    # silhouette completeness: subject runs into the frame edge -> possibly cropped
    ey = max(1, int(round(0.004 * H)))
    ex = max(1, int(round(0.004 * W)))
    touches = []
    if y0 <= ey:
        touches.append("top")
    if y1 >= H - ey:
        touches.append("bottom")
    if x0 <= ex:
        touches.append("left")
    if x1 >= W - ex:
        touches.append("right")
    cropped = bool(touches)

    # left-right symmetry of the silhouette about the bbox centre line
    mb = m[y0:y1, x0:x1]
    mir = mb[:, ::-1]
    symmetry = float((mb & mir).sum() / max(1, (mb | mir).sum()))
    scue = side_cue(mb)

    # texture cues on a resolution-normalised cutout (subject height = NORM_H)
    nc = normalised_cutout(cutout)
    rgb = np.asarray(nc.convert("RGB"), dtype=np.float32)
    na = np.asarray(nc.getchannel("A")) > 127
    lum = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    lap = ndimage.laplace(lum)
    sharpness = float(lap[na].var()) if na.any() else 0.0
    std_lum = float(lum[na].std()) if na.any() else 0.0
    mean_lum = float(lum[na].mean()) if na.any() else 0.0
    hh, ww = lum.shape
    third = max(1, hh // 3)
    upper = np.zeros_like(na)
    upper[:third] = na[:third]
    grad = np.hypot(ndimage.sobel(lum, axis=1), ndimage.sobel(lum, axis=0)) / 4.0
    edge_upper = float(grad[upper].mean()) if upper.any() else 0.0
    edge_all = float(grad[na].mean()) if na.any() else 0.0
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    sat_arr = rgb.max(axis=-1) - rgb.min(axis=-1)
    sat = float(sat_arr[na].mean()) if na.any() else 0.0
    skin = (R > G) & (G > B) & ((R - B) > 12) & (lum > 50) & (lum < 245) & ((R - B) < 120)
    skin_frac = float(skin[na].mean()) if na.any() else 0.0
    upper40 = np.zeros_like(na)
    upper40[: max(1, int(hh * 0.4))] = na[: max(1, int(hh * 0.4))]
    skin_upper = float(skin[upper40].mean()) if upper40.any() else 0.0

    # background uniformity from the raw photo border (cutouts with alpha are already isolated)
    if raw_im is not None:
        arr = np.asarray(raw_im.convert("RGB"), dtype=np.float32)
        ring = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]], axis=0)
        bg_std = float(ring.std(axis=0).mean())
        bg_uniform = _clamp(1.0 - bg_std / 45.0, 0.05, 1.0)
    else:
        bg_std = 0.0
        bg_uniform = 1.0

    # quality terms, each in [0.05, 1] so no single weak cue zeroes out a photo
    sharp_n = _lerp01(sharpness, 10.0, 260.0)
    res_n = 0.10 + 0.90 * _clamp(math.log2(max(bh, 32) / 160.0) / math.log2(1200.0 / 160.0))
    contrast_n = 0.05 + 0.95 * _lerp01(std_lum, 6.0, 32.0)
    frame_n = 0.05 + 0.95 * _lerp01(coverage, 0.15, 0.60)
    complete_n = 0.35 if cropped else 1.0
    bg_n = 0.20 + 0.80 * bg_uniform
    weights = {"sharp": 0.34, "res": 0.18, "contrast": 0.14, "frame": 0.14, "complete": 0.10, "bg": 0.10}
    quality = 1.0
    for name, term in (("sharp", sharp_n), ("res", res_n), ("contrast", contrast_n), ("frame", frame_n),
                       ("complete", complete_n), ("bg", bg_n)):
        quality *= max(term, 0.02) ** weights[name]
    quality = _clamp(quality)

    # front-view cue: faces/chests are richer, more saturated and more skin-coloured than backs
    front_cue = (0.35 * _lerp01(skin_upper, 0.05, 0.40)
                 + 0.25 * _lerp01(edge_upper, 8.0, 45.0)
                 + 0.20 * _lerp01(sat, 8.0, 35.0)
                 + 0.20 * _lerp01(std_lum, 12.0, 40.0))

    usable = bool(out["mask_px"] >= 0.002 * H * W and bh >= 48)
    reject_reason = None
    if not usable:
        reject_reason = "silhouette too small to use"
    elif quality < MIN_QUALITY:
        reject_reason = "quality too low"
        usable = False

    out.update({
        "empty": False, "bbox": [x0, y0, x1, y1], "bbox_w": int(bw), "bbox_h": int(bh),
        "aspect": round(aspect, 3), "fill": round(fill, 3), "coverage": round(coverage, 3),
        "width_share": round(width_share, 3), "touches_border": touches, "cropped": cropped,
        "symmetry": round(symmetry, 3), "side_cue": round(scue, 3), "sharpness": round(sharpness, 1), "std_lum": round(std_lum, 1),
        "mean_lum": round(mean_lum, 1), "edge_upper": round(edge_upper, 2), "edge_all": round(edge_all, 2),
        "sat": round(sat, 1), "skin_frac": round(skin_frac, 3), "skin_upper": round(skin_upper, 3),
        "bg_std": round(bg_std, 1), "bg_uniform": round(bg_uniform, 3), "front_cue": round(front_cue, 3),
        "quality_terms": {"sharp": round(sharp_n, 3), "res": round(res_n, 3), "contrast": round(contrast_n, 3),
                          "frame": round(frame_n, 3), "complete": round(complete_n, 3), "bg": round(bg_n, 3)},
        "quality": round(quality, 4), "usable": usable, "reject_reason": reject_reason,
    })
    return out


def classify(m, hint=None):
    """Heuristic view guess from the silhouette aspect ratio (hv / wv of the bbox).

    `wide`  1.35 <= h/w <= 2.6  -> front or back view (resolved in `assign` by `front_cue`)
    `narrow` h/w > 2.6          -> left or right side view, split here by `side_cue`
                                   (|side_cue| < SIDE_CUE_MIN stays `narrow`, resolved in `assign` by quality)
    `closeup` h/w < 1.35        -> head/detail close-up, not a full-body view
    """
    if hint in VIEWS:
        group = "wide" if hint in ("front", "back") else "narrow"
        return {"view": hint, "group": group, "source": "user_hint", "confidence": 1.0}
    aspect = float(m.get("aspect") or 0.0)
    if m.get("empty") or aspect <= 0.0:
        return {"view": "other", "group": "other", "source": "heuristic", "confidence": 0.0}
    if aspect < 1.35:
        return {"view": "closeup", "group": "closeup", "source": "heuristic", "confidence": 0.8}
    if aspect <= 2.6:
        if m.get("fill", 1.0) < 0.12:
            return {"view": "other", "group": "other", "source": "heuristic", "confidence": 0.3}
        return {"view": "wide", "group": "wide", "source": "heuristic", "confidence": 0.6}
    if aspect > 6.0:
        return {"view": "other", "group": "other", "source": "heuristic", "confidence": 0.3}
    scue = float(m.get("side_cue") or 0.0)
    if abs(scue) >= SIDE_CUE_MIN:
        return {"view": "right" if scue > 0 else "left", "group": "narrow", "source": "heuristic",
                "confidence": round(min(0.9, 0.55 + 3.0 * abs(scue)), 2)}
    return {"view": "narrow", "group": "narrow", "source": "heuristic", "confidence": 0.5}


def assign(photos, primary=None, symmetric_min=SYMMETRY_MIN, front_cue_split=FRONT_CUE_SPLIT):
    """Fill the generator slots and roles from assessed photos.

    photos: list of dicts with keys `index`, `image`, `assess` (assess() result), `guess`
    (classify() result). `primary`: optional override (photo index int, or view name str).
    Returns (assignment, slots) where assignment is a report-ready dict and slots maps
    view -> photo dict for every filled slot.

    Rules (auto mode):
      * explicit `view` hints fill their slot first (best quality wins a contested slot);
      * wide photos with front_cue >= split are front candidates: the best cue*quality one
        fills `front`; wide photos below the split fill `back` by quality (a lone back-like
        photo goes to `back`, never mislabelled as front);
      * narrow photos with a confident side cue fill their own slot (`left` or `right`,
        best quality wins a contested slot, the rest become evidence for that view);
        ambiguous narrow photos fill whatever side slot is still empty by quality;
      * remaining wide/narrow photos become `evidence` for their guessed view, close-ups and
        odd shapes become `detail`, unusable photos are `rejected` with a reason;
      * the primary is the `front` occupant, or the best quality occupant of any slot;
      * a manual override (index or view name) promotes a usable photo to primary (and to
        its slot if it was evidence/detail); invalid or rejected overrides are ignored.
    """
    n = len(photos)
    by_index = {p["index"]: p for p in photos}
    for p in photos:
        p["role"] = None
        p["view"] = None
        p["slot"] = None
        p["reject_reason"] = None
        if not p["assess"].get("usable"):
            p["role"] = "rejected"
            p["view"] = p["guess"]["view"]
            p["reject_reason"] = p["assess"].get("reject_reason") or "unusable"

    slots = {v: None for v in VIEWS}

    def take_slot(v, p):
        slots[v] = p["index"]
        p["slot"] = v
        p["view"] = v

    # 1) explicit view hints fill their slot first (best quality wins a contested slot)
    for v in VIEWS:
        cands = [p for p in photos
                 if p["role"] is None and p["slot"] is None and p["guess"].get("source") == "user_hint"
                 and p["guess"]["view"] == v]
        if cands:
            cands.sort(key=lambda p: (-p["assess"]["quality"], p["index"]))
            take_slot(v, cands[0])
            for p in cands[1:]:
                p["role"] = "evidence"
                p["view"] = v

    # 2) unhinted wide photos -> front (front_cue) / back (quality among back-like)
    wide = [p for p in photos if p["role"] is None and p["slot"] is None and p["guess"]["group"] == "wide"]
    for p in wide:
        p["front_like"] = float(p["assess"].get("front_cue") or 0.0) >= front_cue_split
    if slots["front"] is None:
        fc = [p for p in wide if p["front_like"]]
        if fc:
            p = max(fc, key=lambda p: (p["assess"]["front_cue"] * p["assess"]["quality"],
                                       p["assess"]["quality"], -p["index"]))
            take_slot("front", p)
    if slots["back"] is None:
        bc = [p for p in wide if p["slot"] is None and not p["front_like"]]
        if bc:
            p = max(bc, key=lambda p: (p["assess"]["quality"], -p["assess"]["front_cue"], -p["index"]))
            take_slot("back", p)
    for p in wide:
        if p["role"] is None and p["slot"] is None:
            p["role"] = "evidence"
            p["view"] = "front" if p["front_like"] else "back"

    # 3) unhinted narrow photos: the side cue decides left/right, ambiguous ones fill free slots
    narrow = [p for p in photos if p["role"] is None and p["slot"] is None and p["guess"]["group"] == "narrow"]
    narrow.sort(key=lambda p: (-p["assess"]["quality"], p["index"]))
    for p in narrow:
        gv = p["guess"]["view"]
        if gv in ("left", "right"):
            if slots[gv] is None:
                take_slot(gv, p)
            else:
                p["role"] = "evidence"
                p["view"] = gv
    for p in narrow:
        if p["role"] is not None or p["slot"] is not None:
            continue
        if slots["left"] is None:
            take_slot("left", p)
        elif slots["right"] is None:
            take_slot("right", p)
        else:
            p["role"] = "evidence"
            p["view"] = "left"

    # 4) the rest: close-ups / odd shapes become detail evidence
    for p in photos:
        if p["role"] is None and p["slot"] is None:
            p["role"] = "detail"
            gv = p["guess"]["view"]
            p["view"] = gv if gv in VIEWS else ("closeup" if p["guess"]["group"] == "closeup" else "other")

    def default_primary():
        occ = [by_index[i] for i in slots.values() if i is not None]
        if not occ:
            return None
        bonus = {"front": 1.0, "back": 0.85, "left": 0.7, "right": 0.7}
        return max(occ, key=lambda p: (p["assess"]["quality"] * bonus.get(p["slot"], 0.5),
                                       p["slot"] == "front", -p["index"]))["index"]

    prim_idx = default_primary()
    override_raw = primary
    override_applied = False
    if primary is not None and not isinstance(primary, bool):
        idx, view_hint = None, None
        if isinstance(primary, int):
            idx = primary if 0 <= primary < n else None
        elif isinstance(primary, str):
            s = primary.strip().lower()
            if s.isdigit():
                idx = int(s) if 0 <= int(s) < n else None
            elif s in VIEWS:
                view_hint = s
                if slots[s] is not None:
                    idx = slots[s]
                else:
                    # promote the best usable evidence/detail photo guessed as that view
                    cands = [p for p in photos if p["role"] not in (None, "rejected") and p["slot"] is None
                             and (p.get("view") == s or p["guess"]["view"] == s)]
                    if cands:
                        cands.sort(key=lambda p: (-p["assess"]["quality"], p["index"]))
                        idx = cands[0]["index"]
        if idx is not None and by_index[idx]["role"] != "rejected":
            p = by_index[idx]
            if p["slot"] is None:
                target = p["view"] if p["view"] in VIEWS else view_hint
                if target in VIEWS:
                    oc = slots[target]
                    if oc is not None and oc != idx:
                        old = by_index[oc]
                        old["slot"] = None
                        old["role"] = "evidence"
                        old["view"] = target
                    take_slot(target, p)
            if p["slot"] is not None:
                prim_idx = idx
                override_applied = True

    if prim_idx is None:
        # no slots filled; nothing can be primary
        pass
    for v, idx in slots.items():
        if idx is not None:
            by_index[idx]["role"] = "primary" if idx == prim_idx else "secondary"

    prim = by_index.get(prim_idx) if prim_idx is not None else None
    symmetric = bool(prim is not None and prim["assess"].get("symmetry", 0.0) >= symmetric_min)
    out = {
        "primary": prim["index"] if prim else None,
        "primary_photo": prim["image"] if prim else None,
        "primary_quality": prim["assess"]["quality"] if prim else None,
        "primary_override": override_raw,
        "primary_override_applied": bool(override_applied),
        "symmetric": symmetric,
        "symmetric_min": symmetric_min,
        "front_cue_split": front_cue_split,
        "slots": {v: (by_index[i]["image"] if i is not None else None) for v, i in slots.items()},
        "slot_indices": {v: i for v, i in slots.items()},
        "photos": [],
    }
    role_rank = {"primary": 0, "secondary": 1, "evidence": 2, "detail": 3, "rejected": 4}
    for p in sorted(photos, key=lambda p: (role_rank.get(p["role"], 9), p["index"])):
        a = p["assess"]
        out["photos"].append({
            "index": p["index"], "image": p["image"], "role": p["role"], "view": p["view"],
            "slot": p["slot"], "guess": p["guess"], "reject_reason": p.get("reject_reason"),
            "quality": a.get("quality", 0.0),
            "cues": {k: a.get(k) for k in ("aspect", "fill", "coverage", "cropped", "touches_border", "symmetry",
                                           "side_cue", "sharpness", "std_lum", "sat", "skin_upper", "edge_upper",
                                           "front_cue", "bg_uniform", "bbox_w", "bbox_h", "width", "height")},
        })
    return out, {v: by_index[i] for v, i in slots.items() if i is not None}


def mesh_view_masks(V, F, shapes, npts=250_000, dilate=True):
    """Fast point-splat silhouette masks of a mesh at canonical view resolutions.

    shapes: view -> (height, width). Surface points are sampled once and projected to every view.
    """
    import trimesh

    from . import raster

    pts, _ = trimesh.sample.sample_surface(trimesh.Trimesh(V, F, process=False), int(npts), seed=1)
    out = {}
    for view, (hh, ww) in shapes.items():
        uv = raster.project(view, pts)
        c = np.floor(uv[:, 0]).astype(np.int32)
        r = np.floor(uv[:, 1]).astype(np.int32)
        ok = (c >= 0) & (c < ww) & (r >= 0) & (r < hh)
        m = np.zeros((hh, ww), dtype=bool)
        m[r[ok], c[ok]] = True
        if dilate:
            d = m.copy()
            d[1:] |= m[:-1]
            d[:-1] |= m[1:]
            d[:, 1:] |= m[:, :-1]
            d[:, :-1] |= m[:, 1:]
            m = d
        out[view] = m
    return out


def mirror_mask(mask):
    return np.asarray(mask, dtype=bool)[:, ::-1].copy()


def mirror_rgba(cutout):
    return cutout.transpose(Image.FLIP_LEFT_RIGHT)


def _mirror_frame_mask(src_mask, src_view, dst_view):
    """Re-express a canonical silhouette of src_view in the canonical frame of its mirror view."""
    from . import targets

    if MIRROR_PAIRS.get(src_view) != dst_view:
        raise ValueError(f"not a mirror pair: {src_view} -> {dst_view}")
    axis = "x" if src_view in ("front", "back") else "y"
    fine = targets.sample_fine(np.asarray(src_mask, dtype=bool), src_view, *targets.fine_grid(axis))
    return targets.sample_view(fine, axis, dst_view)


def mirror_ref_rgb(ref_rgb, src_view, dst_view):
    """Horizontal mirror of a canonical RGB ref image into the mirror view frame."""
    from . import prep

    im = Image.fromarray(np.asarray(ref_rgb, dtype=np.uint8)[:, ::-1].copy())
    hh, ww = prep.SHAPES[dst_view]
    if im.size != (ww, hh):
        im = im.resize((ww, hh), Image.LANCZOS)
    return np.asarray(im)


def _mirror_missing(observed_masks, observed_refs, symmetric):
    """Mirror a missing view from its observed opposite when the primary silhouette is symmetric."""
    from . import prep

    mirrored, mirrored_masks, mirrored_refs = {}, {}, {}
    if not symmetric:
        return mirrored, mirrored_masks, mirrored_refs
    for v in VIEWS:
        src = MIRROR_PAIRS[v]
        if v in observed_masks or src not in observed_masks:
            continue
        mm = _mirror_frame_mask(observed_masks[src], src, v)
        rr = mirror_ref_rgb(observed_refs[src], src, v)
        mirrored[v] = src
        mirrored_masks[v] = mm
        mirrored_refs[v] = rr
    return mirrored, mirrored_masks, mirrored_refs


def _save_refs(refs_dir, v, rgb, mask):
    import os

    Image.fromarray(rgb).save(os.path.join(refs_dir, v + ".png"))
    Image.fromarray((np.asarray(mask, dtype=np.uint8)) * 255).save(os.path.join(refs_dir, v + "_mask.png"))


def _photo_rows(metas):
    role_rank = {"primary": 0, "secondary": 1, "evidence": 2, "detail": 3, "rejected": 4}
    rows = []
    for p in sorted(metas, key=lambda q: (role_rank.get(q.get("role") or "", 9), q["index"])):
        a = p["assess"]
        rows.append({
            "index": p["index"], "image": p["image"], "role": p.get("role"), "view": p.get("view"),
            "slot": p.get("slot"), "guess": p.get("guess"), "quality": a.get("quality", 0.0),
            "quality_terms": a.get("quality_terms"), "reject_reason": p.get("reject_reason"),
            "cues": {k: a.get(k) for k in ("aspect", "fill", "coverage", "cropped", "touches_border", "symmetry",
                                           "side_cue", "sharpness", "std_lum", "sat", "skin_upper", "edge_upper",
                                           "front_cue", "bg_uniform", "bbox_w", "bbox_h", "width", "height",
                                           "mask_px")},
        })
    return rows


def prepare_photos(photos, refs_dir, cut_dir, primary=None, symmetric_min=SYMMETRY_MIN,
                   front_cue_split=FRONT_CUE_SPLIT):
    """Auto mode: assess unordered photos, assign roles/slots, build canonical refs and cutouts.

    Only observed slot views are written as generator cutouts and sampled for colour labels; a missing
    view is added to the geometry masks only when the primary silhouette is symmetric (mirrored from its
    observed opposite). Every usable non-slot photo keeps a canonical mask for the evidence IoU table.
    """
    import os

    from . import prep

    os.makedirs(refs_dir, exist_ok=True)
    os.makedirs(cut_dir, exist_ok=True)
    metas = []
    for i, ph in enumerate(photos):
        if isinstance(ph, str):
            ph = {"path": ph}
        path = ph.get("path") or ph.get("image")
        if not path or not os.path.exists(path):
            raise FileNotFoundError(path or f"photo #{i}")
        im = Image.open(path)
        has_alpha = prep._has_alpha(im)
        raw_im = None if has_alpha else im.convert("RGB")
        cutout = im.convert("RGBA") if has_alpha else prep.remove_background(im)
        a = assess(cutout, raw_im)
        g = classify(a, ph.get("view"))
        metas.append({"index": i, "image": path, "assess": a, "guess": g, "hint": ph.get("view"),
                      "cutout": cutout, "had_alpha": has_alpha})

    assignment, slots = assign(metas, primary=primary, symmetric_min=symmetric_min,
                               front_cue_split=front_cue_split)
    observed, observed_cut, observed_masks, observed_refs, info = [], {}, {}, {}, {}
    for v in VIEWS:
        p = slots.get(v)
        if p is None:
            continue
        mask, ref_rgb = prep.canonical_from_alpha(p["cutout"], v)
        _save_refs(refs_dir, v, ref_rgb, mask)
        gen_cut = p["cutout"] if p["had_alpha"] else prep._pad_square(p["cutout"])
        gen_cut.save(os.path.join(cut_dir, v + ".png"))
        observed.append(v)
        observed_cut[v] = gen_cut
        observed_masks[v] = mask
        observed_refs[v] = ref_rgb
        info[v] = {"index": p["index"], "image": p["image"], "role": p["role"], "mask_px": int(mask.sum()),
                   "cutout_size": list(gen_cut.size), "had_alpha": bool(p["had_alpha"]), "explicit_mask": False}

    mirrored, mirrored_masks, mirrored_refs = _mirror_missing(observed_masks, observed_refs,
                                                              assignment["symmetric"])
    for v in mirrored:
        _save_refs(refs_dir, v, mirrored_refs[v], mirrored_masks[v])
        info[v] = {"mirrored_from": mirrored[v], "mask_px": int(mirrored_masks[v].sum()), "symmetric": True}

    ev_masks = []
    for p in metas:
        if p.get("role") in ("evidence", "detail") and p["assess"].get("usable") and p.get("view") in VIEWS:
            try:
                m, _ = prep.canonical_from_alpha(p["cutout"], p["view"])
                ev_masks.append({"index": p["index"], "view": p["view"], "mask": m})
            except Exception:  # noqa: BLE001 - empty silhouette: no canonical mask
                pass

    masks = dict(observed_masks)
    masks.update(mirrored_masks)
    return {
        "mode": "auto", "assignment": assignment, "slots": slots, "observed": observed,
        "geom": [v for v in VIEWS if v in masks], "mirrored": mirrored, "cutouts": observed_cut,
        "masks": masks, "observed_masks": observed_masks, "mirrored_masks": mirrored_masks,
        "evidence_masks": ev_masks, "info": info, "photos": metas,
    }


def prepare_labeled(views_spec, refs_dir, cut_dir, primary=None, symmetric_min=SYMMETRY_MIN):
    """Explicitly labelled mode (`views`: {front: {...}, left: {...}}): trust the labels.

    Each supplied view fills its slot; the primary is chosen by quality (view bonus) or the `primary`
    override (view name or index in VIEWS order); a missing opposite view is mirrored only when the
    primary silhouette is symmetric. Explicit mask/ref files are passed through prep.prepare unchanged.
    """
    import os

    from . import prep

    os.makedirs(refs_dir, exist_ok=True)
    os.makedirs(cut_dir, exist_ok=True)
    present, cutouts, prep_info = prep.prepare(views_spec, refs_dir, cut_dir)
    metas, slots = [], {}
    for i, v in enumerate(present):
        cut = cutouts[v]
        a = assess(cut)
        g = {"view": v, "group": "wide" if v in ("front", "back") else "narrow", "source": "user_hint",
             "confidence": 1.0}
        p = {"index": i, "image": prep_info[v]["image"], "view": v, "slot": v, "guess": g, "assess": a}
        metas.append(p)
        slots[v] = p
    override_raw = primary
    override_applied = False
    prim = None
    if primary is not None and not isinstance(primary, bool):
        if isinstance(primary, int) and 0 <= primary < len(present):
            prim = metas[primary]
            override_applied = True
        elif isinstance(primary, str):
            s = primary.strip().lower()
            if s in slots:
                prim = slots[s]
                override_applied = True
            elif s.isdigit() and 0 <= int(s) < len(present):
                prim = metas[int(s)]
                override_applied = True
    if prim is None:
        bonus = {"front": 1.0, "back": 0.85, "left": 0.7, "right": 0.7}
        prim = max(metas, key=lambda p: (p["assess"]["quality"] * bonus.get(p["slot"], 0.5), -p["index"]))
    for p in metas:
        p["role"] = "primary" if p is prim else "secondary"
        p["reject_reason"] = None
    symmetric = bool(prim["assess"].get("symmetry", 0.0) >= symmetric_min)
    for p in metas:
        prep_info[p["view"]].update(role=p["role"], index=p["index"], quality=p["assess"].get("quality"))
    observed_masks = {v: (np.asarray(Image.open(os.path.join(refs_dir, v + "_mask.png")).convert("L")) > 127)
                      for v in present}
    observed_refs = {v: np.asarray(Image.open(os.path.join(refs_dir, v + ".png")).convert("RGB")) for v in present}
    mirrored, mirrored_masks, mirrored_refs = _mirror_missing(observed_masks, observed_refs, symmetric)
    for v in mirrored:
        _save_refs(refs_dir, v, mirrored_refs[v], mirrored_masks[v])
        prep_info[v] = {"mirrored_from": mirrored[v], "mask_px": int(mirrored_masks[v].sum()), "symmetric": True}
    assignment = {
        "primary": prim["index"], "primary_photo": prim["image"], "primary_quality": prim["assess"]["quality"],
        "primary_override": override_raw, "primary_override_applied": override_applied, "symmetric": symmetric,
        "symmetric_min": symmetric_min, "front_cue_split": FRONT_CUE_SPLIT,
        "slots": {v: (prep_info[v]["image"] if v in present else None) for v in VIEWS},
        "slot_indices": {v: (slots[v]["index"] if v in slots else None) for v in VIEWS},
        "photos": _photo_rows(metas),
    }
    masks = dict(observed_masks)
    masks.update(mirrored_masks)
    return {
        "mode": "views", "assignment": assignment, "slots": slots, "observed": list(present),
        "geom": [v for v in VIEWS if v in masks], "mirrored": mirrored, "cutouts": cutouts,
        "masks": masks, "observed_masks": observed_masks, "mirrored_masks": mirrored_masks,
        "evidence_masks": [], "info": prep_info, "photos": metas,
    }

