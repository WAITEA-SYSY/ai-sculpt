"""Photo -> 3D pipeline: prepare views, generate (Hunyuan3D-2mv), align, SDF, silhouette refinement, labels, field."""
from __future__ import annotations

import json
import os
import time

import numpy as np
from PIL import Image

from . import exact_sdf, field_io, gen, label_ref2, mesh_fields, prep, refine_field, regions, residuals, sil_repair, targets

VIEWS = ("front", "left", "right", "back")
LO = (-240, -128, -16)
HI = (240, 128, 928)


class Cancelled(Exception):
    pass


def _fill_missing_views(refs_dir, present):
    """M1 fallback for missing views: synthesise the canonical ref + mask of every absent view from a
    present view so targets/refinement/labels always see 4 views.

    left<->right and front<->back are mirror pairs (flip horizontally); any other mapping (e.g. a side
    view from the single front photo) squeezes the source view to the target frame, which keeps the
    height/colour correspondence by row but is only a naive guess (M2 replaces it with evidence roles).
    Returns (masks dict for all 4 views, fallback map dst -> src).
    """
    present_set = set(present)
    masks = {v: (np.asarray(Image.open(os.path.join(refs_dir, v + "_mask.png")).convert("L")) > 127) for v in present}
    fallback = {}
    for v, opp in (("back", "front"), ("front", "back"), ("right", "left"), ("left", "right")):
        if v in present_set:
            continue
        src = opp if opp in present_set else present[0]
        hh, ww = prep.SHAPES[v]
        mimg = Image.open(os.path.join(refs_dir, src + "_mask.png")).convert("L")
        rimg = Image.open(os.path.join(refs_dir, src + ".png")).convert("RGB")
        if {src, v} in ({"left", "right"}, {"front", "back"}):
            mimg = mimg.transpose(Image.FLIP_LEFT_RIGHT)
            rimg = rimg.transpose(Image.FLIP_LEFT_RIGHT)
        if mimg.size != (ww, hh):
            mimg = mimg.resize((ww, hh), Image.LANCZOS)
        if rimg.size != (ww, hh):
            rimg = rimg.resize((ww, hh), Image.LANCZOS)
        mimg.save(os.path.join(refs_dir, v + "_mask.png"))
        rimg.save(os.path.join(refs_dir, v + ".png"))
        masks[v] = np.asarray(mimg) > 127
        fallback[v] = src
    return {v: masks[v] for v in VIEWS}, fallback


def run_photo_to_3d(views_spec, out_dir, params=None, emit=None, cancel=None, worker_cfg=None):
    """views_spec: dict view -> {"image": path, "mask": path?, "ref": path?}. Emits progress via emit(stage, frac, msg)."""
    params = dict(params or {})
    worker_cfg = worker_cfg or {}
    t_all = time.time()
    timings = {}

    def emit_stage(stage, frac, msg=""):
        if emit:
            emit(stage, max(0.0, min(1.0, float(frac))), str(msg))

    def check_cancel():
        if cancel is not None and cancel():
            raise Cancelled()

    os.makedirs(out_dir, exist_ok=True)
    name = str(params.get("name") or "model").strip().replace(" ", "_") or "model"
    h = float(params.get("h", 2.0))
    band = float(params.get("band", 4.0))
    steps = int(params.get("steps", 50))
    seed = int(params.get("seed", 1234))
    octree = int(params.get("octree", 384))
    cfg = float(params.get("cfg", 7.5))
    rounds = int(params.get("rounds", 4))
    relax = int(params.get("relax", 1))
    sweeps = int(params.get("sweeps", 8))
    blur = float(params.get("blur", 3.0))
    median = int(params.get("median", 3))
    workers = int(params.get("workers", max(1, min(10, (os.cpu_count() or 4) - 2))))
    lo = np.array(LO, dtype=np.int64)
    hi = np.array(HI, dtype=np.int64)

    # ---------------- 1. prep ----------------
    t = time.time()
    emit_stage("prep", 0.05, "preparing reference views")
    refs_dir = os.path.join(out_dir, "refs")
    cut_dir = os.path.join(out_dir, "views")
    present, cutouts, prep_info = prep.prepare(views_spec, refs_dir, cut_dir)
    masks, fallback = _fill_missing_views(refs_dir, present)
    timings["prep"] = round(time.time() - t, 1)
    check_cancel()

    # ---------------- 2. generate ----------------
    t = time.time()
    gen_dir = os.path.join(out_dir, "gen")
    meta_path = os.path.join(gen_dir, "meta.json")
    old, reuse = None, False
    if bool(params.get("reuse", True)) and os.path.exists(meta_path) and os.path.exists(os.path.join(gen_dir, "mesh.obj")):
        try:
            with open(meta_path, encoding="utf-8") as f:
                old = json.load(f)
            reuse = (old.get("steps") == steps and old.get("seed") == seed and old.get("octree") == octree
                     and abs(float(old.get("cfg", -1)) - cfg) < 1e-9 and sorted(old.get("views", [])) == sorted(present))
        except Exception:  # noqa: BLE001
            reuse = False
    if reuse:
        meta = old
        emit_stage("generate", 1.0, "reusing cached generation")
    else:
        meta = gen.generate({v: cutouts[v] for v in present}, gen_dir, steps=steps, seed=seed, octree=octree, cfg=cfg,
                            emit=emit_stage, cancel=cancel)
    timings["generate"] = round(time.time() - t, 1)
    check_cancel()

    # ---------------- 3. align ----------------
    t = time.time()
    emit_stage("align", 0.02, "loading generated mesh")
    V, F = mesh_fields.load_mesh(meta["mesh_obj"])
    M, oinfo = mesh_fields.align_orientation(V, F, masks)
    V0 = mesh_fields.normalize_initial(V @ M.T)
    emit_stage("align", 0.2, f"orientation {oinfo['orientation_index']} coarse mean {oinfo['coarse_mean']}")
    Vw, Fw, fitinfo = mesh_fields.fit_anisotropic(V0, F, masks, emit=emit_stage)
    np.savez(os.path.join(out_dir, "aligned.npz"), V=Vw, F=Fw)
    emit_stage("align", 1.0, f"alignment splat {fitinfo['splat']}")
    timings["align"] = round(time.time() - t, 1)
    check_cancel()

    # ---------------- 4. field (voxel EDT) ----------------
    t = time.time()
    phi = mesh_fields.edt_field(Vw, Fw, h, lo, hi, emit=emit_stage)
    timings["field"] = round(time.time() - t, 1)
    check_cancel()

    # ---------------- 5. exact signed band ----------------
    t = time.time()
    phi, einfo = exact_sdf.exact_band(phi, lo, h, Vw, Fw, band_mm=6.0, workers=workers, emit=emit_stage)
    timings["exact"] = round(time.time() - t, 1)
    check_cancel()

    # ---------------- 6. silhouette refinement ----------------
    t = time.time()
    T, _, _ = targets.build(masks)
    tmasks = {v: np.asarray(T[v], dtype=bool) for v in VIEWS}
    raw0 = residuals.report((phi, lo, h), masks)
    emit_stage("refine", 0.03, "targets built; refining")

    def round_emit(rnd):
        def f(_stage, frac, msg=""):
            emit_stage("refine", 0.05 + 0.65 * (rnd + frac) / max(1, rounds), msg)
        return f

    sdfs = refine_field.fine_sdfs(phi.shape, lo, h, masks, blur=blur)
    emit_stage("refine", 0.05, "target SDFs sampled")
    for rnd in range(rounds):
        check_cancel()
        phi, _ = refine_field.refine(phi, lo, h, masks, rounds=1, pad_mm=4.0, verbose=False, smax_k=0.0, sdfs=sdfs)
        emit_stage("refine", 0.05 + 0.65 * (rnd + 1) / max(1, rounds), f"round {rnd + 1}/{rounds}")
    raw_ref = residuals.report((phi, lo, h), masks)
    if sweeps > 0:
        emit_stage("refine", 0.72, "silhouette repair")
        sil_repair.repair(phi, lo, h, tmasks, sweeps=sweeps, verbose=False, relax_px=relax)
        refine_field.keep_main(phi, verbose=False)
    emit_stage("refine", 0.82, "median denoise")
    if median >= 3:
        from scipy import ndimage
        phi = ndimage.median_filter(phi, size=median).astype(np.float32)
        refine_field.keep_main(phi, verbose=False)
    raw_fin = residuals.report((phi, lo, h), masks)
    tgt_fin = residuals.report((phi, lo, h), tmasks)
    emit_stage("refine", 1.0, "refinement done")
    timings["refine"] = round(time.time() - t, 1)
    check_cancel()

    # ---------------- 7. labels ----------------
    t = time.time()
    emit_stage("label", 0.05, "colour-class labels")
    regions_tbl = regions.default_regions()
    styles = regions.default_styles()
    labels, lstats = label_ref2.compute_labels(phi, lo, h, refs_dir, regions_tbl, styles, verbose=False)
    emit_stage("label", 1.0, "labels done")
    timings["label"] = round(time.time() - t, 1)
    check_cancel()

    # ---------------- 8. write field + report ----------------
    t = time.time()
    emit_stage("write", 0.1, "writing .field")
    lo_s = np.array(LO, dtype=np.int64)
    fld = field_io.field_from_dense(phi, labels, lo_s, h, band, regions_tbl, styles)
    field_path = os.path.join(out_dir, name + ".field")
    nbytes = field_io.write_field(field_path, fld)
    timings["write"] = round(time.time() - t, 1)

    def iou_dict(r):
        return {v: round(float(r[v]["iou"]), 4) for v in VIEWS}, round(float(np.mean([r[v]["iou"] for v in VIEWS])), 4)

    raw_iou, raw_mean = iou_dict(raw_fin)
    tgt_iou, tgt_mean = iou_dict(tgt_fin)
    report = {
        "name": name, "field": field_path, "field_bytes": int(nbytes), "h_mm": h, "band": band,
        "views_present": present, "views_fallback": fallback, "prep": prep_info,
        "params": {"steps": steps, "seed": seed, "octree": octree, "cfg": cfg, "rounds": rounds, "relax": relax,
                   "sweeps": sweeps, "blur": blur, "median": median, "workers": workers},
        "generate": meta, "orientation": oinfo, "fit": fitinfo, "exact": einfo,
        "timings_s": timings, "total_s": round(time.time() - t_all, 1),
        "silhouette_raw": raw_fin, "silhouette_targets": {v: {"iou": round(float(tgt_fin[v]["iou"]), 4),
                                                              "miss": tgt_fin[v]["miss"], "extra": tgt_fin[v]["extra"]}
                                                           for v in VIEWS},
        "iou_raw": raw_iou, "iou_raw_mean": raw_mean, "iou_targets": tgt_iou, "iou_targets_mean": tgt_mean,
        "iou_raw_before_refine": {v: round(float(raw0[v]["iou"]), 4) for v in VIEWS},
        "iou_raw_after_refine_before_repair": {v: round(float(raw_ref[v]["iou"]), 4) for v in VIEWS},
        "labels": lstats,
        "field_stats": {"regions": len(regions_tbl), "band_blocks": len(fld["band_blocks"]), "solid_blocks": len(fld["solid"])},
    }
    report_path = os.path.join(out_dir, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    emit_stage("write", 1.0, f"done: raw mean IoU {raw_mean} (targets {tgt_mean})")
    return report
