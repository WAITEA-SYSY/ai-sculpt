"""Photo -> 3D pipeline (M4, evidence-driven): assess photos, assign roles, generate seeds (+ a head
crop of a close-up photo), align, SDF, optional local h=1 head patch graft, silhouette refinement over
evidence-backed views, colour labels, field, optional paintpbr texture.

Two input modes:
  * auto (`photos`): an unordered list of photo paths (or {path, view?} hints). Every photo is assessed,
    assigned a role (primary / secondary / evidence / detail / rejected) and a view slot; only occupied
    slots are generated from, and a missing view is mirrored only when the primary silhouette is symmetric.
  * views (`views`): explicitly labelled views {front: {image, mask?, ref?}, ...} (no evidence analysis,
    labels are trusted).
"""
from __future__ import annotations

import json
import os
import shutil
import time

import numpy as np

from . import detail, evidence, exact_sdf, field_io, gen, label_ref2, mesh_fields, refine_field, regions, residuals, sil_repair, targets, texture

VIEWS = ("front", "left", "right", "back")
LO = (-240, -128, -16)
HI = (240, 128, 928)


class Cancelled(Exception):
    pass


def _iou(a, b):
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    u = int((a | b).sum())
    return round(float((a & b).sum()) / u, 4) if u else 0.0


def _seed_list(params, seed):
    seeds_param = params.get("seeds")
    if seeds_param:
        lst = seeds_param if isinstance(seeds_param, (list, tuple)) else [seeds_param]
        seeds = [int(s) for s in lst]
        explicit = True
    else:
        n_seeds = max(1, int(params.get("seed_count", 1)))
        seeds = [int(seed) + k for k in range(n_seeds)]
        explicit = False
    seeds = list(dict.fromkeys(seeds))
    if len(seeds) > 8:
        raise ValueError("too many seeds (max 8)")
    return seeds, explicit


def run_photo_to_3d(views_spec=None, out_dir=None, params=None, emit=None, cancel=None, worker_cfg=None,
                    photos=None, primary=None):
    """Run one photo_to_3d job. Emits progress via emit(stage, frac, msg); returns the report dict."""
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

    if not out_dir:
        raise ValueError("out_dir is required")
    os.makedirs(out_dir, exist_ok=True)
    name = str(params.get("name") or "model").strip().replace(" ", "_") or "model"
    h = float(params.get("h", 2.0))
    band = float(params.get("band", 4.0))
    steps = int(params.get("steps", 30))
    seed = int(params.get("seed", 1234))
    octree = int(params.get("octree", 384))
    cfg = float(params.get("cfg", 7.5))
    refine_mode = str(params.get("refine", "hull")).strip().lower()
    if refine_mode not in ("hull", "none"):
        raise ValueError("refine must be 'hull' or 'none'")
    rounds = int(params.get("rounds", 3))
    relax = int(params.get("relax", 1))
    sweeps = int(params.get("sweeps", 8))
    blur = float(params.get("blur", 3.0))
    median = int(params.get("median", 3))
    if refine_mode == "none":
        # the Rust pipeline does the smooth silhouette refinement on this raw field
        rounds = 0
        sweeps = 0
        median = 0
    detail_on = bool(params.get("detail", True))
    # optional "mesh" mode: use an already built mesh (Sculta / Blender / any OBJ-STL-GLB, mm) instead of
    # running Hunyuan3D-2mv; the mesh goes straight to the voxel field + Rust refinement and paint
    mesh_in = params.get("mesh")
    mesh_in = os.path.abspath(str(mesh_in)) if mesh_in else None
    mesh_frame = str(params.get("mesh_frame", "world")).strip().lower()
    if mesh_frame not in ("world", "align"):
        raise ValueError("mesh_frame must be 'world' or 'align'")
    if mesh_in:
        detail_on = False
    detail_steps = int(params.get("detail_steps", steps))
    detail_octree = int(params.get("detail_octree", octree))
    paint_on = bool(params.get("paint", False))
    workers = int(params.get("workers", max(1, min(10, (os.cpu_count() or 4) - 2))))
    align_sample = int(params.get("align_sample", 300_000))
    align_rounds = int(params.get("align_rounds", 4))
    align_orient_sample = int(params.get("align_orient_sample", 40_000))
    align_tol = float(params.get("align_tol", 2e-5))
    align_max_iter = int(params.get("align_max_iter", 8))
    # the world-field domain (lo/hi) is derived from the aligned mesh after seed selection (step 3b)
    auto = bool(photos)
    if not auto and not views_spec:
        raise ValueError("no photos or views supplied")

    # ---------------- 1. prep (evidence analysis + canonical refs/cutouts) ----------------
    t = time.time()
    emit_stage("prep", 0.05, "analysing photos" if auto else "preparing reference views")
    refs_dir = os.path.join(out_dir, "refs")
    cut_dir = os.path.join(out_dir, "views")
    for d in (refs_dir, cut_dir):
        if os.path.isdir(d):
            shutil.rmtree(d)
    if auto:
        pr = evidence.prepare_photos(photos, refs_dir, cut_dir, primary=primary)
    else:
        pr = evidence.prepare_labeled(views_spec, refs_dir, cut_dir, primary=primary)
    assignment = pr["assignment"]
    observed = pr["observed"]
    geom = pr["geom"]
    mirrored = pr["mirrored"]
    if not observed:
        raise ValueError("no usable photos: every photo was rejected or had no usable silhouette")
    geom_masks = {v: pr["masks"][v] for v in geom}
    emit_stage("prep", 1.0, f"primary {os.path.basename(assignment['primary_photo'] or '?')} "
                            f"({next((v for v, i in assignment['slot_indices'].items() if i == assignment['primary']), '?')}); "
                            f"observed {observed}, mirrored {mirrored or 'none'}")
    timings["prep"] = round(time.time() - t, 1)
    check_cancel()

    # ---------------- 2. generate (main seeds + optional head crop of a close-up, one model load) --------
    t = time.time()
    seeds, seeds_explicit = _seed_list(params, seed)
    gen_dir = os.path.join(out_dir, "gen")
    gen_views = {v: pr["cutouts"][v] for v in observed}
    reuse = bool(params.get("reuse", True))
    # close-up detail photo -> square head crop (highest quality detail photo)
    detail_photo = None
    detail_crop = None
    detail_crop_info = None
    if detail_on:
        meta_by_idx = {m["index"]: m for m in pr.get("photos", [])}
        cands = [p for p in assignment["photos"]
                 if p.get("role") == "detail" and (p.get("quality") or 0.0) >= evidence.MIN_QUALITY and p["index"] in meta_by_idx]
        cands.sort(key=lambda p: (-(p.get("quality") or 0.0), p["index"]))
        for p in cands:
            m = meta_by_idx[p["index"]]
            try:
                crop, cinfo = detail.make_head_crop(m["cutout"])
                detail_dir = os.path.join(out_dir, "detail")
                os.makedirs(detail_dir, exist_ok=True)
                crop_path = os.path.join(detail_dir, "cutout.png")
                crop.save(crop_path)
                detail_photo = {"index": p["index"], "image": p["image"], "view": p.get("view"),
                                "quality": p.get("quality"), "crop_path": crop_path, "crop": cinfo}
                detail_crop = crop
                detail_crop_info = cinfo
                break
            except Exception as e:  # noqa: BLE001
                detail_photo = {"index": p["index"], "image": p["image"], "error": f"{type(e).__name__}: {e}"}
    if mesh_in:
        # mesh mode: no neural generation at all — the supplied mesh (mm, Z up) is the only seed
        if not os.path.isfile(mesh_in):
            raise FileNotFoundError(f"mesh not found: {mesh_in}")
        emit_stage("generate", 0.5, f"mesh mode: {os.path.basename(mesh_in)} (без генерации)")
        V_in, F_in = mesh_fields.load_mesh(mesh_in)
        seeds = [int(seed)]
        seeds_explicit = True
        meta_mesh = {"mesh_obj": mesh_in, "verts": int(len(V_in)), "faces": int(len(F_in)),
                     "steps": 0, "octree": 0, "cfg": 0.0, "seed": int(seed), "views": list(observed),
                     "cached": False, "sampling_s": 0.0, "seconds_total": 0.0, "model_load_s": 0.0,
                     "watertight": None, "source": "mesh"}
        metas = {int(seed): meta_mesh}
        detail_meta = None
    else:
        groups = [{"tag": "main", "views": gen_views, "out_dir": gen_dir, "seeds": seeds, "steps": steps,
                   "octree": octree, "cfg": cfg, "reuse": reuse}]
        if detail_crop is not None:
            groups.append({"tag": "detail", "views": {"front": detail_crop}, "out_dir": os.path.join(out_dir, "detail", "gen"),
                           "seeds": [int(seed)], "steps": detail_steps, "octree": detail_octree, "cfg": cfg, "reuse": reuse})
        all_metas = gen.generate_many(groups, emit=emit_stage, cancel=cancel)
        metas = all_metas["main"]
        detail_meta = all_metas.get("detail", {}).get(int(seed))
        if detail_meta is not None:
            # the head crop was generated: store its decoded mesh alongside the detail metadata
            detail_meta = dict(detail_meta)
            detail_meta["tag"] = "detail"
    timings["generate"] = round(time.time() - t, 1)
    check_cancel()

    # ---------------- 3. align every seed (or use the supplied mesh as is), pick the best -------------
    t = time.time()
    if mesh_in:
        emit_stage("align", 0.05, f"mesh mode: frame={mesh_frame}")
        V, F = V_in, F_in
        if mesh_frame == "world":
            # mesh already in the canonical world frame (mm, Z up, front faces -Y)
            Vw, Fw = V.astype(np.float32), F.astype(np.int32)
            oinfo = {"orientation_index": 0, "coarse_mean": 0.0, "coarse_views": {}, "source": "mesh_world"}
            fitinfo = {"params": [1.0, 1.0, 1.0, 0.0, 0.0, 0.0], "splat": 0.0, "seconds": 0.0,
                       "n_sample": 0, "rounds": 0, "source": "mesh_world"}
        else:
            M, oinfo = mesh_fields.align_orientation(V, F, geom_masks, n_sample=align_orient_sample)
            V0 = mesh_fields.normalize_initial(V @ M.T)
            Vw, Fw, fitinfo = mesh_fields.fit_anisotropic(V0, F, geom_masks, n_sample=align_sample, emit=None,
                                                          rounds=align_rounds, tol=align_tol, max_iter=align_max_iter)
            oinfo = dict(oinfo)
            oinfo["source"] = "mesh_align"
        ious = mesh_fields.splat_iou(Vw, Fw, geom_masks, npts=120_000)
        iou = {v: round(float(ious[v]), 4) for v in geom}
        mean_b = round(float(np.mean([iou[v] for v in geom])), 4)
        sd_b = int(seed)
        row_b = {"seed": sd_b, "mean_iou": mean_b, "iou": iou, "cached": False,
                 "orient_index": int(oinfo["orientation_index"]), "coarse_mean": oinfo.get("coarse_mean", 0.0),
                 "fit_params": fitinfo["params"], "fit_splat": fitinfo["splat"],
                 "align_s": round(time.time() - t, 1), "chosen": True}
        seed_selection = {"seeds": [sd_b], "chosen": sd_b, "explicit": True, "mode": "mesh",
                          "mesh_frame": mesh_frame, "criterion": "supplied mesh (no generation)", "rows": [row_b]}
        meta_w = metas[sd_b]
    else:
        emit_stage("align", 0.02, f"aligning {len(seeds)} seed(s) to {len(geom)} view(s)")
        sel_rows = []
        best = None
        for si, sd in enumerate(seeds):
            check_cancel()
            meta = metas[sd]
            ts = time.time()
            V, F = mesh_fields.load_mesh(meta["mesh_obj"])
            M, oinfo = mesh_fields.align_orientation(V, F, geom_masks, n_sample=align_orient_sample)
            V0 = mesh_fields.normalize_initial(V @ M.T)
            Vw, Fw, fitinfo = mesh_fields.fit_anisotropic(V0, F, geom_masks, n_sample=align_sample, emit=None,
                                                          rounds=align_rounds, tol=align_tol, max_iter=align_max_iter)
            ious = mesh_fields.splat_iou(Vw, Fw, geom_masks, npts=120_000)
            iou = {v: round(float(ious[v]), 4) for v in geom}
            mean = round(float(np.mean([iou[v] for v in geom])), 4)
            row = {"seed": sd, "mean_iou": mean, "iou": iou, "cached": bool(meta.get("cached", False)),
                   "orient_index": int(oinfo["orientation_index"]), "coarse_mean": oinfo["coarse_mean"],
                   "fit_params": fitinfo["params"], "fit_splat": fitinfo["splat"],
                   "align_s": round(time.time() - ts, 1), "chosen": False}
            sel_rows.append(row)
            emit_stage("align", 0.05 + 0.6 * (si + 1) / len(seeds), f"seed {sd}: mean silhouette IoU {mean}")
            if best is None or mean > best[0]:
                best = (mean, sd, Vw, Fw, meta, oinfo, fitinfo, row)
        mean_b, sd_b, Vw, Fw, meta_w, oinfo, fitinfo, row_b = best
        for r in sel_rows:
            r["chosen"] = r["seed"] == sd_b
        seed_selection = {"seeds": seeds, "chosen": sd_b, "explicit": seeds_explicit,
                          "criterion": "max mean splat IoU over evidence-backed geometry views", "rows": sel_rows}
    np.savez(os.path.join(out_dir, "aligned.npz"), V=Vw, F=Fw)
    emit_stage("align", 0.68, f"chosen seed {sd_b} (mean silhouette IoU {mean_b})")
    timings["align"] = round(time.time() - t, 1)
    check_cancel()

    # ---------------- 3b. adaptive world-field domain (covers the aligned mesh) ----------------
    # the old fixed LO/HI domain clipped anything outside x ±480, y ±256, z -32..1856 mm (tail, arms)
    dom_margin = float(params.get("domain_margin_mm", 24.0))
    lo, hi = mesh_fields.adaptive_field_bounds(Vw, h, LO, HI, margin_mm=dom_margin)
    dom_shape = [int(v) for v in (hi - lo)]
    n_cells = int(np.prod(hi - lo))
    max_cells = int(params.get("max_field_cells", 500_000_000))
    emit_stage("field", 0.0, f"field domain {dom_shape[0]}x{dom_shape[1]}x{dom_shape[2]} = {n_cells / 1e6:.1f}M cells "
                             f"(lo {lo.tolist()}, hi {hi.tolist()})")
    if max_cells > 0 and n_cells > max_cells:
        raise ValueError(
            f"field domain too large: {dom_shape} = {n_cells} cells > max_field_cells={max_cells} "
            f"(mesh bounds {np.round(Vw.min(axis=0), 1).tolist()}..{np.round(Vw.max(axis=0), 1).tolist()} mm, "
            f"h={h} mm, margin {dom_margin} mm); raise max_field_cells, increase h or reduce domain_margin_mm")

    # ---------------- 4. field (voxel EDT) ----------------
    t = time.time()
    import gc as _gc
    _gc.collect()
    phi = mesh_fields.edt_field(Vw, Fw, h, lo, hi, emit=emit_stage)
    timings["field"] = round(time.time() - t, 1)
    check_cancel()

    # ---------------- 5. exact signed band ----------------
    t = time.time()
    phi, einfo = exact_sdf.exact_band(phi, lo, h, Vw, Fw, band_mm=6.0, workers=workers, emit=emit_stage)
    timings["exact"] = round(time.time() - t, 1)
    check_cancel()

    # ---------------- 5b. close-up detail: local h=1 head patch + graft (M4) ----------------
    t = time.time()
    detail_info = {"available": False}
    patch_state = None
    if detail_on:
        if detail_meta is None:
            why = (detail_photo or {}).get("error") or "no usable close-up photo"
            detail_info = {"available": False, "reason": why}
        else:
            emit_stage("detail", 0.05, "крупный план: выравнивание головы и локальный h=1 патч")
            try:
                Vh, Fh = mesh_fields.load_mesh(detail_meta["mesh_obj"])
                f_mask = residuals.model_mask(phi, lo, h, "front")
                l_mask = residuals.model_mask(phi, lo, h, "left")
                Vhw, Fhw, ainfo = detail.align_head_mesh(Vh, Fh, phi, lo, h, f_mask, side_mask=l_mask, verbose=False)
                emit_stage("detail", 0.25, f"голова выровнена (front IoU {ainfo['front_iou']}, side IoU {ainfo.get('side_iou')})")
                phi_patch, lo_patch, pinfo = detail.build_patch(Vhw, Fhw, workers=workers, emit=emit_stage)
                emit_stage("detail", 0.82, "прививка патча в поле")
                phi_g, ginfo = detail.graft_patch(phi, lo, h, phi_patch, lo_patch, Vhw)
                T_guard, _, _ = targets.build(geom_masks, verbose=False, views=geom)
                tguard = {v: np.asarray(T_guard[v], dtype=bool) for v in geom}
                rb = residuals.report((phi, lo, h), tguard, views=geom)
                ra = residuals.report((phi_g, lo, h), tguard, views=geom)
                mb = float(np.mean([rb[v]["iou"] for v in geom]))
                ma = float(np.mean([ra[v]["iou"] for v in geom]))
                ginfo["target_iou_before"] = round(mb, 4)
                ginfo["target_iou_after"] = round(ma, 4)
                if ginfo.get("applied") and ma >= mb - 0.012:
                    phi = phi_g
                    ginfo["applied"] = True
                    patch_state = {"phi": phi_patch, "lo": lo_patch, "pinfo": pinfo, "align": ainfo}
                elif ginfo.get("applied"):
                    ginfo["applied"] = False
                    ginfo["reason"] = "graft would drop the mean target IoU"
                detail_info = {"available": True, "photo": detail_photo,
                               "gen": {k: detail_meta.get(k) for k in ("verts", "faces", "watertight", "steps", "octree", "seed", "cached", "sampling_s", "seconds_total")},
                               "align": ainfo, "patch": pinfo, "graft": ginfo}
                msg = f"патч h=1: {pinfo['shape']} ячеек; " + ("привит в основное поле" if ginfo.get("applied") else f"не привит ({ginfo.get('reason', '?')})")
                emit_stage("detail", 1.0, msg)
            except Exception as e:  # noqa: BLE001
                detail_info = {"available": False, "error": f"{type(e).__name__}: {e}", "photo": detail_photo}
                emit_stage("detail", 1.0, f"детальный патч не построен: {type(e).__name__}")
    timings["detail"] = round(time.time() - t, 1)
    check_cancel()

    # ---------------- 6. silhouette refinement (evidence-backed views only) ----------------
    t = time.time()
    T, _, _ = targets.build(geom_masks, verbose=False, views=geom)
    tmasks = {v: np.asarray(T[v], dtype=bool) for v in geom}
    # canonical agreed targets for the Rust smooth refinement (bool masks, 255 = inside)
    from PIL import Image as _PILImage
    for _v in geom:
        _PILImage.fromarray(np.asarray(T[_v], dtype=np.uint8) * 255).save(
            os.path.join(refs_dir, _v + "_target.png"))
    raw0 = residuals.report((phi, lo, h), geom_masks, views=geom)
    if refine_mode == "hull":
        if (lo[0] * h < -480.0 or hi[0] * h > 480.0 or lo[1] * h < -256.0 or hi[1] * h > 256.0
                or lo[2] * h < 0.0 or hi[2] * h > 1850.0):
            emit_stage("refine", 0.02, "warning: refine=hull SDF targets cover only the canonical frame "
                                       "(x ±480, y ±256, z 0..1850 mm); geometry outside it is treated as empty")
        emit_stage("refine", 0.03, f"targets built for {geom}; refining")
        sdfs = refine_field.fine_sdfs(phi.shape, lo, h, geom_masks, blur=blur, views=geom)
        emit_stage("refine", 0.05, "target SDFs sampled")
        cache = {}
        for rnd in range(rounds):
            check_cancel()
            phi, _ = refine_field.refine(phi, lo, h, geom_masks, rounds=1, pad_mm=4.0, verbose=False, smax_k=0.0,
                                         sdfs=sdfs, views=geom, edt_each_round=False, cache=cache)
            emit_stage("refine", 0.05 + 0.62 * (rnd + 1) / max(1, rounds), f"round {rnd + 1}/{rounds}")
        raw_ref = residuals.report((phi, lo, h), geom_masks, views=geom)
        if sweeps > 0:
            emit_stage("refine", 0.70, "silhouette repair")
            sil_repair.repair(phi, lo, h, tmasks, sweeps=sweeps, verbose=False, relax_px=relax, views=geom)
            refine_field.keep_main(phi, verbose=False)
        emit_stage("refine", 0.82, "median denoise")
        if median >= 3:
            from scipy import ndimage
            phi = ndimage.median_filter(phi, size=median).astype(np.float32)
            refine_field.keep_main(phi, verbose=False)
        emit_stage("refine", 1.0, "refinement done")
    else:
        raw_ref = raw0
    raw_fin = residuals.report((phi, lo, h), geom_masks, views=geom)
    tgt_fin = residuals.report((phi, lo, h), tmasks, views=geom)
    timings["refine"] = round(time.time() - t, 1)
    check_cancel()

    # ---------------- 7. labels (colour sampled from observed refs only) ----------------
    t = time.time()
    emit_stage("label", 0.05, "colour-class labels")
    regions_tbl = regions.default_regions()
    styles = regions.default_styles()
    labels, lstats = label_ref2.compute_labels(phi, lo, h, refs_dir, regions_tbl, styles, verbose=False,
                                               views=observed)
    patch_path, patch_bytes, patch_fld = None, 0, None
    if patch_state is not None:
        t_p = time.time()
        emit_stage("label", 0.70, "colour-class labels: локальный h=1 патч")
        # the patch inherits the region labels of the main field (nearest labelled surface cell in
        # 3D) so its semantic regions match the main model; band cells are filled from the nearest
        # labelled surface cell, like label_ref2 does.
        from scipy import ndimage as _nd
        from scipy.spatial import cKDTree as _KD
        surf_m = np.abs(phi) <= 1.5 * h
        mi = np.argwhere(surf_m)
        mpts = (mi + lo) * h
        mlab = labels[surf_m]
        okm = mlab > 0
        tree_m = _KD(mpts[okm])
        pp = patch_state["phi"]
        plo = patch_state["lo"]
        surf_p = np.abs(pp) <= 1.5 * detail.PATCH_H
        pi = np.argwhere(surf_p)
        ppts = (pi + plo) * detail.PATCH_H
        _, jj = tree_m.query(ppts, k=1, workers=-1)
        labs_p = np.zeros(pp.shape, dtype=np.uint16)
        labs_p[surf_p] = mlab[okm][jj]
        src_mask = np.ones(pp.shape, dtype=bool)
        src_mask[surf_p] = labs_p[surf_p] == 0
        ind = _nd.distance_transform_edt(src_mask, return_distances=False, return_indices=True)
        labs_p = labs_p[ind[0], ind[1], ind[2]]
        del ind, src_mask
        vals, cnts = np.unique(labs_p[surf_p], return_counts=True)
        names_p = {r["id"]: r["name"] for r in regions_tbl}
        hist_p = [(names_p.get(int(a), str(int(a))), int(b)) for a, b in sorted(zip(vals, cnts), key=lambda t: -t[1])]
        lstats_p = {"source": "main_nearest", "surface_labels": hist_p, "seconds": round(time.time() - t_p, 1)}
        patch_fld = field_io.field_from_dense(pp, labs_p, plo, detail.PATCH_H, band, regions_tbl, styles)
        patch_path = os.path.join(out_dir, name + "_head.field")
        patch_bytes = field_io.write_field(patch_path, patch_fld)
        patch_state["pinfo"]["labels"] = lstats_p
        patch_state["pinfo"]["field"] = patch_path
        patch_state["pinfo"]["field_bytes"] = int(patch_bytes)
        patch_state["pinfo"]["field_stats"] = {"regions": len(regions_tbl), "band_blocks": len(patch_fld["band_blocks"]),
                                                "solid_blocks": len(patch_fld["solid"])}
    emit_stage("label", 1.0, "labels done")
    timings["label"] = round(time.time() - t, 1)
    check_cancel()

    # ---------------- 8. write field + report ----------------
    t = time.time()
    emit_stage("write", 0.1, "writing .field")
    lo_s = np.asarray(lo, dtype=np.int64)
    fld = field_io.field_from_dense(phi, labels, lo_s, h, band, regions_tbl, styles)
    field_path = os.path.join(out_dir, name + ".field")
    nbytes = field_io.write_field(field_path, fld)
    timings["write"] = round(time.time() - t, 1)

    # ---------------- 9. optional paintpbr texture (Hunyuan3D-2.1, worker) ----------------
    t = time.time()
    if paint_on:
        pout = {"requested": True}
        try:
            emit_stage("texture", 0.05, "paintpbr: проверка окружения")
            paint_dir = os.path.join(out_dir, "paint")
            os.makedirs(paint_dir, exist_ok=True)
            in_obj = os.path.join(paint_dir, "input.obj")
            import trimesh as _trimesh
            _trimesh.Trimesh(Vw, Fw, process=False).export(in_obj)
            # release the 2mv pipeline's cached GPU blocks before the paintpbr subprocess starts
            try:
                import gc as _gc
                _gc.collect()
                import torch as _torch
                if _torch.cuda.is_available():
                    _torch.cuda.empty_cache()
                    _torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                pass
            prim_slot = next((v for v, i in assignment["slot_indices"].items() if i == assignment.get("primary")), None)
            prim_img = None
            if prim_slot is not None:
                cand = os.path.join(cut_dir, prim_slot + ".png")
                if os.path.isfile(cand):
                    prim_img = cand
            if prim_img is None:
                prim_img = assignment.get("primary_photo")
            paint_opts = {
                "views": params.get("paint_views", 6),
                "render_size": params.get("paint_render_size", 1024),
                "texture_size": params.get("paint_texture_size", 1024),
                "remesh_faces": params.get("paint_remesh_faces", 40000),
            }
            pout = texture.run_paint(in_obj, prim_img, paint_dir, timeout=int(params.get("paint_timeout", 600)),
                                     cancel=cancel, emit=emit_stage, options=paint_opts)
            if pout.get("mode") == "cancelled":
                raise Cancelled()
        except Cancelled:
            raise
        except Exception as e:  # noqa: BLE001
            pout = {"requested": True, "mode": "error", "reason": f"{type(e).__name__}: {e}"}
        paint_info = pout
    else:
        paint_info = {"requested": False, "mode": "off"}
    timings["texture"] = round(time.time() - t, 1)

    def iou_dict(r):
        d = {v: round(float(r[v]["iou"]), 4) for v in geom}
        return d, round(float(np.mean([d[v] for v in geom])), 4)

    raw_iou, raw_mean = iou_dict(raw_fin)
    tgt_iou, tgt_mean = iou_dict(tgt_fin)

    # per-photo evidence table: final model IoU and target IoU for every usable photo
    slot_idx = assignment["slot_indices"]
    ev_by_idx = {e["index"]: e for e in pr["evidence_masks"]}
    needed = list(dict.fromkeys(list(geom) + [e["view"] for e in pr["evidence_masks"]]))
    mm_cache = {v: residuals.model_mask(phi, lo, h, v) for v in needed}
    ev_rows = []
    for p in assignment["photos"]:
        idx = p["index"]
        role = p["role"]
        row = {"photo": p["image"], "index": idx, "role": role, "view": p["view"], "slot": p.get("slot"),
               "quality": p.get("quality"), "reject_reason": p.get("reject_reason"),
               "used_in_generation": bool(role in ("primary", "secondary") and slot_idx.get(p.get("slot")) == idx),
               "iou_raw": None, "iou_target": None}
        if role in ("primary", "secondary") and p.get("slot") in observed:
            ve = p["slot"]
            m = pr["observed_masks"][ve]
        elif idx in ev_by_idx:
            ve = ev_by_idx[idx]["view"]
            m = ev_by_idx[idx]["mask"]
        else:
            ve, m = None, None
        if m is not None and ve in mm_cache:
            row["iou_raw"] = _iou(mm_cache[ve], m)
            row["iou_target"] = _iou(T[ve], m) if ve in T else None
        ev_rows.append(row)

    rejected = [{"photo": p["image"], "index": p["index"], "role": p["role"], "view": p["view"],
                 "quality": p.get("quality"), "reason": p.get("reject_reason")}
                for p in assignment["photos"] if p["role"] == "rejected"]
    gen_summary = {str(sd): {k: metas[sd].get(k) for k in ("steps", "seed", "octree", "cfg", "views",
                                                           "verts", "faces", "watertight", "sampling_s",
                                                           "seconds_total", "model_load_s", "cached")}
                   for sd in seeds}
    report = {
        "name": name, "field": field_path, "field_bytes": int(nbytes), "h_mm": h, "band": band,
        "mode": pr["mode"], "refine_mode": refine_mode,
        "mesh": ({"path": mesh_in, "frame": mesh_frame, "verts": int(len(V_in)), "faces": int(len(F_in))}
                 if mesh_in else None),
        "detail": detail_info, "paintpbr": paint_info,
        "views_present": observed, "views_mirrored": mirrored, "views_fallback": mirrored, "views_geom": geom,
        "symmetric": bool(assignment.get("symmetric")),
        "primary": {"index": assignment.get("primary"), "photo": assignment.get("primary_photo"),
                    "quality": assignment.get("primary_quality"), "override": assignment.get("primary_override"),
                    "override_applied": assignment.get("primary_override_applied")},
        "slots": assignment.get("slots"), "assignments": assignment["photos"],
        "rejected": rejected, "evidence": ev_rows,
        "seed_selection": seed_selection, "generate_seeds": gen_summary,
        "prep": pr["info"],
        "params": {"steps": steps, "seed": seed, "seeds": seeds, "octree": octree, "cfg": cfg, "refine": refine_mode,
                   "rounds": rounds, "relax": relax, "sweeps": sweeps, "blur": blur, "median": median, "workers": workers,
                   "h": h, "band": band, "align_sample": align_sample, "align_rounds": align_rounds,
                   "detail": detail_on, "detail_steps": detail_steps, "detail_octree": detail_octree, "paint": paint_on,
                   "domain_margin_mm": dom_margin, "max_field_cells": max_cells,
                   "mesh": mesh_in, "mesh_frame": (mesh_frame if mesh_in else None)},
        "generate": meta_w, "orientation": oinfo, "fit": fitinfo, "exact": einfo,
        "timings_s": timings, "total_s": round(time.time() - t_all, 1),
        "silhouette_raw": raw_fin,
        "silhouette_targets": {v: {"iou": round(float(tgt_fin[v]["iou"]), 4), "miss": tgt_fin[v]["miss"],
                                   "extra": tgt_fin[v]["extra"]} for v in geom},
        "iou_raw": raw_iou, "iou_raw_mean": raw_mean, "iou_targets": tgt_iou, "iou_targets_mean": tgt_mean,
        "iou_raw_before_refine": {v: round(float(raw0[v]["iou"]), 4) for v in geom},
        "iou_raw_after_refine_before_repair": {v: round(float(raw_ref[v]["iou"]), 4) for v in geom},
        "labels": lstats,
        "field_domain": {"lo": [int(v) for v in lo], "hi": [int(v) for v in hi], "shape": dom_shape,
                         "cells": n_cells, "margin_mm": dom_margin, "max_cells": max_cells,
                         "mesh_bounds_mm": [[float(x) for x in np.round(Vw.min(axis=0), 2)],
                                            [float(x) for x in np.round(Vw.max(axis=0), 2)]]},
        "field_stats": {"regions": len(regions_tbl), "band_blocks": len(fld["band_blocks"]),
                        "solid_blocks": len(fld["solid"])},
    }
    report_path = os.path.join(out_dir, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    emit_stage("write", 1.0, f"done: raw mean IoU {raw_mean} (targets {tgt_mean})")
    return report
