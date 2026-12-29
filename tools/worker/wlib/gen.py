"""Hunyuan3D-2mv multi-view shape generation (local, GPU).

`generate_batch` loads the model ONCE and generates several seeds into `out_dir/seed_<seed>/`
each with `mesh.obj`, `mesh.glb`, `meta.json`; cached seeds whose meta matches the request
(views, steps, octree, cfg, seed) are reused without touching the GPU. `generate` is the
single-seed flat-layout wrapper kept for compatibility.
"""
from __future__ import annotations

import json
import os
import sys
import time

DEFAULT_PORT = r"D:\3D\HY3D2\Hunyuan3D2_WinPortable"


def port_root():
    return os.environ.get("SCULPT_HY3D_ROOT", DEFAULT_PORT)


def _meta_matches(meta, views, steps, seed, octree, cfg):
    try:
        return (int(meta.get("seed", -1)) == int(seed)
                and int(meta.get("steps", -1)) == int(steps)
                and int(meta.get("octree", -1)) == int(octree)
                and abs(float(meta.get("cfg", -1.0)) - float(cfg)) < 1e-9
                and sorted(meta.get("views", [])) == sorted(views.keys()))
    except Exception:  # noqa: BLE001
        return False


def _load_pipeline(model, subfolder, emit=None):
    port = port_root()
    os.environ.setdefault("HF_HUB_CACHE", os.path.join(port, "HuggingFaceHub"))
    os.environ.setdefault("HF_HOME", os.path.join(port, "HuggingFaceHub"))
    os.environ.setdefault("HY3DGEN_MODELS", os.path.join(port, "HuggingFaceHub"))
    t0 = time.time()
    if emit:
        emit(0.02, "loading torch")
    import torch
    sys.path.insert(0, os.path.join(port, "Hunyuan3D-2"))
    os.chdir(os.path.join(port, "Hunyuan3D-2"))
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    from hy3dgen.shapegen.pipelines import export_to_trimesh

    if emit:
        emit(0.05, f"loading {model}/{subfolder}")
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        model, subfolder=subfolder, use_safetensors=False, device="cuda", dtype=torch.float16,
    )
    if emit:
        emit(0.12, f"model loaded in {time.time() - t0:.1f}s")
    return pipe, torch, export_to_trimesh, round(time.time() - t0, 1)


def _run_one(pipe, torch, export_to_trimesh, views, out_dir, steps, seed, octree, cfg, chunks,
             progress=None, cancel=None):
    """Run one seed with an already loaded pipeline and write mesh.obj/.glb + meta.json into out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    gen = torch.Generator(device="cuda")
    gen.manual_seed(int(seed))
    t1 = time.time()
    state = {"last": -1.0}

    def cb(step_idx, _t, _out):
        if cancel is not None and cancel():
            raise RuntimeError("cancelled")
        frac = 0.02 + 0.72 * min(1.0, (step_idx + 1) / max(1, int(steps)))
        if frac - state["last"] >= 0.02 or step_idx + 1 >= steps:
            state["last"] = frac
            if progress:
                progress(frac, f"seed {seed}: sampling {step_idx + 1}/{steps}")

    with torch.no_grad():
        outputs = pipe(
            image=views, num_inference_steps=int(steps), guidance_scale=float(cfg), generator=gen,
            octree_resolution=int(octree), num_chunks=int(chunks), output_type="mesh",
            callback=cb, callback_steps=1,
        )
    sampling_s = round(time.time() - t1, 1)
    if progress:
        progress(0.88, f"seed {seed}: sampling done in {sampling_s}s, exporting mesh")
    mesh = export_to_trimesh(outputs)[0]
    obj = os.path.join(out_dir, "mesh.obj")
    glb = os.path.join(out_dir, "mesh.glb")
    mesh.export(obj)
    try:
        mesh.export(glb)
    except Exception as e:  # noqa: BLE001
        print("glb export failed", repr(e)[:200], flush=True)
    meta = {
        "views": list(views.keys()), "steps": int(steps), "cfg": float(cfg), "seed": int(seed),
        "octree": int(octree), "verts": int(len(mesh.vertices)), "faces": int(len(mesh.faces)),
        "bounds": mesh.bounds.tolist(), "watertight": bool(mesh.is_watertight),
        "sampling_s": sampling_s, "seconds_total": round(time.time() - t0, 1), "mesh_obj": obj,
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    if progress:
        progress(1.0, f"seed {seed}: mesh {meta['verts']} verts / {meta['faces']} faces in {meta['seconds_total']}s")
    return meta


def _cache_lookup(views, out_dir, seeds, steps, octree, cfg, reuse):
    metas, missing = {}, []
    for seed in seeds:
        sd = os.path.join(out_dir, f"seed_{seed}")
        mp = os.path.join(sd, "meta.json")
        meta = None
        if reuse and os.path.exists(mp) and os.path.exists(os.path.join(sd, "mesh.obj")):
            try:
                with open(mp, encoding="utf-8") as f:
                    old = json.load(f)
                if _meta_matches(old, views, steps, seed, octree, cfg):
                    meta = dict(old)
                    meta["mesh_obj"] = os.path.join(sd, "mesh.obj")
                    meta["cached"] = True
            except Exception:  # noqa: BLE001
                meta = None
        if meta is not None:
            metas[seed] = meta
        else:
            missing.append(seed)
    return metas, missing


def generate_many(groups, emit=None, cancel=None):
    """Generate several independent view groups (main views, close-up crops, ...) with ONE model load.

    Each group is a dict `{tag, views, out_dir, seeds, steps?, octree?, cfg?, chunks?, reuse?}`.
    Results land in `<out_dir>/seed_<seed>/` (same layout as `generate_batch`), cached seeds whose
    meta matches the request are reused and the model is not loaded when every seed is cached.
    Returns `{tag: {seed: meta}}`. Progress is emitted on stage "generate" over all missing seeds,
    weighted by steps + octree-dependent volume decoding.
    """
    if not groups:
        raise ValueError("generate_many: no groups")
    prepared = []
    total_missing = 0
    cached_n = 0
    for gi, g in enumerate(groups):
        tag = str(g.get("tag") or f"g{gi}")
        out_dir = os.path.abspath(g["out_dir"])
        os.makedirs(out_dir, exist_ok=True)
        seeds = [int(s) for s in g.get("seeds", [])]
        if not seeds:
            raise ValueError(f"generate_many: group {tag} has no seeds")
        steps = int(g.get("steps", 50))
        octree = int(g.get("octree", 384))
        cfg = float(g.get("cfg", 7.5))
        chunks = int(g.get("chunks", 8000))
        reuse = bool(g.get("reuse", True))
        metas, missing = _cache_lookup(g["views"], out_dir, seeds, steps, octree, cfg, reuse)
        total_missing += len(missing)
        cached_n += len(seeds) - len(missing)
        prepared.append({"tag": tag, "views": g["views"], "out_dir": out_dir, "seeds": seeds, "steps": steps,
                         "octree": octree, "cfg": cfg, "chunks": chunks, "metas": metas, "missing": missing})
    multi = len(prepared) > 1
    if total_missing == 0:
        if emit:
            emit("generate", 1.0, f"reusing cached generation for {cached_n} seed(s)")
        return {g["tag"]: g["metas"] for g in prepared}
    # estimated relative cost of one sampling+decoding run
    tasks = []
    for g in prepared:
        w = g["steps"] + 55.0 * (g["octree"] / 384.0) ** 3
        for seed in g["missing"]:
            tasks.append((g, seed, w))
    total_w = sum(t[2] for t in tasks)
    state = {"acc": 0.0}

    def load_emit(frac, msg):
        if emit:
            emit("generate", 0.02 + 0.10 * frac, msg)

    pipe, torch, export_to_trimesh, load_s = _load_pipeline("tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv", emit=load_emit)
    done_w = 0.0
    for g, seed, w in tasks:
        tag = g["tag"]
        prefix = f"{tag}: " if multi else ""
        base = state["acc"]

        def prog(sub, msg, base=base, w=w, prefix=prefix):
            if emit:
                frac = 0.12 + 0.87 * (base + w * sub) / total_w
                emit("generate", min(0.995, frac), prefix + msg)

        sd = os.path.join(g["out_dir"], f"seed_{seed}")
        meta = _run_one(pipe, torch, export_to_trimesh, g["views"], sd, g["steps"], seed, g["octree"],
                        g["cfg"], g["chunks"], progress=prog, cancel=cancel)
        meta["model_load_s"] = load_s if done_w == 0.0 else 0.0
        meta["cached"] = False
        meta["tag"] = tag
        g["metas"][seed] = meta
        done_w += w
        state["acc"] = done_w
    # Release the diffusion pipeline (CUDA context + host copies of the weights, several GB) before the
    # caller builds the dense voxel field: otherwise a large 4-view field can run out of system RAM.
    try:
        del pipe
        import gc as _gc
        _gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    if emit:
        parts = ", ".join(f"{g['tag']} {len(g['metas'])}" for g in prepared)
        emit("generate", 1.0, f"generated {total_missing} seed(s)" + (f", reused {cached_n} cached" if cached_n else "") + f" ({parts})")
    return {g["tag"]: g["metas"] for g in prepared}


def generate_batch(views, out_dir, seeds, steps=50, octree=384, cfg=7.5, chunks=8000,
                   subfolder="hunyuan3d-dit-v2-mv", model="tencent/Hunyuan3D-2mv", reuse=True,
                   emit=None, cancel=None):
    """Generate several seeds with ONE model load into `out_dir/seed_<seed>/`; returns {seed: meta}.

    Cached seeds (matching meta.json + mesh.obj) are reused; when every seed is cached the model is
    not loaded at all. Progress is mapped over the whole batch on stage "generate" (0..1).
    """
    if subfolder != "hunyuan3d-dit-v2-mv" or model != "tencent/Hunyuan3D-2mv":
        raise ValueError("generate_batch: custom model/subfolder is not supported, use generate()")
    res = generate_many([{"tag": "main", "views": views, "out_dir": out_dir, "seeds": list(seeds),
                          "steps": steps, "octree": octree, "cfg": cfg, "chunks": chunks, "reuse": reuse}],
                        emit=emit, cancel=cancel)
    return res["main"]


def generate(views, out_dir, steps=50, seed=1234, octree=384, cfg=7.5, chunks=8000,
             subfolder="hunyuan3d-dit-v2-mv", model="tencent/Hunyuan3D-2mv", emit=None, cancel=None):
    """Single-seed flat-layout generation (mesh.obj / mesh.glb / meta.json directly in out_dir)."""
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    def load_emit(frac, msg):
        if emit:
            emit("generate", 0.02 + 0.88 * frac, msg)

    pipe, torch, export_to_trimesh, load_s = _load_pipeline(model, subfolder, emit=load_emit)

    def prog(sub, msg):
        if emit:
            emit("generate", 0.2 + 0.78 * sub, msg)

    meta = _run_one(pipe, torch, export_to_trimesh, views, out_dir, steps, seed, octree, cfg, chunks,
                    progress=prog, cancel=cancel)
    meta["model_load_s"] = load_s
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return meta
