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


def generate_batch(views, out_dir, seeds, steps=50, octree=384, cfg=7.5, chunks=8000,
                   subfolder="hunyuan3d-dit-v2-mv", model="tencent/Hunyuan3D-2mv", reuse=True,
                   emit=None, cancel=None):
    """Generate several seeds with ONE model load into `out_dir/seed_<seed>/`; returns {seed: meta}.

    Cached seeds (matching meta.json + mesh.obj) are reused; when every seed is cached the model is
    not loaded at all. Progress is mapped over the whole batch on stage "generate" (0..1).
    """
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    seeds = [int(s) for s in seeds]
    if not seeds:
        raise ValueError("generate_batch: no seeds")
    metas, missing, cached = {}, [], []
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
            cached.append(seed)
        else:
            missing.append(seed)
    if not missing:
        if emit:
            emit("generate", 1.0, f"reusing cached generation for {len(cached)} seed(s)")
        for seed in seeds:
            metas[seed]["cached"] = True
        return metas

    def load_emit(frac, msg):
        if emit:
            emit("generate", frac, msg)

    pipe, torch, export_to_trimesh, load_s = _load_pipeline(model, subfolder, emit=load_emit)
    n_miss = len(missing)
    for i, seed in enumerate(missing):
        def prog(sub, msg, i=i, seed=seed):
            frac = 0.12 + (i + sub) / n_miss * 0.87
            if emit:
                emit("generate", min(0.99, frac), msg)
        meta = _run_one(pipe, torch, export_to_trimesh, views, os.path.join(out_dir, f"seed_{seed}"),
                        steps, seed, octree, cfg, chunks, progress=prog, cancel=cancel)
        meta["model_load_s"] = load_s if i == 0 else 0.0
        meta["cached"] = False
        metas[seed] = meta
    if emit:
        emit("generate", 1.0, f"generated {n_miss} seed(s)" + (f", reused {len(cached)} cached" if cached else ""))
    return {seed: metas[seed] for seed in seeds}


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
