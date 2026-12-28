"""Hunyuan3D-2mv multi-view shape generation (local, GPU)."""
from __future__ import annotations

import json
import os
import sys
import time

DEFAULT_PORT = r"D:\3D\HY3D2\Hunyuan3D2_WinPortable"


def port_root():
    return os.environ.get("SCULPT_HY3D_ROOT", DEFAULT_PORT)


def generate(views, out_dir, steps=50, seed=1234, octree=384, cfg=7.5, chunks=8000, subfolder="hunyuan3d-dit-v2-mv",
             model="tencent/Hunyuan3D-2mv", emit=None, cancel=None):
    """views: dict view -> PIL RGBA image (front/left/right/back, only non-empty ones).
    Writes mesh.obj / mesh.glb / meta.json into out_dir; returns meta dict."""
    port = port_root()
    os.environ.setdefault("HF_HUB_CACHE", os.path.join(port, "HuggingFaceHub"))
    os.environ.setdefault("HF_HOME", os.path.join(port, "HuggingFaceHub"))
    os.environ.setdefault("HY3DGEN_MODELS", os.path.join(port, "HuggingFaceHub"))
    os.makedirs(out_dir, exist_ok=True)

    def progress(stage, frac, msg):
        if emit:
            emit(stage, frac, msg)

    t0 = time.time()
    progress("generate", 0.02, "loading torch")
    import torch
    sys.path.insert(0, os.path.join(port, "Hunyuan3D-2"))
    os.chdir(os.path.join(port, "Hunyuan3D-2"))
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    from hy3dgen.shapegen.pipelines import export_to_trimesh

    progress("generate", 0.05, f"loading {model}/{subfolder}")
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        model, subfolder=subfolder, use_safetensors=False, device="cuda", dtype=torch.float16,
    )
    progress("generate", 0.12, f"model loaded in {time.time() - t0:.1f}s")
    for v, im in views.items():
        print("view", v, im.size, flush=True)

    gen = torch.Generator(device="cuda")
    gen.manual_seed(int(seed))
    t1 = time.time()
    state = {"last": -1.0}

    def cb(step_idx, _t, _out):
        if cancel is not None and cancel():
            raise RuntimeError("cancelled")
        frac = 0.15 + 0.7 * min(1.0, (step_idx + 1) / max(1, int(steps)))
        if frac - state["last"] >= 0.02 or step_idx + 1 >= steps:
            state["last"] = frac
            progress("generate", frac, f"sampling {step_idx + 1}/{steps}")

    with torch.no_grad():
        outputs = pipe(
            image=views, num_inference_steps=int(steps), guidance_scale=float(cfg), generator=gen,
            octree_resolution=int(octree), num_chunks=int(chunks), output_type="mesh",
            callback=cb, callback_steps=1,
        )
    sampling_s = round(time.time() - t1, 1)
    progress("generate", 0.9, f"sampling done in {sampling_s}s, decoding mesh")
    mesh = export_to_trimesh(outputs)[0]
    obj = os.path.join(out_dir, "mesh.obj")
    glb = os.path.join(out_dir, "mesh.glb")
    mesh.export(obj)
    try:
        mesh.export(glb)
    except Exception as e:  # noqa: BLE001
        print("glb export failed", repr(e)[:200], flush=True)
    meta = {
        "views": list(views.keys()), "steps": int(steps), "cfg": float(cfg), "seed": int(seed), "octree": int(octree),
        "verts": int(len(mesh.vertices)), "faces": int(len(mesh.faces)), "bounds": mesh.bounds.tolist(),
        "watertight": bool(mesh.is_watertight), "sampling_s": sampling_s, "seconds_total": round(time.time() - t0, 1),
        "mesh_obj": obj,
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    progress("generate", 1.0, f"mesh {meta['verts']} verts / {meta['faces']} faces in {meta['seconds_total']}s")
    return meta
