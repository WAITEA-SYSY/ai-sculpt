"""Subprocess entry of the optional Hunyuan3D-2.1 paintpbr texture pass (M4).

Run by `wlib.texture.run_paint()` from the portable Hunyuan3D-2.1 directory when the compiled
CUDA rasterizer is available. Generates a textured, UV-unwrapped GLB of the aligned source mesh
using the primary photo and prints `RESULT {"glb": "..."}` on success.

GPU budget: the official defaults (texture 4096, render 2048, 6 views) are tuned for 24 GB cards;
on a 12 GB RTX 5070 pass `--texture-size` / `--render-size` / `--views` (or the env vars
`SCULPT_PAINT_RENDER_SIZE`, `SCULPT_PAINT_TEXTURE_SIZE`, `SCULPT_PAINT_VIEWS`) to lower them.
The overrides are applied to the loaded config/renderer after construction (the renderer reads
them lazily during the bake), so the upstream Hunyuan3D code stays untouched.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--views", type=int, default=int(os.environ.get("SCULPT_PAINT_VIEWS", "6")))
    ap.add_argument("--resolution", type=int, default=int(os.environ.get("SCULPT_PAINT_RESOLUTION", "512")))
    ap.add_argument("--render-size", type=int, default=int(os.environ.get("SCULPT_PAINT_RENDER_SIZE", "2048")))
    ap.add_argument("--texture-size", type=int, default=int(os.environ.get("SCULPT_PAINT_TEXTURE_SIZE", "2048")))
    ap.add_argument("--no-remesh", action="store_true")
    ap.add_argument("--remesh-faces", type=int, default=int(os.environ.get("SCULPT_PAINT_REMESH_FACES", "40000")))
    args = ap.parse_args()
    root = os.environ.get("SCULPT_HY3D_ROOT") or r"D:\3D\HY3D2\Hunyuan3D2_WinPortable"
    # the official config paths (cfgs/hunyuan-paint-pbr.yaml, ckpt/RealESRGAN_x4plus.pth) are
    # relative to Hunyuan3D-2.1/hy3dpaint, so the working directory must be that folder
    paint_dir = os.path.join(root, "Hunyuan3D-2.1", "hy3dpaint")
    os.makedirs(args.out, exist_ok=True)
    sys.path.insert(0, paint_dir)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # tools/worker
    os.chdir(paint_dir)
    from wlib import glb_pack
    try:
        import torch
        from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig
        try:
            from utils.torchvision_fix import apply_fix  # type: ignore
            apply_fix()
        except Exception:  # noqa: BLE001
            pass
        t0 = time.time()
        conf = Hunyuan3DPaintConfig(args.views, args.resolution)
        # the upstream config mixes relative paths for two different working directories: resolve
        # both explicitly against the hy3dpaint folder (cwd is already hy3dpaint)
        conf.multiview_cfg_path = os.path.join(paint_dir, "cfgs", "hunyuan-paint-pbr.yaml")
        conf.realesrgan_ckpt_path = os.path.join(paint_dir, "ckpt", "RealESRGAN_x4plus.pth")
        print(f"paintpbr: views={args.views} resolution={args.resolution} render_size={args.render_size} "
              f"texture_size={args.texture_size} vram_total={torch.cuda.get_device_properties(0).total_memory // (1 << 20)} MB",
              flush=True)
        pipe = Hunyuan3DPaintPipeline(conf)
        # GPU budget overrides for 12 GB cards: the renderer reads these lazily during the bake, so
        # lowering them after construction is enough (no upstream code change needed)
        pipe.config.render_size = int(args.render_size)
        pipe.render.set_default_render_resolution(int(args.render_size))
        pipe.config.texture_size = int(args.texture_size)
        pipe.render.set_default_texture_resolution(int(args.texture_size))
        pipe.config.max_selected_view_num = int(args.views)
        print(f"paintpbr: models loaded in {time.time() - t0:.1f} s, "
              f"vram_alloc={torch.cuda.memory_allocated() // (1 << 20)} MB peak={torch.cuda.max_memory_allocated() // (1 << 20)} MB",
              flush=True)
        out_obj = os.path.join(args.out, "textured.obj")
        # Pre-simplify here instead of the upstream remesh_mesh(): that helper calls the old
        # trimesh simplify_quadric_decimation(target_count) positional API, which trimesh 4.7
        # rejects (it now expects face_count=...). The result is the same: a ~40k-face mesh that
        # gets xatlas UV-wrapped by the pipeline.
        mesh_path = args.mesh
        if not args.no_remesh and args.remesh_faces > 0:
            import trimesh
            m = trimesh.load(args.mesh, force="mesh", process=False)
            if len(m.faces) > args.remesh_faces:
                m = m.simplify_quadric_decimation(face_count=args.remesh_faces)
            mesh_path = os.path.join(args.out, "white_mesh_remesh.obj")
            m.export(mesh_path)
            print(f"paintpbr: mesh simplified to {len(m.faces)} faces -> {mesh_path}", flush=True)
        # save_glb=True is upstream's Blender (bpy) conversion, unavailable in the portable Python:
        # it silently writes no GLB. Pack the OBJ + MTL + JPEG maps ourselves instead.
        pipe(mesh_path=mesh_path, image_path=args.image, output_mesh_path=out_obj,
             use_remesh=False, save_glb=False)
        out_glb = out_obj[:-4] + ".glb"
        _, glb_info = glb_pack.pack_glb(out_obj, out_glb)
        print(f"paintpbr: packed GLB {glb_info}", flush=True)
        print(f"paintpbr: vram_alloc={torch.cuda.memory_allocated() // (1 << 20)} MB peak={torch.cuda.max_memory_allocated() // (1 << 20)} MB",
              flush=True)
        print("RESULT " + json.dumps({"glb": os.path.abspath(out_glb), "obj": os.path.abspath(out_obj),
                                       "glb_info": glb_info, "seconds": round(time.time() - t0, 1)}), flush=True)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        print(f"PAINT_ERROR {type(e).__name__}: {e}", flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
