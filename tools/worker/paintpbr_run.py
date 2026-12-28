"""Subprocess entry of the optional Hunyuan3D-2.1 paintpbr texture pass (M4).

Run by `wlib.texture.run_paint()` from the portable Hunyuan3D-2.1 directory when the compiled
CUDA rasterizer is available. Generates a textured, UV-unwrapped GLB of the aligned source mesh
using the primary photo and prints `RESULT {"glb": "..."}` on success.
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
    ap.add_argument("--views", type=int, default=6)
    ap.add_argument("--resolution", type=int, default=512)
    args = ap.parse_args()
    root = os.environ.get("SCULPT_HY3D_ROOT") or r"D:\3D\HY3D2\Hunyuan3D2_WinPortable"
    base = os.path.join(root, "Hunyuan3D-2.1")
    paint_dir = os.path.join(base, "hy3dpaint")
    os.makedirs(args.out, exist_ok=True)
    sys.path.insert(0, paint_dir)
    os.chdir(base)
    try:
        from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig
        try:
            from utils.torchvision_fix import apply_fix  # type: ignore
            apply_fix()
        except Exception:  # noqa: BLE001
            pass
        t0 = time.time()
        conf = Hunyuan3DPaintConfig(args.views, args.resolution)
        pipe = Hunyuan3DPaintPipeline(conf)
        out_obj = os.path.join(args.out, "textured.obj")
        pipe(mesh_path=args.mesh, image_path=args.image, output_mesh_path=out_obj, use_remesh=True, save_glb=True)
        out_glb = out_obj[:-4] + ".glb"
        print("RESULT " + json.dumps({"glb": os.path.abspath(out_glb), "seconds": round(time.time() - t0, 1)}), flush=True)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        print(f"PAINT_ERROR {type(e).__name__}: {e}", flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
