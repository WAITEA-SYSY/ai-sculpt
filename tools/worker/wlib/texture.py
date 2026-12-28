"""Optional Hunyuan3D-2.1 paintpbr texture generation (M4).

`available()` checks the portable Hunyuan3D install: the `Hunyuan3D-2.1/hy3dpaint` code, the
paintpbr weights in the HF cache and the compiled CUDA extensions (`custom_rasterizer`,
`mesh_inpaint_processor`) that `hy3dpaint` needs. `run_paint()` starts `paintpbr_run.py` in a
subprocess (portable python, cwd `Hunyuan3D-2.1`) with a timeout and cancellation, and returns a
report dict:

    {"requested": True, "mode": "paintpbr" | "unavailable" | "error" | "cancelled",
     "reason": "...", "checks": {...}, "glb": "<path>"?, "seconds": 12.3}

The weights and the Python code are present on this machine, but the compiled rasterizer needs
the CUDA toolkit (`nvcc` + MSVC) which is not installed — `available()` reports that honestly and
the pipeline keeps the photo-projected albedo/vertex colours from the Rust paint pass.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

DEFAULT_PORT = r"D:\3D\HY3D2\Hunyuan3D2_WinPortable"


def port_root():
    return os.environ.get("SCULPT_HY3D_ROOT", DEFAULT_PORT)


def paint_code_dir(root=None):
    return os.path.join(root or port_root(), "Hunyuan3D-2.1", "hy3dpaint")


def weights_present(root=None):
    hub = os.path.join(root or port_root(), "HuggingFaceHub")
    pat = os.path.join("hunyuan3d-paintpbr-v2-1", "unet", "diffusion_pytorch_model.bin")
    snapshot_root = os.path.join(hub, "models--tencent--Hunyuan3D-2.1", "snapshots")
    if os.path.isdir(snapshot_root):
        for snap in sorted(os.listdir(snapshot_root)):
            cand = os.path.join(snapshot_root, snap, "hunyuan3d-paintpbr-v2-1")
            if os.path.isfile(os.path.join(cand, "unet", "diffusion_pytorch_model.bin")):
                return True, cand
    # fallback: direct path (local dir / flat cache layout)
    direct = os.path.join(hub, "hunyuan3d-paintpbr-v2-1")
    if os.path.isfile(os.path.join(direct, "unet", "diffusion_pytorch_model.bin")):
        return True, direct
    return False, ""


def available(deep=True, root=None, timeout=90):
    """Checks whether paintpbr can run here. Returns `(ok, checks)`."""
    root = root or port_root()
    code_dir = paint_code_dir(root)
    has_code = os.path.isdir(code_dir) and os.path.isfile(os.path.join(code_dir, "textureGenPipeline.py"))
    has_weights, weights_dir = weights_present(root)
    checks = {"paint_code": has_code, "paint_code_dir": code_dir, "weights": has_weights, "weights_dir": weights_dir}
    ext_ok, ext_detail = False, "not checked"
    if deep and has_code:
        try:
            # torch must be imported first: the extensions link against torch's DLLs (c10, torch_python)
            r = subprocess.run([sys.executable, "-s", "-c",
                                "import torch; import custom_rasterizer; import custom_rasterizer_kernel, mesh_inpaint_processor; print('ok')"],
                               cwd=code_dir, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")
            ext_ok = r.returncode == 0 and "ok" in (r.stdout or "")
            if not ext_ok:
                tail = (r.stderr or r.stdout or "").strip().splitlines()
                ext_detail = tail[-1][:240] if tail else f"exit {r.returncode}"
        except Exception as e:  # noqa: BLE001
            ext_detail = f"{type(e).__name__}: {e}"
    checks["compiled_extensions"] = ext_ok
    checks["extensions_detail"] = ext_detail
    return bool(has_code and has_weights and ext_ok), checks


def _reason(checks):
    if not checks.get("paint_code"):
        return "Hunyuan3D-2.1/hy3dpaint code not found"
    if not checks.get("weights"):
        return "hunyuan3d-paintpbr-v2-1 weights not found in HuggingFaceHub"
    if not checks.get("compiled_extensions"):
        return ("compiled CUDA extensions custom_rasterizer/mesh_inpaint_processor cannot be imported "
                "(rebuild with a CUDA 13.x toolkit + MSVC; " + str(checks.get("extensions_detail", "")) + ")")
    return ""


def _kill_tree(proc):
    try:
        import subprocess as _sp
        if os.name == "nt":
            _sp.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=15)
        else:
            proc.kill()
    except Exception:  # noqa: BLE001
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass


def run_paint(mesh_obj, image_path, out_dir, timeout=600, cancel=None, root=None, python=None, emit=None, options=None):
    """Runs paintpbr if available; never raises for a missing environment (returns mode=unavailable).

    `options` (all optional): `views` (selected views, default 6), `render_size` (default 1024 for
    12 GB cards), `texture_size` (default 2048), `remesh_faces` (default 40000).
    """
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    ok, checks = available(deep=True, root=root)
    if not ok:
        return {"requested": True, "mode": "unavailable", "reason": _reason(checks), "checks": checks,
                "seconds": round(time.time() - t0, 2)}
    root = root or port_root()
    py = python or sys.executable
    script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "paintpbr_run.py")
    env = dict(os.environ)
    env["HF_HUB_CACHE"] = os.path.join(root, "HuggingFaceHub")
    env["HF_HOME"] = os.path.join(root, "HuggingFaceHub")
    env["HY3DGEN_MODELS"] = os.path.join(root, "HuggingFaceHub")
    env["PYTHONPYCACHEPREFIX"] = os.path.join(root, "pycache")
    env.setdefault("SCULPT_HY3D_ROOT", root)
    # the CUDA toolkit used to build the extensions (see setup_paintpbr_cuda.ps1); its DLLs are
    # found through PATH if the extension needs them at runtime
    cuda_home = os.environ.get("SCULPT_CUDA_HOME") or os.path.join(os.path.dirname(root), "cuda134", "cuda")
    if os.path.isdir(os.path.join(cuda_home, "bin")):
        env["CUDA_HOME"] = cuda_home
        env["PATH"] = os.path.join(cuda_home, "bin") + os.pathsep + env.get("PATH", "")
    opts = dict(options or {})
    cmd = [py, "-s", "-u", script, "--mesh", os.path.abspath(mesh_obj), "--image", os.path.abspath(image_path),
           "--out", os.path.abspath(out_dir)]
    for key, flag in (("views", "--views"), ("render_size", "--render-size"), ("texture_size", "--texture-size"),
                      ("remesh_faces", "--remesh-faces"), ("resolution", "--resolution")):
        if opts.get(key) is not None:
            cmd += [flag, str(int(opts[key]))]
    log_path = os.path.join(out_dir, "paint.log")
    if emit:
        emit("texture", 0.05, "paintpbr: загрузка моделей и генерация текстуры")
    try:
        with open(log_path, "w", encoding="utf-8", errors="replace") as log:
            proc = subprocess.Popen(cmd, cwd=os.path.join(root, "Hunyuan3D-2.1", "hy3dpaint"), env=env, stdout=log,
                                    stderr=subprocess.STDOUT, text=True)
            result = None
            while proc.poll() is None:
                if cancel is not None and cancel():
                    _kill_tree(proc)
                    return {"requested": True, "mode": "cancelled", "reason": "cancelled", "seconds": round(time.time() - t0, 2)}
                if time.time() - t0 > timeout:
                    _kill_tree(proc)
                    return {"requested": True, "mode": "error", "reason": f"paintpbr timeout after {timeout}s",
                            "seconds": round(time.time() - t0, 2), "log": log_path}
                time.sleep(0.5)
            txt = open(log_path, encoding="utf-8", errors="replace").read()
            for line in txt.splitlines():
                if line.startswith("RESULT "):
                    try:
                        import json
                        result = json.loads(line[7:])
                    except Exception:  # noqa: BLE001
                        result = None
            if proc.returncode != 0 or not result or not os.path.isfile(result.get("glb", "")):
                tail = txt.strip().splitlines()[-3:]
                return {"requested": True, "mode": "error",
                        "reason": f"paintpbr failed (exit code {proc.returncode}): " + " | ".join(t[-160:] for t in tail),
                        "seconds": round(time.time() - t0, 2), "log": log_path}
            if emit:
                emit("texture", 1.0, "paintpbr: текстура готова")
            return {"requested": True, "mode": "paintpbr", "glb": result["glb"], "obj": result.get("obj"),
                    "glb_info": result.get("glb_info"), "log": log_path, "options": opts,
                    "seconds": round(time.time() - t0, 2), "checks": checks}
    except Exception as e:  # noqa: BLE001
        return {"requested": True, "mode": "error", "reason": f"{type(e).__name__}: {e}",
                "seconds": round(time.time() - t0, 2)}
