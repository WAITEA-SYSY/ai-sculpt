#!/usr/bin/env python
"""ai-sculpt pipeline worker: one JSON request on stdin, JSON-line progress/result/error events on stdout.

Run with the bundled Python that has torch + CUDA (see docs/ROADMAP_PHOTO_TO_3D.md):
    python -s sculpt_worker.py --hello
    python -s sculpt_worker.py < request.json
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

_OUT = sys.stdout
_REAL_STDOUT = sys.stdout


def _emit(obj):
    _OUT.write(json.dumps(obj, ensure_ascii=False) + "\n")
    _OUT.flush()


def _hello():
    info = {"type": "hello", "worker": "sculpt-worker", "protocol": 1, "python": sys.version.split()[0],
            "capabilities": ["photo_to_3d"]}
    try:
        import torch  # noqa: F401
        info["torch"] = torch.__version__
        info["cuda"] = bool(torch.cuda.is_available())
        if info["cuda"]:
            free, total = torch.cuda.mem_get_info()
            info["gpu"] = torch.cuda.get_device_name(0)
            info["vram_total_mb"] = int(total // (1024 * 1024))
            info["vram_free_mb"] = int(free // (1024 * 1024))
    except Exception as e:  # noqa: BLE001
        info["torch"] = None
        info["cuda"] = False
        info["error"] = repr(e)[:200]
    return info


def main():
    global _OUT
    if "--hello" in sys.argv:
        _emit(_hello())
        return 0
    # Keep the protocol channel clean: anything printed by libraries goes to stderr.
    _OUT = _REAL_STDOUT
    sys.stdout = sys.stderr
    try:
        req = json.loads(sys.stdin.read() or "{}")
    except Exception as e:  # noqa: BLE001
        _emit({"type": "error", "message": f"bad request json: {e}"})
        return 2
    t0 = time.time()
    stage = req.get("stage", "photo_to_3d")
    out_dir = req.get("out_dir")
    try:
        if not out_dir:
            raise ValueError("out_dir is required")
        os.makedirs(out_dir, exist_ok=True)
        if stage == "photo_to_3d":
            from wlib import pipeline

            def emit(st, frac, msg=""):
                _emit({"type": "progress", "stage": st, "frac": float(frac), "message": str(msg)})

            report = pipeline.run_photo_to_3d(req.get("views") or None, out_dir, req.get("params") or {},
                                              emit=emit, photos=req.get("photos"), primary=req.get("primary"))
            _emit({"type": "result", "ok": True, "seconds": round(time.time() - t0, 1), "field": report.get("field"),
                   "report": report})
        elif stage == "hello":
            _emit(dict(_hello(), type="result", ok=True))
        else:
            raise ValueError(f"unknown stage: {stage}")
        return 0
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc()
        _emit({"type": "error", "message": f"{type(e).__name__}: {e}", "trace": tb[-6000:]})
        return 1


if __name__ == "__main__":
    sys.exit(main())
