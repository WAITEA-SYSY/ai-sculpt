#!/usr/bin/env python3
"""P0.1 live run: drive the real `sculpt mcp` binary over stdio with PNG references.

The reference silhouettes (front and side) are rasterised from an analytic
"truth" object (head with two ears and a muzzle), independently of the SDF
engine. The script then builds a rough base model through the MCP binary,
adds the references and landmarks, sets acceptance criteria, fits global
morphs, shows a FAIL, adds the missing ears semantically, polishes the
contour, shows PASS, renders previews and exports the mesh.

Usage (from the repository root, after `cargo build --release`):
    python scripts/live_refs/run.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "target" / "release" / "sculpt.exe"
DOCS = ROOT / "docs" / "live"
OUT = ROOT / "out" / "live"

SIZE = 320
EXTENT = 160.0  # mm, square frame [-80, 80]
PX_MM = EXTENT / SIZE  # 0.5 mm per pixel

FRONT_RECT = {
    "origin": [-80.0, 0.0, 80.0],
    "u_mm": [160.0, 0.0, 0.0],
    "v_mm": [0.0, 0.0, -160.0],
}
SIDE_RECT = {
    "origin": [0.0, -80.0, 80.0],
    "u_mm": [0.0, 160.0, 0.0],
    "v_mm": [0.0, 0.0, -160.0],
}

# Truth object (mm): body ellipsoid + two ear ellipsoids + muzzle ellipsoid.
TRUTH = [
    # kind, center, radii
    ("ellipsoid", (0.0, 0.0, 0.0), (42.0, 38.0, 44.0)),
    ("ellipsoid", (-30.0, 0.0, 42.0), (13.0, 12.0, 15.0)),
    ("ellipsoid", (30.0, 0.0, 42.0), (13.0, 12.0, 15.0)),
    ("ellipsoid", (0.0, 38.0, -6.0), (16.0, 14.0, 12.0)),
]

# 3D surface anchors of the truth shape, projected to pixels in both views.
LANDMARK_ANCHORS = {
    "ear_l_tip": (-30.0, 0.0, 57.0),
    "ear_r_tip": (30.0, 0.0, 57.0),
    "body_bottom": (0.0, 0.0, -44.0),
    "cheek_l": (-42.0, 0.0, 0.0),
    "muzzle_tip": (0.0, 52.0, -6.0),
}


def world_to_pixel(view: str, p: tuple[float, float, float]) -> list[float]:
    x, y, z = p
    if view == "front":
        return [2.0 * (x + 80.0), 2.0 * (80.0 - z)]
    return [2.0 * (y + 80.0), 2.0 * (80.0 - z)]


def rasterise(view: str) -> np.ndarray:
    """4x4 supersampled orthographic silhouette of the truth object.

    An ellipsoid projects onto an ellipse with the same centre and with the
    two radii of the projected plane, so each view is an exact union of 2D
    ellipses (no slicing planes).
    """
    ss = 4
    i, j = np.meshgrid(np.arange(SIZE), np.arange(SIZE), indexing="xy")
    fg = np.zeros((SIZE, SIZE), dtype=bool)
    for sj in range(ss):
        for si in range(ss):
            u = (i + (si + 0.5) / ss) * PX_MM - 80.0
            w = 80.0 - (j + (sj + 0.5) / ss) * PX_MM
            for _kind, c, r in TRUTH:
                if view == "front":
                    a, b, ru, rw = c[0], c[2], r[0], r[2]
                else:
                    a, b, ru, rw = c[1], c[2], r[1], r[2]
                fg |= ((u - a) / ru) ** 2 + ((w - b) / rw) ** 2 <= 1.0
    return fg


def write_ref(path: Path, fg: np.ndarray) -> None:
    rgb = np.where(fg[..., None], np.array([28, 30, 36], dtype=np.uint8), 255)
    Image.fromarray(rgb.astype(np.uint8), "RGB").save(path)


class Mcp:
    def __init__(self, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            [str(BIN), "mcp", "--out", str(out_dir), "--h", "0.5", "--band", "4"],
            cwd=str(ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self.next_id = 1
        self.log: list[dict] = []

    def request(self, method: str, params: dict | None = None) -> dict:
        msg = {"jsonrpc": "2.0", "id": self.next_id, "method": method}
        if params is not None:
            msg["params"] = params
        self.next_id += 1
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"MCP server closed stdout: {err}")
        resp = json.loads(line)
        if "error" in resp:
            raise RuntimeError(f"{method} JSON-RPC error: {resp['error']}")
        return resp["result"]

    def notify(self, method: str) -> None:
        assert self.proc.stdin
        self.proc.stdin.write(
            json.dumps({"jsonrpc": "2.0", "method": method}) + "\n"
        )
        self.proc.stdin.flush()

    def call(self, name: str, args: dict | None = None) -> dict:
        t0 = time.perf_counter()
        res = self.request("tools/call", {"name": name, "arguments": args or {}})
        ms = (time.perf_counter() - t0) * 1000.0
        body = res["structuredContent"]
        self.log.append(
            {"tool": name, "args": args or {}, "ms": round(ms, 1), "response": body}
        )
        if not body.get("ok"):
            raise RuntimeError(f"{name} failed: {json.dumps(body, ensure_ascii=False)}")
        return body

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=30)


def main() -> int:
    if not BIN.exists():
        print(f"missing {BIN}; run `cargo build --release` first", file=sys.stderr)
        return 1
    DOCS.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        shutil.rmtree(OUT)

    # 1. Reference silhouettes and landmark pixels.
    front_fg = rasterise("front")
    side_fg = rasterise("side")
    write_ref(DOCS / "ref_front.png", front_fg)
    write_ref(DOCS / "ref_side.png", side_fg)
    print(
        f"refs: front fg {front_fg.mean():.3f}, side fg {side_fg.mean():.3f} -> docs/live/"
    )
    marks = {
        view: [
            {"name": name, "pixel": world_to_pixel(view, p)}
            for name, p in LANDMARK_ANCHORS.items()
        ]
        for view in ("front", "side")
    }

    m = Mcp(OUT)
    init = m.request(
        "initialize",
        {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "ai-sculpt-live-refs", "version": "0.1"},
        },
    )
    m.notify("notifications/initialized")
    tools = m.request("tools/list")["tools"]
    print(f"server: {init['serverInfo']['name']} {init['serverInfo']['version']}, {len(tools)} tools")

    def step(name: str, args: dict | None = None, show: str | None = None) -> dict:
        body = m.call(name, args)
        entry = m.log[-1]
        if show:
            print(f"[{entry['ms']:7.1f} ms] {name}: {show}")
        return body

    # 2. Rough base model: body ellipsoid + muzzle, about 7% too small and no ears yet.
    step(
        "add_primitive",
        {"kind": "ellipsoid", "center": [0, 0, 0], "radii_mm": [38.0, 35.0, 40.0]},
    )
    step(
        "add_primitive",
        {
            "kind": "ellipsoid",
            "center": [0, 34, -7],
            "radii_mm": [14.0, 12.5, 11.0],
            "combine": "smooth_union",
            "blend_mm": 5.0,
        },
    )

    # 3. References and landmarks through MCP.
    f_ref = step(
        "ref_add",
        {"view": "front", "image_path": "docs/live/ref_front.png", "world_rect_mm": FRONT_RECT},
        show=None,
    )["data"]["ref_id"]
    s_ref = step(
        "ref_add",
        {"view": "side", "image_path": "docs/live/ref_side.png", "world_rect_mm": SIDE_RECT},
        show=None,
    )["data"]["ref_id"]
    print(f"ref_add: front #{f_ref}, side #{s_ref}")
    step("ref_landmarks", {"ref_id": f_ref, "landmarks": marks["front"]})
    step("ref_landmarks", {"ref_id": s_ref, "landmarks": marks["side"]})

    def metrics(tag: str) -> dict:
        tag_name = tag
        out = {}
        for view, rid in (("front", f_ref), ("side", s_ref)):
            s = step("silhouette", {"ref_id": rid})
            out[f"iou_{view}"] = s["data"]["iou"]
            out[f"chamfer_{view}"] = s["data"]["chamfer_mm"]
            src = Path(s["data"]["mask_png"])
            if not src.is_absolute():
                src = ROOT / src
            tag = tag_name.replace(" ", "_")
            shutil.copyfile(src, DOCS / f"mask_{tag}_{view}.png")
        lm = step("landmark_error", {})
        out["landmark_p95"] = lm["data"]["p95_mm"]
        out["landmark_max"] = lm["data"]["max_mm"]
        print(
            f"  {tag}: IoU front {out['iou_front']:.4f} side {out['iou_side']:.4f}, "
            f"landmark p95 {out['landmark_p95']:.2f} mm (max {out['landmark_max']:.2f})"
        )
        return out

    print("== base model ==")
    before = metrics("before fit")

    # 4. Acceptance criteria (only criteria_check returns PASS/FAIL).
    criteria = [
        {"name": "one_component", "metric": "components.count", "op": "==", "value": 1},
        {
            "name": "silhouette_front",
            "metric": "silhouette.iou",
            "args": {"view": "front"},
            "op": ">=",
            "value": 0.95,
        },
        {
            "name": "silhouette_side",
            "metric": "silhouette.iou",
            "args": {"view": "side"},
            "op": ">=",
            "value": 0.95,
        },
        {
            "name": "symmetry_x",
            "metric": "symmetry.iou",
            "args": {"axis": 0},
            "op": ">=",
            "value": 0.95,
        },
        {
            "name": "landmarks_p95",
            "metric": "landmark.error_p95_mm",
            "op": "<=",
            "value": 2.5,
        },
    ]
    step("criteria_set", {"items": criteria})

    # 5. Global morph fit (translation + anisotropic scale only).
    print("== fit morphs ==")
    fit1 = step(
        "fit_to_reference",
        {"mode": "morphs", "max_iter": 3},
        show=None,
    )["data"]
    print(
        f"  IoU {fit1['fit']['iou_before']:.4f} -> {fit1['fit']['iou_after']:.4f}, "
        f"evals {fit1['fit']['evals']}, translate {fit1['fit']['morph']['translate_mm']}, "
        f"scale {fit1['fit']['morph']['scale']}"
    )
    after_morph = metrics("after morphs")
    check_fail = step("criteria_check", {})["data"]
    print(
        f"  criteria_check after morphs: pass={check_fail['pass']} "
        f"({check_fail['passed']}/{check_fail['total']})"
    )
    for item in check_fail["items"]:
        flag = "PASS" if item["pass"] else "FAIL"
        print(f"    {flag} {item['name']}: {item['value']:.4f} / {item['target']}")

    # 6. Semantic edit: add the two missing ears at the reference positions.
    print("== semantic edit: ears ==")
    for sx in (-1.0, 1.0):
        e = step(
            "add_primitive",
            {
                "kind": "ellipsoid",
                "center": [sx * 30.0, 0.0, 42.0],
                "radii_mm": [13.0, 12.0, 15.0],
                "combine": "smooth_union",
                "blend_mm": 5.0,
            },
        )
        print(
            f"  ear {'left' if sx < 0 else 'right'}: rev {e['rev']}, "
            f"dV {e['data']['delta']['volume_delta_mm3']:+.1f} mm3, "
            f"IoU vs parent {e['data']['delta']['iou_prev']:.4f}"
        )
    after_ears = metrics("after ears")

    # 7. Contour refinement, then criteria again.
    print("== fit silhouette ==")
    fit2 = step("fit_to_reference", {"mode": "silhouette", "max_iter": 3}, show=None)["data"]
    print(
        f"  sil iters {fit2['fit']['silhouette_iterations']}, "
        f"IoU {fit2['fit']['iou_before']:.4f} -> {fit2['fit']['iou_after']:.4f}, "
        f"displacement p95 {fit2['fit']['displacement']['p95_mm']} mm"
    )
    final = metrics("final")
    check_pass = step("criteria_check", {})["data"]
    print(f"  criteria_check final: pass={check_pass['pass']} ({check_pass['passed']}/{check_pass['total']})")
    for item in check_pass["items"]:
        flag = "PASS" if item["pass"] else "FAIL"
        print(f"    {flag} {item['name']}: {item['value']:.4f} / {item['target']}")
    if not check_pass["pass"]:
        print("ERROR: final criteria did not pass", file=sys.stderr)
        m.close()
        return 1

    # 8. Renders (clay, curvature, deviation overlays) and final export.
    print("== renders & export ==")
    rend = {}

    def copy_artifact(path: str, dst: Path) -> None:
        src = Path(path)
        if not src.is_absolute():
            src = ROOT / src
        shutil.copyfile(src, dst)

    def render(tag: str, args: dict) -> dict:
        r = step("render", args)["data"]
        if "images" in r:
            for img in r["images"]:
                dst = DOCS / f"{tag}_{img['view']}.png"
                copy_artifact(img["path"], dst)
                rend[str(dst.relative_to(ROOT)).replace("\\", "/")] = img.get("coverage")
                print(f"  {dst.relative_to(ROOT).as_posix()}")
        else:
            dst = DOCS / f"{tag}_{r['view']}.png"
            copy_artifact(r["path"], dst)
            rend[str(dst.relative_to(ROOT)).replace("\\", "/")] = r.get("iou")
            print(f"  {dst.relative_to(ROOT).as_posix()} (IoU {r['iou']})")
        return r

    render("clay", {"views": ["front", "iso"], "mode": "clay", "size_px": 512})
    render("curvature", {"views": ["front"], "mode": "curvature", "size_px": 512})
    dev_front = render("deviation", {"mode": "deviation", "ref_id": f_ref})
    dev_side = render("deviation", {"mode": "deviation", "ref_id": s_ref})

    glb = OUT / "final.glb"
    ex = step(
        "export_mesh",
        {"path": str(glb.relative_to(ROOT)).replace("\\", "/"), "format": "glb"},
    )["data"]
    print(f"  export: {glb.name}, {ex.get('triangles')} tris, watertight={ex.get('watertight')}, volume={ex.get('volume_mm3')} mm3")
    mp = step("mass_props", {})["data"]
    print(f"  mass_props: volume {mp['volume_mm3']:.1f} mm3, area {mp['surface_area_mm2']:.1f} mm2")
    state = step("get_state", {})["data"]
    print(f"  state: rev {m.log[-1]['response']['rev']}, blocks {state.get('blocks')}, memory {state.get('memory_mb')} MB")

    m.close()

    report = {
        "server": init["serverInfo"],
        "tools": len(tools),
        "binary": str(BIN.relative_to(ROOT)).replace("\\", "/"),
        "cell_mm": 0.5,
        "band": 4,
        "refs": {"front": "docs/live/ref_front.png", "side": "docs/live/ref_side.png"},
        "landmarks": marks,
        "criteria": criteria,
        "metrics": {
            "before_fit": before,
            "after_morphs": after_morph,
            "after_ears": after_ears,
            "final": final,
        },
        "fit_morphs": fit1["fit"],
        "fit_silhouette": fit2["fit"],
        "criteria_after_morphs": check_fail,
        "criteria_final": check_pass,
        "renders": rend,
        "deviation": {"front": dev_front, "side": dev_side},
        "export": ex,
        "mass_props": mp,
        "steps": [
            {
                "tool": e["tool"],
                "ms": e["ms"],
                "ok": e["response"].get("ok"),
                "rev": e["response"].get("rev"),
                "summary": e["response"].get("summary"),
            }
            for e in m.log
        ],
    }
    (DOCS / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    total_ms = sum(e["ms"] for e in m.log)
    print(f"done: {len(m.log)} tool calls, {total_ms / 1000.0:.1f} s of tool time -> docs/live/report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
