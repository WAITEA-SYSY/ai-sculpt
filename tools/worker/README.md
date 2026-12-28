# ai-sculpt pipeline worker (`sculpt_worker.py`)

The worker is the neural/geometry sidecar of the photo → 3D pipeline. It runs in its own process
(the Rust side spawns it per job) and speaks **JSON lines over stdio**:

* stdin: one JSON request (the whole stdin is read, then the worker runs the job);
* stdout: one JSON object per line:
  * `{"type":"progress","stage":"generate","frac":0.42,"message":"sampling 21/50"}` — stages:
    `prep`, `generate`, `align`, `field`, `exact`, `refine`, `label`, `write`;
  * `{"type":"result","ok":true,"seconds":246.1,"field":".../name.field","report":{...}}`;
  * `{"type":"error","message":"...","trace":"..."}`.
* stderr: library logs / progress bars (drained by the Rust side for error diagnostics).

`--hello` prints runtime capabilities and exits:

```json
{"type":"hello","worker":"sculpt-worker","protocol":1,"python":"3.12.11","capabilities":["photo_to_3d"],
 "torch":"2.8.0+cu129","cuda":true,"gpu":"NVIDIA GeForce RTX 5070","vram_total_mb":12199,"vram_free_mb":11036}
```

## Runtime

Use the bundled Python that has torch + CUDA (on the reference machine
`D:\3D\HY3D2\Hunyuan3D2_WinPortable\python_standalone\python.exe`, torch 2.8.0+cu129, `rtree` installed):

```
python -s tools/worker/sculpt_worker.py --hello
python -s tools/worker/sculpt_worker.py < request.json > events.jsonl 2> worker.log
```

Environment:

| variable | meaning | default |
|---|---|---|
| `SCULPT_HY3D_ROOT` | portable root with `python_standalone/`, `Hunyuan3D-2/`, `HuggingFaceHub/` | `D:\3D\HY3D2\Hunyuan3D2_WinPortable` |
| `SCULPT_MODELS_DIR` | HuggingFace cache with the weights | `<root>/HuggingFaceHub` |

The Rust side (`crates/pipeline/src/neuro.rs`) sets both variables from its `WorkerConfig`
(`SCULPT_WORKER_PYTHON`, `SCULPT_WORKER_SCRIPT`, `SCULPT_HY3D_ROOT`, `SCULPT_MODELS_DIR` override the paths).

## Request

```json
{
  "stage": "photo_to_3d",
  "out_dir": "F:/APPS/ai-sculpt/out/pipeline/<job>",
  "views": {
    "front": {"image": "cutout_or_photo.png", "mask": "optional_canonical_mask.png", "ref": "optional_canonical_ref.png"},
    "left":  {"image": "..."}, "right": {"image": "..."}, "back": {"image": "..."}
  },
  "params": {"name": "drifter", "steps": 50, "seed": 1234, "octree": 384, "cfg": 7.5, "h": 2.0, "band": 4.0,
             "rounds": 4, "relax": 1, "sweeps": 8, "blur": 3.0, "median": 3, "reuse": true}
}
```

* `image` — RGBA cutout (used as is when it has alpha) or a photo (background removed with `rembg`,
  padded to a square). Passed to Hunyuan3D-2mv (only the views present are given to the model);
* `mask` (optional) — canonical sheet mask (3.7 mm/px, 1850 mm tall: front 254×500, back 251×500,
  left/right 136×500); without it the mask is derived from the cutout alpha (bbox normalisation);
* `ref` (optional) — canonical RGB sheet image for the colour-class labels (without it the cutout is used);
* `reuse: true` — reuse `<out_dir>/gen/mesh.obj` when steps/seed/octree/cfg/views match (cached generation).

## Stages (`wlib/pipeline.py`)

1. `prep` — canonical refs/masks + cutouts (`wlib/prep.py`); a missing view is synthesised (M1 fallback)
   from the opposite view when it is present (mirror for `left↔right` / `front↔back`, squeeze otherwise),
   and the report records `views_fallback: {dst: src}`;
2. `generate` — Hunyuan3D-2mv multi-view DiT + shape VAE (`wlib/gen.py`), progress from the diffusion callback;
3. `align` — best of 24 axis orientations by splat IoU, then anisotropic scale/shift pattern search
   (`wlib/mesh_fields.py`);
4. `field` — voxelised mesh → EDT signed distance on the world lattice `h=2 mm`, `lo=(-240,-128,-16)`, `hi=(240,128,928)`;
5. `exact` — exact signed distance to the mesh in the band (±6 mm), sign from the face normal (`wlib/exact_sdf.py`,
   multiprocessing);
6. `refine` — consistent target silhouettes (`wlib/targets.py`), 4 rounds of visual-hull carve + 3D-EDT-constrained
   deficit growth against slightly blurred fine SDFs (`wlib/refine_field.py`), run-end silhouette repair
   (`wlib/sil_repair.py`), main-component cleanup, 3×3×3 median denoise;
7. `label` — colour-class sampling from the 4 views + 3D zone rules (`wlib/label_ref.py`, `wlib/label_ref2.py`,
   region table in `wlib/regions.py`);
8. `write` — `.field` (SCLDFLD1, band = 4 cells) + `report.json` (IoU vs raw masks and targets, timings, label histogram).

The Rust orchestrator (`crates/pipeline`) then publishes the result: `.field` → `<out>/models/<name>.field`,
GLB export by Dual Contouring, clay previews (front, iso) and the metrics snapshot in the job record.
