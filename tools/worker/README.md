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

Auto mode (recommended since M2): unordered photos, evidence-driven views.

```json
{
  "stage": "photo_to_3d",
  "out_dir": "F:/APPS/ai-sculpt/out/pipeline/<job>",
  "photos": ["p7.jpg", "p2_front.png", {"path": "p4.png", "view": "left"}],
  "primary": 1,
  "params": {"name": "drifter", "steps": 30, "seed": 1234, "seed_count": 1, "octree": 384, "cfg": 7.5, "h": 2.0,
             "refine": "none", "rounds": 3, "relax": 1, "sweeps": 8, "blur": 3.0, "median": 3, "reuse": true}
}
```

`refine` selects the silhouette refinement mode:

* `"hull"` (default for standalone worker runs) — the legacy Python refinement of stage 6 below;
* `"none"` — the Rust pipeline sets this (since M3): the worker skips the hull/median refinement and
  only exports the canonical agreed targets `refs/<view>_target.png` (255 = inside, for the geometry
  views) next to the raw masks `refs/<view>_mask.png`; the report gets `"refine_mode": "none"`.
  The smooth refinement is then done in Rust (`crates/pipeline/src/refine.rs` +
  `crates/refs/src/deform.rs`). `rounds`/`relax`/`sweeps`/`blur`/`median` are ignored in this mode;
  `refine_rounds` in the request params is read by the Rust side only.

Labelled mode (explicit view labels, trusted):

```json
{
  "stage": "photo_to_3d",
  "out_dir": "F:/APPS/ai-sculpt/out/pipeline/<job>",
  "views": {
    "front": {"image": "cutout_or_photo.png", "mask": "optional_canonical_mask.png", "ref": "optional_canonical_ref.png"},
    "left":  {"image": "..."}, "right": {"image": "..."}, "back": {"image": "..."}
  },
  "params": {"name": "drifter"}
}
```

Auto mode fields:

* `photos` — paths or `{path, view?}` (`view` = hint `front|left|right|back`); order is irrelevant;
* `primary` (optional) — manual override: 0-based index in `photos` or view name;
* `seeds` / `seed_count` — explicit seed list (≤ 8) or `seed + k` for `k < seed_count` (1..8, default 1);
  one model load, every seed is aligned and scored by splat IoU against the evidence silhouettes, the best wins.
* `params` defaults: `steps 30, seed 1234, octree 384, cfg 7.5, refine "hull"` (`"none"` from the Rust
  pipeline), `rounds 3, relax 1, sweeps 8, blur 3.0, median 3, align_tol 2e-5, reuse true`.

Labelled mode fields:

* `image` — RGBA cutout (used as is when it has alpha) or a photo (background removed with `rembg`,
  padded to a square). Passed to Hunyuan3D-2mv (only the views present are given to the model);
* `mask` (optional) — canonical sheet mask (3.7 mm/px, 1850 mm tall: front 254×500, back 251×500,
  left/right 136×500); without it the mask is derived from the cutout alpha (bbox normalisation);
* `ref` (optional) — canonical RGB sheet image for the colour-class labels (without it the cutout is used);
* `reuse: true` — reuse `<out_dir>/gen/mesh.obj` (or `gen/seed_<seed>/`) when steps/seed/octree/cfg/views match.

## Stages (`wlib/pipeline.py`)

1. `prep` — evidence assessment (`wlib/evidence.py`): every photo gets foreground quality (size, sharpness,
   coverage), a view guess and a role. The view guess is a silhouette/colour heuristic: wide (h/w 1.35–2.6) →
   front/back by `front_cue` (colour: face/chest vs back), narrow (h/w > 2.6) → left/right by `side_cue`
   (feet centroid shifts towards the toes: image-right = canonical `right`, image-left = `left`), h/w < 1.35 →
   close-up. Auto mode: the best clean slot photo becomes `primary`, other usable
   slot photos of different views become `secondary` (generator inputs + canonical masks/refs), close-ups and
   other usable photos become `evidence`/`detail` (IoU table only), bad photos are `rejected` with a reason;
   a view hint or `primary` override wins. Missing views are mirrored from the observed opposite view
   (geometry and refs only; `views_mirrored: {dst: src}`) when the object is symmetric (`symmetric: true`),
   otherwise `views_fallback` = adjacent squeeze; colour labels only sample observed views. Labelled mode keeps
   explicit `mask`/`ref` pass-through and mirrors missing views the same way;
2. `generate` — Hunyuan3D-2mv multi-view DiT + shape VAE (`wlib/gen.py`), one batch for all seeds, progress from
   the diffusion callback;
3. `align` — per seed: best of 24 axis orientations by splat IoU against the geometry masks, then anisotropic
   scale/shift pattern search (`wlib/mesh_fields.py`); the seed with the best mean splat IoU wins
   (`seed_selection` in the report);
4. `field` — voxelised mesh → EDT signed distance on the world lattice `h=2 mm`, `lo=(-240,-128,-16)`, `hi=(240,128,928)`;
5. `exact` — exact signed distance to the mesh in the band (±6 mm), sign from the face normal, kNN-accelerated
   (`wlib/exact_sdf.py`, multiprocessing);
6. `refine` — consistent target silhouettes over the geometry views (`wlib/targets.py`; the targets are
   always exported as `refs/<view>_target.png`). With `"refine": "hull"` (standalone default): rounds of
   visual-hull carve + 3D-EDT-constrained deficit growth against slightly blurred fine SDFs with a per-round
   cache (`wlib/refine_field.py`), silhouette repair (`wlib/sil_repair.py`), main-component cleanup, 3×3×3
   median denoise. With `"refine": "none"` (what the Rust pipeline requests since M3): the field stays raw
   and the smooth refinement happens in Rust;
7. `label` — colour-class sampling from the observed views + 3D zone rules (`wlib/label_ref.py`,
   `wlib/label_ref2.py`, region table in `wlib/regions.py`), nearest-surface fallback for unobserved sides;
8. `write` — `.field` (SCLDFLD1, band = 4 cells) + `report.json` (`mode`, `primary`, `evidence[]` with
   quality/role/view/`used_in_generation`/`iou_raw`/`iou_target`/`reject_reason`, `seed_selection`, `slots`,
   `views_observed/mirrored/geom`, `symmetric`, IoU vs raw masks and targets, timings, label histogram).

The Rust orchestrator (`crates/pipeline`) then refines and publishes the result: smooth silhouette
refinement (`crate::refine`: coarse 22 mm cage + fine 16 mm cage passes of `sculpt_refs::smooth_refine`,
residues `smooth_refine` in `report.json`, the raw worker field is kept as `<name>_raw.field`), `.field` →
`<out>/models/<name>.field`, GLB export by Dual Contouring (watertight check), clay previews (front, iso) and
the metrics snapshot in the job record.
