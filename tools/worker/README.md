# ai-sculpt pipeline worker (`sculpt_worker.py`)

The worker is the neural/geometry sidecar of the photo → 3D pipeline. It runs in its own process
(the Rust side spawns it per job) and speaks **JSON lines over stdio**:

* stdin: one JSON request (the whole stdin is read, then the worker runs the job);
* stdout: one JSON object per line:
  * `{"type":"progress","stage":"generate","frac":0.42,"message":"sampling 21/50"}` — stages:
    `prep`, `generate`, `align`, `field`, `exact`, `detail`, `refine`, `label`, `texture`, `write`;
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
             "refine": "none", "rounds": 3, "relax": 1, "sweeps": 8, "blur": 3.0, "median": 3, "reuse": true,
             "detail": true, "detail_steps": 30, "detail_octree": 384, "paint": false}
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

Mesh mode (no neural generation — a skill-built mesh goes straight into the voxel field, M5.2):

```json
{
  "stage": "photo_to_3d",
  "out_dir": "F:/APPS/ai-sculpt/out/pipeline/<job>",
  "views": {"front": {"image": "views/front.png", "mask": "refs/front_mask.png", "ref": "refs/front.png"}},
  "params": {"name": "anime_girl4", "mesh": "F:/APPS/ai-sculpt/out/skill3d/sculta/char.obj", "mesh_frame": "world", "h": 2.0}
}
```

* `params.mesh` — path to an already built mesh (OBJ/STL/GLB, mm, Z up, front faces −Y — e.g. a
  Sculta-Pipe or Blender bpy blockout traced from the illustration); `params.mesh_frame`:
  `world` (default; the mesh is already in the canonical world frame and is used as is) or `align`
  (`align_orientation` + `normalize_initial` + `fit_anisotropic` against the view masks).
  `generate` is skipped (stage time ~0.1 s, no GPU/Hunyuan load), `detail` is forced off, the single
  "seed" is the mesh; `report.mesh` records `{path, frame, verts, faces}` and
  `seed_selection.mode = "mesh"`. The rest is unchanged: `prep` (masks/refs from `views`), adaptive
  domain → `edt_field` → `exact_band` → `label` → `write`, then Rust `smooth_refine` (silhouette
  polish) → `paint` (photo colours) → `publish`. The mesh must already carry the right pose and
  proportions: the refine is a local cage deformation (22/16 mm, max disp ~25–27 mm), it cannot move
  a limb. `pipeline_run` exposes the same as `mesh` / `mesh_frame` args.

Auto mode fields:

* `photos` — paths or `{path, view?}` (`view` = hint `front|left|right|back`); order is irrelevant;
* `primary` (optional) — manual override: 0-based index in `photos` or view name;
* `seeds` / `seed_count` — explicit seed list (≤ 8) or `seed + k` for `k < seed_count` (1..8, default 1);
  one model load, every seed is aligned and scored by splat IoU against the evidence silhouettes, the best wins.
* `params` defaults: `steps 30, seed 1234, octree 384, cfg 7.5, refine "hull"` (`"none"` from the Rust
  pipeline), `rounds 3, relax 1, sweeps 8, blur 3.0, median 3, align_tol 2e-5, reuse true, detail true,
  detail_steps = steps, detail_octree = octree, paint false`.
* `detail` (M4, default true) — close-up detail pass: the best usable `detail`/close-up photo is cropped to
  the head (`wlib/detail.py: make_head_crop`, top 42 % of the subject bbox + 8 % margin, square RGBA),
  generated in the **same** Hunyuan3D-2mv load as the main views (`wlib/gen.py: generate_many`, group
  `detail`, cache `<out>/detail/gen/seed_<seed>/`), aligned to the main model in the canonical front sheet
  (`align_head_mesh`: front-sheet silhouette IoU pattern search for uniform scale + x/z shift, side-sheet
  silhouette fit for depth scale/shift, capped y stretch 1.6×; typical front IoU ≈ 0.79), voxelised into a
  local **h = 1 mm** field patch (EDT + exact band, ~20–25 M cells, ~25 s) and grafted into the main dense
  field (`graft_patch`: alpha blend above `z_cut = mesh bottom + 0.42·height` (upper neck/chin line) with 34 mm bottom
  feather and 22 mm lateral feather; the graft is rejected if it drops the mean target IoU by more than
  0.012). A generated head mesh that is a 2D relief (depth/height < 0.12 — seen when a
  close-up crop is near-square and single-view 2mv collapses depth) or whose side-silhouette alignment IoU is
  below 0.10 is rejected before grafting (`align_head_mesh` raises; `detail_worker.available=false` with the
  reason, the main field stays untouched and no head patch is published). The patch's region labels are inherited from the nearest labelled main surface cell, and the
  patch is written as `<name>_head.field` (h = 1, same region table/styles, band 4). `report.detail` carries
  photo/crop/gen/align/patch/graft details;
* `paint` (M4, default false) — optional Hunyuan3D-2.1 **paintpbr** texture pass (`wlib/texture.py`,
  subprocess `paintpbr_run.py` in `Hunyuan3D-2.1/hy3dpaint`). `available()` checks the code, the
  `hunyuan3d-paintpbr-v2-1` weights and the compiled CUDA extensions `custom_rasterizer` /
  `mesh_inpaint_processor`. They are not shipped as wheels: `tools/worker/setup_paintpbr_cuda.ps1`
  installs a CUDA 13.x toolkit with micromamba (no admin; MSVC 14.52 needs CUDA ≥ 13.4) and builds both
  extensions. On a machine without them the pass does not fail the job:
  `report.paintpbr = {"requested": true, "mode": "unavailable", "reason": ...}` and the Rust paint pass
  below still provides photo-projected albedo / vertex colours.
  `paintpbr_run.py` works around three upstream issues without editing Hunyuan3D: the config's relative
  paths (`cfgs/…`, `ckpt/…`) are resolved explicitly; the upstream `remesh_mesh()` calls the old trimesh
  positional API (we pre-simplify with `face_count=` and pass `use_remesh=False`); `save_glb=True` uses
  Blender `bpy` (absent) so we pack the OBJ+MTL+JPEG maps into a PBR GLB ourselves (`wlib/glb_pack.py`:
  baseColor + metallicRoughness = G roughness / B metallic). For a 12 GB card the defaults are
  `render_size 1024`, `texture_size 1024` (override with `paint_render_size`, `paint_texture_size`,
  `paint_remesh_faces`, `paint_timeout`); the 2mv CUDA cache is emptied before the subprocess starts.
  Measured on the RTX 5070 (standalone, 1024/1024): model load 138 s + bake/pack 103 s = 241 s, ~11.4 GB
  VRAM peak during the 512 px six-view diffusion, output 40k-face mesh + 512² base-colour / roughness /
  metallic maps (1024² for `paint_texture_size 2048`) + PBR GLB. Full M4 job with paintpbr (job
  `179847786065701`): texture stage 291.7 s (model load ~150 s), wall 770 s = 12.8 min; without paintpbr
  the same job takes 479 s. `setup_paintpbr_cuda.ps1` reproduces the CUDA 13.x + extension build.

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
   scale/shift pattern search (`wlib/mesh_fields.py`: `sx`/`sy` free, depth scale `sz ∈ [0.9, 1.1]`, shifts
   `|dx|,|dy| ≤ 90 mm`, `|dz| ≤ 120 mm` — wide enough for a cropped or dynamic-pose photo; the old ±30 mm
   `dz` cap was binding on the anime reference); the seed with the best mean splat IoU wins
   (`seed_selection` in the report);
4. `field` — voxelised mesh → EDT signed distance on the world lattice `h=2 mm`; the domain is **adaptive**
   (`mesh_fields.adaptive_field_bounds`): every aligned mesh vertex with a 24 mm margin, aligned outward to
   16-cell blocks, never smaller than the base domain `lo=(-240,-128,-16)`, `hi=(240,128,928)` cells
   (x ±480, y ±256, z −32..1856 mm), guarded by `max_field_cells` (default 500 M cells → explicit `ValueError`
   instead of silent clipping). The bounds are logged (`field domain W×H×D = N cells`), stored in
   `report.field_domain` and used everywhere downstream (field, exact band, labels, `.field` write);
   a tail or wide arms outside the old base box are no longer cut off;
5. `exact` — exact signed distance to the mesh in the band (±6 mm), sign from the face normal, kNN-accelerated
   (`wlib/exact_sdf.py`, multiprocessing);
6. `detail` (M4) — close-up head pass described above; emits progress on stage `detail`, adds
   `report.detail`; the grafted field continues to the refinement and labelling stages;
7. `refine` — consistent target silhouettes over the geometry views (`wlib/targets.py`; the targets are
   always exported as `refs/<view>_target.png`). With `"refine": "hull"` (standalone default): rounds of
   visual-hull carve + 3D-EDT-constrained deficit growth against slightly blurred fine SDFs with a per-round
   cache (`wlib/refine_field.py`), silhouette repair (`wlib/sil_repair.py`), main-component cleanup, 3×3×3
   median denoise. With `"refine": "none"` (what the Rust pipeline requests since M3): the field stays raw
   and the smooth refinement happens in Rust;
8. `label` — colour-class sampling from the observed views + 3D zone rules (`wlib/label_ref.py`,
   `wlib/label_ref2.py`, region table in `wlib/regions.py`), nearest-surface fallback for unobserved sides;
   when a local h=1 patch exists its region labels are inherited from the nearest labelled main surface cell
   (kNN + nearest-surface fill) and `<name>_head.field` is written in the same stage;
9. `texture` (M4, only when `paint: true`) — optional paintpbr texture; stage weight in the Rust progress bar
   is 0 (the pass runs after `label`/before `write`, its report goes to `report.paintpbr`);
10. `write` — `.field` (SCLDFLD1, band = 4 cells) + `report.json` (`mode`, `primary`, `evidence[]` with
   quality/role/view/`used_in_generation`/`iou_raw`/`iou_target`/`reject_reason`, `seed_selection`, `slots`,
   `views_observed/mirrored/geom`, `symmetric`, IoU vs raw masks and targets, timings, label histogram,
   `detail`, `paintpbr`).

The Rust orchestrator (`crates/pipeline`) then refines, paints and publishes the result:
* smooth silhouette refinement (`crate::refine`: coarse 22 mm cage + fine 16 mm cage passes of
  `sculpt_refs::smooth_refine`, residues `smooth_refine` in `report.json`, the raw worker field is kept as
  `<name>_raw.field`);
* **photo colour projection** (`crate::paint`, M4, ~1.2 s): surface cells are projected into the reference
  sheets (facing, visibility along the view axis, reference mask), albedo = edge-preserving linear blend of
  the contributing views; evidence state per cell (`confirmed` / `disputed` (ΔE > 26 or class conflict with
  ΔE > 14) / `synthetic` / `unseen`); disputed cells are re-labelled to **palette** regions
  (`palette_<class>`, per-class k-means of observed photo pixels, ≤ 10 colours); region styles are
  re-estimated from the dominant photo class of confirmed cells with a class guard (ΔE ≤ 30, same colour
  class as the palette style); painting accuracy is measured per observed view by splatting the painted
  surface back onto the sheet and comparing colour classes with the photo (`accuracy.overall` vs raw photo
  class map, `majority_overall`, per-class recall/precision, confusion matrix; `style_accuracy` is the
  diagnostic with flat region styles); sparse `albedo.bin` sidecar + `COLOR_0` vertex colours in GLBs;
  hidden cells are not painted with the flat region style: their colour is the Gaussian-blurred
  (σ = 6 sheet px ≈ 22 mm) observed photo at the cell's own canonical projection, taken from the observed
  view the cell faces away from the most (the material seen "through" the cell: pink hair behind the head,
  dress behind the dress, stockings behind the legs); cells whose projection is not covered by the observed
  sheet keep the multi-source BFS colour of the nearest evidenced cell (region style when unreachable);
  then 8 Jacobi iterations of the 26-neighbour surface-graph Laplacian smooth the hidden fill while every
  evidenced cell (confirmed / disputed / synthetic) stays fixed as a Dirichlet boundary (never changes);
  the job also writes `preview_front_albedo.png` / `preview_iso_albedo.png`, and `<name>_albedo.bin` is copied
  next to the library model so the studio serves `/api/albedo.bin` (per-vertex sRGB, 3 bytes/vertex) and the
  «Цвета» surface mode shows the albedo instead of the flat region styles;
* **evidence map (M5)** inside the same Rust paint pass: every surface cell gets a state (`confirmed` /
  `disputed` / `synthetic` / `hidden`), canonical view bitmasks (front=1, left=2, right=4, back=8) and a
  confidence; written as `<name>_evidence.bin` (`EVID0001`, 40-byte header + 16 bytes/cell) to the job dir and
  copied to `<out>/models/<name>_evidence.bin`; `report.json` gets `paint.evidence_map` (states/fracs,
  `supported_frac`, `unsupported_frac`, `occluded_frac`, `views_observed/synthetic/missing`, `hints`), the job
  record `metrics.evidence_map`, artifact kind `evidence`. The studio serves `/api/evidence.bin` (one byte per
  mesh vertex) and `local_model.evidence` in `/api/meta` for the «Доказательства» surface mode. The worker
  itself does not need to change: it already exports `views_present`/`views_mirrored` and the reference sheets;
* the **head patch** (if `<name>_head.field` exists) is published as `<out>/models/<name>_head.field` with
  the main model's region styles, GLB with `COLOR_0`, 512 px clay/styled previews;
* `.field` → `<out>/models/<name>.field`, GLB export by Dual Contouring (watertight check, `COLOR_0` vertex
  colours), clay/styled previews (front, iso), `report.json` (`paint`, `publish_detail`) and the metrics
  snapshot in the job record (`paint`, `detail`, `detail_worker`, `paintpbr`).
