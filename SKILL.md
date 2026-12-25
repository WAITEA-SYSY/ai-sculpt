---
name: ai-sculpt
description: Точный 3D-скульптинг через MCP-сервер `sculpt mcp`: SDF-поле, ревизии, измерения, критерии PASS/FAIL. Использовать, когда нужно слепить/поправить 3D-модель (существо, голову, деталь, прототип) инструментами ai-sculpt и получить STL/OBJ или срез PNG.
---

# ai-sculpt — цикл скульптинга для агента

MCP-сервер запускается командой `sculpt mcp --out <каталог_для_png>` (JSON-RPC 2.0,
newline-delimited, stdio). Координаты и размеры — **миллиметры**, объектное
пространство. Поле — разреженное SDF (полоса ±band вокруг поверхности, по
умолчанию 4 ячейки); меш — производный Dual Contouring. Всё детерминировано:
один и тот же вызов даёт один и тот же результат и одинаковый `rev`.

Ты **не видишь** картинку модели: «глаза» — измерительные инструменты (`probe`,
`raycast`, `slice`, `mass_props`, `thickness_report`, `symmetry_error`,
`components`, `diff_revs`). Прежде чем что-то править, измерь; после правки —
измерь снова и сравни.

## Золотые правила

1. **Критерии до правок.** `criteria_set` задаёт измеримые цели (объём, площадь
   среза, IoU симметрии, толщина, число компонент, замки). PASS/FAIL выдаёт
   только `criteria_check`; правки никогда не возвращают PASS.
2. **Каждая правка = ревизия.** Ответ `{ok, rev, data, summary}`; в `data.delta`
   — `volume_mm3`, `volume_delta_mm3`, `iou_prev`, `bounds_mm`, `cells_changed`,
   `locked_skipped`. Провал по критериям → `rollback {"rev": N}` (создаёт
   потомка от N, история сохраняется).
3. **Локальные правки — селекторами.** `selector`: `{"region":"nose"}`,
   `{"sphere":{"center":[x,y,z],"radius_mm":r}}`, `{"aabb":{"min":[..],"max":[..]}}`,
   `{"all":true}`. Не трогай модель целиком, если можно задеть регион.
4. **Сначала регионы и замки.** `assign_region` метит и создаёт регион,
   `lock_region` защищает: для `inflate`, `stroke`, `symmetrize` правка по
   запертому региону → ошибка `LOCKED`; `smooth`, `grab`, `warp`, `deform`
   пропускают запертые ячейки и считают `locked_skipped`.
5. **Списки ≤ 20, координаты — только мм.** Числа в ответах округлены; картинки
   и SVG лежат файлами (`png_path`, `svg_path`), в ответе — путь.
6. **Не знаешь состояние — спроси `get_state`.** История ветки — `history`,
   сравнение ревизий — `diff_revs`.

## Рабочий цикл

1. `get_state` — что уже есть (`rev`, `cell_mm`, `bounds_mm`, блоки, регионы).
2. `criteria_set` — 2–5 измеримых критериев под задачу (например: `volume.mm3`,
   `symmetry.iou` по осям, `components.count == 1`, `thickness.p05_mm`).
3. Блок-аут: `add_primitive` (`sphere`, `ellipsoid`, `box`, `capsule`;
   `combine`: `union` / `smooth_union` + `blend_mm` / `subtract` / `intersect`).
   Добавляй крупные формы первыми, детали — после.
4. Разметка: `assign_region` для зон (`head`, `nose`, `arm_l`, …), при
   необходимости `lock_region` для защиты готового.
5. Формовка: `inflate` (± мм, `falloff_mm`), `smooth`, `stroke`
   (`inflate`/`crease`/`pinch`/`flatten` по пути), `grab`, `warp`, `deform`
   (`twist`/`taper`/`bend`), `symmetrize` (ось 0/1/2, `keep` 1/−1/0).
6. Измерения после каждого крупного шага: `probe` (внутри/снаружи, φ, регион),
   `slice` (площадь/периметр/контуры + PNG), `mass_props`, `symmetry_error`,
   `components`, `thickness_report`, `diff_revs`.
7. `criteria_check` — единственный источник PASS.
   - PASS → `export_mesh {"path":"out/model.stl"}` (или `.obj`), финальный отчёт.
   - FAIL → `rollback {"rev": <до правки>}` или новая серия локальных правок.
8. `export_field {"path":"out/model.field"}` — снапшот поля (для CLI и повторного
   запуска).

## Инструменты (кратко)

| Инструмент | Тип | Аргументы (главные) | Ответ (`data`) |
|---|---|---|---|
| `get_state` | read | — | rev, cell_mm, bounds_mm, blocks, memory_mb, regions[{name,parent,locked,volume_mm3}], criteria_count |
| `history` | read | `limit?` (≤20) | items[{rev,parent,tool,summary,delta}] |
| `diff_revs` | read | `a, b` | iou, volume_delta_mm3, mean/p95/max_surface_mm, changed_bounds_mm |
| `probe` | read | `point` | inside, phi_mm, far, region, locked |
| `raycast` | read | `origin, dir, max_mm?, mode?` | count, hits[{t_mm, point, normal, region, entering}] |
| `project` | read | `point` | closest, distance_mm, normal, region |
| `slice` | read | `plane_origin?, plane_normal?, extent_mm?, px_per_mm?, want?` | area_mm2, perimeter_mm, loops[{area_mm2,perimeter_mm,holes}], bounds_mm, png_path?, svg_path? |
| `mass_props` | read | — | volume_mm3, surface_area_mm2, centroid, bounds, inertia, triangles |
| `thickness_at` | read | `point, dirs?` | thickness_mm, samples, confidence |
| `thickness_report` | read | `selector?, samples?, min_mm?` | min/p05/median/max_mm, below_min_cells, samples |
| `components` | read | — | count, items[{id, volume_mm3, centroid, bounds, region}] |
| `symmetry_error` | read | `axis` (0/1/2) | iou, mean_mm, p95_mm, volume_asym_mm3 |
| `ref_add` | state | `view, image_path, world_rect_mm:{origin,u_mm,v_mm}` | ref_id, width, height, foreground_frac, bbox_px, pixel_mm, silhouette_png |
| `ref_landmarks` | state | `ref_id, landmarks:[{name, pixel:[px,py]}]` | ref_id, count, items[{name,pixel,world}] |
| `landmark_error` | read | `ref_id?, names?` | p95_mm, max_mm, count, items[{name,error_mm,target}] |
| `silhouette` | read | `ref_id?` / `view?`, `px?` | size_px, iou, chamfer_mm, bounds_px, foreground_frac, mask_png |
| `fit_to_reference` | edit | `ref_id?`/`view?`, `mode?` (both/morphs/silhouette), `max_iter?` | fit:{iou_before, iou_after, per_view, displacement, morph, evals, silhouette_iterations}, delta |
| `render` | read | `views?` (front/back/left/right/top/bottom/iso..iso4/"x,y,z"), `mode?` (clay/curvature/deviation), `size_px?`, `extent_mm?`, `ref_id?`/`view?` | images[{view, path, width, height, coverage}]; у deviation ещё iou, missing_frac, excess_frac, overlap_frac |
| `criteria_set` | state | `items:[{name, metric, args?, op, value}]` | count, names |
| `criteria_check` | read | — | pass, passed, total, items[{name,metric,value,target,pass,margin,error?}] |
| `add_primitive` | edit | `kind` (sphere/ellipsoid/box/capsule/torus), `center?, radius_mm?, radii_mm?, half_extents_mm?, rot_deg?, major_radius_mm?, minor_radius_mm?, axis?, a?, b?, combine?, blend_mm?, region?` | delta |
| `inflate` | edit | `selector, amount_mm, falloff_mm?` | cells_changed, roi_blocks, delta |
| `smooth` | edit | `selector, strength?, iterations?, falloff_mm?` | cells_changed, locked_skipped, delta |
| `stroke` | edit | `kind, path:[Vec3], radius_mm, amount_mm` | cells_changed, delta |
| `grab` | edit | `selector?, from, to, falloff_mm` | cells_changed, locked_skipped, delta |
| `warp` | edit | `selector?, pivot?, translate_mm?, rotate_deg?, scale?, falloff_mm?` | cells_changed, locked_skipped, delta |
| `deform` | edit | `kind(bend/twist/taper), selector?, axis, amount, falloff_mm?` | cells_changed, locked_skipped, delta |
| `symmetrize` | edit | `axis, keep?` (1 / −1 / 0) | cells_changed, delta |
| `assign_region` | edit | `selector, name, parent?` | name, cells_labelled |
| `lock_region` | edit | `name, locked` | name, locked |
| `rollback` | edit | `rev` | rollback_to, delta (относительно прошлой головы) |
| `export_mesh` | read | `path, format?` (stl / obj / glb) | path, format, units, bytes, triangles, watertight, volume_mm3 |
| `export_field` | read | `path` | path, bytes |

Метрики для критериев: `volume.mm3`, `surface_area.mm2`, `components.count`,
`symmetry.iou` (`args.axis`), `symmetry.mean_mm` (`args.axis`),
`thickness.min_mm` / `thickness.p05_mm` / `thickness.median_mm` (`args.samples?`),
`revision.iou`, `revision.surface_p95_mm` (`args.a/b?` — по умолчанию родитель →
текущая), `lock.violation_mm` (`args.region`), `silhouette.iou` (`args.ref` —
id референса или имя вида, либо `args.view`), `landmark.error_p95_mm`
(`args.names?`). Операторы: `>=`, `<=`, `==`, `within` (тогда `args.target` —
цель, `value` — допуск). `margin >= 0` = PASS. Неизвестная метрика или
ошибка в аргументах → `pass:false` + `error`.

## Референсы и подгонка (M4)

1. `ref_add {"view":"front","image_path":"ref_front.png","world_rect_mm":{"origin":[-18,0,18],"u_mm":[36,0,0],"v_mm":[0,0,-36]}}` —
   `origin` = мировой угол левого верхнего пикселя, `u_mm` — вектор левого края к
   правому, `v_mm` — от верхнего края к нижнему (мм). Фон однотонный (белый/
   чёрный/прозрачный), объект выделяется как силуэт. Для «вида спереди» бери
   плоскость, перпендикулярную оси взгляда (например, XZ при взгляде вдоль Y).
2. `ref_landmarks {"ref_id":1,"landmarks":[{"name":"nose_tip","pixel":[42,30]}]}` —
   одинаковое имя в двух видах (например, front и side) даёт 3D-цель как
   пересечение лучей; один вид — точка на видимой с +normal стороны поверхности.
3. Критерии: `silhouette.iou` по видам (≥ 0.92…), `landmark.error_p95_mm` (≤ 1–2 мм).
4. `fit_to_reference {"mode":"both"}` — одна ревизия: глобальные морфы (сдвиг +
   анизотропный масштаб, pattern search по IoU) и локальная подгонка контура
   (inflate/deflate самых больших недостающих/лишних пятен силуэта, 1–6 итераций).
   Возвращает `iou_before/after`, смещение поверхности (`mean/p95/max` мм), морфы.
   `mode:"morphs"` — только глобальные морфы, `mode:"silhouette"` — только контур.
5. Недоволен — `rollback` и другой `fit_to_reference`/ручные правки; PASS — только
   `criteria_check`.

## Визуальная проверка (`render`)

- `render {"views":["front","iso"],"mode":"clay"}` — глиняный рендер (мягкий свет,
  блик); `mode:"curvature"` — карта средней кривизны (выпуклое тёплое, вогнутое
  синее, плоское серое); `mode:"deviation","ref_id":1` — наложение силуэта модели
  на референс: серо-зелёное — совпало, синее — не хватает материала, красное —
  лишнее, белый контур — граница референса.
- PNG-файлы лежат в каталоге `--out`; в ответе — пути, размер и доля покрытия
  (`coverage`). Решения всё равно принимай по числам и критериям: рендер — для
  глаз человека/агента, PASS даёт только `criteria_check`.

## Параметры и ограничения

- Ячейка `h` и полоса задаются при старте сервера (`--h 0.25 --band 4` → полоса
  ±1 мм). `blend_mm` для `smooth_union` обрезается до полуширины полосы.
- `far: true` у `probe` значит, что точка вне узкой полосы и `phi_mm` — оценка
  ±band, а не точное расстояние.
- `twist`: `amount` в радианах на мм; `taper`/`bend`: 1/мм. Для `warp` поворот
  в градусах (X, затем Y, затем Z), масштаб > 0.
- `grab`/`warp`/`deform`/`smooth` — мягкие к замкам (`locked_skipped`);
  `inflate`/`stroke`/`symmetrize` — жёсткие (`LOCKED`).
- `fit_to_reference` использует **все** референсы документа; `selector` и
  `weight` пока игнорируются; `apply_stamp` и `ref_auto_landmarks` не реализованы.
- `render` работает на CPU: clay 320 px ≈ 0.2 с на вид, curvature ≈ 0.5 с,
  512 px ≈ 0.5–1 с (на модели ~150 блоков); `deviation` всегда рисуется в
  разрешении референса.
- Экспорт: `stl`, `obj`, `glb` (glTF 2.0: координаты в метрах, мм × 0.001;
  `units: "m"`); формат `3mf` не поддерживается.
- `add_primitive`: `box` и `ellipsoid` принимают `rot_deg` (градусы вокруг X, Y, Z,
  применяются X → Y → Z); `torus` — `major_radius_mm` (радиус кольца),
  `minor_radius_mm` (радиус трубки, 0 < minor < major), `axis?` (ось отверстия,
  по умолчанию [0,0,1]). `sphere` и `capsule` без поворотов.
- `criteria_check` запоминает метрики внутри одного вызова: критерии с одинаковыми
  `metric` и `args` считаются один раз.
- Ответ об ошибке: `{ok:false, rev, error:{code,message}}`; коды: `INVALID_ARGS`,
  `UNKNOWN_TOOL`, `NOT_FOUND`, `LOCKED`, `INVALID_STATE`, `IO`.

## Пример цикла (JSON)

```json
// criteria_set
{"items":[
  {"name":"vol","metric":"volume.mm3","op":">=","value":4000},
  {"name":"sym_x","metric":"symmetry.iou","args":{"axis":0},"op":">=","value":0.98},
  {"name":"one_piece","metric":"components.count","op":"==","value":1}
]}
// add_primitive → rev 1
{"kind":"sphere","center":[0,0,0],"radius_mm":10}
// assign_region → rev 2 ; lock_region → rev 3
{"selector":{"sphere":{"center":[10,0,0],"radius_mm":3}},"name":"nose"}
// inflate region → rev 4 (data.delta.volume_delta_mm3 > 0)
{"selector":{"region":"nose"},"amount_mm":0.6,"falloff_mm":1.5}
// slice → area_mm2, loops, png_path
{"plane_origin":[0,0,0],"plane_normal":[0,0,1],"extent_mm":30,"want":"png"}
// criteria_check → {pass, passed, total, items}
{}
// FAIL у sym_x → откат к ревизии 2 (создаёт rev 5), критерии снова проходят
{"rev":2}   // rollback
// export_mesh → {path, triangles, watertight, volume_mm3}
{"path":"out/model.stl"}
```

## CLI (без MCP)

`sculpt mcp --out out` — сервер; `sculpt state --doc m.field` — состояние;
`sculpt measure m.field <tool> '<json>'` — read-only инструмент;
`sculpt edit m.field <tool> '<json>'` — правка + сохранение снапшота;
`sculpt export m.field out.stl` (или `.obj`, `.field`) — экспорт.
