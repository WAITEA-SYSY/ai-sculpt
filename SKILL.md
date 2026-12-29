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
   `{"brush":{"points":[[x,y,z],...],"radius_mm":r}}` (кисть из студии: объединение
   сфер вдоль нарисованного пути), `{"all":true}`. Не трогай модель целиком, если
   можно задеть регион.
4. **Сначала регионы и замки.** `assign_region` метит и создаёт регион;
   `add_primitive` с `region` тоже создаёт регион и метит активную геометрию
   (`union`/`smooth_union` — добавленный примитив, `subtract` — стенки новой
   полости, `intersect` — оставленное примитивом). `lock_region` защищает:
   для `inflate`, `stroke`, `symmetrize` правка по запертому региону → ошибка
   `LOCKED`; `smooth`, `grab`, `warp`, `deform` пропускают запертые ячейки и
   считают `locked_skipped`.
5. **Списки ≤ 20, координаты — только мм.** Числа в ответах округлены; картинки
   и SVG лежат файлами (`png_path`, `svg_path`), в ответе — путь.
6. **Не знаешь состояние — спроси `get_state`.** История ветки — `history`,
   сравнение ревизий — `diff_revs`.

## Рабочий цикл

1. `get_state` — что уже есть (`rev`, `cell_mm`, `bounds_mm`, блоки, регионы).
2. `criteria_set` — 2–5 измеримых критериев под задачу (например: `volume.mm3`,
   `symmetry.iou` по осям, `components.count == 1`, `thickness.p05_mm`).
3. Блок-аут: `add_primitive` (`sphere`, `ellipsoid`, `box`, `capsule`, `torus`,
   `prism`, `cone`; `combine`: `union` / `smooth_union` + `blend_mm` / `subtract`
   (+ `blend_mm` = сглаженное вычитание, скругляет кромку выреза) /
   `intersect`; `region?` — создать регион и пометить им активную геометрию).
   Для деталей с точным 2D-силуэтом (шипы, губы, зубы, пластины) бери `prism`:
   выпуклый XZ-полигон × полутолщина по Y. Добавляй крупные формы первыми,
   детали — после.
4. Разметка: `assign_region` для зон (`head`, `nose`, `arm_l`, …) или сразу
   `region` в `add_primitive`; при необходимости `lock_region` для защиты
   готового.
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
| `get_state` | read | — | rev, cell_mm, bounds_mm, blocks, memory_mb, regions[{name,parent,locked,volume_mm3,style:{color,roughness,metalness,explicit}}] (все), region_count, criteria_count |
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
| `ref_add` | state | `view, image_path, world_rect_mm:{origin,u_mm,v_mm}` | ref_id, width, height, foreground_frac, bbox_px, pixel_mm, silhouette_png (также сохраняет RGB-пиксели для `render mode:"textured"`) |
| `ref_add_mask` | state | `ref_id?`/`view?`, `region`, `image_path` (PNG/JPEG/BMP, силуэт на однотонном фоне или alpha; размер строго равен референсу; имя = имя региона документа; ≤16 масок на референс, повторная заменяет) | ref_id, view, region, width, height, foreground_frac, bbox_px, masks, mask_png |
| `ref_shading` | read | `ref_id?`/`view?`, `region?` (маска фичи из `ref_add_mask`), `pixel_bbox?` [x0,y0,x1,y1], `cols?` (4..32) | cols, rows, roi_px, grid (строки цифр 0–9 = яркость, `.` = вне силуэта), luma_min/max/mean, contrast, grad_mean, grad_p90, bright_dir_deg (куда растёт яркость, °), pixels — подсказки глубины/формы: плавный градиент поперёк луча = конус, ровные ступени = плоские грани |
| `ref_landmarks` | state | `ref_id, landmarks:[{name, pixel:[px,py], region?, anchor? ("centroid"\|"extreme"), dir? [x,y,z] мм}]` (`region` — существующий регион документа, иначе `NOT_FOUND`; `anchor`/`dir` — только с `region`; для `extreme` нужен ненулевой `dir`) | ref_id, count, items[{name,pixel,world,region?,anchor?,dir?}] |
| `landmark_error` | read | `ref_id?, names?` | p95_mm, max_mm, count, items[{name,error_mm,target,region?,anchor?}]; для региональных — расстояние от якоря региона до луча (один вид) или до триангулированной цели (два непараллельных вида) |
| `silhouette` | read | `ref_id?` / `view?`, `px?` | size_px, iou, chamfer_mm, bounds_px, foreground_frac, mask_png |
| `region_mask` | read | `ref_id?`/`view?`, `region`, `px?` | ref_id, view, region, size_px, iou, chamfer_mm, model_frac, ref_frac, bounds_px, mask_png, overlay_png (проекция региона модели — inside-ячейки с меткой региона + solid-блоки — против маски фичи из `ref_add_mask`) |
| `fit_to_reference` | edit | `ref_id?`/`view?`, `mode?` (both/morphs/silhouette), `max_iter?` | fit:{iou_before, iou_after, per_view, displacement, morph, evals, silhouette_iterations}, delta |
| `render` | read | `views?` (front/back/left/right/top/bottom/iso..iso4/"x,y,z"), `mode?` (clay/curvature/textured/deviation), `size_px?`, `extent_mm?`, `ref_id?`/`view?` | images[{view, path, width, height, coverage}]; у deviation ещё iou, missing_frac, excess_frac, overlap_frac; textured — цвета референса, спроецированные на поверхность с камеры референса (`views` игнорируется) |
| `criteria_set` | state | `items:[{name, metric, args?, op, value}]` | count, names |
| `criteria_check` | read | — | pass, passed, total, items[{name,metric,value,target,pass,margin,error?}] |
| `add_primitive` | edit | `kind` (sphere/ellipsoid/box/capsule/torus/prism/cone), `center?, radius_mm?, radii_mm?, half_extents_mm?, rot_deg?, round_mm? (скругление box, 0..min half_extents), major_radius_mm?, minor_radius_mm?, axis?, a?, b?, vertices_mm? ([[x,z],...], 3..16 вершин, выпуклый XZ-полигон для prism), half_depth_mm? (>0, полутолщина по Y для prism), base?, apex? ([x,y,z], для cone — правый круговой конус с круглым сечением), combine?, blend_mm?, region?` (создаёт регион, имя 1..40 символов, и метит активную геометрию) | delta |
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
| `ui_messages` | read | `after?` | pending:[{id,text,ts_ms,rev,selection?}], pending_count, last_id, total; с `after` ещё `messages` (все сообщения с id > after) — комментарии пользователя из веб-UI с выделением |
| `ui_reply` | state | `text` (1..4000), `to?` (id пользовательского сообщения) | id, answered, last_id, rev — ответ агенту в чат веб-UI |
| `region_style` | edit | `region, color?` (`#rrggbb` или `[r,g,b]`), `roughness?` (0..1), `metalness?` (0..1), `reset?` | region, style{color,roughness,metalness,explicit}, delta — цвет и материал региона (хранится в `.field`, виден в студии) |
| `list_models` | read | — | count, library_dir, models[{id,name,dir,size_kb,modified_ms,removable}] — библиотека `<out>/models/*.field` и `<out>/*.field` |
| `load_model` | edit | `model` (id `models/sun.field`, имя `sun` или путь к `.field`) | model, regions, cell_mm, blocks, delta — загружает снапшот новой ревизией (референсы и критерии очищаются) |
| `save_model` | read | `name` (1..64 символов: буквы, цифры, пробел, `- _ .`) | id, name, path, bytes — сохраняет документ в `<out>/models/<name>.field` |
| `pipeline_models` | read | — | models[{id,required,present,bytes,total_bytes,missing,license,dir}], worker{ready,python,script,hello{torch,cuda,gpu,vram_*},unavailable_reason}, required_present — статус весов (Hunyuan3D-2mv, 2.1 paintpbr) и Python-воркера |
| `pipeline_run` | state | `photos?` `[путь \| {path, view?}]` (авто-режим, порядок любой) + `primary?` (`0..N-1` или `front\|left\|right\|back`) ИЛИ `views?` `{front\|left\|right\|back: путь \| {image, mask?, ref?}}` (явные метки; вместе с `photos` нельзя), `name?`, `steps?` (30), `seed?` (1234), `seed_count?` (1..8), `seeds?` (≤8), `octree?` (384), `cfg?` (7.5), `h?` (2.0), `rounds?` (0..8: раунды Rust-доводки на этап coarse/fine; 0 отключает доводку, по умолчанию 3 coarse + 2 fine), `reuse?` (true), `detail?` (true: крупный план → головной патч h=1 + прививка), `paint?` (false: опция paintpbr в воркере) | job{id,kind,name,status,progress,stage,message,...} — ставит задачу `photo_to_3d` в очередь (один GPU-слот), результат публикуется в `<out>/models/<name>.field` (+ `<name>_head.field` при крупном плане) + GLB + превью + `report.json` |
| `pipeline_status` | read | `job_id?` | job{id,status(queued/running/done/failed/cancelled),progress(0..1),stage,message,error,log,metrics,artifacts,inputs,params,events}, active; без `job_id` — `jobs[]` (новые первыми) |
| `pipeline_cancel` | state | `job_id` | cancelled, job — очередь снимается сразу, работающий воркер убивается вместе с дочерними процессами (≤ ~0.1 с) |

Метрики для критериев: `volume.mm3`, `surface_area.mm2`, `components.count`,
`symmetry.iou` (`args.axis`), `symmetry.mean_mm` (`args.axis`),
`thickness.min_mm` / `thickness.p05_mm` / `thickness.median_mm` (`args.samples?`),
`revision.iou`, `revision.surface_p95_mm` (`args.a/b?` — по умолчанию родитель →
текущая), `lock.violation_mm` (`args.region`), `silhouette.iou` (`args.ref` —
id референса или имя вида, либо `args.view`), `region.iou` и
`region.chamfer_mm` (`args.region`, `args.ref` или `args.view`),
`landmark.error_p95_mm` / `landmark.error_mm` (`args.names?`) и
`landmark.error_max_mm` (`args.names?`). Операторы: `>=`, `<=`, `==`, `within`
(тогда `args.target` — цель, `value` — допуск). `margin >= 0` = PASS.
Неизвестная метрика или ошибка в аргументах → `pass:false` + `error`.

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

### Проверка идентичности по референсу

Когда важна не только общая форма, но и совпадение конкретных черт (рот, глаза,
шипы, уши), проверяй идентичность по цепочке:

1. `ref_add` — зарегистрировать вид (front/side/…).
   `ref_shading {"ref_id":1,"cols":16}` (или с `region`/`pixel_bbox`) — посмотреть светотень:
   сетка яркости 0–9 и градиент подсказывают форму (плавный перепад поперёк луча — конус
   `cone`, ровные ступени — плоские грани `prism`/`box`).
2. `ref_add_mask {"ref_id":1,"region":"mouth","image_path":"mask_mouth.png"}` —
   маска фичи: тот же размер, что у референса; `region` = имя региона документа.
3. Регионы: `assign_region` или `region` прямо в `add_primitive` (`union` —
   добавленный примитив, `subtract` — стенки полости, `intersect` — оставленное).
4. `ref_landmarks` с `region` (и при необходимости `anchor:"extreme"` + `dir`) —
   якорные лендмарки для вершин/кончиков (`кончик носа`, `угол рта`, `кончик шипа`).
5. Проверка: `landmark_error` (p95 и max по всем/выбранным), `region_mask`
   (IoU и chamfer региона против маски фичи), `silhouette` (общий силуэт).
6. `criteria_set`: `silhouette.iou`, `region.iou` (по `region`),
   `landmark.error_max_mm` — затем `criteria_check`. FAIL → локальная правка
   (часто `add_primitive` с `prism`/`ellipsoid` и `region`) или `rollback`.

Ориентиры реального прогона: силуэт с конусами IoU 0.973 (призмы 0.972, эллипсоиды 0.893),
`region.iou` рта 0.901, глаз 0.768/0.767, max ошибка лендмарков на лучах/роге/
глазах 1.34 мм; остаточное расхождение — угол рта справа 7.14 мм.

## Фото → 3D (пайплайн, M5)

Локальный пайплайн «фото → модель»: Rust-оркестратор (`crates/pipeline`) ставит задачу в очередь,
запускает Python-воркер `tools/worker/sculpt_worker.py` (Hunyuan3D-2mv на GPU; JSON-строки
`progress`/`result`/`error` по stdio), **сам делает гладкую доводку силуэта** (M3), **сам проецирует
цвета фото** в альбедо/стили/палитру (M4) и публикует результат в библиотеку; воркер дополнительно
строит локальный **h=1 патч головы по крупному плану** (M4).

1. `pipeline_models {}` — проверить веса (по умолчанию `D:\3D\HY3D2\Hunyuan3D2_WinPortable\HuggingFaceHub`)
   и воркер (`hello`: torch/cuda/GPU/VRAM). Переменные окружения: `SCULPT_HY3D_ROOT`,
   `SCULPT_WORKER_PYTHON`, `SCULPT_WORKER_SCRIPT`, `SCULPT_MODELS_DIR`.
2. Авто-режим (рекомендуется): `pipeline_run {"name":"drifter","photos":["a.jpg","b.png",{"path":"c.png","view":"left"}],"seed_count":1}` —
   фото неупорядоченные; воркер сам оценивает качество, угадывает ракурс, выбирает главное фото (primary),
   остальные использует как доказательства (в генерацию идут пригодные слоты разных видов; крупные планы —
   источник детали, дубли — только в таблицу IoU; плохие фото отбрасываются с причиной). Ручное
   переопределение: `primary` = индекс фото (0..N-1) или имя вида. `views` (явные метки: пути или
   `{image, mask?, ref?}`) — тоже поддерживается, но вместе с `photos` его задавать нельзя.
   `seeds`/`seed_count` — батч сидов за одну загрузку модели, победитель по IoU силуэтов против доказательств.
   Выравнивание (`fit_anisotropic`): масштаб глубины `sz` 0.9–1.1, сдвиги `|dx|,|dy| ≤ 90 мм`, `|dz| ≤ 120 мм`
   (широкие сдвиги для обрезанных/динамичных фото); домен поля адаптивный по aligned-меше (запас 24 мм,
   выравнивание наружу по блокам 16, не меньше базового x ±480 / y ±256 / z −32..1856 мм; `max_field_cells`
   по умолчанию 500 млн ячеек — при превышении явная ошибка, а не тихое обрезание; `report.field_domain`).
   **Режим «mesh» без генерации:** `mesh` — путь к готовому мешу (OBJ/STL/GLB, мм, Z вверх, фронт −Y;
   Sculta-Pipe / Blender bpy) + `mesh_frame`: `world` (как есть) | `align`; при этом `generate`
   пропускается (GPU не нужен), `detail` off, меш сразу идёт в воксельное поле → Rust `smooth_refine`
   → `paint` → публикация. Требует `views` (маски/референсы); меш должен уже иметь правильную позу
   (доводка — локальная деформация до ~25–27 мм, конечности не переносит). Если меш уже точно совпадает
   с силуэтом (raw IoU ≥ 0.985), доводку лучше отключить (`rounds: 0`) — иначе она может искажать тонкие
   детали ради +0.001 IoU; для мелкой скульптуры (нос/губы/борозды 3–5 мм) брать `h: 1.6` (домен
   ~194 млн клеток, ~4–5 мин CPU, GLB ~3 млн тр.). `report.mesh` —
   `{path, frame, verts, faces}`, `seed_selection.mode="mesh"`.
   Название по умолчанию — `model`. `rounds` (0..8) — число раундов гладкой доводки на этап (coarse/fine);
   0 оставляет сырое поле воркера без доводки. `detail` (по умолчанию true) — крупный план: лучшее
   close-up фото обрезается по голове, генерируется в той же загрузке модели, выравнивается по главной
   модели, даёт локальное поле h=1 (`<name>_head.field`) и прививается в основное поле; `detail:false`
   отключает. `paint` (по умолчанию false) — paintpbr-текстура Hunyuan3D-2.1 (воркер запускает
   `paintpbr_run.py`: упрощение до 40k граней, UV, 6 видов, текстура 512², PBR GLB `_textured.glb`); нужны
   скомпилированные CUDA-расширения — `tools/worker/setup_paintpbr_cuda.ps1` ставит CUDA 13.x (micromamba, без
   админа) и собирает `custom_rasterizer_kernel` + `mesh_inpaint_processor`. На этой машине они собраны
   (CUDA 13.5, `D:\3D\cuda134`); если их нет, задача не падает: `metrics.paintpbr.mode="unavailable"` с
   причиной, а альбедо/vertex colors всё равно приходят из Rust-раскраски. Бюджет под 12 ГБ:
   `render_size 1024`, `texture_size 1024` (переопределяются параметрами `paint_render_size`,
   `paint_texture_size`, `paint_timeout`); paintpbr добавляет ~4.8 мин (загрузка моделей ~150 с + генерация
   ~140 с) и до 11.7 ГБ VRAM — это опция для разового прогона, не для каждого черновика.
3. Что происходит после генерации:
   * воркер (`refine:"none"`) пишет сырое поле `SCLDFLD1` и согласованные цели `refs/<view>_target.png` +
     маски `refs/<view>_mask.png`; при крупном плане — `detail` стадия: `make_head_crop` (верхние 42 % bbox
     субъекта + поля), `generate_many` (одна загрузка модели: main + detail), `align_head_mesh` (IoU по
     фронт-листу + подгонка глубины по боковому листу, y-растяжение ≤ 1.6×), `build_patch` (EDT + exact
     band, h=1, ~20–25 млн ячеек, ~25 с), `graft_patch` (альфа-блендинг выше линии шеи `z_cut = низ меша +
     0.42·высота`, боковое перо 22 мм, нижнее 34 мм; прививка отменяется, если mean target IoU падает > 0.012);
     метки патча наследуются от ближайших ячеек основного поля;
   * Rust (`crates/refs/src/deform.rs`, `crates/pipeline/src/refine.rs`) деформирует поле B-сплайновым
     кейджем в два прохода — coarse (кейдж 22 мм, 3 раунда) и fine (кейдж 16 мм, 2 раунда, плотные
     пиксельные контурные ограничения, redistance) — с 2D-SDF целей, ретрагенцией, симметрией и выбором
     лучшего раунда по mean target IoU; сырое поле сохраняется как `<name>_raw.field`;
   * Rust-раскраска (`crates/pipeline/src/paint.rs`, ~1.3 с, выполняется всегда): проекция поверхностных
     ячеек в листы `refs/<view>.png` (видимость, нормаль, маска), альбедо = линейный бленд близких по Lab
     видов; статусы ячеек `confirmed / disputed (ΔE>26 или конфликт классов >14) / synthetic / hidden`; спорные →
     палитра `palette_<class>` (k-means по классам, ≤ 10 цветов); стили регионов пересчитываются по
     доминирующему фото-классу (guard: тот же класс и ΔE ≤ 30); точность раскраски измеряется по видимым
     пикселям (splat обратно в листы, классы цвета против фото): `paint.accuracy.overall` (≥ 0.95),
     `per_class`, `per_view`, `confusion`, диагностический `style_accuracy`; спарс `albedo.bin` + `COLOR_0`
     в GLB; **скрытые ячейки** получают не плоский цвет региона, а цвет размытого (σ≈22 мм) наблюдаемого
     фото в своей проекции (вид, от которого клетка отвёрнута сильнее всего: за затылком — волосы, за
     платьем — платье), вне маски — BFS-цвет ближайшей доказанной клетки, затем 8 итераций Jacobi-сглаживания
     по 26-соседнему графу поверхности (доказанные клетки — закреплённая граница, не меняются);
     **карта доказательств (M5)**: на каждую ячейку — состояние (`confirmed` — видна в ≥1 наблюдённом
     фото; `disputed` — фото расходятся; `synthetic` — видна только в зеркальном листе; `hidden` — скрыта
     от всех камер, додумано), битовые маски видов (front=1,left=2,right=4,back=8), уверенность 30–255;
     сайдкар `EVID0001` `<name>_evidence.bin` в `out/` и `out/models/` (40-байтный заголовок + 16 байт/ячейка);
     `paint.evidence_map` в `report.json` и `metrics.evidence_map` (`states/fracs/visible_frac/supported_frac/
     unsupported_frac/occluded_frac/views_observed/synthetic/missing/hints`). Как читать: `unsupported_frac` —
     доля поверхности без поддержки силуэтом ни одного наблюдённого фото (4 вида Drifter — 0.29 %, 1 фото —
     59 %); `hidden` (30.5 % при 4 видах) — окклюзия во всех ортогональных видах (внутри плаща, под руками,
     между ног), это честно «додумано (скрыто)»; `synthetic` — зеркало. Подсказки: «вид left зеркалирован —
     доснимите», «вид right не снят — додумано». В студии кнопка «Доказательства» (рядом Глина/Цвета/Текстура):
     подтверждено — приглушённые реальные цвета, спорно — янтарный, синтетика — оранжевый, скрыто — фиолетовый;
     легенда с долями и подсказками. Сервер: `/api/evidence.bin` (по байту на вершину) и `local_model.evidence`
     в `/api/meta`; сайдкар читается, только если модель открыта из библиотеки и лежит рядом с `.field`;
   * публикация: `.field` в `out/models/<name>.field`, GLB (Dual Contouring, watertight, `COLOR_0`),
     clay/styled/**albedo**-превью (`preview_front/iso_albedo.png`), `_albedo.bin` рядом с моделью в
     `out/models/` → студийный `/api/albedo.bin` (sRGB, 3 байта/вершину) и режим «Цвета» показывают альбедо
     (цвета фото), а не стили регионов; головной патч → `out/models/<name>_head.field` (h=1, стили основного поля,
     GLB `_head.glb`, превью 512px clay/styled `preview_head_*.png`); опционально `_textured.glb` от paintpbr.
4. `pipeline_status {"job_id":"…"}` — опрашивай раз в 3–5 с: стадии `prep → generate → align → field → exact →
   detail → label → texture (0 вес) → write → refine → paint → publish`, `progress` 0..1, `log`, по завершении
   `metrics` (`mode`, `refine_mode`, `primary`, `views_observed/mirrored`, `evidence[]`, `seed_selection`,
   `iou_raw/iou_targets` + `*_before`, `smooth_refine`, `paint` {overall_accuracy, macro_recall, per_class,
   per_view, confirmed/disputed/inferred_frac, styles_updated, palette, seconds}, `detail` {h_mm, glb,
   library_model}, `detail_worker` {front_iou, side_iou, patch_shape, graft_applied, …}, `paintpbr`,
   `library_model`, `glb` {triangles, watertight, vertex_colors}, `evidence_map` {states, fracs, visible_frac,
   supported_frac, unsupported_frac, occluded_frac, views_missing, hints}, `timings_s`, `rust_refine_s`,
   `rust_paint_s`) и `artifacts` (`field`, `field_raw`, `glb`, `preview`, `report`, `albedo`, `evidence`,
   `detail_field`, `detail_glb`, `detail_preview`, при успехе paintpbr — `textured_glb`). `pipeline_status {}` — все задачи.
5. `pipeline_cancel {"job_id":"…"}` — снять из очереди или убить воркер (GPU освобождается сразу).
6. Готовая модель лежит в `<out>/models/<name>.field`; её можно открыть `load_model {"model":"models/<name>.field"}`
   и дальше править инструментами скульптинга. Рядом в `<out>/pipeline/<id>/`: `report.json` (роли и IoU,
   `smooth_refine`, `paint` с точностями по классам/видам и обновлёнными стилями, `detail`/`publish_detail`,
   `paintpbr`), `<name>.field`, `<name>_raw.field`, `<name>_albedo.bin`, `<name>_evidence.bin`, `<name>.glb`, `<name>_head.field`/
   `_head.glb`, превью (`preview_front/iso[_styled|_albedo].png`, `preview_head_*.png` 512px), `refs/`, `views/`.

Ограничения: один активный GPU-джоб на процесс (очередь в памяти процесса); отсутствующие виды —
зеркало противоположного наблюдаемого вида (для симметричных объектов) или сжатие соседнего вида;
качество одного фото ограничено генератором; авто-повтор с другим сидом не делается. Крупный план в
текущей реализации — головной патч по close-up (кисти — тем же механизмом при наличии их крупного плана);
paintpbr — отдельный проход: модель Hunyuan3D-2.1 грузится в подпроцессе ~150 с, поэтому это опция для
финального прогона. Ожидания по времени на RTX 5070: ~7.5–8 мин без paint (30 шагов, octree 384, один сид +
крупный план; main+detail в одной загрузке), ~12.8 мин с paintpbr (замер: 770 с); повтор с `reuse:true`
пропускает генерацию (кэш `<out>/pipeline/<id>/gen/seed_<seed>/` и `detail/gen/seed_<seed>/`). Экран «Фото → 3D»
в студии (`ui.html`, область `photo3d`): режимы «Авто по фото» и «По видам», параметры (шаги, seed, число
сидов, octree, флажки «Крупный план (h=1)» и «paintpbr-текстура»), прогресс, отмена, отчёт по фото в логе,
автооткрытие модели.

## Студия, цвета и библиотека моделей

**Производительность вьюера (модели из пайплайна).** Плотное поле h=2 даёт 3–6 млн треугольников — браузеру это тяжело. Студия отдаёт в браузер облегчённый display-меш: `current_mesh()` в `crates/mcp/src/ui.rs` после `extract_mesh()` децимирует его vertex-clustering'ом до `DISPLAY_MAX_TRIS = 1_200_000` треугольников (для `anime_girl13`: 6.28M → 1.11M тр., GLB 25 МБ вместо 162 МБ); `labels.bin`/`albedo.bin`/`evidence.bin` считаются по этому же мешу, сам `.field` и экспорт не меняются. Чисто открытая библиотечная модель кешируется на диске в `<out>/ui_cache/<name>_<mtime>_<size>.{glb,labels,albedo,evidence}` (повторное открытие — доли секунды; после любого редактирования кеш не используется, токен `CleanOpen` сбрасывается). `ui.html` рендерит по требованию (`requestRender()`, только при движении камеры/изменениях, а не каждый кадр), `setPixelRatio(1)`, у моделей >1.2M вершин отключён shadow pass. Для просмотра тяжёлых моделей в студии это норма; полный меш — в GLB/экспорте.

Пользователь работает в десктоп-студии `ai-sculpt-gui.exe` (нативное окно: 3D-вьюер, цвета/материалы/свет/текстура референса, библиотека моделей, редактор стилей регионов, чат) или в браузере (`http://127.0.0.1:8765` у `sculpt mcp --ui-port 8765`).

1. **Комментарии из UI.** Периодически (и в начале хода, если пользователь пишет «посмотри в UI») вызывай `ui_messages {}` — вернёт `pending`: непрочитанные сообщения с `text` и `selection`.
2. `selection`: `{kind:"region", region:"horn", region_id, point_mm}` → правь через `selector: {"region":"horn"}`; `{kind:"sphere", point_mm:[x,y,z], radius_mm}` → `selector: {"sphere":{"center":[…],"radius_mm":…}}`; `{kind:"brush", radius_mm, points:[[x,y,z],…], bbox_mm}` (выделение кистью в студии) → `selector: {"brush":{"points":[…],"radius_mm":…}}` — те же `points` и `radius_mm` без изменений (точек ≤ 256; это объединение сфер, работает в `inflate`/`smooth`/`grab`/`warp`/`deform`/`assign_region`/`thickness_report`). Для мелких деталей используй `box` с `round_mm` (зубы), `prism`, `cone`, `sphere`/`ellipsoid`, `torus`, `subtract` с `blend_mm`.
3. После правок измерь (`silhouette`/`region_mask`/`landmark_error`/`criteria_check`) и ответь `ui_reply {"text":"…"}` — сообщение появится в чате UI, модель там обновится сама (ревизия).
4. **Цвета.** `region_style {"region":"horn","color":"#e8b84a","roughness":0.35,"metalness":0.6}` или `{"region":"horn","reset":true}`. По умолчанию у регионов палитра по имени (зубы/язык/глаза/рот/рога/тело), цвета видны в студии и сохраняются в `.field`.
5. **Библиотека.** `list_models {}` → что доступно; `save_model {"name":"sun"}` → `<out>/models/sun.field`; `load_model {"model":"sun"}` (или `"models/sun.field"`) → загружает снапшот новой ревизией (референсы и критерии при этом очищаются — добавь их заново, если нужны).
6. `ui_messages {"after": N}` возвращает всю переписку с id > N.
7. В пуле воркеров (OpenCode запускает несколько `sculpt mcp --ui-port N`) документ живёт в том воркере, который обрабатывает вызовы; свежий воркер стартует с пустым документом, но не затирает снимок в `<out>/ui_published/`. Для долгой работы сохраняй модель (`save_model`/`export_field`); студия при правке стиля сама подхватывает последний опубликованный снимок агента.
8. **Фото-референсы из студии.** Пользователь может добавить фото прямо в окне (панель «Референсы (фото)» или перетаскиванием файла): PNG/JPEG/BMP, вид `front|right|back|left|top`, авто-маска силуэта, bbox вписывается в габариты модели. Референс сразу виден в `get_state` (`refs[]`: `id`, `view`, `width`, `height`, `has_image`, `world_rect_mm`, `ref_count`) и работает в `silhouette`, `landmark_error`, `fit_to_reference` по `ref_id`; рядом с моделью сохраняется `<name>.refs.json` + `.ref.png`/`.refmask.png`. Новый референс того же вида заменяет старый; удаление — кнопкой в панели. В MCP-воркере фото не появляется само: если нужен `ref_shading`/`ref_add_mask`, попроси у пользователя файл или зарегистрируй его `ref_add`.
9. **История правок в студии.** Кнопки «↶ Отменить» / «↷» (Ctrl+Z / Ctrl+Y) и область «История» (под вьюпортом; кнопка «История» в верхней панели сворачивает/разворачивает её) показывают шаги: правки стиля, усыновлённые снимки внешнего агента (шаг «внешний агент: <summary>»), правки встроенного агента. Клик по шагу возвращает модель к нему через `rollback` (новая ревизия, поэтому откат тоже можно отменить); новая правка после отката обрезает «будущие» шаги. Таймлайн — в памяти студии, сбрасывается при открытии/создании модели и не связан с ветками твоего воркера.
10. **Кто отвечает в чате.** Кнопка «Агент» открывает список с поиском (провайдер, модель, название) и переключает: внешний (OpenCode / MCP через `ui_messages`/`ui_reply`, по умолчанию) или встроенный агент студии (OpenAI-совместимый профиль из `opencode.json` или `<out>/agents.json`; сам вызывает инструменты скульптинга на документе окна). Рядом с агентом — плашка доступности: **доступен / недоступен / проверка…**. Встроенные профили студия проверяет сама (`GET /models` + пробный запрос в 1 токен, кеш 3 минуты; `POST /api/agents/probe {"ids":[…],"force":false}`). Внешний агент считается доступным, пока жив MCP-воркер (`sculpt mcp --ui-port` пишет heartbeat в `<out>/ui_workers/<pid>.json` каждые 3 с; свежесть 10 с) — если у внешнего плашка «недоступен», значит MCP-воркер не запущен (открой OpenCode или перезапусти MCP в нём). Если выбран встроенный агент, твой `ui_messages` новых сообщений не получит — их обрабатывает студия; после переключения обратно продолжай с `ui_messages {"after": N}`. Выбор хранится в `<out>/ui_agent.json`, список с состоянием — `GET /api/agents` (`health`, `current_health`).
11. **Раскладка как в Blender.** Окно состоит из областей-редакторов (Библиотека, Фото → 3D, Референсы, Регионы и цвета, 3D-вьюпорт, История, Комментарий, Чат): границы перетаскиваются, область сворачивается (кнопка в шапке или двойной клик по границе), разворачивается на весь экран (Ctrl+Space или двойной клик по шапке), редактор в области меняется через меню в её шапке; раскладка хранится в браузере (`localStorage`, ключ `ai-sculpt.layout.v2`). Не рассчитывай на фиксированные координаты панелей в скриншотах пользователя — работай через инбокс и API.

## Визуальная проверка (`render`)

- `render {"views":["front","iso"],"mode":"clay"}` — глиняный рендер (мягкий свет,
  блик); `mode:"curvature"` — карта средней кривизны (выпуклое тёплое, вогнутое
  синее, плоское серое); `mode:"deviation","ref_id":1` — наложение силуэта модели
  на референс: серо-зелёное — совпало, синее — не хватает материала, красное —
  лишнее, белый контур — граница референса; `mode:"textured","ref_id":1` —
  цвета референса проецируются на поверхность (камера-маппинг с ракурса
  референса): с этого ракурса модель выглядит как картинка, из других ракурсов
  цвета растягиваются; точки вне силуэта референса рисуются clay.
- PNG-файлы лежат в каталоге `--out`; в ответе — пути, размер и доля покрытия
  (`coverage`). Решения всё равно принимай по числам и критериям: рендер — для
  глаз человека/агента, PASS даёт только `criteria_check`.

## Параметры и ограничения

- Ячейка `h` и полоса задаются при старте сервера (`--h 0.25 --band 4` → полоса
  ±1 мм). `blend_mm` для `smooth_union` и `subtract` обрезается до полуширины
  полосы (для `subtract` это сглаженное вычитание: `smax(old, -d, k)` +
  redistance).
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
- `add_primitive` `kind:"prism"`: `vertices_mm` — выпуклый многоугольник
  `[[x,z],...]` в плоскости XZ относительно `center` (3..16 вершин, любое
  направление обхода), `half_depth_mm` — полутолщина по Y (> 0). SDF точный:
  2D-расстояние до выпуклого многоугольника + отсечение по `|y| ≤ half_depth_mm`.
  Невыпуклый/вырожденный/слишком мало вершин → `INVALID_ARGS`.
- `add_primitive` с `region` (имя 1..40 символов) создаёт регион, если его нет, и
  метит активную геометрию: `union`/`smooth_union` — ячейки внутри добавленного
  примитива, `subtract` — срезанные примитивом ячейки (стенки новой полости),
  `intersect` — оставленные примитивом. Без `region` метки не меняются (кроме
  унаследованных от исходных ячеек).
- Маски фич: до 16 масок на референс, повторная с тем же `region` заменяет
  старую; `region_mask` требует существующий регион документа и маску на
  референсе (иначе `NOT_FOUND`), `px` (16..512) уменьшает растр.
- Региональные лендмарки: `region` должен существовать в документе (иначе
  `NOT_FOUND`); `anchor` (`centroid` по умолчанию | `extreme`) и `dir` — только
  вместе с `region`; для `extreme` `dir` обязателен и ненулевой. Ошибка
  считается от якоря региона модели (центроид объёма или extreme-слой ячеек
  вдоль `dir`) до луча лендмарка (один вид) или до триангулированной цели (два
  непараллельных вида).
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
