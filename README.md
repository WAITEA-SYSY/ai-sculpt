# ai-sculpt

[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-orange.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-edition%202024-orange.svg)](https://www.rust-lang.org)
[![MCP](https://img.shields.io/badge/MCP-stdio-6b5bd6.svg)](SKILL.md)
[![CI](https://github.com/WAITEA-SYSY/ai-sculpt/actions/workflows/ci.yml/badge.svg)](https://github.com/WAITEA-SYSY/ai-sculpt/actions/workflows/ci.yml)

**Детерминированный 3D-скульптинг для LLM-агентов через MCP.** Вместо «глаз» нейросети — солверы: разреженное SDF-поле, точные измерения, критерии приёмки PASS/FAIL и откат ревизий. Агент формулирует намерение типизированными командами, а геометрию считает Rust-ядро.

![clay render](docs/preview_clay.png)

<sub>`render {"views":["iso"],"mode":"clay"}` — модель, собранная из сферы, двух сглаженных капсул и вырезанных глазниц.</sub>

## Зачем

LLM плохо «видит» 3D-геометрию и не умеет считать в уме миллиметры. ai-sculpt даёт агенту MCP-инструменты, где:

- каждая правка — ревизия с метриками (`delta`: объём, IoU с прошлой, границы изменений);
- «глаза» заменены измерителями: probe, raycast, project, slice, mass_props, thickness, symmetry, components, silhouette;
- PASS/FAIL выдаёт только `criteria_check` — правки никогда не возвращают PASS;
- провал по критериям лечится `rollback` (откат создаёт потомка ревизии, история сохраняется);
- референсы (фронт/профиль) дают силуэты, лендмарки и `fit_to_reference` — глобальные морфы плюс подгонку контура.

## Возможности

- **Ядро SDF**: разреженное поле — блоки 16³, `i16`, узкая полоса ±B ячеек (по умолчанию 4); COW-ревизии (`im` + `Arc`) — новая ревизия шарит незатронутые блоки.
- **Меш**: Dual Contouring с QEF и корректной обработкой неоднозначных (checkerboard) граней; watertight; объём, площадь и инерция на CPU.
- **CSG и примитивы**: sphere, ellipsoid, box (с `rot_deg` и `round_mm` — скруглённая коробка), capsule, torus, prism (выпуклый многоугольник в плоскости XZ, выдавленный по Y; `vertices_mm` — 3..16 вершин, `half_depth_mm`), cone (правый круговой конус с круглым сечением: `base`, `apex`, `radius_mm`); union / smooth_union (blend) / subtract (с `blend_mm` — сглаженное вычитание, скругляющее кромку выреза) / intersect.
- **Правки**: inflate, smooth, stroke (inflate/crease/pinch/flatten), grab, warp (сдвиг/поворот/масштаб), deform (twist/taper/bend), symmetrize; fast-sweeping redistance в ROI после каждой правки.
- **Регионы и замки**: метки регионов; `add_primitive` с `region` создаёт регион, если его нет, и метит активную геометрию (добавленный примитив и материал сглаженного стыка для union/smooth_union, стенки вырезанной полости для subtract, оставленную часть для intersect). Метки переживают union/smooth_union поверх плотных (solid) блоков, вычитание и правки, превращающие solid в band (grab, сжатие); у пустых ячеек метки нет. `probe`, `raycast` и `render mode:"styled"` берут регион у поверхности по самому глубокому узлу под точкой попадания, поэтому диагональные грани не дают `body`. Жёсткие замки (`LOCKED`) для inflate/stroke/symmetrize, мягкий пропуск с `locked_skipped` для остальных.
- **Ревизии**: DAG, `rollback`, `checkout` и ветки, `diff_revs` (IoU, Δобъёма, точные расстояния до поверхности), `history`. Производные на ревизию (меш, масс-свойства, компоненты, симметрия, толщина, diff) кэшируются по `RevId`.
- **Измерения**: probe, raycast (first/last/all), project (точная ближайшая точка меша), slice (marching squares, площадь/периметр/дырки, PNG с осями и линейкой, SVG), mass_props, components, thickness_at/report, symmetry_error, diff.
- **Критерии**: `criteria_set` / `criteria_check`; метрики volume, surface_area, components.count, symmetry.*, thickness.*, revision.*, lock.violation_mm, silhouette.iou, landmark.error_p95_mm, landmark.error_max_mm, region.iou, region.chamfer_mm; операторы `>=`, `<=`, `==`, `within`; `margin >= 0` = PASS.
- **Референсы**: `ref_add` (PNG/JPEG, world_rect, извлечение силуэта + RGB для textured-рендера), `ref_shading` (светотень как подсказка глубины/формы: контраст, градиент, направление роста яркости и сетка яркости 0–9 по силуэту, региону или пиксельному bbox), `ref_landmarks` (обычные и региональные: `region`, `anchor: centroid|extreme`, `dir`), `landmark_error` (3D-цель по двум видам; для региональных — от якоря региона до луча/цели), `silhouette` (IoU / chamfer / PNG), `ref_add_mask` (маска фичи), `region_mask` (IoU/chamfer проекции региона против маски фичи, PNG + overlay), `fit_to_reference` (морфы + контур, `iou_before/after`).
- **Рендер**: clay, curvature (средняя кривизна), styled (цвета и материалы регионов из `region_style`, как в студии), textured (цвета референса проецируются на поверхность: камера-маппинг из вида референса, вне силуэта референса — clay), deviation (наложение силуэта на референс); ортографические виды в мировых осях (+Z вверх, лицо смотрит в −Y: `front` — камера с −Y). `ref_add` хранит RGB-пиксели референса для textured-режима.
- **Экспорт**: STL, OBJ, GLB (glTF 2.0, метры), `.field`-снапшот поля.
- **Интерфейсы**: MCP-сервер (stdio, JSON-RPC 2.0, 46 инструментов), десктоп-студия `ai-sculpt-gui` (нативное окно WebView2: 3D с цветами, материалами, светом и текстурой референса, библиотека моделей, экран «Фото → 3D», редактор цветов регионов, фото-референсы, история правок с откатом к любому шагу, чат с агентом и выбором агента), тот же UI в браузере (`sculpt mcp --ui-port`, `sculpt ui`), CLI, [SKILL.md](SKILL.md) для агента.
- **Фото → 3D (M1–M5)**: локальный пайплайн «фото → модель» — Rust-оркестратор `crates/pipeline` (очередь с одним GPU-слотом, прогресс/стадии, отмена с убийством воркера, `job.json`, менеджер весов) + Python-сайдкар `tools/worker/sculpt_worker.py` (Hunyuan3D-2mv multi-view на CUDA, JSON-строки `progress`/`result`/`error` по stdio). M1 — каркас, 4 вида Drifter одной командой (IoU 0.976/0.989/0.988/0.976). M2 — **авто-режим по неупорядоченным фото**: `photos` (пути или `{path, view?}`) + `primary?`; воркер оценивает качество, угадывает ракурс, делит фото на primary/secondary/evidence/detail/rejected, зеркалит недостающие виды для симметричных объектов, батч сидов `seeds`/`seed_count` с выбором по IoU силуэтов. M3 — **гладкая доводка силуэта в Rust вместо hull**: воркер с `refine:"none"` отдаёт сырое поле и цели `refs/<view>_target.png`; `crates/refs/src/deform.rs` + `crates/pipeline/src/refine.rs` деформируют поле B-сплайновым кейджем (coarse 22 мм / 3 раунда, fine 16 мм / 2 раунда, плотные контурные ограничения, redistance) с 2D-SDF целей, ретрагенцией, симметрией и выбором лучшего раунда; `pipeline_run.rounds` (0..8) → `refine_rounds`. M4 — **детали и материалы**: (1) **крупный план** — лучшее close-up фото обрезается по голове (`wlib/detail.py: make_head_crop`, верхние 42 % bbox субъекта), генерируется в **той же загрузке** Hunyuan3D-2mv (`wlib/gen.py: generate_many`, группы main + detail), выравнивается по главной модели (IoU по фронт-листу + глубина по боковому листу, y-растяжение ≤ 1.6×), даёт **локальный h=1 патч** (EDT + точный band, `detail.py: build_patch`) и **прививается** в основное поле альфа-блендингом выше линии шеи `z_cut = низ + 0.42·высота` (боковое перо 22 мм, нижнее 34 мм; прививка отменяется при падении mean target IoU > 0.012); метки патча наследуются от ближайших ячеек основного поля; патч публикуется как `models/<name>_head.field` (h=1, стили основного поля) + `_head.glb` + превью 512 px clay/styled; (2) **проекция цветов фото в Rust** (`crates/pipeline/src/paint.rs`, ~1.4 с на финальном поле): видимость/нормаль/маска по листам `refs/<view>`, альбедо = линейный бленд близких по Lab видов, статусы ячеек `confirmed / disputed (ΔE>26 или конфликт классов >14) / synthetic / unseen`; спорные зоны → **палитра** `palette_<class>` (per-class k-means по наблюдаемым пикселям, 8 цветов); стили регионов пересчитываются по доминирующему фото-классу (guard: тот же класс, ΔE ≤ 30, ≥ 20 ячеек); точность раскраски — splat painted-поверхности обратно в наблюдаемые листы и сравнение классов цвета с фото (`paint.accuracy`: overall/majority/per-class recall+precision/per-view/confusion; `style_accuracy` — диагностика по плоским стилям); альбедо экспортируется в `albedo.bin` (спарс) и `COLOR_0` vertex colors в GLB; (3) **paintpbr-текстура** (`pipeline_run.paint`, `wlib/texture.py` + `paintpbr_run.py`): опция Hunyuan3D-2.1 paintpbr. Ей нужны скомпилированные CUDA-расширения (`custom_rasterizer_kernel`, `mesh_inpaint_processor`), которых нет в wheels; `tools/worker/setup_paintpbr_cuda.ps1` без прав администратора ставит CUDA 13.x через micromamba (MSVC 14.52 требует CUDA ≥ 13.4) и собирает оба расширения (CUDA 13.5 + MSVC, `sm_120`), затем `paintpbr_run.py` решает три проблемы upstream без правки кода Hunyuan3D: относительные пути конфига, устаревший вызов trimesh в `remesh_mesh()` (упрощение меша до 40k граней делаем сами, `face_count=`) и `save_glb`, который требует Blender `bpy` (OBJ+MTL+JPEG упаковываются в PBR GLB сами: `wlib/glb_pack.py`, baseColor + metallicRoughness G/B). Бюджет под 12 ГБ: `render_size 1024`, `texture_size 1024` (выход 512² из-за `downsample`), 6 видов, кэш CUDA 2mv очищается перед подпроцессом; при отсутствии расширений задача не падает — `paintpbr.mode="unavailable"` с причиной. **Приёмка M4** (MCP E2E, те же 7 фото Drifter + `paint:true`, job `179847786065701`): голова по close-up — 345 152 верт./690 300 треуг., align front IoU 0.8382, side 0.5194, патч h=1 [306×189×272] за 17.6 с, прививка applied (target mean 0.9255→0.9225 до доводки); Rust refine 22.07 с: mean target 0.9223 → **0.9862** (front 0.9829, left/right 0.9898, back 0.9822); Rust paint 1.4 с: **accuracy 0.9651** (majority 0.9385, macro recall 0.9232; recall dark 0.964, olive 0.984, red 0.959, skin 0.969, grey 0.893, teeth 0.780), стилей обновлено 17, палитра 8 цветов, disputed 2.53 %, confirmed 59.3 %, inferred 38.1 %; публикация: `drifter_m4.field` 101 МБ, `drifter_m4.glb` 3 146 848 треуг. watertight (COLOR_0), `drifter_m4_albedo.bin`, `drifter_m4_head.field`/`drifter_m4_head.glb` 488 220 треуг. watertight (h=1), **`drifter_m4_textured.glb`** — paintpbr 40 000 треуг., 1.6 МБ, base colour + roughness/metallic 512² (режим `paintpbr`, 290.7 с, пик VRAM 11.7 ГБ из 12.2); in-app IoU 0.9483/0.9510/0.9625/0.9558; тайминги воркера 709.0 с (generate 254.1, texture 291.7, field 48.4, exact 30.2, label 27.9, detail 22.4, prep 18.0, align 12.2, refine 2.0, write 1.9), Rust refine 22.1 с + paint 1.4 с, всего **770.1 с** (12.8 мин: без paint 479.4 с ≤ 8 мин, paintpbr 290.7 с) — целевые 8 мин с paint не достигнуты, укладывается в бюджет плана 6–12 мин с небольшой оговоркой 0.8 мин. Визуально (512 px clay): лицо на h=1 патче читается (кепка, волосы, зубастая улыбка; глаза скрыты козырьком/волосами), без дыр и швов; голова привита к телу без заметного шва (лёгкий контур у шеи); тестовая текстура paintpbr по одному фото — цвета в целом правдоподобны, но размыты и темнее на спине (3/5). M5 — **карта доказательств** (Rust, `crates/pipeline/src/paint.rs`): каждая поверхностная ячейка получает состояние `confirmed` (видна в ≥ 1 наблюдённом фото, виды согласны), `disputed` (ΔE > 26 или конфликт классов при ΔE > 14), `synthetic` (видна только в зеркальном листе) или `hidden` (скрыта от всех камер — додумано по непрерывности), битовые маски видов (front=1, left=2, right=4, back=8), уверенность 30–255 и признак поддержки силуэтом (`face_obs`); сайдкар `<name>_evidence.bin` (`EVID0001`: 40-байтный заголовок + 16 байт/ячейка) кладётся в `out/<name>_evidence.bin` и в библиотеку `out/models/<name>_evidence.bin`; в `report.json` — `paint.evidence_map` (states/fracs/visible_frac/supported_frac/unsupported_frac/occluded_frac/views_observed/synthetic/missing/hints) и `metrics.evidence_map`; подсказки: «вид left зеркалирован с противоположного — доснимите…» / «вид right не снят — эта сторона додумана генератором». Студия: кнопка «Доказательства» в режиме поверхности, шейдер `aEvidence`/`uEvidenceMode` (подтверждено — приглушённые реальные цвета, спорно — янтарный, синтетика — оранжевый, скрыто — фиолетовый), легенда с долями и подсказками; сервер отдаёт `/api/evidence.bin` (состояние на вершину меша) и `local_model.evidence` в `/api/meta`. **Приёмка M5** (MCP E2E `out/drifter/hy3d/test_pipeline_m5.py`): (а) 4 реальных вида Drifter (`drifter_m5`, job `179849024721601`): confirmed 65.23 %, disputed 4.29 %, synthetic 0 %, hidden 30.48 %, видно напрямую 69.52 %, **поддержано силуэтами фото 99.71 % (unsupported 0.29 % ≤ 12 %)**, подсказок нет; (б) 1 фото (`drifter_m5_1p`, job `179849068774001`): observed `front`, synthetic `back` (зеркало) 27.24 %, hidden 44.53 %, unsupported 59.02 %, подсказки «left/right не сняты», «back зеркалирован»; UI-сервер отдаёт сводку и побайтовую карту на все вершины. Критерий «inferred ≤ 12 %» считается по `unsupported_frac` (нет поддержки силуэтом ни одного наблюдённого фото); отдельно честно измеряется `hidden` (окклюзия во всех 4 ортогональных видах — внутренние стороны плаща, под руками, между ног: 30.5 % у Drifter) и показывается в студии фиолетовым. Примеры и скриншоты — `out/examples/`. Подробности: [tools/worker/README.md](tools/worker/README.md), [docs/ROADMAP_PHOTO_TO_3D.md](docs/ROADMAP_PHOTO_TO_3D.md).
- **Цвета, материалы, библиотека**: стиль региона (sRGB-цвет, шероховатость, металличность) хранится в `.field`; по умолчанию — палитра по имени региона (зубы — слоновая кость, язык — красный, рога/лучи — золото, тело — оранжевый); библиотека моделей `<out>/models/*.field` (список с превью, открыть/сохранить/удалить, `list_models`/`load_model`/`save_model`).
- **Студия: фото, история, агент**: фото-референс добавляется перетаскиванием в окно или кнопкой «＋ Фото» (PNG/JPEG/BMP, вид спереди/справа/сзади/слева/сверху, авто-маска силуэта, подгонка bbox под габариты модели); клик по референсу включает режим «Текстура». История изменений — таймлайн шагов (стили, правки агента) с отменой/повтором и возвратом к любому шагу. В чате выбирается агент: внешний (OpenCode / MCP через инбокс) или встроенный — OpenAI-совместимый профиль из `opencode.json` или `<out>/agents.json`, который сам вызывает инструменты скульптинга на документе студии.
- **Раскладка как в Blender, поиск агента, доступность**: окно собрано из областей-редакторов (8 штук: Библиотека, Фото → 3D, Референсы, Регионы и цвета, 3D-вьюпорт, История, Комментарий, Чат) с шапками и перетаскиваемыми границами; область можно свернуть, развернуть на весь экран (Ctrl+Space) или сменить её редактор через меню в шапке — раскладка запоминается. Агент выбирается через поиск (провайдер/модель/название, несколько слов, подсветка совпадений, ↑/↓/Enter), рядом с агентом — плашка **доступен / недоступен / проверка…**: встроенные профили проверяются в фоне (`GET /models` + пробный запрос в 1 токен), внешний агент доступен, пока жив MCP-воркер (heartbeat в `<out>/ui_workers/`).

| curvature (`render mode:"curvature"`) | slice (`slice want:"png"`) |
|---|---|
| ![curvature](docs/preview_curvature.png) | ![slice](docs/preview_slice.png) |

## Быстрый старт

```bash
cargo build --release          # бинарь target/release/sculpt
cargo test --release           # 97 тестов
```

Нужен Rust с edition 2024 (проверено на 1.100).

### MCP-сервер

```bash
sculpt mcp --out out           # JSON-RPC 2.0 по stdio (newline-delimited), PNG/SVG-артефакты в out/
```

Пример подключения в `opencode.json` (OpenCode):

```json
{
  "mcp": {
    "ai-sculpt": {
      "type": "local",
      "command": ["F:/APPS/ai-sculpt/target/release/sculpt.exe", "mcp", "--out", "F:/APPS/ai-sculpt/out"],
      "enabled": true
    }
  }
}
```

Подойдёт любой MCP-клиент: сервер реализует `initialize`, `tools/list`, `tools/call`, `ping`. Инструменты возвращают `{ok:true, rev, data, summary}` или `{ok:false, rev, error:{code, message}}`; списки ≤ 20, числа округлены, `summary` на русском.

### CLI

```bash
sculpt edit model.field add_primitive '{"kind":"sphere","radius_mm":10,"center":[0,0,0]}'
sculpt edit model.field inflate '{"selector":{"sphere":{"center":[10,0,0],"radius_mm":3}},"amount_mm":0.6}'
sculpt measure model.field slice '{"plane_normal":[0,0,1],"extent_mm":30,"want":"png"}'
sculpt measure model.field mass_props
sculpt export model.field model.stl      # .stl / .obj / .glb / .field
```

Снапшот `.field` — бинарный файл поля; отсутствующий файл означает пустой документ.

## Десктоп-студия и веб-интерфейс

`ai-sculpt-gui` — отдельное окно приложения (WebView2, без браузера): 3D-вьюер, цвета и материалы, библиотека моделей, редактор стилей регионов и чат с ИИ-агентом. Страница и API — тот же локальный сервер (`sculpt-mcp`), three.js r160 вшит в бинарник (`crates/mcp/src/vendor/`), интернет не нужен.

```bash
ai-sculpt-gui.exe                                  # окно студии; библиотека из out/models, чат/рендеры в out/
ai-sculpt-gui.exe --doc out/models/sun.field       # открыть модель; правки автосохраняются в этот .field
ai-sculpt-gui.exe --window edge|browser            # запасные режимы: окно Edge (--app) или браузер по умолчанию
ai-sculpt-gui.exe --out out --port 8790 --no-save  # свой каталог/порт, без автосохранения
sculpt mcp --out out --h 0.5 --ui-port 8765        # UI в процессе MCP-сервера (для пула OpenCode): http://127.0.0.1:8765
sculpt ui --doc model.field --port 8765            # только просмотр снапшота .field в браузере
```

- **3D-студия**: PBR-освещение (RoomEnvironment/IBL, тени, ACES), режимы поверхности **Глина / Цвета / Текстура** (проекция референса на модель; для библиотечных моделей референс лежит рядом в `<name>.refs.json` + `<name>.ref.png`/`.refmask.png`), материалы (глина, пластик, металл, воск, матовый), свет (студия, закат, ночь, драма), ракурсы (спереди/справа/сзади/сверху/изо), кнопка **Снимок** — PNG 1920 px сохраняется в `<out>/renders/`.
- **Цвета регионов**: клик по детали или строке в списке регионов → редактор стиля: цвет (пипетка + палитра), шероховатость, металличность, «Сбросить». Правка создаёт ревизию (`region_style`), стиль хранится в `.field` и виден агенту в `get_state`.
- **Библиотека моделей**: `<out>/models/*.field` (и `.field` в корне `<out>`): карточки с превью (CPU-рендер clay, кэш в `models/.previews/`), «Открыть», «Сохранить как» (Ctrl+S), «Новая», «Удалить», «Открыть путь…» для произвольного `.field`.
- **Выделение кистью**: режим «Кисть» в панели комментария — закрасьте на модели место правки (радиус 1–30 мм, кольцо-курсор на поверхности, Alt или «Ластик» — стереть, Shift или ЛКМ вне модели — вращать). Пятно превращается в набор сфер (`selection.kind = "brush"`: `points` ≤ 120, `radius_mm`, `bbox_mm`), который агент передаёт в любой инструмент с `selector` как `{"brush": {"points": [...], "radius_mm": r}}` (`inflate`, `smooth`, `stroke`, `grab`, `warp`, `deform`, `assign_region`, `thickness_report`).
- **Фото-референсы**: панель «Референсы (фото)» — кнопка «＋ Фото» или перетаскивание файла (PNG/JPEG/BMP, до 1536 px по длинной стороне, EXIF-ориентация учитывается) в окно. Выбирается вид (спереди, справа, сзади, слева, сверху); силуэт выделяется автоматически (у однотонного фона), bbox силуэта вписывается в габариты модели на этом виде для проекции текстуры. Референс одного вида заменяет старый; файлы лежат рядом с моделью (`<name>.refs.json`, `<name>.ref.png`, `<name>.refmask.png`). После загрузки студия переключается в режим «Текстура» (проекция фото на модель); клик по строке референса включает его снова, «×» — удалить. API: `POST /api/refs/add?view=front|right|back|left|top&fit=silhouette|frame` (тело — сырые байты картинки), `POST /api/refs/delete {"id":N}`, `GET /api/refs`, `GET /api/ref/image|mask?id=N`.
- **История изменений**: кнопки «↶ Отменить» (Ctrl+Z), «↷» (Ctrl+Y) в верхней панели и область «История» (под вьюпортом; кнопка «История» в верхней панели показывает/сворачивает её) — таймлайн ревизий сессии: правки стиля в студии, усыновлённые снимки внешнего агента, правки встроенного агента. Клик по шагу возвращает модель к нему (откат — новая ревизия, поэтому его тоже можно отменить); новая правка после отката обрезает «будущие» шаги. `GET /api/history` → `{rev, cursor, can_undo, can_redo, entries:[{index, rev, tool, summary, created_ms, delta, current}]}`; `POST /api/history/undo|redo`, `POST /api/history/restore {"index":N}` (или `{"rev":R}`). Таймлайн живёт в памяти студии и сбрасывается при открытии/создании модели.
- **Чат с агентом и выбор агента**: выделение (регион, сфера радиуса R или кисть) + комментарий уходят в общий инбокс `<out>/ui_inbox.json`; MCP-инструменты `ui_messages` / `ui_reply` доставляют их любому внешнему агенту (OpenCode и др.). Кнопка «Агент» в панели чата открывает окно выбора с **поиском** (подстрока в названии, модели, провайдере или id; несколько слов через пробел; совпадения подсвечиваются; ↑/↓/Enter/Esc; счётчик «Найдено: N из M · доступно K»): **внешний (OpenCode / MCP)** — по умолчанию, или **встроенный агент студии** — OpenAI-совместимый профиль (`/chat/completions`, цикл tool-calling по тем же инструментам скульптинга, без `ui_*`). Профили берутся из `opencode.json` OpenCode (`oc:<provider>:<model>`) и из `<out>/agents.json` (`{"agents":[{"name","base_url","model","api_key"|"api_key_env","system_prompt","timeout_s"}]}`); выбор хранится в `<out>/ui_agent.json`. Запросы идут через системный `curl` (ключ не попадает в командную строку и в ответы API). Внешний или встроенный агент правит модель и публикует снимок в `<out>/ui_published/` — студия показывает самую свежую правку (локальную или агента) и добавляет её в историю.
- **Доступность агента**: рядом с кнопкой агента — плашка **доступен** (зелёная) / **недоступен** (красная, причина в подсказке) / **проверка…** (янтарная) / **не проверен**; в списке выбора у каждой строки — цветная точка. Встроенные профили проверяются в фоне: `GET {base_url}/models` (8 с), затем минимальный `POST /chat/completions` с `max_tokens: 1` (10–20 с) — так ловятся и ошибки квоты/модели (402/429/5xx); результат кешируется на 3 минуты, параллельно проверяются до 3 профилей, при открытии списка проверяются видимые строки (до 12), кнопка «Проверить» перепроверяет принудительно. Внешний агент считается доступным, пока жив хотя бы один MCP-воркер: `sculpt mcp --ui-port` каждые 3 с обновляет `<out>/ui_workers/<pid>.json`, студия видит свежие файлы (≤ 10 с) и пишет в подсказку PID. `GET /api/agents` → `{ok, builtin_available, busy, current, selected_label, agents, health:{<id>:{status,detail,latency_ms,checked_ms}}, current_health}` (без ключей); `POST /api/agents/probe {"ids":[…],"force":false}` запускает проверки и сразу возвращает снимок; `POST /api/agent {"id"}` — выбор.
- **Раскладка как в Blender**: окно — набор областей-редакторов в трёх колонках; у каждой области шапка с кнопкой-редактором (меню из 7 редакторов: выбрать другой — редакторы меняются местами), кнопкой свернуть/развернуть и действиями редактора. Границы колонок и областей перетаскиваются мышью (подсвечиваются акцентом), двойной клик по горизонтальной границе сворачивает/разворачивает область; двойной клик по шапке или Ctrl+Space разворачивает область на весь экран (Esc — выйти); в меню редактора есть «Сбросить раскладку». Раскладка (ширины колонок, высоты и порядок редакторов, свёрнутые области) хранится в `localStorage` (`ai-sculpt.layout.v2`), вьюпорт следит за своим размером через `ResizeObserver`. По умолчанию: слева Библиотека / Референсы / Регионы и цвета, в центре 3D-вьюпорт и История, справа Комментарий и Чат.
- **HTTP API** (только `127.0.0.1`, без аутентификации): `/api/meta`, `/api/mesh.glb`, `/api/labels.bin`, `/api/pick`, `/api/messages`, `/api/style`, `/api/models` (+`/open`, `/save`, `/new`, `/delete`, `/preview`), `/api/raycast` (точное попадание лучом в SDF — курсор и покраска кисти), `/api/refs` (+`/add`, `/delete`), `/api/ref/image`, `/api/ref/mask`, `/api/history` (+`/undo`, `/redo`, `/restore`), `/api/agents` (+`/probe`), `/api/agent`, `/api/render`, `/vendor/*`.

В OpenCode сервер подключается в `opencode.json` (`"mcp": {"servers": {"ai-sculpt": {"type": "local", "command": [".../sculpt.exe", "mcp", "--out", ".../out", "--h", "0.5", "--ui-port", "8765"], "cwd": ".../ai-sculpt"}}}`). Пул-воркеры публикуют снимок модели в `<out>/ui_published/` (атомарно, `published.field` + `published.json`), инбокс у всех общий; свежий пустой воркер не затирает уже опубликованный снимок.

## Живой прогон по референсам

Полный контур «референс → fit → FAIL → семантическая правка → PASS → экспорт» через настоящий
`sculpt.exe mcp` (JSON-RPC stdio, 32 вызова, 18.8 с) на эталоне из четырёх эллипсоидов:
база (тело без ушей) → `fit_to_reference` (морфы, IoU 0.687/0.787 → 0.835/0.934, критерии 2/5) →
два `add_primitive`-уха → IoU **0.964/0.960**, ошибка лендмарков 24.9 → **1.94 мм**, критерии **5/5** →
`render` (clay/curvature/deviation) → `export_mesh` (watertight GLB, 306 876 треугольников).

![live run clay](docs/live/clay_iso.png)

<sub>`render {"views":["iso"],"mode":"clay"}` после подгонки. Подробности и таблица шагов —
[docs/live/RUN.md](docs/live/RUN.md); воспроизведение — `cargo build --release && python scripts/live_refs/run.py`.</sub>

## Идентичность по референсу: метрики

Четыре уровня проверки — от внешнего контура к внутренним деталям:

- **Силуэт** (`silhouette`, IoU/chamfer) — ворота по внешнему контуру, слеп к внутренним деталям (рот ≈ 9.5% площади силуэта, глаз ≈ 0.2%).
- **Региональные лендмарки** (`ref_landmarks` с `region`) — ошибка = расстояние от якоря региона модели (центроид или extreme-слой вдоль `dir`) до луча лендмарка (один вид) или триангулированной цели (два непараллельных вида); метрики `landmark.error_p95_mm`, `landmark.error_max_mm`.
- **Маски фич** (`ref_add_mask` + `region_mask` / `region.iou`, `region.chamfer_mm`) — площадь и форма рта, глаз и т.п.
- **Светотень / глубина** (`ref_shading`) — по RGB-пикселям референса: контраст, градиент, направление роста яркости и сетка яркости 0–9. Плавный градиент поперёк луча означает круглое (конусное) сечение, ровные ступени — плоские грани; это подсказка для выбора 3D-примитива, а не автоматическая реконструкция рельефа.
- **Текстурный рендер** (`render mode:"textured"`) — цвета референса проецируются на поверхность (камера-маппинг): с ракурса референса модель выглядит как картинка, из других ракурсов цвета растягиваются; вне силуэта референса — clay. Числовая метрика сходства рендера с картинкой (SSIM/рёбра) не реализована.

Реальное изображение (локальный прогон, в репозиторий картинка не входит): персонаж-«солнце» (JPEG 736×736) —
шар + 10 лучей-конусов (`cone`, правые круговые конусы с круглым сечением; параметры подобраны по маске) →
IoU **0.973** (chamfer 0.392 мм; с эллипсоидами было 0.893, с плоскими призмами 0.972). `ref_shading` показывает
светотень каждого луча (контраст 0.61, градиент 16.1, направление роста яркости 99° — плавный перепад поперёк
луча, как у конуса). Рот — две повёрнутые эллипсоидные выемки (вторая со сглаженным вычитанием `blend_mm:4`) с
`region:"mouth"` → `region.iou` 0.901; глаза `eye_l`/`eye_r` → 0.768/0.767; 14 региональных лендмарков
(10 кончиков лучей/рога, 2 глаза, 2 угла рта): max 1.34 мм на лучах/роге/глазах, углы рта — 2.14 мм слева и
7.14 мм справа (остаточное расхождение, край рта в рисунке не эллиптический); `criteria_check` 7/7; 39 вызовов MCP,
10.2 с; текстурный рендер с ракурса референса почти совпадает с картинкой; GLB watertight, 464 548 треугольников, 442 718 мм³.

## Как это работает

```mermaid
flowchart LR
    A[get_state] --> B[criteria_set]
    B --> C[блок-аут: add_primitive]
    C --> D[assign_region / lock_region]
    D --> E[формовка: inflate/smooth/stroke/grab/warp/deform/symmetrize]
    E --> F[измерения: probe/slice/mass_props/silhouette/...]
    F --> G{criteria_check}
    G -- PASS --> H[export_mesh]
    G -- FAIL --> I[rollback / новая правка]
    I --> E
```

| шаг | вызов | результат |
|---|---|---|
| 1 | `add_primitive {"kind":"sphere","radius_mm":10}` | rev 1, объём 4187 мм³ |
| 2 | `assign_region`, затем `inflate {"selector":{"region":"nose"},"amount_mm":0.6}` | rev 2–3, Δобъёма, IoU с прошлой ревизией |
| 3 | `criteria_set` (volume, symmetry.iou, components.count, …) | — |
| 4 | `criteria_check` | `{pass, passed, total, items:[{value, target, margin}]}` |
| 5 | `rollback {"rev":1}` после FAIL | новая ревизия = состояние rev 1 |
| 6 | `export_mesh {"path":"out/model.glb"}` | watertight-меш |

Подробный сценарий для агента — в [SKILL.md](SKILL.md).

## Инструменты MCP (46)

| Группа | Инструменты |
|---|---|
| Документ | `get_state` (все регионы + `region_count`), `history`, `diff_revs`, `rollback` |
| Измерения | `probe`, `raycast`, `project`, `slice`, `mass_props`, `thickness_at`, `thickness_report`, `components`, `symmetry_error`, `silhouette`, `region_mask`, `render` |
| Критерии | `criteria_set`, `criteria_check` |
| Референсы | `ref_add`, `ref_add_mask`, `ref_shading`, `ref_landmarks`, `landmark_error`, `fit_to_reference` |
| UI-мост | `ui_messages`, `ui_reply` |
| Стили и библиотека | `region_style`, `list_models`, `load_model`, `save_model` |
| Фото → 3D | `pipeline_run`, `pipeline_status`, `pipeline_cancel`, `pipeline_models` |
| Правки | `add_primitive`, `inflate`, `smooth`, `stroke`, `grab`, `warp`, `deform`, `symmetrize`, `assign_region`, `lock_region` |
| Экспорт | `export_mesh`, `export_field` |

У каждого инструмента есть JSON Schema (schemars) и аннотации read-only / mutating.

## Архитектура

```
crates/
  sdf/      sculpt-sdf      SDF-ядро: блоки, примитивы, CSG, правки, redistance, Dual Contouring, экспорт STL/OBJ/GLB, .field
  measure/  sculpt-measure  probe, raycast, project, slice (marching squares + PNG/SVG), mass_props, components, thickness, symmetry, diff
  refs/     sculpt-refs     референсы и маски, лендмарки, IoU/chamfer силуэтов, fit_morphs + fit_silhouette, deviation overlay
  render/   sculpt-render   CPU-рендер: clay, curvature, styled
  pipeline/ sculpt-pipeline Оркестратор фото → 3D: job-очередь (один GPU-слот), neuro-клиент воркера (kill по отмене), менеджер весов, гладкая доводка силуэта (refine.rs + refs/deform.rs), проекция цветов фото и палитра (paint.rs), публикация (`.field`, GLB с COLOR_0, головной h=1 патч, превью, метрики)
  ops/      sculpt-ops      Document и COW-ревизии, критерии, реестр из 46 инструментов (serde + JSON Schema), библиотека моделей, UI-инбокс, dispatch, менеджер пайплайна
  mcp/      sculpt-mcp      MCP stdio-сервер (JSON-RPC 2.0) + UI-сервер (студия, встроенный three.js r160) + встроенный чат-агент (agent.rs, OpenAI-совместимый API через curl)
  cli/      sculpt-cli      CLI: mcp, state, measure, edit, export; ai-sculpt-gui — нативное окно студии (wry/tao, WebView2)
tools/worker/               Python-сайдкар (sculpt_worker.py + wlib/): Hunyuan3D-2mv (+ голова по крупному плану в той же загрузке), точный SDF, локальный h=1 патч/прививка (detail.py), доводка силуэтов, раскраска регионов, опция paintpbr (texture.py) (JSON по stdio)
```

Зависимости: `sdf ← measure ← refs ← ops ← mcp ← cli`, `sdf ← render ← ops`, `sdf/measure/render ← pipeline ← ops`.

## Числа

### Тесты

- Сфера r=10, h=0.25: объём и площадь в пределах 0.3%, меш watertight.
- Срез экватора: площадь и периметр в пределах 1%; raycast ±h/10.
- Подгонка под референсы, сфера → эллипсоид 13×7.5×10 с бугром: IoU 0.749 → **0.986** (front 0.993, side 0.979), ошибка лендмарка 5.4 → <1.0 мм, повтор после rollback побитово совпадает.
- 105 тестов (sdf 34, measure 14, refs 6, render 6, ops 26, mcp 17, cli 2) — зелёные в release; `clippy -D warnings` и `rustfmt` чисты. CI (`.github/workflows/ci.yml`): lint на Ubuntu, release-тесты и сборка на Ubuntu + Windows. Живая проверка студии: загрузка фото-референса (силуэт «солнца», bbox 29..706 px → 174 мм), стиль → шаг истории → откат/повтор/возврат к шагу, выбор встроенного агента (`oc:kitani:qwen/qwen4-35b-a3b`) и ответ с вызовом `get_state`; поиск агента («kitani» → 4 из 358, «qwen» → 69 с подсветкой), проба доступности (Kitani — «доступен», AnyModel — «недоступен: HTTP 402 … balance has run out»), heartbeat воркера (`sculpt mcp --ui-port 0` → external «доступен», после остановки через 10 с — «недоступен»), перетаскивание границ областей, сворачивание, смена редакторов, Ctrl+Space.

### Бенчмарк головы (h = 0.5 мм, ~90 мм, `bench_head_h05`)

Сценарий: сборка головы (эллипсоид + сглаженные уши и нос) → `inflate` → `symmetry_error` →
`thickness_report` → `project` ×10 → `slice` → рендеры → `criteria_check` (холодный/тёплый) →
`diff_revs` → пробы `fit_morphs` / `apply_morph` / `fit_silhouette` → `fit_to_reference` (оба вида) →
экспорт. Запуск: `cargo test --release -p sculpt-ops --test bench_head -- --ignored --nocapture`.

| метрика | первый замер | сейчас |
|---|---|---|
| весь сценарий | 167.9 с | **26.3 с** |
| сборка головы | 14.0 с (inflate 6.8 с) | 3.8 с (inflate 3.1 с) |
| `mass_props` / `components` | 3.1 с / 2.1 с | 0 мс (кэш ревизии) |
| `thickness_report` | 2.1 с | 50 мс |
| `project` ×10 | 20.4 с | 10 мс |
| `criteria_check` холодный / тёплый | 20.8 с / 20.9 с | 2.45 с / 1.72 с |
| `diff_revs` | 7.1 с | 1.70 с |
| `export_mesh` STL / GLB | 2.2 с / 2.2 с | 0.15 с / 0.13 с |
| `fit_to_reference` (оба вида) | 57.2 с, IoU 0.5846 → 0.6353 | **8.9 с**, 0.8167 → 0.9814 (97 оценок) |
| `fit_morphs` (бюджет 10 оценок) | — | 48 мс |
| `apply_morph` (масштаб 1.02) | — | 1.05 с |
| кэш ревизий | — | 37 попаданий, 2 промаха; меш 12.1 МБ |

Промежуточный замер после кэша ревизий и `LocalChunk`-представления (без правок ядра SDF):
72.0 с всего, `fit_to_reference` 49.4 с — там же маска силуэта ещё страдала «шахматкой»
(IoU 0.5619), из-за чего подгонка не сходилась.

Что дало ускорение: разреженный redistance только по band-блокам ROI (локальные halo-оболочки
вместо плотного bbox), ROI у `warp` по движущейся полосе и её образу, только граничный слой
inside-точек для силуэтов, растрирование футпринта ячейки в `projected_mask` (исправление
«шахматки» в масках и рост IoU подгонки).

### Живой прогон по референсам (h = 0.5 мм, `scripts/live_refs/run.py`)

32 вызова MCP, 18.8 с; IoU по видам 0.687/0.787 → 0.835/0.934 (морфы) → **0.964/0.960** (уши);
лендмарки p95 24.9 → 17.9 → **1.94 мм**; критерии 2/5 → **5/5**; экспорт 306 876 треугольников,
watertight, 334 748 мм³. Подробности — [docs/live/RUN.md](docs/live/RUN.md).

## Ограничения и планы

- Встроенного LLM нет: студия и MCP дают интерфейс и инструменты, «интеллект» — внешний MCP-агент (OpenCode и др.) или OpenAI-совместимый профиль, выбранный в чате студии (встроенный агент работает только в окне `ai-sculpt-gui`, качество и доступность зависят от провайдера; запросы идут через системный `curl`, до 16 раундов и 64 вызовов инструментов на сообщение).
- `fit_silhouette` — эвристика по пятнам контура (не ARAP/лапласиан); `selector` и `weight` в `fit_to_reference` пока игнорируются; при 0 итераций ревизия всё равно записывается (пустая). первый на новой ревизии `landmark_error` платит ~0.6 с за извлечение меша (дальше кэш ревизии).
- У региона-маски и лендмарков нет автоматического поиска соответствий (регионы и маски задаются вручную/скриптом); маска фичи `ref_add_mask` требует изображение того же размера, что референс.
- `fit_to_reference` по-прежнему использует только силуэт; textured-рендер — проекция (камера-маппинг), а не UV-текстура; числовая метрика сходства рендера с изображением (SSIM/рёбра) не реализована; GLB экспортируется без текстур и цветов; `ref_shading` — анализ яркости, а не восстановление 3D-рельефа (shape-from-shading нет).
- Снапшот `.field` не хранит историю ревизий, критерии и референсы (стили регионов — хранит); референсы для студии сохраняются рядом с моделью в `<name>.refs.json` + PNG. Таймлайн «Истории» в студии — в памяти процесса (не переживает перезапуск окна и сбрасывается при открытии/создании модели); откат к шагу создаёт новую ревизию. Раскладка областей хранится в `localStorage` профиля WebView2 (у `--window edge|browser` своя); в браузере без `sculpt mcp --ui-port` внешний агент показывается как «недоступен» (нет heartbeat). Проверка доступности — эвристика: модель без `/models` и без ответа на `ping` за 20 с считается недоступной; платные запросы не тратятся (1 токен на пробу).
- Нет: alpha-штампов/fine-блоков, `ref_auto_landmarks`, `apply_stamp`, 3MF, matcap/WGPU.
- Студия/UI: только Windows-нативное окно (WebView2; на других ОС — `--window browser`; встроенный агент — только в окне); сервер без аутентификации и только на 127.0.0.1; `--ui-port` у MCP публикует снимок модели на диск после каждой правки (~10–15 МБ на запись); библиотека и рендеры — файлы в `<out>/models` и `<out>/renders`; three.js r160 (MIT) вшит в бинарник (`crates/mcp/src/vendor/LICENSE-three.txt`); ключи агентов читаются из `opencode.json`/`agents.json` и в ответы API не попадают.
- **Фото → 3D (M1–M2)**: очередь и один GPU-слот живут в памяти процесса (внешний `sculpt mcp` и студия не видят задачи друг друга; межпроцессного замка на GPU нет), список задач не переживает перезапуск (артефакты и `job.json` остаются на диске); классификация ракурса и качества фото — эвристическая (силуэт, резкость, полнота, цвет), без отдельной нейросети, поэтому фото нестандартного ракурса может быть отнесено к соседнему слоту — проверяйте `evidence[]` в отчёте и при необходимости задавайте `view`/`primary` вручную; отсутствующие виды — зеркало для симметричных объектов или сжатие соседнего вида (это синтез, а не доказательство; полная карта «подтверждено/додумано» — M5); авто-повтор с новым сидом не делается (батч сидов задаётся заранее); качество одного фото ограничено генератором; воркер требует портативный Python с torch+CUDA (пути по умолчанию — `D:\3D\HY3D2\Hunyuan3D2_WinPortable`, переопределяются `SCULPT_HY3D_ROOT`/`SCULPT_WORKER_PYTHON`/`SCULPT_WORKER_SCRIPT`/`SCULPT_MODELS_DIR`); `rembg` при первом фото без alpha скачивает `u2net.onnx` (~176 МБ) в `~/.u2net`. Веса Hunyuan3D — под лицензией Tencent (в репозиторий не входят).
- Этапы M0–M4 завершены; M5-бэклог — по потребности.

## Разработка

```bash
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --release --workspace
cargo test --release -p sculpt-ops --test bench_head -- --ignored --nocapture   # бенчмарк
```

## Лицензия

[PolyForm Noncommercial 1.0.0](LICENSE) © 2026 ai-sculpt contributors (WAITEA-SYSY).

- **Некоммерческое использование** — бесплатно: личные, учебные, исследовательские и хобби-проекты, некоммерческие организации (условия PolyForm Noncommercial 1.0.0: сохранять текст лицензии и `Required Notice`).
- **Коммерческое использование** (продукт или сервис с извлечением прибыли, использование компанией) — только по отдельному коммерческому соглашению с автором: [@WAITEA-SYSY](https://github.com/WAITEA-SYSY).
- Коммиты до тега `v0.1.0` включительно (первая публикация 2026-12-25) были опубликованы под MIT и остаются доступными на условиях MIT; начиная со следующего коммита действует PolyForm Noncommercial 1.0.0. Подробности — в [NOTICE](NOTICE).
