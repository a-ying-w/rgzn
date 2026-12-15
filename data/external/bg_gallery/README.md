# bg_gallery：背景替换素材图库 + 真实场景番茄叶片测试照

2026-12-15 整理。本目录已被 `.gitignore` 忽略（`data/external/*` 只有顶层 `data/external/README.md` 入库），
属于本地数据资产，不入库。所有图片均为 CC0 / CC BY / CC BY-SA 许可，来源、作者与许可链接见两个 manifest CSV。

## 目录结构

```
bg_gallery/
├── backgrounds/                  # 背景替换素材图库（60 张）
│   ├── field/bg_field_01..20.jpg     # 田间/菜地/温室/水培等户外或种植场景
│   ├── soil/bg_soil_01..20.jpg       # 裸土/翻耕土/龟裂土/盆栽土/堆肥等土壤场景
│   └── desktop/bg_desktop_01..20.jpg # 木桌面/木纹/旧木板/大理石/砧板等桌面场景
├── leaf_test/                    # 真实场景番茄叶片测试照（32 张，按背景场景分目录）
│   ├── field/lt_field_01..15_<Class>.jpg
│   ├── soil/lt_soil_01..10_<Class>.jpg
│   └── desktop/lt_desktop_01..07_<Class>.jpg
├── manifest_backgrounds.csv
├── manifest_leaf_test.csv
└── README.md
```

## 1. backgrounds/ — 背景替换素材图库（60 张：田间 20 / 土壤 20 / 桌面 20）

- 用途：给背景替换 / copy-paste 数据增强与三态诊断（背景替换）实验当背景池。
  只要求场景为田间、土壤、桌面，**不要求含番茄叶，不按病害类别分配**。
- 使用规则（与改进方案一致）：
  - 图库对六个类别**共享**，每次随机抽取背景，不得按类别绑定背景；
  - 这批图是**素材**，不是评测数据，没有类别标签；
  - 背景合成后的图不要与 PlantVillage 划分混用评估；定性对比只用 `leaf_test/` 或外部 PlantDoc。
- 多样性：麦田/稻田/菜地/温室/大棚/水培/地膜/杂草/草地；裸土/翻耕土/龟裂土/盆栽土/堆肥/培养土；
  木桌面/木纹/旧木板/大理石/砧板/风化木等。已剔除明显含人物、文字标牌、水印的候选。
- 许可：CC BY 51、CC BY-SA 5、CC0 4；来源 Flickr 58（经 Openverse API 检索）、Wikimedia Commons 2。
- 尺寸：以 1280px 长边缩略图转 JPEG(q=92) 保存（`bg_field_19` 为 2048×1536 原图）；每张原始页面/原图链接在 manifest 里。
- manifest 列：`id, category, rel_path, title, creator, license, license_version, license_url, source, landing_url, origin_url, width, height, bytes, sha256, attribution`
  - `license` 为机器可读标识（`by` / `by-sa` / `cc0`），`attribution` 为可粘贴的署名文本；
    再分发 CC BY / BY-SA 图片时需保留署名与许可链接，BY-SA 衍生图需同许可共享。

## 2. leaf_test/ — 真实场景番茄叶片测试照（32 张）

主体是番茄叶片，按画面主导背景分到 `field/`、`soil/`、`desktop/` 三个子目录，文件名带六分类标签：
`lt_{bg}_{nn}_{Class}.jpg`，`Class ∈ {Early_blight, Septoria_leaf_spot, Bacterial_spot, Late_blight, Leaf_Mold, healthy}`。

| 背景 | 张数 | Early_blight | Septoria_leaf_spot | Bacterial_spot | Late_blight | Leaf_Mold | healthy |
|---|---:|---:|---:|---:|---:|---:|---:|
| field | 15 | 3 | 3 | 1 | 3 | 2 | 3 |
| soil | 10 | 2 | 2 | 0 | 2 | 2 | 2 |
| desktop | 7 | 0 | 0 | 0 | 2 | 3 | 2 |
| **合计** | **32** | **5** | **5** | **1** | **7** | **7** | **7** |

- 来源：Wikimedia Commons 18、iNaturalist 14（均为 S3 原图，长边约 1012–2048px）。
- 许可：CC BY 15、CC BY-SA 13、CC0 4。manifest 里列了 `creator / license / license_url / landing_url / origin_url / attribution`。
- `label_confidence` / `label_source`（**不是**人工病理复核，只是来源可信度的记录）：
  - `high` 20：Commons 文件标题/分类明确为对应病害或健康叶（如 "Tomato septoria leaf spot 3025.jpg"、"Passalora fulva a1 (4).jpg"），或 iNat research grade；
  - `medium` 11：iNat `needs_id` 社区鉴定（多数来自番茄寄主明确的观测）；
  - `low` 1：`Bacterial_spot` 唯一一张（iNat obs 318314684，Xanthomonas vesicatoria，设施花园番茄叶，寄主未在描述中显式说明）。
- **已知缺口与限制**：
  - **Bacterial_spot 只有 1 张**。Wikimedia Commons、Openverse、iNaturalist 上均未找到其他许可清晰的"番茄细菌性斑点病叶片"照片
    （Commons/Openverse 的 bacterial spot 多为 Hibiscus、pepper 或 bacterial speck；iNat 的 Xanthomonas 观测基本是辣椒/果实/其他寄主）。
    该类别需要时请自行补拍，或将其视作 unknown/低置信样本，不要把定量结论建立在这 1 张上。
  - 标签来自来源页面的病害标注，**未经植保人员复核**；仅用于真实场景定性观察与"标签噪声"讨论，不作为精确指标的唯一依据。
  - `desktop/` 的叶片照主要是**离体叶片放在白纸/木板上**（公开图源里几乎没有"盆栽番茄放办公桌"这类 CC 图片），
    且集中在 Late_blight / Leaf_Mold / healthy；Early_blight、Septoria、Bacterial_spot 无桌面背景照。
  - `field/` 与 `soil/` 的归类按画面主导背景主观划分（例如土壤清晰可见的植株/落叶归 soil），便于后续分层统计。
- manifest 列：`id, label_6class, bg_category, rel_path, title, creator, license, license_version, license_url, source, landing_url, origin_url, width, height, bytes, sha256, attribution, label_confidence, label_source, notes`

## 3. 质控与查重（2026-12-15 校验）

- 92 张（60 + 32）全部可正常解码，尺寸/字节/SHA-256 与两个 manifest 完全一致，无未入表文件。
- 内部近重复：pHashing（`src.data.dedupe.phash`，hamming 距离 ≤ 8 视为近重复）在 92 张内 **0 对**。
- 与训练/外部测试集泄漏检查（同口径 `max_dist=8`，对照 `outputs/external/phash_cache_{pv,plantdoc}.csv`）：
  - 对 PlantVillage（9350 张）**0 命中**；
  - 对 PlantDoc（614 张）**0 命中**。
- 筛选时剔除的坑（记录备查）：
  - Commons `Late blight on tomato leaf (7871756748).jpg` 与 PlantDoc `Late_blight_on_tomato_leaf_(7871756748).jpg` 为同一张图（dist=0）；
  - Commons `Healthy tomato leaves (7871755330).jpg` 与 PlantDoc healthy `tomato-leaves.jpg` 为同一张图（dist=0）；
  - Commons `Tomate Blatt Brantfleck.jpg` 实为水滴灼伤（非生物性）而非 Septoria，已换成 Septoria 图；
  - Commons `Tomaat bladvlekkenziekte.jpg` 描述为 leaf mold，与 Septoria 标签不符，未选用。
- 外部定量测试集仍以 PlantDoc（`data/splits/external_plantdoc.csv`，613 行）为准；本目录 `leaf_test/` 仅作定性/真实场景补充。

## 4. 复现/更新提示

- 背景图库与叶片测试照的下载脚本与筛选中间产物为临时文件，已清理；重新维护时按 manifest 的
  `source + landing_url + origin_url` 可逐张回溯。
- 检索入口：Openverse API（`https://api.openverse.org/v1/images/`）、Wikimedia Commons API、
  iNaturalist API（`https://api.inaturalist.org/v1/observations`）。
- 若补充 Bacterial_spot 或新背景，追加文件后请重跑 pHash 对 `phash_cache_pv.csv` / `phash_cache_plantdoc.csv`
  的 ≤8 查重，避免把 PlantDoc/PlantVillage 的图混入。
