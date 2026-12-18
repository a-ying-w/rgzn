# 外部测试数据集（背景依赖改进实验）

本目录除 `bg_gallery/`（背景替换素材图库 + 真实场景番茄叶片测试照，92 张，约 34 MB，
已随仓库提交，见 `bg_gallery/README.md`）外，其余数据集只存图像，**不入库**（见 .gitignore）；
对外可见的元数据就是本 README、`bg_gallery/` 目录（含两个 manifest CSV），
以及后续生成到 `data/splits/` 的外部测试集 CSV。

## PlantDoc（主外部测试集）

- 来源：GitHub https://github.com/pratikkayal/PlantDoc-Dataset （master 分支），
  论文 https://arxiv.org/abs/1911.10317
- 互联网采集、真实场景、标签有噪声（"Tomato leaf" 健康类里混有病害叶），
  使用前需与 PlantVillage 训练集做感知哈希查重。
- 本仓库只取番茄与六分类共同类别（train/test 两个原始划分都取）：

  | 原始类目 | 对应我们类别 | 文件数(train+test) |
  |---|---|---|
  | Tomato Early blight leaf | Early_blight | 79 + 9 |
  | Tomato Septoria leaf spot | Septoria_leaf_spot | 140 + 11 |
  | Tomato leaf bacterial spot | Bacterial_spot | 101 + 9 |
  | Tomato leaf late blight | Late_blight | 101 + 10 |
  | Tomato mold leaf | Leaf_Mold | 85 + 6 |
  | Tomato leaf | healthy | 55 + 8 |

  共 614 个文件（2026-12-14 从 GitHub API 目录树统计，已全量下载并按
  git blob SHA-1 逐文件校验）。
  不取：mosaic virus / yellow virus / spider mites（不属于六分类）。

- **下载方式说明**（Windows 下已验证，614/614 校验通过）：
  1. `api.github.com` 的 git/trees 接口取目录树（每文件带 git blob SHA-1）；
  2. 文件内容走第三方加速镜像（`ghfast.top` / `gh-proxy.com`）8 线程下载；
     本机实测直连 GitHub（raw.githubusercontent / codeload / git pack）均被
     限速到约 25 KB/s，镜像约 400 KB/s；
  3. 每个文件落地后按目录树里的 blob SHA-1 校验（防镜像截断/错误内容）；
  4. 19 个文件名含 `?`（如 `IMG_1629.JPG?1507122477.jpg`，Windows 非法），
     本地把非法字符替换为 `_`（尾部哈希保留，不影响内容）。
  复现脚本见 `scripts/download_external_data.py plantdoc`。

## Bangladesh Tomato Leaf Dataset（补充外部测试集）

- 来源：Mendeley Data https://data.mendeley.com/datasets/bpfd9cns5g/2
  （DOI 10.17632/bpfd9cns5g.2，Version 2，2025-03-05，CC BY 4.0），
  论文 https://pmc.ncbi.nlm.nih.gov/articles/PMC12008584/
- 下载：`https://data.mendeley.com/public-api/zip/bpfd9cns5g/download/2`
  （46.7 MB 整包，SHA-256 = 677e32fad7fd3eb3e532e03c137bf570127b2448750d591a382650b9b8f426b1，
  2026-12-14 下载并校验一致；v1 同页 download/1）。
- 结构（v2 解压后）：

  ```
  TomatoLeafMulticlass (Raw Data)/images/                     731 个 jpg
  TomatoLeafMulticlass (Annotated)/{train,valid,test}/images  689 个 jpg（Roboflow 导出）
  TomatoLeafMulticlass (Annotated)/{train,valid,test}/labels  689 个 YOLO txt（病灶级框）
  ```

- **重要发现（与方案假设不同，使用前必读）**：
  1. "731 张"不是 731 张独立照片：文件名形如 `IMG_0210_JPG.rf.<hash>.jpg`，
     按 `IMG_XXXX` 归并后只有 **302 张唯一照片**，其余是 Roboflow 导出的
     增强/重复副本（14 对像素级完全相同，其余为增强变体）。
     外部测试集必须按 302 个唯一照片建，一个照片只取一份。
  2. 标注是**病灶级目标检测框**（一张图可含多个类别 id 的框），不是图像级分类标签。
     300 个有标注的照片中 106 个存在混杂类别 id。图像级标签需要定口径
     （纯净子集 / 多数投票），并记录歧义比例。
  3. 类别 id(0-6) 与类名的对应关系**无法从公开产物恢复**：导出包缺 data.yaml；
     论文 Table 1 的各类数量（325/254/202/194/233/213/200，共 1621）与 v2 导出
     （2278 框，分布形状相反）对不上；v1 包（70.75 MB，多一个 "Annotated &
     Augmented"）同样没有按类文件夹、没有 yaml；作者的 Roboflow 项目未公开。
  4. 标注一致性本身不过关：论文 Fig 1 里同一照片的不同副本，一份被标 "Healthy"
     整叶框、另一份标 "black spot" 小斑框。**结论：本数据集不参与定量评测**
     （不进入外部 Macro-F1），只作域移位/背景依赖的定性可视化素材；
     302 张唯一照片仍可用于预测分布的定性观察。
  5. 类目与我们的六分类不完全重合：Early Blight / Late Blight / Leaf Mold /
     Bacterial Spot 疑似对应（映射不可靠，仅作示意）；**Black Spot、Target Spot
     无对应类，不能映射为 Septoria**；本数据集**没有 Septoria**。
  6. 采集为手机实拍（田间背景），属于真实场景外部数据。

## 外部测试集生成与查重（2026-12-14）

- 外部测试 CSV：`data/splits/external_plantdoc.csv`（613 行，列与 PV 划分一致
  `path,class_name,group_id`，root 指向本目录 `plantdoc/raw/`）。由
  `scripts/external_overlap.py` 生成（复用 `src/data/dedupe.py`，max_dist=8，
  与 PV 建划分同口径）。
- 跨集查重（PlantDoc 614 × PV 9350）：仅 1 张 PlantDoc 图与 PV 近重复——
  `train/Tomato leaf late blight/TomatoLateBlightTop.jpg` 与 PV val 的
  Late_blight 图 hamming 距离 6（另 2 条 dist=8 是同一张图的误配），已从
  CSV 剔除 → 613 行。其余 613 张与 PlantVillage 无近重复，外部评测无泄漏。
- PlantDoc 内部查重：23 个近似对（≤8），归并为 17 个多成员组（group_id 已标）。
  其中 **6 对跨类 dist=0（同一张图同时出现在两个类）**，是标签噪声的直接
  证据，例如：`b54d0e40...garden-guide...jpg`（Early_blight）与
  `b54d0e40....jpg`（Septoria_leaf_spot）；`tomato_V8.jpg` 在 Septoria
  train 与 Bacterial_spot test 各一份；`early-blight-septoria-ls-fig-3.jpg`
  在 Septoria 的 train 和 test 各一份（同名同图）。明细见
  `outputs/external/plantdoc_internal_pairs.csv`。
  用法约定：外部评测按整集算 Macro-F1 即可（train/test 都是测试集），
  group_id 用于需要去重的敏感性分析。
- 人工标签抽查：分层抽 102 张（每类 17 张，`scripts/spot_check_plantdoc.py`
  生成拼图到 `outputs/external/spotcheck/`，不入库）。主观评估约 10–15% 存疑：
  主要是图库示意图/信息图混入（Early_blight、Tomato leaf 健康类较多），
  Leaf_Mold 类中有数张疑似 late blight / 营养缺素；与"PlantDoc 标签有噪声，
  外部指标只用于相对比较、不追求绝对值"的口径一致。

## bg_gallery（背景替换素材图库 + 真实场景番茄叶片测试照，2026-12-15，已入库）

详见 `bg_gallery/README.md`，两个 manifest 均带来源 URL、作者、许可与署名文本。

- `bg_gallery/backgrounds/`：背景替换素材 60 张，`field` / `soil` / `desktop` 各 20 张；
  来源 Flickr 58（Openverse 检索）+ Wikimedia Commons 2；许可 CC BY 51 / BY-SA 5 / CC0 4。
  用途是 copy-paste 背景替换与三态诊断（背景替换）实验的背景池：六类共享、随机抽取背景、
  不按类别分配；无类别标签，不属于评测数据。
- `bg_gallery/leaf_test/`：真实场景番茄叶片测试照 32 张，按主导背景分 `field` 15 / `soil` 10 /
  `desktop` 7；文件名带六分类标签：Early_blight 5、Septoria_leaf_spot 5、Bacterial_spot 1、
  Late_blight 7、Leaf_Mold 7、healthy 7。来源 Wikimedia Commons 18 + iNaturalist 14；
  许可 CC BY 15 / BY-SA 13 / CC0 4。
- 已知缺口与口径：**Bacterial_spot 仅 1 张**（CC 图源里没有更多番茄细菌性斑点病叶片）；
  标签来自 Commons 标题/分类或 iNaturalist 社区鉴定（high 20 / medium 11 / low 1），未经植保人工复核；
  `desktop/` 主要是离体叶片放在白纸/木板上拍的。`leaf_test/` 只用于真实场景定性观察与标签噪声讨论，
  **不参与外部定量指标**——定量外部评测仍只认 `data/splits/external_plantdoc.csv`（613 行）。
- 质控（2026-12-15）：92 张全部可解码、与 manifest 尺寸/SHA-256 一致；内部 pHash 近重复（≤8）
  0 对；与 PlantVillage（9350 张）及 PlantDoc（614 张）phash 缓存查重（max_dist=8）均 0 命中。
  筛选时剔除了 2 张与 PlantDoc 完全相同的 Commons 图（`Late blight on tomato leaf (7871756748).jpg`、
  `Healthy tomato leaves (7871755330).jpg`），以及 1 张实为水滴灼伤的 `Tomate Blatt Brantfleck.jpg`。

## 外部基线结果（2026-12-15，D 跑）

评测脚本：`src/eval.py`（唯一评测入口；直接读 `data/splits/external_plantdoc.csv` 与 `plantdoc/raw/`，
不改 `results/results.csv`，输出 `eval.json` + 逐图 `predictions.csv`，并记录 ckpt 与 CSV 的 SHA-256）。
原 D 侧 `scripts/eval_external.py` 已废弃删除（此前与统一入口 613/613 路径核对逐位一致，避免两套实现口径分叉）。
产物写到 `runs/<run_name>/{eval.json, predictions.csv}`；D 侧 `outputs/external/eval/summary.csv` 为旧脚本汇总
（`runs/` 与 `outputs/` 均不入库）。

```
python -m src.eval \
    --config configs/e1_resnet18_ft.yaml \
    --ckpt runs/e1b_resnet18_ft_r100_s42/best.pth \
    --split-csv data/splits/external_plantdoc.csv \
    --data-root data/external/plantdoc/raw \
    --run-name e1b_resnet18_ft_r100_s42_eval_external_plantdoc_clean \
    --exp-id e1b --model-name E1B --no-append
```

PlantDoc 613 张上的 clean 外部基线（PV test 为同一 ckpt 在 PlantVillage test 1403 张上的同入口复测）：

| 模型 | ckpt SHA-256（前 12 位） | PV test Acc / Macro-F1 | PlantDoc Acc | PlantDoc Macro-F1 | Macro-Recall | Loss |
|---|---|---|---|---|---|---|
| e1b（basic 增强） | `2600fb1c44dd` | 0.9957 / 0.9953 | 0.2887 | 0.1997 | 0.2793 | 2.2295 |
| e2c（strong 增强） | `a6a0c248f44a` | 0.9943 / 0.9928 | 0.3018 | 0.2099 | 0.2872 | 2.1521 |

注：`results.csv` 里由 B 机器训练记录的 e2c 行为 0.9929 / 0.9913，与本地 ckpt
`runs/e2c_resnet18_ft_r100_s42/best.pth` 的复测值 0.9943 / 0.9928 不一致（两份训练产物）；
外部基线用的是本地 ckpt，PV 对照以同权重复测值为准。e2c 权重已上传 Release `v1.0-e2c`
（资产 `e2c_resnet18_ft_r100_s42_best.pth`，SHA-256 相同）供 A 独立复核。e1b 权重与 Release `v1.0-e1b`
一致（SHA-256 相同），A 用统一入口复测 PV color 为 0.995723 / 0.995317，与上表一致；
PV segmented 统一口径采用 A 的复测值 0.682823 / 0.655573（D 本地同命令为 0.683535 / 0.657136，
历史 `results.csv` e4a 行 0.6571 为旧权重/非确定性评测，后续对比统一用 0.6556）。

各类 F1（PlantDoc）：

| 类别 | support | e1b | e2c |
|---|---|---|---|
| Bacterial_spot | 110 | 0.0160 | 0.0488 |
| Early_blight | 88 | 0.3238 | 0.3345 |
| Late_blight | 110 | 0.4558 | 0.4220 |
| Leaf_Mold | 91 | 0.0588 | 0.1042 |
| Septoria_leaf_spot | 151 | 0.3439 | 0.3188 |
| healthy | 63 | 0.0000（0/63） | 0.0312（1/63） |

要点：
- PV test → PlantDoc 断崖约 −78～−80 点 Macro-F1（e1b −79.56、e2c −78.29），
  直接印证"背景依赖是首要局限"；
  C 组模型的外部提升以此基线为准（成功口径：PlantDoc Macro-F1 ≥ +5 点且 PV 干净集跌幅 ≤ 1 点）。
- e2c 比 e1b 仅高 1.0 点（0.2099 vs 0.1997），强增强没有解决跨域问题。
- 错判集中在健康/细菌性斑点被吞进 Late_blight / Early_blight
  （e1b：healthy→Late_blight 36/63、Bacterial_spot→Early_blight 75/110；
  e2c：healthy→Late_blight 48/63、Bacterial_spot→Late_blight 48/110），
  Septoria 与 Leaf_Mold 也大量混入 Early_blight / Late_blight。
- 外部指标只作相对比较（PlantDoc 有约 10–15% 标签噪声，见上节抽查）。

## 不采用的数据集

- Tomato Leaf Disease Classification Dataset（10,581 张，GitHub
  ai-agriculture-circuits-and-systems/tomato_leaf_disease）：核实为 PlantVillage
  重打包/重采样（256×256、类别/数量与 PV 番茄子集一致、"Original dataset: TBD"），
  不能作外部泛化测试，已排除。

## 口径约定

- 定量外部评测只有 PlantDoc 一个集合：固定使用 `data/splits/external_plantdoc.csv`
  （613 行，已完成 PV 跨集查重剔除与内部去重标注），按共同类别算 Macro-F1；
  孟加拉数据集不参与定量指标（原因见上），也不与 PlantVillage 混算六分类整体精度。
- 外部集与 PlantVillage 训练/验证/测试集的感知哈希查重、以及外部集内部查重
  均已完成（结果见上节）；后续若增删数据需重跑 `scripts/external_overlap.py`。
