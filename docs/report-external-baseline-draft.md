# 背景依赖外部基线素材稿（D 整理，2026-12-16；2026-12-17 按 A 复核口径更新）

> 对应"降低背景依赖"改进实验（方案 v2.3）。供报告/答辩材料直接取用；数字来源
> `data/external/README.md` 与 `outputs/external/eval/`。

## 1. 动机与口径

- 答辩已定口径：背景依赖是首要局限（color → segmented 跌幅 33.8 点）。改进实验要回答的是：
  **模型在真实场景（复杂背景）下究竟有多差，改善背景利用后能拉回多少。**
- 外部定量只用一个集合：PlantDoc 番茄六类 613 张（已剔除 1 张与 PlantVillage val 近重复的图；
  内部 23 个近似对归 17 组，其中 6 对跨类同图，`group_id` 已标注）。
- 孟加拉数据集（302 张唯一照片）标签口径无法恢复，只作定性素材，不计指标。
- 口径约定：PlantDoc 标签抽查约 10–15% 存疑，**绝对值不做真值解读，外部指标只用于相对比较**；
  成功标准写死为：C 组（背景替换）相对 E1B 在 PlantDoc 上 Macro-F1 ≥ +5 点，且 PV color 干净集跌幅 ≤ 1 点
  （补充：≥3 点且三态诊断方向一致可判"方向有效（未达 5 点目标）"）。

## 2. 评测设置

- 权重：
  - E1B `runs/e1b_resnet18_ft_r100_s42/best.pth`（SHA-256 `2600fb1c44dd…`，与 Release `v1.0-e1b` 一致，epoch 13）
  - E2C `runs/e2c_resnet18_ft_r100_s42/best.pth`（SHA-256 `a6a0c248f44a…`，epoch 8；已上传 Release
    [`v1.0-e2c`](https://github.com/a-ying-w/rgzn/releases/tag/v1.0-e2c) 资产 `e2c_resnet18_ft_r100_s42_best.pth`，
    GitHub 返回 digest 与本地 SHA-256 一致）
- 变换：ImageNet 归一化，Resize 256 → CenterCrop 224；CPU 推理。
- 三套定量（A 统一口径）：PV color（`data/splits/test.csv` + `color/`）、
  PV segmented（同 CSV + `--set data.variant=segmented`，`segmented/`）、
  PlantDoc（`--split-csv data/splits/external_plantdoc.csv --data-root data/external/plantdoc/raw`）。
- 入口：`src/eval.py --no-append`（唯一评测入口）；D 原 `scripts/eval_external.py` 已废弃删除
  （此前与统一入口 613/613 路径核对逐位一致，保留两套并行实现易口径分叉）。
- 产物：`runs/<run>_eval_external_plantdoc_clean/{eval.json, predictions.csv}`（外部）、
  `runs/<run>_eval_segmented_clean/{eval.json, predictions.csv}`（PV segmented）；
  CSV 含逐图六类置信度与 `group_id`，`eval.json` 记录 ckpt 与 CSV 的 SHA-256。

## 3. 结果

### 3.1 总体（三套定量，clean）

| 模型 | PV color Acc / Macro-F1 | PV segmented Acc / Macro-F1 | PlantDoc Acc / Macro-F1 |
|---|---|---|---|
| E1B（basic 增强） | 0.9957 / 0.9953 | 0.6828 / 0.6556 | 0.2887 / 0.1997 |
| E2C（strong 增强） | 0.9943 / 0.9928 | **0.9408 / 0.9364** | 0.3018 / 0.2099 |

- E1B 从 PV color 到 PlantDoc：Acc 下降 70.70 点、Macro-F1 下降 79.56 点；
  E2C：Acc 下降 69.25 点、Macro-F1 下降 78.29 点。**跨域断崖约 −79 点。**
- **PV color → PV segmented 跌幅**：E1B Acc −31.29 点 / Macro-F1 −33.97 点（统一口径，与答辩口径 −33.8 同量级）；
  E2C 仅 Acc −5.35 点 / Macro-F1 −5.64 点——
  强增强（RandAugment + RandomErasing）大幅缓解了"合成去背景图"上的退化
  （E2C segmented 逐类 recall 最低 Leaf_Mold 0.867；E1B segmented 上 healthy 0.238 / Leaf_Mold 0.266）。
- **但 E2C 相对 E1B 在真实场景 PlantDoc 上仅 +1.02 点 Macro-F1（+1.31 点 Acc）**：
  "PV segmented 跌得少 ≠ 真实场景可用"，强增强没有解决背景依赖，两种配方在真实场景都只有约
  20% Macro-F1。外部基线约 0.20，C 组目标（≥ +5 点，约 ≥ 0.25）以此为准。
- 平凡基线参照（仅用标签计算，不涉及模型）：PlantDoc 613 张上均匀随机预测 Macro-F1 ≈ 0.164
  （6 类期望 1/6 ≈ 0.167）、Accuracy ≈ 0.167；多数类（Septoria 151/613）全猜它
  Acc 0.246 / Macro-F1 0.066。E1B/E2C 的 Macro-F1 0.20/0.21 仅略高于随机水平
  （约 +3～+4 点），说明模型在真实背景上基本没有可用的判别信息。
- 注：E1B PV segmented 统一口径采用 A 的复测值 `0.682823 / 0.655573`（Release 验收权重 + 确定性评测）；
  D 本地同命令复测为 `0.683535 / 0.657136`（与历史 e4a 行 0.6571 一致），差约 0.15 点（约 1 张图）。
  `results.csv` 按只追加原则不改、历史 e4a 行保留；后续 A/B/C 对比统一用 `0.6556`。
  E2C 权重已上传 Release `v1.0-e2c`（SHA-256 `a6a0c248…`），A 已独立复跑：
  PV color `0.9943 / 0.9928`、PlantDoc `0.3018 / 0.2099` 与 D 一致；PV segmented 统一采用 A 值
  `0.940841 / 0.936416`（D 本地同权重为 `0.940128 / 0.935788`，差约 0.07 点/约 1 张图）。
  `results.csv` 中 e2c 行的 0.9929 / 0.9913 来自另一份训练产物（B 机器），不是同一权重，报告中不混用。

### 3.2 逐类 F1（PlantDoc 613）

| 类别 | support | E1B | E2C |
|---|---:|---:|---:|
| Bacterial_spot | 110 | 0.0160 | 0.0488 |
| Early_blight | 88 | 0.3238 | 0.3345 |
| Late_blight | 110 | 0.4558 | 0.4220 |
| Leaf_Mold | 91 | 0.0588 | 0.1042 |
| Septoria_leaf_spot | 151 | 0.3439 | 0.3188 |
| healthy | 63 | 0.0000（0/63） | 0.0312（1/63） |

### 3.3 错判结构

- healthy、Bacterial_spot 几乎整体被判成病害（主要流向 Late_blight / Early_blight）：
  E1B：healthy→Late_blight 36/63、Bacterial_spot→Early_blight 75/110；
  E2C：healthy→Late_blight 48/63、Bacterial_spot→Late_blight 48/110。
- Septoria、Leaf_Mold 也大量混入 Early_blight / Late_blight；
  E1B 最典型错判：Septoria→Early_blight 99/151、Leaf_Mold→Late_blight 54/91。
- 解读：PV 上靠"干净背景下的病斑颜色/纹理"区分，换到真实背景后健康叶与病叶的
  全局统计不再可分，模型向先验大类坍缩。此即后续 C 组（背景替换 p=0.5）要攻击的点。

### 3.4 真实场景叶片照定性（leaf_test 32 张，原图，不计定量）

| 模型 | N | Acc | Macro-F1 | 分背景 Acc（field / soil / desktop） |
|---|---:|---:|---:|---|
| E1B | 32 | 0.3125 | 0.2900 | 0.333 / 0.400 / 0.143 |
| E2C | 32 | 0.3438 | 0.2192 | 0.333 / 0.300 / 0.429 |

- 数据：`data/external/bg_gallery/leaf_test/` 32 张（field 15 / soil 10 / desktop 7），
  标签来自 Commons/iNat 元数据、未经植保复核，Bacterial_spot 仅 1 张（low）；只作定性，不计入定量指标。
- 预测严重向 Early_blight / Late_blight 坍缩：E1B 预测分布 EB 17 / LB 11 / Bact 2 / Septoria 2
  （Leaf_Mold、healthy 均 0）；E2C LB 18 / EB 12 / healthy 2（其余 0）。
  healthy 7 张：E1B 0 中、E2C 2 中；Leaf_Mold 7 张两者全错；Septoria 5 张 E1B 1 中、E2C 0 中。
- 置信度：错答平均置信度不低于答对（E1B 0.692 vs 0.659；E2C 0.678 vs 0.615），
  真实场景下模型过自信，不能靠置信度阈值过滤错例。
- 与 PlantDoc 方向一致（真实场景 0.2–0.3、流向 EB/LB），作为定性佐证（样本小、标签有噪声）。
- **补充：孟加拉 302 张唯一照片（田间手机实拍，无可用标签，仅看预测分布）**：
  E1B 预测 Late_blight 237（78.5%）/ Early_blight 58（19.2%）/ Septoria 7（2.3%），
  healthy、Leaf_Mold、Bacterial_spot 均为 0；E2C 预测 Late_blight 273（90.4%）/
  Early_blight 29（9.6%），其余全 0。平均最大置信度 E1B 0.743、E2C 0.821
  （≥0.9 占比 14.9% / 30.5%）。无真值标签不算准确率，只作预测坍缩与过自信的定性佐证；
  731 个 jpg 按 `IMG_XXXX` 归并取 302 张唯一照片（各取 1 份），
  明细见 `outputs/external/eval/bangladesh302_diag.md`。

## 4. 需同时说明的局限

1. PlantDoc 标签有噪声（10–15% 抽查存疑、6 对跨类同图、图库示意图混入），
   绝对值不能当无噪声真值；本表只用于模型间相对比较与 C 组前后对比。
2. E2C 的 PV test 用本地 ckpt 复测为 0.9943 / 0.9928；`results.csv` 中 e2c 行的
   0.9929 / 0.9913 来自另一份训练产物（B 机器），不是同一权重，报告中不混用。
   E2C 权重已上传 Release `v1.0-e2c`（SHA-256 `a6a0c248…`），A 已完成独立复跑
   （PV color / PlantDoc 与 D 一致；PV segmented 统一采用 A 值 `0.9408 / 0.9364`）。
3. 外部定量只有 PlantDoc 一个集合；孟加拉集仅定性、不计指标；leaf_test 32 张只作定性。
4. 改进结果（C 组 e5a / 三态诊断）已由 A 用 Release 权重与三态产物独立复跑（见 5.5 节），
   三套定量与三态六个数字均与 C 报告值逐位一致，判定"成功达标"；缺陷见 5.3 节。

## 5. C 组（e5a）与三态诊断（A 已独立复跑验收）

**成功口径（v2.3）**：C 组 e5a 相对 E1B：PlantDoc Macro-F1 提升 ≥ +5 点（约 ≥ 0.25），
且 PV color 干净集跌幅 ≤ 1 点。补充判定（A 确认）：提升 ≥ 3 但未达 5 点、且三态诊断方向一致 →
"方向有效（未达 5 点目标）"；不混写为"成功达标"，也不据此判失败。

**结果来源（C 在 Issue #27 报告，2026-12-18）**：e5a 权重 `runs/e5a_resnet18_ft_r100_s42/best.pth`
（best_epoch=13，SHA-256 `1b4ce150069ea3846beb141b9076f5a4b702b00b2040035c09f5100e71f35ab4`）；
配方为 E1B + 背景替换 p=0.5；基线统一用官方 Release `v1.0-e1b` 权重
（`2600fb1c44dd…`，PlantDoc Macro-F1 0.1997）。**切勿混用早期"本地重训 E1B 作基线"的数字**
（那组 PlantDoc 提升为 +4.29 点，不达 5 点）。

表 5-1 e5a 三套定量（C 报告，A 独立复跑逐位一致）

| 模型 | PV color Acc / F1 | PV segmented Acc / F1 | PlantDoc Acc / F1 | PlantDoc 提升（点） | PV color 跌幅（点） | 判定 |
|---|---|---|---|---|---|---|
| E1B（基线） | 0.9957 / 0.9953 | 0.6828 / 0.6556 | 0.2887 / 0.1997 | — | — | — |
| E2C（对照） | 0.9943 / 0.9928 | 0.9408 / 0.9364 | 0.3018 / 0.2099 | +1.02 | −0.25（F1） | 未达标 |
| e5a（C 组） | 0.9943 / 0.9943 | 0.9337 / 0.9294 | 0.3573 / 0.2608 | +6.11 | −0.10（F1） | **成功达标（A 已独立复跑验收）** |

表 5-2 三态诊断（test，1403 × 3；A 独立复跑，与 C 报告值逐位一致）

| 模型 | normal Acc / F1 | foreground Acc / F1 | background Acc / F1 | 说明 |
|---|---|---|---|---|
| E1B | 0.9957 / 0.9953 | 0.9081 / 0.8997 | 0.3920 / 0.2977 | |
| E2C | 待填 | 待填 | 待填 | PV segmented 0.9408/0.9364 可作 foreground 参照（A 已复核） |
| e5a | 0.9943 / 0.9943 | 0.9879 / 0.9871 | 0.5025 / 0.4136 | |

- 三态 CSV 约定（B 的 `scripts/build_tri_state.py`，PR #35 已合入 main）：产物在
  `data/work/tri_state/{normal,foreground,background}/<split>/<class>/...`，清单
  `data/work/tri_state/{condition}_{split}.csv`（列 `path,class_name,group_id`，
  三份各 1403 行、按 `group_id` 一一对应），`manifest.csv` 含 `group_id` 与 mask/out_path；
  脚本自带缺图/缺 mask 的完整性校验。C 已在 Issue #27 给出复现命令。
- **三态解释的 caveat（A 审核指出，必须保留）**：不能写成"三个方向都一致"。
  foreground Acc/F1 0.9081/0.8997 → 0.9879/0.9871（+7.98 点 Acc）是降低背景依赖的正向证据；
  但 background Acc/F1 从 0.3920/0.2977 升至 0.5025/0.4136，**不能解释为"背景依赖减弱"**——
  背景单独输入更能预测真实标签，可能意味着背景仍含更多类别线索。该项的预测类别分布、
  置信度/熵及 normal→background 翻转统计见 5.4 节，结论仍保留 caveat。
- 现阶段：表 5-1 / 表 5-2 数字已由 A 用 Release `v1.0-e5a` + `v1.0-tristate` 独立复跑确认（见 5.5 节）。
  PV segmented 与 foreground 的提升方向一致，但 background 项不能单独作为"背景依赖减弱"的证据。

### 5.3 e5a 局限（C 在 Issue #27 声明，写报告时保留）

- 名义 p=0.5，但 train 有 588/6544（8.99%）fallback 样本不参与替换，**实际替换率约 45.5%**；
  fallback 集中于 Late blight（26.9%），是 u2net 对大面积枯死组织的固有局限。
- 三态图只跑了 test 集，val 未跑。
- 孟加拉外部集无可用标签，只作定性，不进指标。
- PlantDoc 标签 10–15% 抽查存疑，绝对值不做真值解读，只做相对比较。

### 5.1 E5 实施核验备注（2026-12-16，D）

- B 交付 `masks_e5.zip`（9350 张二值 mask：train 6544 / val 1403 / test 1403）与
  `mask_qc.csv`（9350 行，mask 列为相对仓库根路径，需在仓库根目录运行/训练）；
  `scripts/build_masks.py` 已随 PR #32 合入 main。
- 启动校验口径澄清：`src/data/bg_replace.py` 的 95% 检查是 `train.csv` 的 path
  在 `mask_qc.csv` 中的**覆盖率**（`no_entry > 5%` 才报错），不是可替换率；
  B 每张图都有 mask（覆盖率 100%）可直接通过，**不需要降阈值或给 Late blight 设例外**。
  `fallback=1` 样本按设计跳过替换、保留原图。
- 正式 `mask_qc.csv` 已与 D 按交付 PNG 反算（`(mask>0).mean()`，与 `build_masks.py`
  同公式）逐条核对一致（9350 行 path 集合相等、0 缺 mask、0 err、`fg_ratio`/`fallback`
  完全一致）：整体 fallback 9.22%（862/9350），train 8.99%（588/6544），
  train 可替换 5956/6544 = 91.0%；train 分病种 fallback：Late blight 26.9%、
  Leaf Mold 11.6%、Septoria 8.2%、healthy 2.3%、Bacterial_spot 1.1%、Early_blight 1.1%。
  （B 先前口头的 Late blight 约 32% / Septoria 13% 是 retry 前旧值，报告以最终版为准。）
- 对实验的含义：名义 `prob=0.5` 下 train 实际替换率约 45.5%，Late blight 约 36.5%；
  fallback 集中于 Late blight 是 u2net 对大面积枯死组织的固有局限，需写入局限讨论。
  `BackgroundReplacer` 用正式 qc + 交付 mask 的初始化、可替换样本合成、fallback
  原样返回均已实测通过（`data/work/` 就地布局）。
- `scripts/eval_bg_exp.py` 已备好：e5a 权重出来后一条命令依次跑 PV color / PV segmented /
  PlantDoc 三套定量（`--no-append`），自动对照 E1B 基线输出表 5-1 行与成功口径判定。
- 端到端冒烟：在 `data/work/` 放好 mask + qc（与正式 qc 逐条一致）后，用
  `configs/e5a_bg_replace.yaml` 跑 1 epoch 小样本（train 12 / val 1403 / test 1403，
  `--no-append`）完整通过（exit 0，`runs/_smoke_e5a/`，已清理），
  确认 C 解压 mask + 放 qc 后可直接开训。

### 5.2 评测口径同步（2026-12-17，A 在 Issue #27 回复后）

- **唯一评测入口**：外部评测统一走 `src/eval.py --split-csv ... --no-append`（导出 `eval.json` + 逐图
  `predictions.csv`，记录 ckpt 与 CSV 的 SHA-256）；`scripts/eval_external.py` 已废弃删除。
- **E1B 三套基线已由 A 用统一入口复核**：PV color `0.995723 / 0.995317`、PV segmented `0.682823 / 0.655573`、
  PlantDoc `0.288744 / 0.199721`；表 5-1 E1B segmented 已改为 `0.6828 / 0.6556`（与 D 本地 `0.6835 / 0.6571`
  差约 0.15 点/约 1 张图；`results.csv` 历史 e4a 行不动，后续对比统一用 `0.6556`）。
- **队友进展（2026-12-18）**：B 的 `scripts/build_tri_state.py`（含三态 CSV、`group_id` 与完整性校验，
  PR #35）、C 的 e5a 结果 + 随机性修复（PR #36）与 D 的五/六章及口径收尾（PR #37，merge `e699911`）
  均已合入 main。A 审核的三项必须修正：
  ① 三态 split × condition CSV 与数量校验 → PR #35 已补；② `num_workers=0` 主进程 `random.seed`
  → PR #36 已补；③ 三态解释 caveat 与补充诊断（见 5.1 节 caveat）→ D 已补，见 5.4 节。
- **A 已独立复核 E2C（2026-12-18）**：Release `v1.0-e2c` 权重下载校验 SHA-256 与 digest 一致；
  PV color `0.994298 / 0.992807`、PlantDoc `0.301794 / 0.209923` 与 D 一致；PV segmented 统一采用
  A 复测值 `0.940841 / 0.936416`（D 本地 `0.940128 / 0.935788`，差约 1 张图），E2C 的
  PV color → PV segmented 跌幅改为 Acc −5.35 点 / Macro-F1 −5.64 点；判定仍为“未达标”。
- **D 侧共享（2026-12-18）**：E2C `best.pth` 已上传 Release
  [`v1.0-e2c`](https://github.com/a-ying-w/rgzn/releases/tag/v1.0-e2c)（资产
  `e2c_resnet18_ft_r100_s42_best.pth`，SHA-256 `a6a0c248…`，GitHub 返回 digest 与本地一致）。
- **C 已共享两项验收输入（2026-12-19）**：Release
  [`v1.0-e5a`](https://github.com/a-ying-w/rgzn/releases/tag/v1.0-e5a)（`e5a_resnet18_ft_r100_s42_best.pth`，
  SHA-256 `1b4ce150…`）与 [`v1.0-tristate`](https://github.com/a-ying-w/rgzn/releases/tag/v1.0-tristate)
  （`tristate_test.zip`，SHA-256 `fc3ad9ad…`，含 test 三态图 4209 张、`manifest.csv` 与三份 CSV）；
  D 已下载校验（SHA-256 与 Release digest 一致），用统一入口重跑三态并补 5.4 节诊断。
- **验收阻塞项：无**。A 已于 2026-12-19 用 `v1.0-e5a` + `v1.0-tristate`
  完成 e5a 三套定量与 E1B/e5a 三态独立复跑，结论见 5.5 节；e5a 判定为“成功达标”。

### 5.4 三态补充诊断（D，2026-12-19；对应 A 审核第 ③ 项）

针对 A 指出的“不能只比较 Acc、不能写成背景依赖减弱”，D 用 C 共享的 `v1.0-e5a` 权重与
`v1.0-tristate`（SHA-256 均已校验）在统一入口 `src.eval --no-append` 上重跑 E1B / e5a ×
normal / foreground / background（test 1403×3），并用 `scripts/tri_state_diag.py` 统计预测类别分布、
置信度/熵与 normal→background 翻转。下表数字已按 A 的独立复跑值统一（A 与 C 报告值逐位一致；
D 本地 background 行曾差约 1 张图：E1B `0.2976`、e5a `0.5032 / 0.4140`，以 A 值为最终口径）。

表 5-3 三态置信度 / 熵（置信度 = softmax 最大概率；熵 = 六类 softmax 香农熵，bit；归一化熵 = H / log2(6)）

| 模型 | 状态 | Acc / Macro-F1 | 平均置信度 | 平均熵（bit） | 归一化熵 | 置信度 ≥0.9 | 答对 / 答错平均置信 |
|---|---|---:|---:|---:|---:|---:|---:|
| E1B | normal | 0.9957 / 0.9953 | 0.9146 | 0.588 | 0.227 | 80.1% | 0.9159 / 0.6158 |
| E1B | foreground | 0.9081 / 0.8997 | 0.7023 | 1.342 | 0.519 | 13.3% | 0.7257 / 0.4708 |
| E1B | background | 0.3920 / 0.2977 | 0.4767 | 1.994 | 0.771 | 0.9% | 0.5297 / 0.4425 |
| e5a | normal | 0.9943 / 0.9943 | 0.9100 | 0.606 | 0.234 | 77.8% | 0.9122 / 0.5291 |
| e5a | foreground | 0.9879 / 0.9871 | 0.8878 | 0.705 | 0.273 | 58.9% | 0.8918 / 0.5606 |
| e5a | background | 0.5025 / 0.4136 | 0.3505 | 2.300 | 0.890 | 0.0% | 0.3804 / 0.3204 |

表 5-4 预测类别分布（数量 / 占比，N=1403；列名省略 `Tomato___` 前缀）

| 模型 | 状态 | Bacterial_spot | Early_blight | Late_blight | Leaf_Mold | Septoria_leaf_spot | healthy |
|---|---|---:|---:|---:|---:|---:|---:|
| E1B | normal | 318 / 22.7% | 151 / 10.8% | 286 / 20.4% | 142 / 10.1% | 267 / 19.0% | 239 / 17.0% |
| E1B | foreground | 321 / 22.9% | 166 / 11.8% | 388 / 27.7% | 100 / 7.1% | 254 / 18.1% | 174 / 12.4% |
| E1B | background | 34 / 2.4% | 39 / 2.8% | 592 / 42.2% | 31 / 2.2% | 693 / 49.4% | 14 / 1.0% |
| e5a | normal | 320 / 22.8% | 150 / 10.7% | 285 / 20.3% | 143 / 10.2% | 266 / 19.0% | 239 / 17.0% |
| e5a | foreground | 319 / 22.7% | 148 / 10.5% | 289 / 20.6% | 140 / 10.0% | 268 / 19.1% | 239 / 17.0% |
| e5a | background | 401 / 28.6% | 149 / 10.6% | 431 / 30.7% | 1 / 0.1% | 219 / 15.6% | 202 / 14.4% |

表 5-5 normal→background 翻转统计（按图片 key 对齐，N=1403）

| 模型 | 预测变化 | 变化率 | 都不变且都对 | 对→错 | 错→对 | 前后都错 | normal→foreground 变化 |
|---|---:|---:|---:|---:|---:|---:|---:|
| E1B | 853 | 60.80% | 548 | 849 | 2 | 4 | 127（9.05%） |
| e5a | 701 | 49.96% | 702 | 693 | 3 | 5 | 9（0.64%） |

- 转移矩阵摘要：E1B 的 background 预测坍缩到 Septoria（693，49.4%）与 Late_blight（592，42.2%），
  两者合计 91.6%，healthy 仅 14（1.0%）、Bacterial_spot 34（2.4%）；e5a background 分布更分散
  （Bacterial_spot 401 / 28.6%、Late_blight 431 / 30.7%、healthy 202 / 14.4%、Septoria 219 / 15.6%、
  Early_blight 149 / 10.6%），但 **Leaf_Mold 仅 1 张（0.1%）**，仍明显偏斜。完整转移矩阵与
  逐类 recall 见 `outputs/external/eval/tri_state_diag.md`。
- 解读（按 A 口径，**不能写成“背景依赖减弱”或“三态方向一致”**）：
  1. **正向证据**：e5a foreground 从 `0.9081 / 0.8997` 升到 `0.9879 / 0.9871`，normal→foreground
     仅 9 张翻转（E1B 127 张）；normal→background 翻转从 853（60.80%）降到 701（49.96%），
     说明背景依赖确实被削弱。
  2. **保留项**：e5a 在 background-only 上 Acc 仍从 0.3920 升至 0.5025（远高于随机 ≈0.167），
     且预测分布仍偏向 Late_blight / Bacterial_spot，背景单独输入仍含类别线索。与此同时 e5a 在
     background-only 上平均置信度更低（0.3505 vs E1B 0.4767）、熵更高（2.300 vs 1.994 bit，
     归一化熵 0.890、置信度 ≥0.9 占 0.0%），说明它并非“更自信地依赖背景”，但不能据此声称
     背景依赖消失。
  3. 结论表述：foreground 提升与翻转减少支持“背景被削弱”；background 项保留上述
     分布 / 置信度 caveat。该结论与 A 独立复跑值一致（见 5.5 节）。
- 复现命令：`python scripts/tri_state_diag.py --model e1b=e1b_resnet18_ft_r100_s42 --model e5a=e5a_resnet18_ft_r100_s42`
  （读取 `runs/<prefix>_eval_tristate_{normal,foreground,background}/predictions.csv`）。

### 5.5 A 独立复跑验收（2026-12-19，最终口径）

**输入校验**（全部下载后做整文件 SHA-256，与 GitHub Release digest 逐字节一致）：

- `v1.0-e5a` 资产 `e5a_resnet18_ft_r100_s42_best.pth`：44,794,571 字节，`1b4ce150…35ab4`
- `v1.0-tristate` 资产 `tristate_test.zip`：345,007,087 字节，`fc3ad9ad…d9542`
  （`zipfile.testzip()` 通过；含 test 三态图 4209 张 + `manifest.csv` + 三份 CSV，各 1403 行）

**三套定量**（`scripts/eval_bg_exp.py` → `src.eval --no-append`，CPU，确定性设置）：

| 模型 | PV color Acc / Macro-F1 | PV segmented Acc / Macro-F1 | PlantDoc Acc / Macro-F1 |
|---|---|---|---|
| E1B（基线，Release `v1.0-e1b`） | 0.995723 / 0.995317 | 0.682823 / 0.655573 | 0.288744 / 0.199721 |
| e5a（Release `v1.0-e5a`） | **0.994298 / 0.994274** | **0.933713 / 0.929358** | **0.357259 / 0.260820** |

- PlantDoc Macro-F1 提升 **+6.11 点**（0.199721 → 0.260820）；PV color Macro-F1 跌幅 **−0.10 点**
  （0.995317 → 0.994274）。两项同时满足 v2.3 成功口径 → **成功达标**。
- 与 C 报告值（`0.9943 / 0.9943`、`0.9337 / 0.9294`、`0.3573 / 0.2608`）四位小数逐位一致；
  D 本地 `0.940128 / 0.935788` 的 1 张图差异未复现。
- 逐图 `predictions.csv` 用独立实现复算（不调用 `src.eval` 的指标函数）：
  `0.994298 / 0.994274`、`0.933713 / 0.929358`、`0.357259 / 0.260820`，与 `eval.json` 完全一致；
  三份产物样本数 1403 / 1403 / 613，混淆矩阵总数与样本数相等。

**三态诊断**（`src.eval --condition`，同一入口）：

| 模型 | normal Acc / F1 | foreground Acc / F1 | background Acc / F1 |
|---|---|---|---|
| E1B | 0.995723 / 0.995317 | 0.908054 / 0.899745 | 0.392017 / 0.297671 |
| e5a | 0.994298 / 0.994274 | 0.987883 / 0.987070 | 0.502495 / 0.413586 |

- 六个数字与 C 报告值逐位一致（E1B background `0.3920 / 0.2977`、e5a `0.5025 / 0.4136`）。
- 诊断统计（`scripts/tri_state_diag.py`，A 复跑）：e5a 的 normal→foreground 翻转 **9 张（0.64%）**、
  E1B **127 张（9.05%）**；normal→background 翻转 e5a **701 张（49.96%）**、E1B **853 张（60.80%）**；
  e5a background-only 平均置信度 0.3505、平均熵 2.300 bit，E1B 为 0.4767 / 1.994 bit。
- 判定表述：**foreground 稳定性提升 + 翻转减少 → 背景依赖被削弱（正向证据成立）**；
  background-only 的 Acc 上升仍不作“方向一致”的证据，保留 5.4 节的分布 / 置信度 caveat。

**复现命令**（仓库根目录，权重与三态包按 5.2 节放入对应路径）：

```bash
python scripts/eval_bg_exp.py --ckpt runs/e5a_resnet18_ft_r100_s42/best.pth --exp-id e5a --model-name E5A
python scripts/tri_state_diag.py --model e1b=e1b_resnet18_ft_r100_s42 --model e5a=e5a_resnet18_ft_r100_s42
```

全程 `--no-append`，`results/results.csv` 未新增或修改任何行。

## 6. 可引用文件

- `data/splits/external_plantdoc.csv`（613 行）
- `data/external/README.md`（数据来源、查重、口径、外部基线小节）
- `src/eval.py --split-csv`、`--condition`
- `scripts/tri_state_diag.py`（三态分布 / 置信度 / 熵 / 翻转统计）
- `outputs/external/eval/summary.csv`、`outputs/external/eval/leaf_test_diag.md`、`outputs/external/eval/tri_state_diag.md`
- `runs/*_eval_external_plantdoc_clean/eval.json`、`runs/*_eval_segmented_clean/eval.json`、
  `runs/*_eval_tristate_{normal,foreground,background}/{eval.json,predictions.csv}`
