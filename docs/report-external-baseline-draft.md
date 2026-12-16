# 背景依赖外部基线素材稿（D 整理，2026-12-16）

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
  - E2C `runs/e2c_resnet18_ft_r100_s42/best.pth`（SHA-256 `a6a0c248f44a…`，本地 ckpt，epoch 8）
- 变换：ImageNet 归一化，Resize 256 → CenterCrop 224；CPU 推理。
- 入口：`src/eval.py --split-csv data/splits/external_plantdoc.csv --data-root data/external/plantdoc/raw --no-append`
  （A 统一入口）与 D 的 `scripts/eval_external.py` 两套实现数字逐位一致（613/613 路径核验）。
- 产物：`runs/<run>_eval_external_plantdoc_clean/{eval.json, predictions.csv}`；
  CSV 含逐图六类置信度与 `group_id`，`eval.json` 记录 ckpt 与 CSV 的 SHA-256。

## 3. 结果

### 3.1 总体（clean）

| 模型 | PV test Acc / Macro-F1 | PlantDoc Acc | PlantDoc Macro-F1 | Macro-Recall |
|---|---|---|---|---:|
| E1B（basic 增强） | 0.9957 / 0.9953 | 0.2887 | **0.1997** | 0.2793 |
| E2C（strong 增强） | 0.9943 / 0.9928 | 0.3018 | **0.2099** | 0.2872 |

- E1B 从 PV color 到 PlantDoc：Acc 下降 70.70 点、Macro-F1 下降 79.56 点；
  E2C：Acc 下降 69.25 点、Macro-F1 下降 78.29 点。**跨域断崖约 −79 点。**
- E2C 相对 E1B：PlantDoc 上仅 +1.02 点 Macro-F1（+1.31 点 Acc）——强增强没有解决背景依赖，
  两种训练配方在真实场景都只有约 20% Macro-F1。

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

## 4. 需同时说明的局限

1. PlantDoc 标签有噪声（10–15% 抽查存疑、6 对跨类同图、图库示意图混入），
   绝对值不能当无噪声真值；本表只用于模型间相对比较与 C 组前后对比。
2. E2C 的 PV test 用本地 ckpt 复测为 0.9943 / 0.9928；`results.csv` 中 e2c 行的
   0.9929 / 0.9913 来自另一份训练产物（B 机器），不是同一权重，报告中不混用。
3. 外部定量只有 PlantDoc 一个集合；孟加拉集仅定性、不计指标。
4. 改进结果（C 组 / 三态诊断）待 C、B 产出后由 A/D 按同一流程补齐。

## 5. 可引用文件

- `data/splits/external_plantdoc.csv`（613 行）
- `data/external/README.md`（数据来源、查重、口径、外部基线小节）
- `scripts/eval_external.py`、`src/eval.py --split-csv`
- `outputs/external/eval/summary.csv`、`runs/*_eval_external_plantdoc_clean/eval.json`
