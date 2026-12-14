# 外部测试数据集（背景依赖改进实验）

本目录只存图像，**不入库**（见 .gitignore）；对外可见的元数据就是本 README，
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

## 不采用的数据集

- Tomato Leaf Disease Classification Dataset（10,581 张，GitHub
  ai-agriculture-circuits-and-systems/tomato_leaf_disease）：核实为 PlantVillage
  重打包/重采样（256×256、类别/数量与 PV 番茄子集一致、"Original dataset: TBD"），
  不能作外部泛化测试，已排除。

## 口径约定

- 定量外部评测只有 PlantDoc 一个集合：按共同类别算 Macro-F1；孟加拉数据集
  不参与定量指标（原因见上），也不与 PlantVillage 混算六分类整体精度。
- PlantDoc 图像使用前与 PlantVillage 训练/验证/测试集做感知哈希查重（跨数据集同样查）。
- 各集合内部也要查重（含孟加拉按 302 唯一照片归并）。
