# 报告五六章素材稿

> 本文件为报告素材，待报告模板定稿后按模板结构并入 `report/full_report.md`。
> 数据核对：2026-12-17 按 `web/data/tomato.db`、`data/exports/model_vs_human.json`、`data/exports/pv-v5/meta.json` 复核。

---

## 第五章：系统部署与验收

### 5.1 部署架构

本系统采用前后端分离架构：

- **前端**：静态 HTML/CSS/JS，通过 FastAPI 的 StaticFiles 挂载
- **后端**：FastAPI + Uvicorn，提供 RESTful API
- **数据库**：SQLite（8 张业务表：users/sessions/datasets/images/annotations/predictions/model_versions/dataset_images）
- **模型**：PyTorch ResNet-18（CPU 推理），权重通过 GitHub Release 分发

### 5.2 部署方式

**本地启动**：
```powershell
# 一键启动（含权重检查与 SHA256 校验）
.\start.ps1

# 或手动启动
python web/server.py --port 8010
```

**Docker 部署**：
```bash
docker build -t tomato-guard .
docker run -p 8010:8010 -v $(pwd)/runs:/app/runs tomato-guard
```
> 注：Dockerfile 与 DEPLOY.md 已随仓库提供，但 Docker 方式未在答辩环境实测；本地验收以 `start.ps1` / `python web/server.py` 为准。

**模型权重获取**：
- Release 地址：https://github.com/a-ying-w/rgzn/releases/download/v1.0-e1b/best.pth
- SHA256：`2600FB1C44DD13CFE10F7392BC1F85BBB437D877099FD01A742BDF283EA57EBF`
- 默认路径：`runs/e1b_resnet18_ft_r100_s42/best.pth`

### 5.3 验收结果

**部署自检**（`scripts/check_deploy.py --skip-serve`，2026-12-17 复跑 9/9 通过）：
```
9/9 项通过（--skip-serve 模式）
- Python 3.13.9
- Web 依赖齐全（9 个包）
- 配置文件可加载（6 类）
- 权重文件存在（44.8 MB）
- 权重 SHA256 一致
- 模型可加载（resnet18 · 11.18M 参数 · CPU）
- 前端首页存在
- 展示数据存在
```

**接口契约验收**（`scripts/check_api.py`，2026-12-06 记录）：
```
21/22 PASS，0 FAIL
- 认证流程：注册/登录/登出/权限边界全部通过
- 预测接口：字段完整，661.9 ms（CPU）
- 数据集管理：字段完整，盲标任务无标签泄露
- 标注统计：字段完整且数量守恒
- 模型管理：激活权限边界正确
- 导出接口：仅管理员可访问（401 拦截正确）

1 项 PASS-WARN（已修复）：
- /api/images 未登录上传曾返回 422（B 路由未先卡 auth 再验 form）；
  PR #22 修复后，2026-12-17 复核未登录 POST /api/images 返回 401。
```

### 5.4 跨机器协作工具

为解决库文件不入 Git 的协作问题，开发了三个工具：

1. **`tools/merge_annotations.py`**：按 `images.sha256` 合并他人机器的标注结果
2. **`tools/fix_image_paths.py`**：批量修复 `images.abs_path` 机器前缀
3. **`tools/model_vs_human.py`**：模型 vs 人工标注一致性对比（第六章数据来源）

---

## 第六章：人工标注一致性分析

### 6.1 盲标设计

为评估公开数据集标签质量与人工标注一致性，设计了四槽位盲标实验：

- **样本量**：180 张（A/B/C/D 各 45 张）
- **盲标规则**：标注时不显示原始标签，提交后与原始标签比对；A/B/D 为纯人工独立标注，C 槽位为 AI 辅助标注（模型预填 + 人工确认）
- **状态流转**：`pending` → `passed`（一致）/ `conflict`（不一致）→ `reviewed`（复审后）

### 6.2 一致性统计

数据库最终统计（四个槽位全部提交并完成复审）：

| 槽位 | 已提交 | 一致（passed） | 冲突（conflict） | 已复审 | 一致率 |
|------|--------|---------------|-----------------|--------|--------|
| A    | 45     | 22            | 23              | 23     | 48.9%  |
| B    | 45     | 18            | 27              | 27     | 40.0%  |
| C    | 45     | 45            | 0               | 0      | 100.0% |
| D    | 45     | 19            | 26              | 26     | 42.2%  |
| **合计** | **180** | **104** | **76** | **76** | **57.78%** |

- 76 条冲突全部复审（未复审冲突 0）：74 条采信数据集原始标签，2 条复审判为 uncertain/invalid 并从导出训练集剔除（类别修正为 0 张）。
- C 槽位 45 条通过 `scripts/merge_c_slot.py` 按 `sha256` 合并入库；C 使用 AI 辅助标注（模型预填 + 人工确认），45 条全部与原始标签一致。
- 纯人工三槽（A/B/D）一致率 43.7%（59/135），与 C 槽位的差距见 6.5。

### 6.3 模型 vs 人工对比

对 168 条有效人工标注（跳过 12 条标签为 uncertain 的记录），用 E1B 验收权重进行预测：

| 指标 | 数值 |
|------|------|
| **人工 vs 原始标签** | **61.90%（104/168）** |
| **模型 vs 原始标签** | **100.00%（168/168）** |
| 模型 vs 人工 | 61.90% |

**分槽位对比**：

| 槽位 | 样本数 | 人工一致率 | 模型一致率 |
|------|--------|-----------|-----------|
| A    | 42     | 52.38%    | 100%      |
| B    | 36     | 50.00%    | 100%      |
| C    | 45     | 100.00%   | 100%      |
| D    | 45     | 42.22%    | 100%      |

**关键发现**：
- 模型对同一批 168 张数据 **100% 命中公开数据集标签**
- 人工整体一致率 **61.90%**；剔除 AI 辅助的 C 槽后，纯人工三槽一致率仅 **43.7%（59/135）**
- 人工判错的 64 条中，模型 **64/64 全部支持原始标签**

### 6.4 错误模式分析

按原始类别统计人工准确率（有效样本 168）：

| 原始类别 | 人工判对 / 样本 | 准确率 |
|---------|----------------|--------|
| healthy | 29/30 | 96.7% |
| Leaf_Mold | 19/24 | 79.2% |
| Septoria_leaf_spot | 17/28 | 60.7% |
| Late_blight | 15/30 | 50.0% |
| Bacterial_spot | 12/27 | 44.4% |
| Early_blight | 12/29 | 41.4% |

人工标注的主要错误模式：

1. **早疫病 ↔ 斑枯病系统性互判**：Early_blight → Septoria_leaf_spot 9 次（最多），Septoria_leaf_spot → Early_blight 4 次；两类病害症状相似（均为褐色斑点）。
2. **早疫病准确率最低（41.4%）**：细菌性斑点也仅 44.4%，且常被判为 healthy（7 次）。
3. **健康叶识别准确率高（96.7%）**：明显高于病叶。

### 6.5 结论

1. **公开数据集标签可信**：模型对 168 张有效盲标图 100% 命中原始标签；人工判错的 64 条模型全部支持原始标签。
2. **纯人工标注是瓶颈**：纯人工三槽一致率仅 43.7%（59/135），相似病害（早疫 ↔ 斑枯、细菌性斑点 ↔ healthy）容易混淆。
3. **模型可辅助复审**：模型对人工判错的样本全部支持原始标签，可用于预筛和辅助复审。
4. **AI 辅助标注有效**：C 槽位（模型预填 + 人工确认）一致率 100%，明显高于纯人工三槽的 43.7%。

### 6.6 数据闭环

经过复审与导出，最新导出数据集为 `pv-v5`（`data/exports/pv-v5/meta.json`）：

- **版本**：pv-v5
- **总量**：9334 张（9336 - 2 张 invalid/uncertain）
- **划分**：train 6534 / val 1397 / test 1403
- **未复审 conflict**：0
- **剔除 excluded**：2（复审为 uncertain 1 张、invalid 1 张）；**类别修正 corrected**：0
- **SHA256**（可验证完整性）：
  - train：`78cbda38bfa36f3531856f469c30459433c0267d036d7e827974c9d6fd5caa2d`
  - val：`6fd83db329ab974bb14ac6a5d4c22b25b7756530e0ab1a2b5beb4c3f8e5a0709`
  - test：`40987abfd5218493af594e935015003a37fddd1568db072ff578b0e3ee277609`

## 数据核对与截图

- 本稿数字 2026-12-17 已按 `web/data/tomato.db`、`data/exports/model_vs_human.json`、`data/exports/pv-v5/meta.json` 逐项复核。
- 截图：S1–S8 在 `docs/screenshots/`，S9–S11（启动服务 / 部署自检 / 数据导出）在 `.screenshots/`。
- 待报告模板定稿后按模板结构并入 `report/full_report.md`。
