# 待实现接口契约（D 岗维护）

本文给的是**尚未实现的接口**的字段级约定，用于前端与后端并行开发。

状态说明：这些接口目前**没有代码实现**。本文是契约，不是接口文档。实现完成后，真实字段以 `docs/api.md` 为准，本文对应条目会被移除。

| 角色 | 用法 |
|---|---|
| C（前端） | 按本文写字段和 API 封装，不用等后端 |
| B（后端） | 按本文实现路由，返回结构不要私自改字段名 |
| A（数据） | 按本文提供数据函数，特别是统计和导出两项 |

---

## 1. 通用约定

| 项目 | 约定 |
|---|---|
| 成功响应 | 均含 `"ok": true`，业务数据另起字段 |
| 失败响应 | `{"detail": "错误说明"}` |
| 未登录访问受限接口 | 401 |
| 非管理员访问管理接口 | 403 |
| 资源不存在 | 404 |
| 时间字段 | ISO 8601 带时区，如 `2026-12-01T02:00:00+00:00` |
| 类别名 | 训练类别用原始 `class_name`，中文名由前端映射 |

标注专用取值（**不是训练类别**）：`invalid`（无效图片）、`uncertain`（无法确定）。

### 权限要求

| 接口 | 匿名 | 登录用户 | 管理员 |
|---|---|---|---|
| `GET /api/datasets` | 允许 | 允许 | 允许 |
| `GET /api/datasets/{id}/export` | 401 | 403 | 允许 |
| `GET /api/models` | 允许 | 允许 | 允许 |
| `GET /api/annotations/next` | 401 | 允许 | 允许 |
| `GET /api/annotations/stats` | 401 | 允许 | 允许 |
| `POST /api/annotations` | 401 | 允许 | 允许 |
| `GET /api/annotations/conflicts` | 401 | 允许 | 允许 |
| `POST /api/annotations/{id}/review` | 401 | 允许 | 允许 |
| `POST /api/images` | **401（必须登录）** | 允许 | 允许 |
| `GET /api/history` | 401 | 仅本人 | 仅本人 |
| `DELETE /api/history/{id}` | 401 | 仅本人，他人 403 | 仅本人 |
| `POST /api/models` | 401 | 403 | 允许 |
| `POST /api/models/{id}/activate` | 401 | 403 | 允许 |

上传必须登录的理由：采集人需要可追溯，匿名上传会让 `images` 表出现无法归属的记录。

> 实测记录：PR #16 分支（0740b4d）上 `POST /api/images` 匿名返回 200 并成功落库，与本条不符，已在 PR 评论中提出，待 B 修正。其余权限项实测符合本表。

---

## 2. GET /api/annotations/stats

标注统计，供标注中心的统计区使用。无需参数。

**响应 200**

```json
{
  "ok": true,
  "dataset_id": 1,
  "total_images": 9350,
  "prelabeled": 9350,
  "tasks": 180,
  "submitted": 45,
  "pending": 135,
  "agreed": 40,
  "conflicts": 5,
  "reviewed": 0,
  "corrected": 0,
  "invalid": 0,
  "uncertain": 0,
  "by_class": [
    {
      "class_name": "Tomato___Bacterial_spot",
      "tasks": 30,
      "submitted": 8,
      "conflicts": 1
    }
  ],
  "updated_at": "2026-12-01T02:00:00+00:00"
}
```

**字段约束**

| 字段 | 含义 | 约束 |
|---|---|---|
| `total_images` | 数据集图片总数 | 含未参与盲标的图 |
| `prelabeled` | 来源为公开预标注的数量 | 不得计入人工标注量 |
| `tasks` | 已生成的盲标任务数 | `tasks = submitted + pending` |
| `submitted` | 已提交盲标的任务数 | 含一致与冲突 |
| `agreed` | 盲标与原标签一致 | `agreed + conflicts ≤ submitted`，差值为 invalid/uncertain |
| `conflicts` | 盲标与原标签不一致 | 待复审 |
| `reviewed` | 已完成复审的冲突数 | `reviewed ≤ conflicts` |
| `corrected` | 复审后确实修改了标签 | `corrected ≤ reviewed` |
| `by_class` | 分类统计 | 数组长度等于类别数，无任务时可为空数组 |

前端注意：`by_class` 可能为空数组，要处理空态，不能默认有 6 项。

A 在 PR #18 中新增 `by_slot` 字段，按 A/B/C/D 槽位返回各自任务数与完成数，用于核对四人分工进度。该字段为新增，前端读取前应判断是否存在。

---

## 3. GET /api/datasets/{id}/export

**仅管理员可用**：匿名 401，普通登录用户 403。导出会生成可供训练使用的数据版本，不应开放给普通用户。

导出一个数据版本，**必须能直接作为训练输入**。

### 3.1 格式

| 请求 | 返回 |
|---|---|
| `GET /api/datasets/{id}/export` | ZIP，`Content-Type: application/zip` |
| `GET /api/datasets/{id}/export?format=csv&split=train` | 单个 CSV，`text/csv; charset=utf-8` |

ZIP 内结构固定，与现有 `data/splits/` 完全一致：

```
train.csv
val.csv
test.csv
meta.json
```

**CSV 列固定为**：

```
path,class_name,group_id
```

这是硬约束。[src/data/dataset.py](file:///d:/projects/ai/plant/src/data/dataset.py#L50-L82) 直接读这三列，多列少列都会影响训练。解压后即可作为 `--split-dir` 使用。

`meta.json` 记录数据集版本、各类数量、导出时间、排除数量，便于追溯。

### 3.2 导出规则

| 样本状态 | 是否导出 | 用哪个标签 |
|---|---|---|
| 公开预标注（prelabeled，未参与盲标） | 导出 | 原标签 |
| 待盲标（pending） | **导出** | 原标签 |
| 盲标一致（passed） | 导出 | 原标签 |
| 冲突未复审（conflict） | **不导出** | — |
| 复审通过（reviewed） | 导出 | `final_label` |
| 复审判定无效（invalid / uncertain） | **不导出** | — |

**关于 pending 的修正**：本契约初版曾写"待盲标不导出"，该规则有误，已更正。

理由：被抽中盲标的图只是尚未复核，并不代表质量有问题。若 pending 不导出，会出现"被抽中复核的图反而从训练集消失"，盲标任务越多训练集越小，逻辑上站不住。pending 样本保留原标签参与训练，等有复审结论再决定是否剔除。

真正需要剔除的是**已经有负面结论或存在争议**的样本：复审判定无效的，以及标签有争议但尚未裁决的（conflict）。

被排除的数量写进 `meta.json` 的 `excluded` 字段，不能只静默丢弃。

### 3.3 其他约束

- 导出新目录或新文件，**不得覆盖现有 `data/splits/*.csv`**（冻结只读）。
- 同一 `group_id` 的样本不得跨 train/val/test，避免数据泄漏。
- 数据集不存在返回 404。

---

## 4. GET /api/datasets

数据集列表。前端需要它才能拿到 `dataset_id`，否则第 3 节无从调用。

**响应 200**

```json
{
  "ok": true,
  "items": [
    {
      "id": 1,
      "name": "PlantVillage Tomato",
      "version": "v1",
      "source": "plantvillage",
      "image_count": 9350,
      "created_at": "2026-12-01T02:00:00+00:00"
    }
  ]
}
```

无数据时返回 `{"ok": true, "items": []}`，不要返回 404。

---

## 5. 其余待实现接口（简要约定）

### 5.1 POST /api/images

`multipart/form-data`，字段 `file`，另加 `source`、`captured_at`、`note`（均可选）。

```json
{"ok": true, "image_id": 101, "sha256": "abc…", "duplicated": false}
```

重复图片返回 `duplicated: true` 并附已存在的 `image_id`，不重复存储。

### 5.2 GET /api/annotations/next

支持可选参数 `assignee`，用于按槽位取任务：

```
GET /api/annotations/next?assignee=D
```

不传 `assignee` 时保持全局取任务，原有行为不变。当前 180 条任务按 A/B/C/D 轮转分配，每槽位 45 张。

```json
{"ok": true, "task": {"task_id": 7, "image_id": 101, "image_url": "/api/images/101/raw"}}
```

**响应中不得出现原标签**，这是盲标成立的前提。

无剩余任务时：

```json
{"ok": true, "task": null, "reason": "no_more"}
```

### 5.3 POST /api/annotations

```json
{"task_id": 7, "label": "Tomato___Bacterial_spot", "note": ""}
```

返回：

```json
{"ok": true, "annotation_id": 55, "result": "agreed"}
```

`result` 取值：`agreed` / `conflict` / `invalid` / `uncertain`。

### 5.4 GET /api/annotations/conflicts

```json
{
  "ok": true,
  "items": [
    {
      "annotation_id": 55,
      "image_id": 101,
      "image_url": "/api/images/101/raw",
      "original_label": "Tomato___Early_blight",
      "blind_label": "Tomato___Bacterial_spot",
      "annotator": "zhangsan",
      "note": ""
    }
  ]
}
```

复审环节**可以**返回原标签，与盲标环节不同。

### 5.5 POST /api/annotations/{id}/review

```json
{"final_label": "Tomato___Early_blight", "decision": "approve", "note": "复核后确认"}
```

`decision` 取值：`approve` / `reject`。返回 `{"ok": true, "annotation_id": 55, "status": "approved"}`。

### 5.6 GET /api/history 与 DELETE /api/history/{id}

```json
{
  "ok": true,
  "items": [
    {
      "prediction_id": 900,
      "top1": {"class_name": "Tomato___Bacterial_spot", "cn": "番茄细菌性斑点病", "prob": 0.929},
      "model": "resnet18",
      "created_at": "2026-12-01T02:00:00+00:00"
    }
  ]
}
```

只返回当前登录用户自己的记录。删除返回 `{"ok": true}`，删除他人记录返回 403。

### 5.7 GET /api/models 与 POST /api/models/{id}/activate

```json
{
  "ok": true,
  "items": [
    {
      "id": 1,
      "name": "resnet18",
      "version": "e1b",
      "params_m": 11.18,
      "metrics": {"test_acc": 0.9957, "macro_f1": 0.9953},
      "active": true,
      "created_at": "2026-12-01T02:00:00+00:00"
    }
  ]
}
```

启用接口仅管理员可用，返回 `{"ok": true, "active_id": 1}`。普通用户调用返回 403。

### 5.8 POST /api/models（模型登记）

模型登记走接口，**没有独立 CLI，也没有 `/train` 在线端点**。训练仍由脚本执行，产物通过本接口登记。

仅管理员可用。请求体：

```json
{
  "version": "e2c",
  "model_name": "resnet18",
  "ckpt_path": "runs/e2c_resnet18_ft_r100_s42/best.pth",
  "config_path": "configs/e2c_resnet18_ft_r100_s42.yaml",
  "metrics": {"test_acc": 0.9929, "macro_f1": 0.9913}
}
```

服务启动时会自动登记当前加载的模型并激活为 `default`（见 `web/server.py` 的 `_bootstrap_data`）。

数据库用部分唯一索引保证全表只有一个 `is_active = 1`，见 `docs/database.md` 第 3.2 节。

---

## 6. 状态枚举以数据库为准

`annotations.status` 的实际取值为 `pending` / `passed` / `conflict` / `reviewed`，详见 `docs/database.md` 第 4 节。

本文早期草稿出现过的 `agreed` / `approved` 不再作为状态名使用：`agreed` 仅作为统计字段名，对应 `status='passed'` 的计数。前端展示用中文文案，不要直接暴露枚举名。

---

## 7. 开发用假数据的边界

前端并行开发可以用假数据，但必须守三条：

1. **只放本地，不提交进 `web/data/`**。该目录的 `site_data.json` 由 `scripts/build_web_data.py` 从真实实验结果生成，混入假数据会污染实验口径。
2. **正式页面不得读取 mock 文件**。接口接通后要切回真实接口，不能留 `if (mock)` 之类的开关。
3. **统计数字不得写进报告**。报告里的已盲标数、一致率、修正数必须来自真实运行结果。

假数据的合理位置是前端本地临时文件或浏览器 Mock，不进版本库。
