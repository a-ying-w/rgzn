# 数据库设计（D 岗整理）

来源：`web/db.py` 的 `SCHEMA`（A 岗实现，PR #18 版本）。本文是结构说明与 ER 图，不改动建表语句。

库文件默认 `web/data/tomato.db`，可用环境变量 `TOMATOGUARD_DB` 覆盖。

```powershell
python web/db.py init      # 建库建表
python web/db.py schema    # 打印建表 SQL
```

---

## 1. 表清单

SCHEMA 中实际有 **8 张表**。A 在群里说"7 张表"，是漏数了关联表 `dataset_images`，报告里按 8 张写。

| 表 | 作用 | 类别 |
|---|---|---|
| `users` | 账号与角色 | 账号 |
| `sessions` | 登录会话 | 账号 |
| `datasets` | 数据集与版本 | 数据 |
| `images` | 图片元数据与原始标签 | 数据 |
| `dataset_images` | 数据集与图片的多对多关联 | 数据 |
| `annotations` | 盲标任务、标注与复审留痕 | 标注 |
| `model_versions` | 模型权重登记与启用 | 模型 |
| `predictions` | 识别历史 | 业务 |

---

## 2. ER 图

```mermaid
erDiagram
    users ||--o{ sessions : "user_id"
    users ||--o{ predictions : "user_id"
    users ||--o{ annotations : "annotator_id"
    users ||--o{ annotations : "reviewer_id"
    datasets ||--o{ datasets : "parent_id"
    datasets ||--o{ images : "origin_dataset_id"
    datasets ||--o{ dataset_images : "dataset_id"
    datasets ||--o{ annotations : "dataset_id"
    images ||--o{ dataset_images : "image_id"
    images ||--o{ annotations : "image_id"
    images ||--o{ predictions : "image_id"
    model_versions ||--o{ predictions : "model_version"

    users {
        int id PK
        text username "唯一，2-32 字符"
        text password "PBKDF2 哈希"
        text role "user / admin"
        text created_at
    }
    sessions {
        text sid PK
        int user_id FK
        text created_at
        real expires_at
    }
    datasets {
        int id PK
        text name "唯一"
        text source
        text note
        int parent_id FK "版本父级"
        text created_at
    }
    images {
        int id PK
        text sha256 "唯一，64 位"
        text rel_path
        text class_name "六类或 NULL"
        text group_id "防泄漏分组"
        text split "train/val/test/new"
        text label_source "预标注或人工"
        int origin_dataset_id FK
        int size_bytes
        text created_at
    }
    dataset_images {
        int dataset_id PK_FK
        int image_id PK_FK
        text split
        text class_name
        text group_id
    }
    annotations {
        int id PK
        int image_id FK
        int dataset_id FK
        int task_no
        text assignee "A/B/C/D 槽位"
        text original_label "原标签"
        text label "盲标结果"
        text final_label "复审结果"
        int match_result "0/1"
        text status "pending/passed/conflict/reviewed"
        int annotator_id FK
        int reviewer_id FK
        text note
        text review_note
        text created_at
        text submitted_at
        text reviewed_at
    }
    model_versions {
        int id PK
        text version "唯一"
        text model_name
        text ckpt_path
        text config_path
        text metrics_json
        int is_active "0/1"
        text created_at
    }
    predictions {
        int id PK
        int user_id FK
        int image_id FK "可空"
        text filename
        text sha256
        text top1_class
        real top1_prob
        text top3_json
        text model_version FK
        text model_name
        real inference_ms
        text created_at
    }
```

---

## 3. 关键设计点

### 3.1 标签来源可追溯（与报告口径直接相关）

`images.label_source` 只有两个合法取值：

- `PlantVillage预标注`
- `人工标注`

**注意默认值是 `人工标注`。** 导入公开数据集时必须显式写成 `PlantVillage预标注`，否则公开数据会被记成人工标注，与项目"不伪称人工标注"的口径冲突。这一点已在验收清单里挂账。

### 3.2 只允许一个激活模型

```sql
CREATE UNIQUE INDEX uq_model_active
ON model_versions(is_active) WHERE is_active = 1;
```

部分唯一索引，从数据库层面保证不会出现两个同时激活的模型。切换模型不需要依赖应用层自觉。

### 3.3 盲标槽位分配

`annotations.assignee` 记录任务归属，当前 180 条任务按 A/B/C/D 轮转，**每槽位 45 张**。

`next_blind_task(assignee="D")` 只取分配给自己的任务；不传则全局取。统计接口的 `by_slot` 可核对每人完成情况。

### 3.4 数据版本快照

`datasets.parent_id` 形成版本树，`dataset_images` 把图片挂到具体版本上，并保存该版本下的 `split`、`class_name`、`group_id`。

好处：同一张图在不同版本里可以有不同标签或划分，**不需要改 `images` 原表**，也不会污染冻结的原始划分。

### 3.5 识别历史的归属与级联

- `predictions.user_id` 非空且 `ON DELETE CASCADE`：删用户则其历史一并删除。
- `predictions.image_id` 可空且 `ON DELETE SET NULL`：删图片不丢历史记录。
- 未登录的预测不落库，接口返回 `prediction_id: null`。

### 3.6 防数据泄漏

`images.group_id` 与 `dataset_images.group_id` 都保留分组信息，导出训练集时同一组不得跨 train/val/test。

---

## 4. 标注状态机

数据库实际使用的状态枚举：

```
pending   待盲标
passed    盲标已提交且与原标签一致
conflict  盲标与原标签不一致，待复审
reviewed  已完成复审
```

`label` 与 `final_label` 额外允许 `invalid`（无效图片）、`uncertain`（无法确定），这两个不是训练类别。

**口径统一说明**：`docs/api-contract.md` 早期草稿里写过 `agreed` / `approved`，与数据库的 `passed` / `reviewed` 不一致。**以数据库为准**：接口统计字段 `agreed` 对应 `status='passed'` 的计数，`reviewed` 对应 `status='reviewed'`。前端展示文案用"一致/待复审/已复审"，不要直接把枚举名暴露给用户。

---

## 5. 运维要点

| 项目 | 值 |
|---|---|
| 库路径 | `web/data/tomato.db` |
| 覆盖方式 | 环境变量 `TOMATOGUARD_DB` |
| 初始化 | `python web/db.py init` |
| 查看建表语句 | `python web/db.py schema` |
| 上传图片目录 | `web/data/uploads/` |
| 数据导出去向 | `data/exports/<version>/{train,val,test}.csv + meta.json` |
| 是否入库 | 库文件与上传目录均已被 `.gitignore` 忽略 |

### 备份

SQLite 备份就是复制文件，但**服务运行中直接复制可能拿到不一致状态**。建议先停服务再复制：

```powershell
Copy-Item web\data\tomato.db "web\data\tomato-$(Get-Date -Format yyyyMMdd-HHmmss).db.bak"
```

### 部署挂载

Docker 部署时，`web/data/` 必须作为卷挂载，否则容器重建后数据库和上传图片全部丢失。详见 `DEPLOY.md`。

---

## 6. 待 A 补齐的项（不影响本文结构说明）

| 项 | 现状 | 影响 |
|---|---|---|
| `annotation_stats` 的 `by_class` 明细 | 返回空数组 | 前端分类图表无数据 |
| `invalid` / `uncertain` 分类计数 | 返回 0 | 统计页这两项恒为 0 |
| `export_dataset` 未剔除 conflict | 实测 10 张未复审冲突图全部被导出 | 争议标签可能进训练集 |
| `model_versions` 无 `params_m` 字段 | 接口返回 null | 模型列表参数量显示为空 |

以上四项在验收清单中单独跟踪，不计入 B 的问题。

**已实测正确的部分**：复审判定 invalid 的 5 张图全部被剔除（`excluded=5`）；复审改标的 5 张图导出时全部使用 `final_label`（`corrected=5`）。导出功能主体可用，只差 conflict 过滤一项。

---

## 7. 数据量口径（实测）

| 口径 | 数值 | 说明 |
|---|---|---|
| `data/splits/*.csv` 总行数 | 9350 | train 6544 + val 1403 + test 1403 |
| 导入后 `images` 表记录数 | **9336** | 有 14 张图片内容重复，按 sha256 去重 |
| 去重后各 split | train 6536 / val 1397 / test 1403 | 重复集中在 train 与 val |

导入结果原文：`rows: 9350, inserted: 9336, duplicates: 14, missing: 0`。

报告里两个数字都可以用，但必须说明口径：**"划分文件 9350 条"与"去重后唯一图片 9336 张"**，不要混用导致对不上账。

全量导入实测耗时约 54 秒（本机 CPU），无缺失文件。
