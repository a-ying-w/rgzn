# 数据层接口契约（A 岗交付）

统一 SQLite 数据层：`web/db.py`。B 只调用本模块的函数，不直接写 SQL；C 只消费返回字段。
A 不修改 `web/server.py` 的路由，B 按下面的签名接入即可。

## 1. 连接约定

| 项 | 值 |
|---|---|
| 默认数据库 | `web/data/tomato.db`（可用环境变量 `TOMATOGUARD_DB` 或函数参数 `db_path` 覆盖） |
| 上传图片落盘 | `web/data/uploads/<sha 前 2 位>/<sha256>.<ext>` |
| 图片根目录 | `data/raw/plantvillage/raw/color`（不入 Git，按 README §2 拉取） |
| 建表 | `python web/db.py init`（幂等） |
| 导入预标注 | `python web/db.py import`（幂等，按 SHA-256 去重） |
| 盲标任务 | `python web/db.py blind --per-class 30`（默认每类 30、共 180，幂等） |
| 槽位分配 | `python web/db.py assign`（按任务顺序轮转 A/B/C/D，幂等；`init` 也会自动补齐） |
| 建表 SQL | `python web/db.py schema`（输出 CREATE TABLE 全文，供 ER 图/文档引用） |

当前状态：`plantvillage-v1` 已导入 **9336** 条图片（9350 行中 14 行为字节级完全重复，按 SHA-256 去重），
已创建 **180** 条盲标任务；`users` 表已有 `admin/admin123`、`user/user123`。

## 2. 表与约束

| 表 | 作用 | 关键约束 |
|---|---|---|
| `users` | 账号 | `username` 唯一，长度 2~32；`role in (user, admin)` |
| `sessions` | 登录会话（替代内存 dict） | `sid` 主键，`user_id` 外键，`expires_at` 为 Unix 秒 |
| `datasets` | 数据版本 | `name` 唯一，`parent_id` 指向来源版本 |
| `images` | 图片元数据 | `sha256` 唯一且长度 64；`label_source in (PlantVillage预标注, 人工标注)`；`split in (train,val,test,new)` |
| `dataset_images` | 数据集 ↔ 图片 | 主键 `(dataset_id, image_id)`，保留 `split/class_name/group_id` |
| `annotations` | 盲标任务与复审 | `(dataset_id, image_id)` 唯一；`assignee in (A,B,C,D,空)`；`status in (pending,passed,conflict,reviewed)`；`label/final_label` 允许六个训练类别或 `invalid`/`uncertain` |
| `model_versions` | 模型登记 | `version` 唯一；`is_active=1` 唯一（部分索引） |
| `predictions` | 预测历史 | `user_id` 外键；`model_version` 外键指向 `model_versions.version` |

类别常量：`db.CLASSES`（六个训练类别，顺序与 `base.yaml` 一致）、`db.VALID_LABELS = CLASSES + (invalid, uncertain)`。

## 3. 函数签名（B 直接调用）

所有函数都接受关键字参数 `db_path=None`，默认使用统一数据库。返回 dict / list[dict]，参数非法抛 `ValueError`。

### 账号与会话（替换 users.json + 内存 SESSIONS）

```python
init_db(db_path=None, seed_defaults=True) -> dict
hash_password(password, salt=None) -> str
verify_password(password, stored) -> bool
create_user(username, password, role="user", *, db_path=None) -> dict
get_user(username, *, db_path=None) -> dict | None
get_user_with_password(username, *, db_path=None) -> dict | None   # 仅登录校验
list_users(*, db_path=None) -> list[dict]
create_session(user_id, ttl_seconds=604800, *, db_path=None) -> str  # 返回 sid
get_session_user(sid, *, db_path=None) -> dict | None               # 过期自动删除
delete_session(sid, *, db_path=None) -> bool
cleanup_sessions(*, db_path=None) -> int
migrate_users_json(path=None, *, db_path=None) -> dict               # 旧 users.json 一次性迁移
```

### 数据集 / 图片

```python
import_plantvillage(root=None, splits_dir=None, dataset_name="plantvillage-v1",
                    limit=None, verbose=True, *, db_path=None) -> dict
save_image_bytes(data, filename, *, class_name=None, label_source="人工标注",
                 dataset_name=None, split="new", db_path=None) -> {"duplicate": bool, "image": dict}
get_image(image_id, *, db_path=None) -> dict | None
get_image_path(image_id, *, db_path=None) -> str | None   # 直接给 FileResponse 用
update_image_class(image_id, class_name, *, db_path=None) -> dict | None
list_images(dataset_name=None, *, class_name=None, split=None, limit=100, offset=0, db_path=None)
create_dataset(name, source="", note="", parent_id=None, *, db_path=None) -> dict
get_dataset(name, *, db_path=None) -> dict | None
list_datasets(*, db_path=None) -> list[dict]
```

### 盲标 / 复审 / 统计 / 导出

```python
create_blind_tasks(dataset_name="plantvillage-v1", per_class=30, seed=42, *, db_path=None) -> dict
next_blind_task(dataset_name="plantvillage-v1", *, assignee=None, db_path=None) -> dict | None
submit_annotation(task_id, label, note="", annotator=None, *, db_path=None) -> dict
list_conflicts(dataset_name="plantvillage-v1", limit=200, *, db_path=None) -> list[dict]
review_annotation(task_id, final_label, reviewer=None, note="", *, db_path=None) -> dict
annotation_stats(dataset_name="plantvillage-v1", *, db_path=None) -> dict
export_dataset(version_name, base_dataset="plantvillage-v1", *, out_root=None, db_path=None) -> dict
```

字段契约（D 已冻结）：

- `next_blind_task` 只返回三个字段，**不含原标签**：
  `{"task_id": 1, "image_id": 457, "image_url": "/api/images/457/file"}`
  `assignee` 可选传 `A/B/C/D`，只取该槽位任务；不传保持全局取，兼容 B 现有实现。
- `create_blind_tasks` 返回额外包含 `by_slot`（每槽位任务数，默认各 45）。
- `submit_annotation` 返回 `{task_id, image_id, status, submitted_at}`，`status` 为 `passed` 或 `conflict`，不回传原标签。
- `list_conflicts` 是管理员视图，含 `original_label / label / note / annotator_name / rel_path / image_url`。
- `annotation_stats` 返回：
  `dataset, total_images, prelabeled, blind_done, matched, conflict_pending, reviewed, corrected, pending, agreement_rate, by_slot`
  其中 `by_slot` 为 `[{assignee,total,submitted,pending,matched,conflicts,reviewed}]`。
- `export_dataset` 产出 `<out_root>/<version>/{train,val,test}.csv`（仅 `path,class_name,group_id`）与 `meta.json`；
  应用复审后的 `final_label`，剔除 `invalid/uncertain`；**未复审的 `conflict` 不导出**（计入 `meta.excluded_unreviewed_conflict`）；
  `pending` 与未标注图片按原标签正常导出；**不覆盖 `data/splits`**；默认 `out_root=data/exports`。

### 模型 / 预测

```python
register_model(version, model_name, ckpt_path, config_path="", metrics=None, *, db_path=None) -> dict
list_models(*, db_path=None) -> list[dict]
activate_model(version, *, db_path=None) -> dict
get_active_model(*, db_path=None) -> dict | None
add_prediction(user_id, top1_class, top1_prob, top3=None, *, filename="", image_id=None,
               sha256=None, model_version=None, model_name="", inference_ms=None, db_path=None) -> dict
list_predictions(user_id, limit=20, offset=0, *, db_path=None) -> list[dict]   # 含解析后的 top3
get_prediction(prediction_id, user_id=None, *, db_path=None) -> dict | None
delete_prediction(prediction_id, user_id, *, db_path=None) -> bool
```

## 4. B 的接入步骤

1. **登录/注册**：`init_db()` 启动时调用一次；注册用 `create_user`，登录用 `get_user_with_password` + `verify_password`；
   登录成功 `create_session(user_id)` 写 Cookie，鉴权用 `get_session_user(sid)`，登出 `delete_session(sid)`。
2. **上传/识别**：`save_image_bytes(raw, filename, class_name=None, label_source="人工标注", dataset_name="plantvillage-v1")`
   判重；预测成功后 `add_prediction(..., image_id=..., sha256=..., model_version=get_active_model()["version"])`，
   把 `prediction_id` 加进原 `/api/predict` 响应（原字段保持不变）。
3. **历史**：`list_predictions` / `get_prediction` / `delete_prediction`，全部带 `user_id` 隔离。
4. **模型页**：`list_models`、`activate_model`（管理员）；`/api/health` 显示 `get_active_model()`。
5. **图片访问**：新增 `GET /api/images/{image_id}/file` → `FileResponse(db.get_image_path(image_id))`，供盲标/复审使用。
6. **训练**：不做在线 `/train`，训练仍走脚本；Web 只做 `/models` 登记与启停（按 D 的结论）。

## 5. C 的消费字段

- 盲标页：只用 `task_id / image_id / image_url`，六类 + `invalid` + `uncertain` + 备注 + 提交/下一张。
- 复审区：`list_conflicts` 的 `original_label / label / image_url`，提交 `review_annotation(task_id, final_label, note=...)`。
- 统计区：直接用 `annotation_stats`，不要前端自己算。

## 6. 错误约定

- 参数/状态错误统一抛 `ValueError`，B 转成 FastAPI `HTTPException(status_code=400, detail=str(e))`；
  资源不存在转 404；无权限转 403，保持 `detail` 字段不变。

## 7. 对 B 四个确认点的答复

1. **盲标槽位过滤**：已加 `annotations.assignee` 与 `next_blind_task(..., assignee="A")`；默认不传仍全局取，现有实现不用改。
   现有 180 条已按任务顺序轮转为 A/B/C/D 各 45 条，可用 `python web/db.py assign` 补齐、`stats.by_slot` 核对。
2. **`/api/predict` 可选登录**：同意。未登录不写历史，登录才写 `predictions`。
3. **`/api/export` 仅管理员**：同意，导出走 `export_dataset`。
4. **`users.json` 迁移在启动时自动触发**：同意，`migrate_users_json` 幂等，重复调用无副作用。
