# TomatoGuard 系统设计

> 全组系统设计主文档。描述当前**已建成并合入 main** 的 TomatoGuard 番茄叶片病害智能识别平台，覆盖数据层、算法层、服务层、前端层、实验与报告层、部署层的端到端设计。

- 文档基线：`main` 分支提交 `0aab724`（含 PR #20—#24）
- 适用范围：课程/答辩的"系统设计"章节，以及新成员快速理解全系统
- 与其他文档的关系：本文是总览；数据库细节见 [`database.md`](./database.md)，接口字段见 [`api.md`](./api.md) 与 [`api-contract.md`](./api-contract.md)，验收项见 [`acceptance.md`](./acceptance.md)，部署操作见 [`DEPLOY.md`](../DEPLOY.md)，研究结论见 [`report/`](../report/)
- 早期设计快照 [`architecture.md`](./architecture.md) 写于功能未齐时，部分内容已过时，以本文为准

---

## 1. 系统总览

### 1.1 目标

TomatoGuard 面向番茄叶片病害的六分类识别（5 种病害 + 健康），提供从**数据管理 → 模型训练评测 → 在线推理 → 人工标注闭环 → 实验报告**的完整平台。核心目标：

1. 用统一数据管线在 PlantVillage 上训练可复现的分类模型，并比较不同架构/增强/跨域设定；
2. 把模型包装成可交互的 Web 服务：上传图片即返回 Top-3 结果与 Grad-CAM 热力图；
3. 用账号、历史、标注、数据集版本管理把"识别"和"数据改进"连成闭环；
4. 全流程可复现、可追溯、可部署（Docker / 本地一键启动）。

### 1.2 技术栈

| 层 | 技术 | 说明 |
|---|---|---|
| 前端 | 原生 HTML/CSS/JS + ECharts | 无构建步骤，`web/static/` 直接由 FastAPI 静态托管 |
| 后端 | FastAPI + Uvicorn | 单文件 `web/server.py`，约 790 行 |
| 数据层 | SQLite（WAL 模式） | `web/db.py` 统一封装，8 张表 |
| 算法 | PyTorch + torchvision | `src/` 包，模型/数据/训练/评测分离 |
| 可解释性 | 自实现 Grad-CAM | `src/models/gradcam.py` |
| 实验管理 | YAML 配置 + CSV 结果长表 | `configs/*.yaml` → `runs/` → `results/results.csv` |
| 部署 | Docker（python:3.11-slim）+ 本地 start.ps1 | CPU torch，权重走挂载/Release |

### 1.3 端到端数据流

```
data/splits/*.csv (冻结划分, 9350 条)
        │  import_plantvillage (SHA-256 去重 → 9336 张唯一图)
        ▼
 web/data/tomato.db  ─── images / dataset_images / annotations
        │
        ├── 训练侧:  src/data/build_loaders ──► src/train ──► runs/<run>/best.pth + metrics.json
        │                                              │
        │                         评测侧: src/eval (clean / 扰动 / 跨域) ──► results/results.csv
        │                                              │
        │                         可解释性: src/models/gradcam ──► results/figures/*.png
        │                                              ▼
        │                                     report/  (研究论文)
        ▼
 服务侧: web/server.py 启动加载 best.pth ──► STATE{model, eval_tf, cam}
        │
        │  POST /api/predict (上传图)
        ▼
 build_payload: 统一预处理 → 前向 → softmax → Grad-CAM → top3 + 热力图
        │  登录用户: _save_upload (落库判重) + db.add_prediction (写历史)
        ▼
 前端 18 个页面: detect / history / data-manage / annotate / models / ...
        │  标注闭环: 盲标(隐藏原标签) → 冲突 → 管理员复审 → final_label
        ▼
 数据集导出: export_dataset → data/exports/<ver>/{train,val,test}.csv + meta.json
```

### 1.4 成员分工（按现有约定与提交记录）

| 成员 | 主要负责 | 关键产物 |
|---|---|---|
| A | 数据层与数据基建 | `web/db.py`、`src/data/`（dataset/transforms/corruptions/dedupe/splits）、`scripts/prepare_data.py`、`scripts/build_web_data.py`、`data/splits/` |
| B | 后端服务与训练/评测框架 | `web/server.py`、`src/train.py`、`src/eval.py`、`src/models/`（cnn/resnet 注册）、依赖清单 |
| C | 前端交互与可解释性 | `web/static/`（18 页 + api.js/app.js）、`src/models/gradcam.py`、`app.py`（Gradio Demo）、`docs/screenshots/` |
| D | 实验编排、报告与部署 | `configs/`、`results/`、`report/`、`DEPLOY.md`、`Dockerfile`、`scripts/`（profile/eval_corruptions/make_figures/check_*）、`docs/` |

> 实际开发中有少量跨岗补齐（例如 C 为解除前端阻塞在 `server.py`/`db.py` 增加读接口），均为小范围联调改动，不改变上表的职责主归属。

---

## 2. 总体架构与模块分解

系统按六层组织，层间通过明确接口解耦：

```mermaid
flowchart TB
    subgraph Deploy["部署层"]
        D1[Dockerfile / start.ps1]
        D2[uvicorn :8000]
    end
    subgraph Frontend["前端层 (C)"]
        F1["18 个 HTML 页面<br/>web/static/"]
        F2[api.js / app.js 公共层]
    end
    subgraph Service["服务层 (B)"]
        S1[FastAPI 路由<br/>web/server.py]
        S2[模型加载与推理<br/>STATE + build_payload]
    end
    subgraph Data["数据层 (A)"]
        DB[(web/data/tomato.db<br/>8 张表)]
        UP[web/data/uploads/]
    end
    subgraph Algo["算法层 (B/C/A)"]
        A1[models/build 注册表]
        A2[data transforms/dataset]
        A3[gradcam]
    end
    subgraph Exp["实验与报告层 (D)"]
        E1[configs/*.yaml]
        E2[runs/*.pth / metrics.json]
        E3[results/*.csv + figures]
        E4[report/*.md]
    end

    D2 --> S1
    S1 --> F2
    F2 --> F1
    S1 --> DB
    S1 --> UP
    S2 --> A1
    S2 --> A2
    S2 --> A3
    E1 --> A1
    E2 --> S2
    S1 -.健康检查.-> D1
```

设计原则：

- **算法层只读复用**：`web/server.py` 只 `import src.*`，不写 `runs/`、`results/`，也不改 `app.py`。训练产物和服务推理共用同一套 `build_model` / `build_eval_transform` / `GradCAM`，保证演示与实验等价。
- **数据层唯一入口**：所有 SQL 经由 `web/db.py` 的函数，路由层只做字段契约，不直连数据库。
- **静态与 API 同源**：FastAPI 既托管 `web/static/` 又暴露 `/api/*`，前端用相对基址 `/api`，无需跨域配置。
- **结果与代码分离**：`.pth`、`tomato.db`、`uploads/` 不入库（`.gitignore`），权重走 GitHub Release，保证仓库轻量且可复现。

---

## 3. 数据架构

> 详细表结构与 ER 图见 [`database.md`](./database.md)，本节只讲设计要点与各表在系统中的角色。

### 3.1 八张表的职责

| 表 | 作用 | 关键设计 |
|---|---|---|
| `users` | 账号与角色 | `role` ∈ {user, admin}；密码 PBKDF2 哈希 |
| `sessions` | 登录会话 | `sid` 主键，`expires_at`，Cookie `tg_sid` 对应；TTL 7 天 |
| `datasets` | 数据集与版本 | `parent_id` 形成版本树，名字唯一 |
| `images` | 图片元数据 | `sha256` 唯一去重；`class_name` 六类或 NULL；`split`/`label_source`/`group_id` |
| `dataset_images` | 数据集-图片多对多 | 保存某版本下的 split/class_name/group_id，版本化不改原表 |
| `annotations` | 盲标任务与复审留痕 | `assignee`（A/B/C/D 槽位）、`original_label`/`label`/`final_label`、状态机 |
| `model_versions` | 模型权重登记与启停 | 部分唯一索引保证全局仅一个 `is_active=1` |
| `predictions` | 识别历史 | `user_id` 隔离；`image_id` 可空（删图不丢历史）；存 top3_json 与 inference_ms |

### 3.2 图片存储与去重

- 图片本体落盘在 `web/data/uploads/`，数据库只存相对路径、SHA-256 与元数据。
- 上传/导入时按 SHA-256 判重：`save_image_bytes` 返回 `{duplicate, image}`，重复图片不新增记录，避免污染训练集。
- 实测：划分文件共 **9350** 条，导入后 `images` 表 **9336** 条（14 张内容重复被去重）。报告中两个数字都可用，但必须说明口径。

### 3.3 数据集版本化

`datasets.parent_id` + `dataset_images` 让同一张图在不同版本里可以有不同标签或划分，**不修改 `images` 原表，也不污染冻结的原始划分**。导出训练集时以版本快照为准（见 §9.3）。

### 3.4 标注状态机

```
pending ──提交盲标──► passed   (label == original_label)
                 └──► conflict (label != original_label，待复审)
conflict ──管理员复审──► reviewed (写 final_label；驳回则回退 original_label)
```

`label`/`final_label` 额外允许 `invalid`（无效图片）、`uncertain`（无法确定），这两个不是训练类别。统计接口的 `agreed` 对应 `status='passed'` 计数，`reviewed` 对应 `status='reviewed'`。

### 3.5 识别历史的归属

- 未登录预测不落库，响应 `prediction_id: null`；
- 登录预测写 `predictions`，`prediction_id` 把本次响应与历史记录关联；
- 详情/删除接口校验 `user_id`，防止水平越权。

---

## 4. 后端服务设计

实现：`web/server.py`，单文件 FastAPI 应用，启动时 `init_model` 加载权重、`_bootstrap_data` 初始化数据库并登记默认模型。

### 4.1 路由总表

| 方法 | 路径 | 鉴权 | 用途 | 行号 |
|---|---|---|---|---|
| GET | `/api/health` | 公开 | 模型/设备/类别/激活模型 | 264 |
| GET | `/api/site-data` | 公开 | 前端展示数据（`site_data.json`） | 280 |
| POST | `/api/predict` | 公开* | 推理 + 热力图；登录用户写历史 | 287 |
| GET | `/api/images/{id}/file` | 登录 | 图片文件访问 | 336 |
| GET | `/api/images/{id}/raw` | 登录 | 图片文件访问（兼容别名） | 340 |
| POST | `/api/auth/register` | 公开 | 注册并下发会话 Cookie | 346 |
| POST | `/api/auth/login` | 公开 | 登录 | 358 |
| POST | `/api/auth/logout` | 登录 | 登出 | 369 |
| GET | `/api/auth/me` | 登录 | 当前用户（触发会话清理） | 377 |
| GET | `/api/history` | 登录 | 本人预测历史列表 | 384 |
| GET | `/api/history/{id}` | 登录+本人 | 历史详情 | 403 |
| DELETE | `/api/history/{id}` | 登录+本人 | 删除本人历史 | 436 |
| GET | `/api/models` | 公开 | 模型版本列表 | 464 |
| POST | `/api/models` | 管理员 | 登记模型版本 | 468 |
| POST | `/api/models/{id}/activate` | 管理员 | 切换激活模型 | 479 |
| GET | `/api/images` | 登录 | 图片列表（q/class/split + 分页） | 514 |
| GET | `/api/images/{id}` | 登录 | 图片详情 | 526 |
| GET | `/api/images/{id}/versions` | 登录 | 版本记录（当前唯一 v1） | 533 |
| POST | `/api/images` | 登录 | 上传图片（15MB 上限） | 550 |
| GET | `/api/annotations/next` | 登录 | 取一条盲标任务（隐藏原标签） | 572 |
| POST | `/api/annotations` | 登录 | 提交盲标 | 581 |
| GET | `/api/annotations/conflicts` | 管理员 | 冲突列表 | 598 |
| POST | `/api/annotations/{id}/review` | 管理员 | 复审裁决 | 616 |
| GET | `/api/annotations/stats` | 登录 | 标注统计（真实 by_class/by_slot） | 636 |
| GET | `/api/datasets` | 公开 | 数据集列表 | 685 |
| GET | `/api/datasets/{id}/export` | 管理员 | 导出 zip 或单 split csv | 689 |
| GET | `/` | 公开 | 返回 `index.html` | 729 |
| — | `app.mount("/", StaticFiles)` | — | 静态托管 `web/static/` | 733 |

> *`/api/predict` 本身匿名可调用以保证 Demo 可用，但只有登录用户的结果会落库。

### 4.2 会话与权限模型

- 登录成功后服务端 `db.create_session` 生成随机 `sid`，通过 `Set-Cookie: tg_sid`（`httponly`、`samesite=lax`、7 天）下发；不存前端 localStorage。
- `_require_user`：未登录抛 401；`_require_admin`：非 admin 抛 403。
- 上传路由用 `Depends(_require_user_dep)` 在解析 multipart **之前**鉴权，避免未登录请求先返回 422。
- 前端 `data-role` 隐藏按钮只是体验优化，**真正权限由后端守卫保证**。

### 4.3 核心链路一：推理与历史写入（`build_payload` + `/api/predict`）

1. 校验：非空、≤15MB、可被 PIL 解析为 RGB、最短边 ≥32px；
2. 统一预处理：`STATE["eval_tf"]`（来自 `build_eval_transform`，Resize256→CenterCrop224→Normalize）；
3. 加锁前向 + Grad-CAM（`GradCAM.explain` 需反传梯度，不包 `inference_mode`），得到 top3、热力图、推理耗时；
4. 拒识：top1 概率 < `--reject-threshold`（默认 0.6）时标 `uncertain` 并给提示；
5. 登录用户：`_save_upload` 落库判重 → `db.add_prediction` 写历史，回填 `prediction_id`。

### 4.4 核心链路二：盲标 → 冲突 → 复审

- `GET /api/annotations/next` 返回的任务**只含 task_id/image_id/image_url，绝不回传 original_label**，避免锚定；
- 提交后 `submit_annotation` 与原标签比对：一致 `passed`（接口返回 `agreed`），不一致 `conflict`；`invalid`/`uncertain` 直接作为特殊结果；
- 管理员在 `/conflicts` 看到预标注与盲标并列，`/review` 写 `final_label`；`decision=reject` 时回退原标签。

### 4.5 核心链路三：模型登记与启停

- 启动时 `_bootstrap_data` 把当前加载模型登记为 `version="default"` 并激活（幂等，已存在则跳过）；
- `model_versions` 的部分唯一索引保证全局只有一个激活模型；
- 管理员可 `/api/models` 登记新版本、`/activate` 切换；切换只改数据库激活位，在线推理进程的 `STATE` 模型需重启服务生效（当前设计）。

### 4.6 核心链路四：数据集导出

`/api/datasets/{id}/export`（管理员）调用 `db.export_dataset`，基于 `dataset_images` + `annotations` 生成 `train/val/test.csv` 与 `meta.json`：

- `format=zip`：打包四个文件下载；`format=csv&split=train`：下载单个 split；
- 复审改标用 `final_label`，判 `invalid` 的图被剔除；
- 已知边界：未复审的 `conflict` 记录当前仍会被导出（见 [`database.md`](./database.md) §6 跟踪项），导出前应尽量完成复审。

---

## 5. 前端设计

实现：`web/static/`，18 个页面 + 公共 `assets/js/api.js`、`assets/js/app.js` + 4 个 CSS + ECharts。无构建工具，直接静态托管。

### 5.1 页面矩阵

| 分组 | 页面 | 用途 | 归属 |
|---|---|---|---|
| 核心业务 | `data-manage.html` | 上传、列表、搜索分页、版本、数据集导出 | C |
|  | `annotate.html` | 盲标 / 复审 / 统计 三 Tab | C |
|  | `history.html` | 预测历史、详情、删除、CSV 导出 | C |
|  | `models.html` | 模型版本与指标、管理员启停 | C |
| 识别与实验 | `detect.html` | 单图识别（top3 + 热力图） | C |
|  | `batch.html` | 批量识别 | C |
|  | `gradcam.html` | 可解释性展示 | C |
|  | `robustness.html` | 扰动鲁棒性实验展示 | D/C |
|  | `crossdomain.html` | 跨域实验展示 | D/C |
|  | `compare.html` | 模型横向对比 | C |
| 站点信息 | `index.html` | 首页 | C/D |
|  | `library.html` | 模型/实验索引 | C/D |
|  | `dataset.html` | 数据集说明 | A |
|  | `disease.html` | 病害种类科普 | — |
|  | `reports.html` | 报告入口 | D |
|  | `about.html` | 关于 | — |
| 账号 | `login.html` / `register.html` | 登录 / 注册 | B/C |

### 5.2 公共契约：`api.js`

- 从 `<meta name="api-base" content="/api">` 读基址，页面不硬编码端口/域名；
- 统一 `TG.api.get/post/del`：自动带 `credentials:"same-origin"`、`cache:"no-store"`、JSON 序列化；FormData 不手动设 Content-Type（让浏览器生成 multipart boundary）；
- `ApiError(message, status, data)`：区分 401（登出跳转）、403（无权限）、404/501（接口未就绪）、413（文件过大）、5xx；
- 上传用 `XMLHttpRequest` 拿 `upload.progress`（fetch 不便获取上传进度），下载用 Blob + `Content-Disposition` 解析文件名；
- `TG.ui.loading/empty/error` 统一加载/空态/失败，`TG.escape` 转义动态文本防 XSS。

### 5.3 公共契约：`app.js`

- 统一注入导航与页脚；调用 `/api/health` 显示在线模型；
- `TG.applyRole(user)` 按 `data-role` 控制管理员元素显隐；
- Toast 通知、图片灯箱、时间/字节格式化、CSV 下载、移动端菜单。

### 5.4 管理员 / 普通用户视图差异

| 能力 | 普通用户 | 管理员 |
|---|---|---|
| 识别、看自己历史 | ✓ | ✓ |
| 盲标提交 | ✓ | ✓ |
| 数据管理（上传/列表） | ✓ | ✓ |
| 冲突复审 | ✗ | ✓（`/conflicts`、`/review`） |
| 模型登记与启停 | ✗（只读列表） | ✓ |
| 数据集导出 | ✗ | ✓ |

前端通过 `data-role` 控制可见性，后端接口再次鉴权，双重保证。

---

## 6. 算法与模型设计

### 6.1 模型注册表契约

`src/models/build.py` 用 `BackboneHeadNet` 统一包装，所有模型暴露 `.backbone` / `.head`：

- 训练脚本据此做分组学习率（`lr_backbone` / `lr_head`）和可选 `freeze_backbone`；
- `build_model(name, num_classes, pretrained)` 从注册表取模型，支持 `cnn`、`resnet18`、`mobilenet_v3_small`；
- MobileNetV3-Small 保留官方预训练的 `576→1024` 隐层，仅替换最后 `Linear(1024, 6)`，避免维度不匹配；
- `load_checkpoint` 兼容纯 state_dict / 带包装的 checkpoint，去除 DataParallel `module.` 前缀；`guess_model_name` 从 run 名推断架构。

### 6.2 统一数据与预处理

- `src/data/dataset.py::LeafDataset` 从 `data/splits/*.csv` 读划分，`build_loaders` 同时支持 clean 与 `corruption`/`severity` 扰动；
- `build_eval_transform`：`Resize(256) → CenterCrop(224) → ToTensor → Normalize(mean/std)`，训练/评测/Demo/服务端推理**共用同一函数与同一组 YAML 参数**，保证等价；
- `dedupe.py`、`splits.py` 负责划分冻结与防泄漏（`group_id` 同组不跨 train/val/test）。

### 6.3 Grad-CAM 可解释性

`src/models/gradcam.py` 自实现：

1. `register_forward_hook` 保存目标层激活；对输出张量 `register_hook` 保存梯度；
2. 对目标类别分数反向传播，梯度在 H/W 维求均值得通道权重；
3. 加权求和 → ReLU → 双线性插值回 224×224 → min-max 归一化 → jet 色图叠加；
4. CLI 复用 `build_loaders(cfg, corruption, severity)` 取扰动输入，并按类轮转抽样（`pick_balanced_indices`）保证六类各有样本；
5. `model.eval()` 只切换训练行为，**不能**用 `no_grad`/`inference_mode` 包裹（需要反传）。

### 6.4 训练 → 评测 → 产物管线

```
configs/<exp>.yaml
   │  python -m src.train --config ... --seed 42
   ▼
runs/<run_name>/        run_name = {exp_id}_{model}_{ft|scratch}_r{ratio*100}_s{seed}
   ├─ best.pth          (监控 macro_f1 保存最佳；含 state_dict/arch/class_names/cfg/val_metrics)
   └─ metrics.json      (val/test 指标 + 训练 history)
   │
   │  自动 append val + test 两行到 results/results.csv
   ▼
python -m src.eval --ckpt runs/<run>/best.pth --corruption blur --severity 3
   ▼
runs/<run>_eval_<cond>/eval.json  +  append 一行到 results/results.csv
```

训练细节：AdamW + 分组学习率（backbone 1e-4 / head 1e-3）、CosineAnnealingLR、可选 AMP（`torch.amp.GradScaler("cuda")`）、可选 class_weight=balanced、label_smoothing、早停（patience）。冻结时 `model.backbone.eval()` 以保留 BN running stats。

---

## 7. 训练与实验管线

### 7.1 配置体系（`configs/`）

| 配置 | 实验 | 含义 |
|---|---|---|
| `base.yaml` | 基线 | 公共 data/model/train 默认值 |
| `e0_resnet18_ft.yaml` | E0 | ResNet18 预训练 + 冻结 backbone（迁移学习下限） |
| `e1_resnet18_scratch.yaml` | E1a | ResNet18 从零训练 |
| `e1_resnet18_ft.yaml` | E1b | ResNet18 全量微调（主模型） |
| `e1_resnet18_ft_cw.yaml` | E1d | E1b + balanced 类别权重 |
| `e1_cnn_scratch.yaml` | E1c | 自建 CNN 从零 |
| `e1_mobilenet_v3_small.yaml` | E1e | MobileNetV3-Small 微调（轻量化候选） |
| `e2a_aug_none*.yaml` | E2a | 无数据增强（ft / scratch） |
| `e2c_aug_strong*.yaml` | E2c | 强数据增强（ft / scratch） |
| `e4a_color2seg.yaml` | E4a | color→segmented 跨域测试（背景依赖） |
| `e4b_seg2seg.yaml` | E4b | seg→seg 训练与测试 |
| `e3*` 通过 `src.eval --corruption` | E3 | 在 E1/E2 权重上评测扰动鲁棒性 |

### 7.2 结果产物

- `results/results.csv`：实验长表，每实验 val/test（或各扰动等级）一行，字段含 exp_id/model/pretrained/aug/seed/split/corruption/severity/acc/macro_f1/params_m；
- `results/summary.csv`：按实验聚合的均值/标准差（多 seed）；
- `results/model_cost.csv` / `model_cost_cpu.csv`：参数量、FLOPs、GPU/CPU 单张延迟（`scripts/profile_models.py`）；
- `results/figures/`：训练曲线、混淆矩阵、Grad-CAM 对比图（`scripts/make_figures.py`、`gradcam.py`）。

### 7.3 关键结论（服务当前主模型为 E1b ResNet18）

| 实验 | 模型 | test acc | test macro-F1 | 参数量 | 备注 |
|---|---|---|---|---|---|
| E0 | resnet18（冻结） | 0.9009 | 0.8907 | 11.18M | 迁移学习下限 |
| E1a | resnet18（从零） | 0.9815 | 0.9807 | 11.18M | — |
| **E1b** | **resnet18（微调）** | **0.9957** | **0.9953** | **11.18M** | **在线主模型** |
| E1c | cnn（从零） | 0.9758 | 0.9745 | 1.17M | — |
| E1d | resnet18 + 类别权重 | 0.9950 | 0.9950 | 11.18M | — |
| E1e | mobilenet_v3_small | 0.9957 | 0.9958 | 1.52M* | 轻量化候选 |

> *`results.csv` 中为 1.52M（保留两位），`count_parameters` 实测 1.524M。

模型成本（batch=1）：

| 模型 | Params | FLOPs | GPU p50 延迟 | CPU p50 延迟 |
|---|---|---|---|---|
| cnn | 1.175M | 5.173G | 1.041 ms | 21.630 ms |
| mobilenet_v3_small | 1.524M | 0.111G | 3.959 ms | 19.662 ms |
| resnet18 | 11.18M | 3.627G | 1.840 ms | 27.898 ms |

> FLOPs 最低不等于所有设备最快：本机 GPU 上 MobileNet 反而慢于 ResNet18（深度可分离卷积的硬件利用差异），但 CPU 上更快。选型需结合目标设备实测，详见报告可解释性与效率章节。

实验观察（详见 [`report/`](../report/)）：E2c 强增强显著提升 E3 扰动鲁棒性（blur s5 macro-F1 从 ~0.37 提升到 ~0.60）；E4a color→segmented 跌至 0.6835，提示模型对背景存在依赖，与 Grad-CAM 热区观察相互印证。

### 7.4 报告

`report/` 为研究论文结构：`abstract / introduction / data_and_setup / method / results / interpretability / conclusion / references`，由 `full_report.md` 聚合。系统设计不在论文正文中，独立在本文档维护，避免论文与工程文档混杂。

---

## 8. 数据闭环与多人协作

### 8.1 盲标槽位分配

- `annotations.assignee` 记录任务归属，180 条盲标任务按 A/B/C/D 轮转，**每槽位 45 张**；
- `next_blind_task(assignee=...)` 只取自己的 pending 任务；`annotation_stats` 的 `by_slot` 可核对每人进度；
- `backfill_assignees` 幂等补齐缺失槽位，重复执行不覆盖已有分配。

### 8.2 跨库标注合并（C 槽位交接范例）

各成员本地 `tomato.db` 是独立初始化的，`image_id` 自增主键各不相同，**不能直接合并或覆盖权威库**。解决方案：

1. **导出**：`scripts/export_c_slot.py` 联表 `annotations`+`images`，只导出 `assignee='C'` 且非 pending 的记录，输出 `data/exports/c_slot_annotations.csv`（45 条 + 表头），按 **SHA-256** 对齐，不依赖本地 image_id；先回滚 `note` 含"联调"的测试行，避免污染。
2. **合并**：`scripts/merge_c_slot.py` 在权威库上：
   - 用 `sha256` 找到目标图片与 `assignee='C'` 的标注任务；
   - **只更新仍为 `pending` 的记录**，已 submitted/passed/conflict/reviewed 全部跳过 → 幂等，重复执行不覆盖他人结果；
   - 重新计算 `match_result`，按一致与否写 `passed`/`conflict`；
   - 支持 `--dry-run` 先统计 matched/updated/skipped/missing，不写库。

> 45 条记录为 **AI-辅助** 标注（备注含置信度），不是纯人工盲标；合并脚本已用模拟库验证幂等（首次写 45 条、二次全跳过），但是否在 D 的权威库执行以权威库持有方确认为准。

### 8.3 完整闭环

```
上传/导入图片 ──► images 表(SHA-256 去重)
      │
      ├── 划分到 dataset_images (版本快照)
      │
      ├── 盲标任务(assignee A/B/C/D) ──提交──► passed / conflict
      │                                      │
      │                                管理员复审 ──► reviewed + final_label
      │                                      │
      └── export_dataset ──► 训练集 CSV ──► 重新训练 ──► 新模型版本登记/激活
```

---

## 9. 安全与权限

| 维度 | 措施 | 位置 |
|---|---|---|
| 认证 | PBKDF2 哈希存密码；会话 sid 随机、7 天 TTL、httponly Cookie | `db.py`、`server.py` |
| 越权 | 历史详情/删除校验 `user_id`；模型/导出/复审 `_require_admin` | `server.py:409,442,471,481,594,693` |
| 注入 | 全部参数化 SQL（`db.py` 统一封装，无字符串拼接 SQL） | `db.py` |
| 上传 | 15MB 上限、PIL 真实解析、最短边 ≥32、SHA-256 去重 | `server.py:290-300,550` |
| XSS | 前端 `TG.escape` 转义动态文本；图片返回 `FileResponse` | `api.js`、`server.py` |
| 拒识 | top1 概率 < 阈值标 uncertain，不硬判（非完整开集识别） | `server.py:233`、`app.py` |
| 单激活模型 | 部分唯一索引从数据库层保证 | `db.py` SCHEMA |

已知边界：前端隐藏管理员按钮不是安全措施，权限以后端为准；拒识阈值不能识别所有非六类输入；SQLite 适合单机/小组规模，高并发需迁移数据库（见 §11）。

---

## 10. 部署与运行

> 操作步骤与常见问题见 [`DEPLOY.md`](../DEPLOY.md)，本节只讲部署架构。

### 10.1 本地启动

```powershell
pip install -r requirements-web.txt
python web/server.py            # http://127.0.0.1:8000
# 或一键脚本（自检 Python/权重/依赖）
.\start.ps1
```

启动时：`init_model` 加载权重（默认 `runs/e1b_resnet18_ft_r100_s42/best.pth`）→ `_bootstrap_data` 建库 + 迁移旧 `users.json` + 登记默认模型 → uvicorn 监听。

### 10.2 Docker

`Dockerfile`（`python:3.11-slim`，CPU torch）：

- 镜像**不含权重和数据集**，`.dockerignore` 排除；
- 运行时挂载 `runs/`（权重，只读）和 `web/data/`（数据库 + 上传图，可写）；
- 自带 `HEALTHCHECK` 轮询 `/api/health`，`docker ps` 显示 `(healthy)`；
- 命令：`docker build -t tomato-guard .` → `docker run -p 8000:8000 -v runs:/app/runs:ro -v web/data:/app/web/data tomato-guard`。

> Docker 实际构建在开发机未验证（无 Docker），命令按标准写法给出，首次使用需补跑确认——报告中不得写成已验证。

### 10.3 数据持久化

`web/data/` 目录同时包含 `tomato.db` 和 `uploads/`，挂一个卷即可覆盖两者；二者均已 `.gitignore`，不随仓库分发。权重走 GitHub Release（`v1.0-e1b`），仓库内无 `.pth`。

### 10.4 健康检查

`GET /api/health` 返回模型名、参数量、设备、类别列表、拒识阈值与当前激活模型，供容器 HEALTHCHECK 与前端在线状态显示使用。`scripts/check_deploy.py` 提供 16 项本地/部署验收。

---

## 11. 非功能与已知边界

| 项 | 现状 | 边界/后续 |
|---|---|---|
| 并发 | 推理用进程内 `LOCK` 串行；SQLite WAL | 适合小组演示；高并发需换数据库 + 推理服务拆分 |
| 模型热切换 | 激活位改数据库，在线进程需重启加载 | 如需不重启切换，需加权重热加载逻辑 |
| FLOPs vs 延迟 | FLOPs 低 ≠ 所有设备最快（见 §7.3） | 选型必须目标设备实测 |
| Grad-CAM | 空间敏感性可视化 | 是相关性证据，不是模型理解病害的因果证明 |
| 拒识阈值 | softmax 概率阈值 | 不是完整开集/异常检测 |
| 实验显著性 | 多数实验单 seed（summary.csv 记录多 seed 均值/std 的有限项） | 结论按"观察"表述，不外推统计显著性 |
| Docker | 命令就绪，未在本机实建 | 首次部署需验证 |
| 图片版本 | 无独立版本表，接口返回唯一 v1 | 真正多次替换追溯需新增版本模型 |
| 导出 conflict | 未复审冲突图仍会被导出 | 导出前应完成复审（database.md §6 跟踪） |
| OpenMP | 启动脚本已设 `KMP_DUPLICATE_LIB_OK` | 自写脚本直接 import torch 时需手动设置 |
| 代理 | Gradio 绑定 `127.0.0.1` 避免 Windows 代理 502 | — |
| PR 状态口径 | 本文基线 main 0aab724 已含 PR #20–#24 | 引用时按实际合入状态表述，不把未合并 PR 写成已完成 |

---

## 12. 附录

### 12.1 复现命令清单

```powershell
# 0. 环境（需要时避免 OpenMP 冲突）
$env:KMP_DUPLICATE_LIB_OK = "TRUE"

# 1. 训练（例：E1b 主模型）
python -m src.train --config configs/e1_resnet18_ft.yaml --seed 42

# 2. 评测（例：在 E1b 权重上测 blur severity 3）
python -m src.eval --config configs/base.yaml --ckpt runs/e1b_resnet18_ft_r100_s42/best.pth --corruption blur --severity 3

# 3. 模型成本
python scripts/profile_models.py --device cuda --out results/model_cost.csv
python scripts/profile_models.py --device cpu  --out results/model_cost_cpu.csv

# 4. Grad-CAM
python -m src.models.gradcam --config configs/e1_mobilenet_v3_small.yaml --ckpt runs/e1e_mobilenet_v3_small_ft_r100_s42/best.pth --corruption clean --num 8
python -m src.models.gradcam --config configs/e1_mobilenet_v3_small.yaml --ckpt runs/e1e_mobilenet_v3_small_ft_r100_s42/best.pth --corruption blur --severity 4 --num 8

# 5. 出图
python scripts/make_figures.py

# 6. 数据准备 / Web 展示数据
python web/db.py init
python scripts/build_web_data.py

# 7. 启动 Web 服务
python web/server.py --port 8000

# 8. 部署验收
python scripts/check_deploy.py

# 9. C 槽位导出与合并（权威库持有方执行）
python scripts/export_c_slot.py
python scripts/merge_c_slot.py --csv data/exports/c_slot_annotations.csv --dry-run
python scripts/merge_c_slot.py --csv data/exports/c_slot_annotations.csv
```

### 12.2 代码定位速查表

| 想找 | 文件 | 行/位置 |
|---|---|---|
| 后端所有路由 | `web/server.py` | 264–733 |
| 推理+写历史链路 | `web/server.py` | `build_payload` 204；`predict` 287 |
| 鉴权守卫 | `web/server.py` | `_require_user` 121；`_require_admin` 128 |
| 模型加载与启动 | `web/server.py` | `init_model` 156；`main` 758；`_bootstrap_data` 737 |
| 8 张表建表 SQL | `web/db.py` | `SCHEMA` |
| 图片查询/计数 | `web/db.py` | `list_images` 607；`count_images` 635 |
| 盲标/提交/统计/导出 | `web/db.py` | `next_blind_task` 727；`submit_annotation` 752；`annotation_stats` 833；`export_dataset` 888 |
| 模型版本管理 | `web/db.py` | `register_model` 976；`activate_model` 999；`get_active_model` 1009 |
| 预测历史 | `web/db.py` | `add_prediction` 1014；`get_prediction` 1049；`delete_prediction` 1060 |
| 模型注册表 | `src/models/build.py` | `build_model`、`_make_mobilenet_v3_small` |
| 统一预处理 | `src/data/transforms.py` | `build_eval_transform` |
| 数据集/扰动加载 | `src/data/dataset.py` | `build_loaders` |
| Grad-CAM | `src/models/gradcam.py` | `GradCAM.explain`、CLI `main` |
| 训练入口 | `src/train.py` | `main` 94 |
| 评测入口 | `src/eval.py` | `main` 27 |
| 前端统一请求 | `web/static/assets/js/api.js` | `request`、`ApiError` |
| 前端公共壳 | `web/static/assets/js/app.js` | 导航/鉴权/`applyRole` |
| 部署 | `Dockerfile`、`DEPLOY.md` | 根目录 |

### 12.3 术语表

| 术语 | 含义 |
|---|---|
| E0–E4 | 实验系列编号：基线 / 主实验 / 增强消融 / 鲁棒性 / 跨域 |
| ft / scratch | 预训练微调 / 从零训练 |
| macro-F1 | 各类 F1 的算术平均，对类别不均衡更稳健 |
| Grad-CAM | 梯度加权类激活图，可视化模型关注区域 |
| SHA-256 | 图片内容哈希，用于跨库去重与对齐 |
| assignee 槽位 | 盲标任务归属（A/B/C/D），每人 45 张 |
| prediction_id | 一次预测在 `predictions` 表中的主键，关联历史与详情 |
| `tg_sid` | 登录会话 Cookie 名 |
| `STATE` | `server.py` 进程内的模型/预处理/相机运行时状态 |

---

*本文随 main 演进维护；如代码与本文冲突，以 `main` 实际代码为准并更新本文。*
