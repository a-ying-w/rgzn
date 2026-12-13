# 系统架构（D 岗维护）

> ⚠️ **本文档已过时**：写于功能未齐阶段，其中标注为"待建"的数据库、`/api/history`、`/api/annotations`、`/api/datasets` 等功能现已全部合入 main。全组当前真实的系统设计请以 [`system_design.md`](./system_design.md) 为准；本文保留作为早期设计快照参考。

本文描述 Web 系统的现状架构与目标架构。图中"现有"部分均可在代码中对应到具体文件，"待建"部分标注清楚，不做已完成处理。

---

## 1. 分层总览（现状）

```mermaid
flowchart TB
    subgraph FE["前端 · web/static（原生 HTML/CSS/JS，16 个页面）"]
        F1["识别类<br/>index · detect · batch"]
        F2["实验展示类<br/>models · compare · robustness · crossdomain · dataset"]
        F3["账号与本地记录<br/>login · register · history"]
        F4["内容类<br/>disease · library · gradcam · reports · about"]
    end

    subgraph BE["后端 · web/server.py（FastAPI）"]
        B1["/api/health 健康检查"]
        B2["/api/predict 推理"]
        B3["/api/auth/* 注册登录"]
        B4["/api/site-data 展示数据"]
        B5["STATE 模型常驻内存"]
        B6["SESSIONS 会话（内存）"]
        B7["users.json 账号（文件）"]
    end

    subgraph CORE["算法层 · src/（只读复用，不写 runs/、results/）"]
        C1["config.py 配置加载"]
        C2["models/build.py 模型注册表"]
        C3["models/gradcam.py Grad-CAM"]
        C4["data/transforms.py 预处理"]
        C5["data/dataset.py 数据加载"]
    end

    subgraph ASSET["产物与资产"]
        A1["runs/&lt;exp&gt;/best.pth 权重"]
        A2["results/results.csv 结果长表"]
        A3["data/splits/*.csv 冻结划分"]
        A4["web/data/site_data.json"]
    end

    FE -->|"HTTP / JSON"| BE
    B2 --> B5
    B5 --> C2
    B2 --> C3
    B2 --> C4
    B3 --> B6
    B3 --> B7
    B4 --> A4
    B5 --> A1
```

要点：

- 前端是原生页面，没有构建步骤，直接由 FastAPI 用 `StaticFiles` 托管在 `/`。
- 后端只在启动时加载一次模型到内存（`STATE`），每次请求复用，不重复加载。
- 后端不修改算法层产物，只读取权重与配置。

---

## 2. 单张识别请求链路

```mermaid
sequenceDiagram
    participant U as 浏览器
    participant S as FastAPI
    participant T as 预处理
    participant M as ResNet18
    participant G as Grad-CAM

    U->>S: POST /api/predict（multipart，字段名 file）
    S->>S: 校验非空 / ≤15MB / 可解析 / 最短边≥32
    S->>T: Resize 256 → CenterCrop 224 → Normalize
    T->>M: 前向计算
    M->>G: 取 layer4 特征与梯度
    G-->>S: cam 热力图 + 类别概率
    S->>S: 排序取 top3，判断置信度是否低于 0.6
    S-->>U: top3 + 原图/热力图/叠加图（base64）+ inference_ms
```

关键实现位置：

| 环节 | 文件 |
|---|---|
| 请求校验 | [web/server.py](file:///d:/projects/ai/plant/web/server.py#L315-L328) |
| 推理与出图 | [web/server.py](file:///d:/projects/ai/plant/web/server.py#L233-L287) |
| 模型加载 | [web/server.py](file:///d:/projects/ai/plant/web/server.py#L186-L222) |
| 预处理 | [src/data/transforms.py](file:///d:/projects/ai/plant/src/data/transforms.py) |
| Grad-CAM | [src/models/gradcam.py](file:///d:/projects/ai/plant/src/models/gradcam.py) |

置信度低于 `--reject-threshold`（默认 0.6）时返回 `uncertain: true` 和一段提示，不强行归类。

---

## 3. 训练到展示的离线链路（不在 Web 运行时执行）

```mermaid
flowchart LR
    P1["PlantVillage 原始数据"] --> P2["prepare_data.py<br/>pHash 去重 + 分层划分"]
    P2 --> P3["data/splits/*.csv<br/>冻结只读"]
    P3 --> P4["src/train.py<br/>训练"]
    P4 --> P5["runs/&lt;exp&gt;/best.pth"]
    P4 --> P6["results/results.csv<br/>只追加"]
    P5 --> P7["src/eval.py<br/>干净集 + 15 组扰动"]
    P7 --> P6
    P6 --> P8["make_figures.py<br/>出图"]
    P6 --> P9["build_web_data.py"]
    P9 --> P10["web/data/site_data.json"]
    P10 --> P11["前端实验展示页"]
```

训练与评测全部离线执行，`web/server.py` 不提供训练接口。这是有意的：训练是重任务，挂进长期运行的服务里容易被误触发。

---

## 4. 前端页面与后端接口对应

| 页面 | 主要接口 | 数据来源 |
|---|---|---|
| index / detect / batch | `POST /api/predict` | 实时推理 |
| history | 无（浏览器 localStorage） | 本地存储 |
| models / compare / robustness / crossdomain / dataset | `GET /api/site-data` | `web/data/site_data.json` |
| login / register | `POST /api/auth/login`、`/register`、`GET /auth/me` | 账号文件 + 内存会话 |
| disease / library / gradcam / reports / about | 无 | 静态内容 |

---

## 5. 目标架构（数据库与标注闭环，待 A/B/C 完成）

```mermaid
flowchart TB
    FE2["前端<br/>新增：数据管理 · 标注中心 · 模型管理"] --> BE2["FastAPI"]
    BE2 --> DB[("SQLite<br/>users / sessions / datasets<br/>images / annotations<br/>predictions / model_versions")]
    BE2 --> IMG["上传图片目录<br/>（路径待 A 定稿）"]
    BE2 --> W["runs/&lt;exp&gt;/best.pth"]
    DB --> EXP["数据版本导出"] --> TRAIN["训练 / 评测"] --> W
    TRAIN --> DB
```

与现状的差异：

| 项目 | 现状 | 目标 |
|---|---|---|
| 账号 | `web/data/users.json` | `users` 表 |
| 会话 | 内存字典，重启失效 | `sessions` 表 |
| 识别历史 | 浏览器 localStorage | `predictions` 表，按用户隔离 |
| 数据标注 | 无 | `images` + `annotations`，支持盲标与复审 |
| 模型版本 | 无登记，路径写死 | `model_versions` 表，可切换启用 |

目标架构中的表结构以 A 的建表语句为准，本文不预设字段。

---

## 6. 目录职责

| 目录 | 职责 | 归属 |
|---|---|---|
| `web/static/` | 前端页面与样式 | C |
| `web/server.py` | FastAPI 服务与接口 | B |
| `web/data/` | 账号文件、前端展示数据 | A/B 交界，改动前需确认 |
| `src/data/` | 数据集、划分、增强、扰动 | A |
| `src/models/` | 模型注册表、Grad-CAM | B/C |
| `src/train.py`、`src/eval.py` | 训练与评测 | B |
| `scripts/` | 数据处理、出图、验收脚本 | A/D 分工，见各脚本头部 |
| `results/` | 结果长表与图表 | 只追加，不改写 |
| `report/` | 报告正文与配图 | D |
| `DEPLOY.md`、`Dockerfile`、`start.ps1`、`scripts/check_deploy.py` | 部署与部署验收 | D |

---

## 7. 设计取舍说明

| 取舍 | 原因 |
|---|---|
| 服务启动时一次性加载模型 | 单模型场景，避免每请求加载带来的秒级延迟 |
| 前端不引入框架 | 页面以展示和表单为主，原生实现无构建依赖，部署最简单 |
| 训练不进 Web 服务 | 训练耗时长、资源占用高，在线触发风险大于收益 |
| 图片用 base64 回传 | 免去静态文件生命周期管理，单张图体积可控 |
| Grad-CAM 不包在 `inference_mode` 里 | 需要反传梯度才能生成热力图 |
