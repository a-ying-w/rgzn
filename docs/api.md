# 接口清单（D 岗维护）

服务地址默认 `http://127.0.0.1:8000`，启动方式见 `DEPLOY.md`。

本清单只收录**当前代码已实现**的接口。数据库与标注相关接口由 A、B 开发中，实现后追加到第 6 节，不提前写进正式表。

---

## 1. 通用约定

| 项目 | 约定 |
|---|---|
| 数据格式 | 请求与响应均为 JSON，上传接口除外 |
| 字符编码 | UTF-8 |
| 认证方式 | Cookie，名为 `tg_sid`，`HttpOnly`、`SameSite=Lax`、有效期 7 天 |
| 错误格式 | `{"detail": "错误说明"}`，字段固定为 `detail` |
| 参数校验失败 | 返回 422，由 FastAPI 自动生成 |
| 接口前缀 | 全部为 `/api/*`，`/` 为前端静态页面 |

---

## 2. 接口总表

| # | 方法 | 路径 | 说明 | 需登录 |
|---|---|---|---|---|
| 1 | GET | `/api/health` | 健康检查，返回模型与类别 | 否 |
| 2 | GET | `/api/site-data` | 实验展示数据 | 否 |
| 3 | POST | `/api/predict` | 单张图片识别 | 否 |
| 4 | POST | `/api/auth/register` | 注册并自动登录 | 否 |
| 5 | POST | `/api/auth/login` | 登录 | 否 |
| 6 | POST | `/api/auth/logout` | 登出 | 否（幂等） |
| 7 | GET | `/api/auth/me` | 当前登录用户 | 否（未登录返回 null） |

---

## 3. 接口详情

### 3.1 GET /api/health

健康检查，用于启动验收与容器探活。

**响应 200**

```json
{
  "ok": true,
  "model": "resnet18",
  "params_m": 11.18,
  "device": "cpu",
  "ckpt": "D:/projects/ai/plant/runs/e1b_resnet18_ft_r100_s42/best.pth",
  "classes": [
    {"class_name": "Tomato___Bacterial_spot", "cn": "番茄细菌性斑点病", "en": "Bacterial Spot"}
  ],
  "reject_threshold": 0.6
}
```

`classes` 实际返回 6 项，此处只列 1 项示意。`ckpt` 为绝对路径，可据此确认加载的是哪个权重。

---

### 3.2 GET /api/site-data

原样返回 `web/data/site_data.json`，供前端实验展示页使用。

**响应 200**，顶层键如下：

| 键 | 类型 | 说明 |
|---|---|---|
| `generated_at` | string | 数据生成时间 |
| `meta` | object | 实验与数据集概况 |
| `models` | array | 模型对比结果 |
| `robustness` | object | 三扰动 × 五等级的鲁棒性结果 |
| `crossdomain` | object | E4 跨域结果 |
| `aug_ablation` | object | E2 增强消融 |
| `diseases` | array | 六类病害科普 |
| `images` | object | 图片资源映射 |
| `figures` | array | 图表清单 |
| `cost` / `cost_cpu` | array | 参数量、FLOPs、推理延迟 |
| `history_best` | array | 训练曲线数据 |
| `class_order` | array | 类别顺序 |

该文件由 `scripts/build_web_data.py` 生成，不手工编辑。

**错误**

| 状态码 | 场景 |
|---|---|
| 500 | `site_data.json` 不存在，提示先运行 `scripts/build_web_data.py` |

---

### 3.3 POST /api/predict

单张图片识别，返回 top3 与 Grad-CAM 三种图。

**请求**：`multipart/form-data`，字段名固定为 `file`。

```bash
curl -X POST http://127.0.0.1:8000/api/predict -F "file=@leaf.jpg"
```

**限制**

| 项目 | 限制 |
|---|---|
| 文件大小 | 不超过 15MB |
| 格式 | JPG / PNG，需能被 PIL 解析 |
| 最小尺寸 | 最短边不小于 32 像素 |

**响应 200**

```json
{
  "ok": true,
  "filename": "leaf.jpg",
  "model": "resnet18",
  "device": "cpu",
  "params_m": 11.18,
  "inference_ms": 708.1,
  "top1": {
    "class_name": "Tomato___Bacterial_spot",
    "cn": "番茄细菌性斑点病",
    "en": "Bacterial Spot",
    "prob": 0.929,
    "disease_id": "bacterial-spot"
  },
  "top3": ["…3 项，按概率降序…"],
  "uncertain": false,
  "note": null,
  "images": {
    "original": "data:image/jpeg;base64,…",
    "heatmap": "data:image/jpeg;base64,…",
    "overlay": "data:image/jpeg;base64,…"
  },
  "input_size": [1024, 768]
}
```

| 字段 | 说明 |
|---|---|
| `uncertain` | 最高置信度低于 `reject_threshold` 时为 `true` |
| `note` | `uncertain` 为真时给出拍摄建议，否则为 `null` |
| `images` | 三张图均为 base64 data URL，可直接放进 `<img src>` |
| `input_size` | 原图宽高，单位为像素 |

**错误**

| 状态码 | 场景 | detail |
|---|---|---|
| 400 | 文件为空 | 空文件 |
| 400 | 无法解析 | 无法解析图片，请上传 JPG / PNG 格式 |
| 400 | 尺寸过小 | 图片尺寸过小，至少 32×32 |
| 413 | 超过 15MB | 图片超过 15MB，请压缩后再上传 |

---

### 3.4 POST /api/auth/register

注册并直接下发登录 Cookie。

**请求**

```json
{"username": "zhangsan", "password": "1234"}
```

| 字段 | 约束 |
|---|---|
| `username` | 2-32 字符，不能是 `admin` 或 `user` |
| `password` | 4-64 字符，服务端以 PBKDF2-SHA256（12 万次迭代）加盐存储 |

**响应 200**

```json
{"ok": true, "user": {"username": "zhangsan", "role": "user", "created_at": "2026-11-30T02:00:00+00:00"}}
```

同时返回 `Set-Cookie: tg_sid=…`。

**错误**

| 状态码 | 场景 |
|---|---|
| 400 | 用户名已被占用（含重复注册与保留名） |
| 422 | 用户名或密码长度不符合约束 |

---

### 3.5 POST /api/auth/login

**请求**：同注册。

**响应 200**：`{"ok": true, "user": {…}}`，并下发 `tg_sid`。

**错误**

| 状态码 | 场景 |
|---|---|
| 401 | 用户名或密码错误 |

用户名不存在与密码错误返回同一提示，不区分，避免账号探测。

---

### 3.6 POST /api/auth/logout

清除服务端会话并删除 Cookie。

**响应 200**

```json
{"ok": true}
```

未登录调用也返回 200，属幂等操作。

---

### 3.7 GET /api/auth/me

查询当前登录用户。

**响应 200（已登录）**

```json
{"user": {"username": "zhangsan", "role": "user", "created_at": "2026-11-30T02:00:00+00:00"}}
```

**响应 200（未登录）**

```json
{"user": null}
```

注意：未登录返回 `user: null` 而不是 401，前端据此判断。

---

## 4. 权限现状

| 角色 | 获取方式 | 现有权限 |
|---|---|---|
| 未登录 | 默认 | 可调 health、site-data、predict；auth/me 返回 null |
| `user` | 注册 | 同上 + logout、me |
| `admin` | 仅由 `web/data/users.json` 预置 | 目前与 user 无差别，管理接口尚未实现 |

现状说明：`/api/predict` **不需要登录**，识别记录存在浏览器 localStorage，服务端不保存。这是后续要改的点，见第 6 节。

---

## 5. 待实现接口（规划中，勿当作已完成）

以下接口在分工方案中已约定，代码尚未合入。实现后由 A/B 提供真实返回样例，D 再补进第 3 节。

| 方法 | 路径 | 负责 |
|---|---|---|
| POST | `/api/images` | B |
| GET | `/api/annotations/next` | B |
| POST | `/api/annotations` | B |
| GET | `/api/annotations/conflicts` | B |
| POST | `/api/annotations/{id}/review` | B |
| GET | `/api/annotations/stats` | B |
| GET | `/api/datasets/{id}/export` | B |
| GET / DELETE | `/api/history` | B |
| GET | `/api/models` | B |
| POST | `/api/models/{id}/activate` | B |

已冻结的字段级约定：

- 盲标任务响应只能含 `task_id`、`image_id`、`image_url`，**不得含原标签**。
- 标注允许 `invalid`（无效图片）与 `uncertain`（无法确定），两者不是训练类别。
- `predict` 现有响应结构不变，只新增 `prediction_id`。
