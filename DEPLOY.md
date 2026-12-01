# 部署与运行说明（D 岗维护）

面向"拿到仓库的人如何把 Web 服务跑起来"。算法实验部分见 `README.md`，本文只讲 Web 服务。

实测环境：Windows 11 + Python 3.13.9 + torch 2.14.0+cpu，CPU 推理，`scripts/check_deploy.py` 16/16 通过。

---

## 1. 环境要求

| 项目 | 要求 | 说明 |
|---|---|---|
| Python | 3.10 及以上 | 实测 3.13.9 |
| 内存 | 4GB 以上 | 模型加载约占用 300MB |
| 显卡 | 不需要 | 纯 CPU 可跑，单张推理约 0.7 秒 |
| 端口 | 8000 | 被占用可用 `--port` 改 |

---

## 2. 获取权重（必须做，否则起不来）

仓库不包含 `*.pth`，权重单独发布在 GitHub Release。

| 项目 | 值 |
|---|---|
| 发布页 | https://github.com/a-ying-w/rgzn/releases/tag/v1.0-e1b |
| 直链 | https://github.com/a-ying-w/rgzn/releases/download/v1.0-e1b/best.pth |
| 大小 | 44,793,924 字节（约 42.7 MB） |
| SHA256 | `2600FB1C44DD13CFE10F7392BC1F85BBB437D877099FD01A742BDF283EA57EBF` |

**必须放回这个路径**，`web/server.py` 默认从这里读：

```
runs/e1b_resnet18_ft_r100_s42/best.pth
```

PowerShell 下载并校验：

```powershell
New-Item -ItemType Directory -Force runs\e1b_resnet18_ft_r100_s42 | Out-Null
curl.exe -L -o runs\e1b_resnet18_ft_r100_s42\best.pth `
  https://github.com/a-ying-w/rgzn/releases/download/v1.0-e1b/best.pth
(Get-FileHash runs\e1b_resnet18_ft_r100_s42\best.pth -Algorithm SHA256).Hash
```

哈希对不上就是下载坏了，重下，不要凑合。

---

## 3. 本地启动

```powershell
# 1) 装 Web 依赖（不含训练用的 gradio 等）
pip install -r requirements-web.txt

# 2) 一键启动
.\start.ps1

# 3) 浏览器打开
#    http://127.0.0.1:8000
```

数据库在服务启动时会自动初始化，并把旧的 `web/data/users.json` 账号迁移进来（幂等，重复启动不会重复迁移）。需要手动建库时：

```powershell
python web/db.py init      # 建库建表
python web/db.py schema    # 查看建表 SQL
```

库文件在 `web/data/tomato.db`，上传图片在 `web/data/uploads/`，两者都已被 `.gitignore` 忽略。表结构见 `docs/database.md`。

`start.ps1` 会依次检查 Python、权重、依赖，缺什么直接报缺什么，不会让你看到一个看不懂的报错。

不想用脚本，等价命令：

```powershell
python web/server.py --port 8000
```

局域网访问（同组同学用你电脑演示时）：

```powershell
.\start.ps1 -BindHost 0.0.0.0
```

此时 Windows 防火墙会弹提示，需要允许；访问地址换成你本机的内网 IP。

### 3.1 服务启动参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--config` | `configs/base.yaml` | 类别、预处理参数都从这里读 |
| `--ckpt` | `runs/e1b_resnet18_ft_r100_s42/best.pth` | 权重路径 |
| `--host` | `127.0.0.1` | 改 `0.0.0.0` 才能被局域网访问 |
| `--port` | `8000` | 端口 |
| `--device` | 自动 | 有 CUDA 用 CUDA，否则 CPU |
| `--reject-threshold` | `0.6` | 低于此置信度返回"不确定"提示 |

---

## 4. 部署验收

一条命令验完环境、权重、模型、服务和真实推理：

```powershell
python scripts/check_deploy.py
```

预期输出（节选）：

```
[PASS] Python 版本 — 3.13.9
[PASS] Web 依赖齐全 — 9 个包
[PASS] 权重文件存在 — 44.8 MB
[PASS] 权重 SHA256 — 一致
[PASS] 模型可加载 — resnet18 · 11.18M 参数 · CPU
[PASS] 服务启动 /api/health — resnet18 · cpu
[PASS] /api/predict 返回合法结果 — 番茄细菌性斑点病 0.929 · 708.1 ms

16/16 项通过
```

只查环境和权重、不起服务（没装 torch 或想快速自查时）：

```powershell
python scripts/check_deploy.py --skip-serve
```

全部通过返回 0，任一失败返回 1，可直接作为答辩演示或 CI 的一步。

---

## 5. Docker 部署

> 本次未在本机验证（开发机未安装 Docker），命令按标准写法给出，首次使用请先跑一遍确认。

### 5.1 构建

```powershell
docker build -t tomato-guard .
```

镜像内**不包含权重和数据集**，`.dockerignore` 已排除。torch 走 CPU 源，体积比默认小。

### 5.2 运行

权重和数据库通过挂载提供，不要打进镜像：

```powershell
docker run --rm -p 8000:8000 -v "${PWD}\runs:/app/runs:ro" tomato-guard
```

数据库和上传图片必须挂载出来，否则容器重建后数据全丢：

```powershell
docker run --rm -p 8000:8000 `
  -v "${PWD}\runs:/app/runs:ro" `
  -v "${PWD}\web\data:/app/web/data" `
  tomato-guard
```

`web/data/` 里同时放着 `tomato.db` 和 `uploads/`，挂一个目录即可覆盖两者。

### 5.3 验证

```powershell
curl.exe http://127.0.0.1:8000/api/health
docker ps
```

镜像自带 `HEALTHCHECK`，`docker ps` 的 STATUS 列出现 `(healthy)` 即表示容器内服务正常。

### 5.4 常见问题

| 现象 | 原因 |
|---|---|
| 容器启动即退出，日志"找不到权重" | 没挂载 `runs/`，或挂载路径不是 `/app/runs` |
| 启动很慢 | 首次加载 torch + matplotlib，约 5-15 秒属正常 |
| `(unhealthy)` 但能访问 | 检查 8000 端口是否被宿主机其他进程占用 |

---

## 6. 现有接口

服务同时托管前端静态页面和 API，前端在 `/`，接口在 `/api/*`。

| 方法 | 路径 | 说明 | 需登录 |
|---|---|---|---|
| GET | `/api/health` | 健康检查，返回模型、设备、类别 | 否 |
| GET | `/api/site-data` | 前端展示数据（来自 `web/data/site_data.json`） | 否 |
| POST | `/api/predict` | 上传图片，返回 top3、Grad-CAM 三种图 | 否 |
| POST | `/api/auth/register` | 注册 | 否 |
| POST | `/api/auth/login` | 登录，下发 `tg_sid` Cookie | 否 |
| POST | `/api/auth/logout` | 登出 | 是 |
| GET | `/api/auth/me` | 当前用户 | 是 |

`/api/predict` 限制：单文件 15MB 以内，支持 JPG/PNG，最短边不小于 32 像素。

数据库与标注相关接口（图片上传、盲标、复审、历史、模型管理）由 A、B 开发中，尚未合入，接口齐全后本节会补齐。

---

## 7. 常见问题

### 7.1 `ModuleNotFoundError: No module named 'fastapi'`

```powershell
pip install -r requirements-web.txt
```

### 7.2 `找不到权重 runs\e1b_resnet18_ft_r100_s42\best.pth`

按第 2 节下载。`start.ps1` 遇到这个会直接给出下载链接和校验值。

### 7.3 `OMP: Error #15: Initializing libiomp5md.dll`

本地 torch 与 matplotlib 同时加载时的已知问题。

`web/server.py` 第 27 行已经自动设置 `KMP_DUPLICATE_LIB_OK`，**通过 `start.ps1` 或 `python web/server.py` 启动不会触发**。

只有自己写脚本直接 `import torch` 时才需要手动设置：

```powershell
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
```

### 7.4 端口被占用

```
[Errno 10048] error while attempting to bind on address ('127.0.0.1', 8000)
```

```powershell
.\start.ps1 -Port 8010
```

### 7.5 首页能开但数据是空的

```powershell
python scripts/build_web_data.py
```

`web/data/site_data.json` 由该脚本从 `results/` 和 `runs/` 生成，未生成时前端实验展示区为空。

### 7.6 上传图片报"无法解析图片"

只支持 JPG / PNG，且需真实图片文件。改扩展名的方式骗不过去。

---

## 8. 未验证项与后续

| 项目 | 状态 | 说明 |
|---|---|---|
| Docker 实际构建 | 未验证 | 开发机无 Docker，需在有 Docker 的环境补一次 |
| 数据库接入 | 已接入 | A 的 `web/db.py` 已进 main，8 张表，详见 `docs/database.md` |
| 标注相关接口 | 已实现待合入 | B 的 PR #16，D 回归 20 项通过，1 项鉴权待修 |
| 上传图片目录 | 已确定 | `web/data/uploads/`，`.gitignore` 已忽略 |

以上各项在报告里按实际进度写，Docker 构建一项不得写成已验证。

---

## 9. 目录与产物约定

| 路径 | 内容 | 是否入库 |
|---|---|---|
| `runs/<实验名>/best.pth` | 模型权重 | 否，走 Release |
| `runs/<实验名>/metrics.json` | 训练指标 | 否 |
| `web/static/` | 前端页面 | 是 |
| `web/data/site_data.json` | 前端展示数据（脚本生成） | 是 |
| `web/data/users.json` | 旧账号文件，启动时自动迁移到 SQLite | 是 |
| `web/data/tomato.db` | SQLite 数据库 | 否 |
| `web/data/uploads/` | 上传图片 | 否 |
| `data/exports/<版本>/` | 标注数据导出结果 | 视需要，通常否 |
| `data/splits/*.csv` | 数据划分，冻结只读 | 是 |
| `results/results.csv` | 实验结果长表 | 是 |
