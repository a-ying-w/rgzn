"""TomatoGuard 前端后端：静态托管 + 真实模型推理 + 数据层接入。

    python web/server.py                    # http://127.0.0.1:8000
    python web/server.py --port 8010
    python web/server.py --ckpt runs/e1b_resnet18_ft_r100_s42/best.pth

只读复用 src/ 下的模型与预处理，不写 runs/、results/，也不改动 app.py（Gradio Demo）。
数据层统一走 web.db（A 岗交付），本文件只做路由与字段契约，不直接写 SQL。
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# 本地 torch + matplotlib 同时加载会触发 OpenMP 重复链接（见项目经验记录）
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from fastapi import Cookie, FastAPI, File, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from PIL import Image, UnidentifiedImageError  # noqa: E402

from src.config import load_config  # noqa: E402
from src.data.transforms import build_eval_transform  # noqa: E402
from src.models.build import build_model, count_parameters, guess_model_name, load_checkpoint  # noqa: E402
from src.models.gradcam import GradCAM, denormalize, overlay_cam  # noqa: E402
from web import db  # noqa: E402  A 岗交付的统一数据层

DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]

CLASS_CN = {
    "Tomato___Bacterial_spot": "番茄细菌性斑点病",
    "Tomato___Early_blight": "番茄早疫病",
    "Tomato___Late_blight": "番茄晚疫病",
    "Tomato___Leaf_Mold": "番茄叶霉病",
    "Tomato___Septoria_leaf_spot": "番茄斑枯病",
    "Tomato___healthy": "番茄健康叶片",
}
CLASS_EN = {
    "Tomato___Bacterial_spot": "Bacterial Spot",
    "Tomato___Early_blight": "Early Blight",
    "Tomato___Late_blight": "Late Blight",
    "Tomato___Leaf_Mold": "Leaf Mold",
    "Tomato___Septoria_leaf_spot": "Septoria Leaf Spot",
    "Tomato___healthy": "Healthy",
}
CLASS_DISEASE_ID = {
    "Tomato___Bacterial_spot": "bacterial-spot",
    "Tomato___Early_blight": "early-blight",
    "Tomato___Late_blight": "late-blight",
    "Tomato___Leaf_Mold": "leaf-mold",
    "Tomato___Septoria_leaf_spot": "septoria-leaf-spot",
    "Tomato___healthy": "healthy",
}

STATE: dict = {}
LOCK = threading.Lock()

# ---------------------------------------------------------------- Auth（统一走 web.db，替代 users.json + 内存 session）

AUTH_COOKIE = "tg_sid"
AUTH_TTL_SEC = 7 * 24 * 3600


class _AuthRequest(BaseModel):
    username: str = Field(min_length=2, max_length=32)
    password: str = Field(min_length=4, max_length=64)


class _AnnotateRequest(BaseModel):
    task_id: int
    label: str
    note: str = ""


class _ReviewRequest(BaseModel):
    final_label: str
    note: str = ""


class _ExportRequest(BaseModel):
    version_name: str
    base_dataset: str = db.DEFAULT_DATASET


class _RegisterModelRequest(BaseModel):
    version: str
    model_name: str
    ckpt_path: str
    config_path: str = ""
    metrics: Optional[dict] = None


def _current_user(sid: str | None) -> dict | None:
    if not sid:
        return None
    return db.get_session_user(sid)


def _require_user(sid: str | None) -> dict:
    user = _current_user(sid)
    if user is None:
        raise HTTPException(401, "未登录或登录已过期")
    return user


def _require_admin(sid: str | None) -> dict:
    user = _require_user(sid)
    if user.get("role") != "admin":
        raise HTTPException(403, "需要管理员权限")
    return user


def _save_upload(raw: bytes, filename: str) -> dict:
    """保存上传图片到统一数据层，返回 {duplicate, image}。

    优先挂到 plantvillage-v1 数据集；若该数据集尚未导入（本机未跑 import），
    退化为只落盘不挂数据集，保证预测接口在任何环境都不崩。
    """
    try:
        return db.save_image_bytes(raw, filename, class_name=None,
                                   label_source="人工标注",
                                   dataset_name=db.DEFAULT_DATASET)
    except ValueError:
        return db.save_image_bytes(raw, filename, class_name=None,
                                   label_source="人工标注",
                                   dataset_name=None)


def init_model(ckpt: str, config_path: str, device_name: str | None, reject_threshold: float) -> None:
    cfg = load_config(str(ROOT / config_path))
    dcfg = cfg["data"]
    classes: list[str] = dcfg["classes"]
    ckpt_path = (ROOT / ckpt) if not Path(ckpt).is_absolute() else Path(ckpt)
    if not ckpt_path.exists():
        raise SystemExit(
            f"找不到权重 {ckpt_path}\n先训练：python -m src.train --config configs/e1_resnet18_ft.yaml --seed 42"
        )

    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    model_name = guess_model_name(ckpt_path, cfg["model"]["name"])
    model = build_model(model_name, num_classes=len(classes), pretrained=False)
    load_checkpoint(model, ckpt_path)
    model.to(device).eval()

    STATE.update(
        {
            "cfg": cfg,
            "classes": classes,
            "model": model,
            "model_name": model_name,
            "params_m": count_parameters(model) / 1e6,
            "device": device,
            "ckpt": str(ckpt_path),
            "config_path": config_path,
            "cam": GradCAM(model),
            "mean": dcfg.get("mean") or DEFAULT_MEAN,
            "std": dcfg.get("std") or DEFAULT_STD,
            "eval_tf": build_eval_transform(
                image_size=dcfg["image_size"],
                resize_size=dcfg["resize_size"],
                mean=dcfg.get("mean") or DEFAULT_MEAN,
                std=dcfg.get("std") or DEFAULT_STD,
            ),
            "reject_threshold": reject_threshold,
        }
    )


def to_data_url(array: np.ndarray, fmt: str = "JPEG", quality: int = 88) -> str:
    """uint8 [H, W, 3] → data URL。"""
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, fmt, quality=quality, optimize=True)
    mime = "image/jpeg" if fmt == "JPEG" else "image/png"
    return f"data:{mime};base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def build_payload(filename: str, image: Image.Image) -> dict:
    classes = STATE["classes"]
    device = STATE["device"]
    x = STATE["eval_tf"](image).unsqueeze(0).to(device)

    started = time.perf_counter()
    with LOCK:
        # Grad-CAM 需要反传梯度，不能包在 inference_mode 里
        cam, probs = STATE["cam"].explain(x)
    elapsed_ms = (time.perf_counter() - started) * 1000

    order = np.argsort(probs)[::-1]
    top3 = [
        {
            "class_name": classes[int(i)],
            "cn": CLASS_CN.get(classes[int(i)], classes[int(i)]),
            "en": CLASS_EN.get(classes[int(i)], classes[int(i)].split("___")[-1]),
            "prob": float(probs[int(i)]),
            "disease_id": CLASS_DISEASE_ID.get(classes[int(i)], "healthy"),
        }
        for i in order[:3]
    ]

    rgb = denormalize(x[0], STATE["mean"], STATE["std"])
    rgb_u8 = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    heat_rgb = (STATE["cmap"](cam)[..., :3] * 255).astype(np.uint8)
    overlay = overlay_cam(rgb, cam)

    top1 = top3[0]
    uncertain = top1["prob"] < STATE["reject_threshold"]
    note = None
    if uncertain:
        note = (
            f"不确定：图片特征与六类番茄叶片差异较大（最高置信度 {top1['prob']:.1%}），"
            "请尝试拍摄叶片正面、光照均匀、背景简洁的照片。"
        )

    return {
        "ok": True,
        "filename": filename,
        "model": STATE["model_name"],
        "device": str(device),
        "params_m": round(STATE["params_m"], 3),
        "inference_ms": round(elapsed_ms, 1),
        "top1": top1,
        "top3": top3,
        "uncertain": bool(uncertain),
        "note": note,
        "images": {
            "original": to_data_url(rgb_u8),
            "heatmap": to_data_url(heat_rgb),
            "overlay": to_data_url(overlay),
        },
        "input_size": [image.width, image.height],
    }


def create_app(static_dir: Path) -> FastAPI:
    app = FastAPI(title="TomatoGuard API", version="1.0")

    @app.get("/api/health")
    def health() -> dict:
        return {
            "ok": True,
            "model": STATE["model_name"],
            "params_m": round(STATE["params_m"], 3),
            "device": str(STATE["device"]),
            "ckpt": STATE["ckpt"],
            "classes": [
                {"class_name": c, "cn": CLASS_CN.get(c, c), "en": CLASS_EN.get(c, c)}
                for c in STATE["classes"]
            ],
            "reject_threshold": STATE["reject_threshold"],
            "active_model": db.get_active_model(),
        }

    @app.get("/api/site-data")
    def site_data() -> JSONResponse:
        path = ROOT / "web" / "data" / "site_data.json"
        if not path.exists():
            raise HTTPException(500, "site_data.json 不存在，请先运行 python scripts/build_web_data.py")
        return JSONResponse(json.loads(path.read_text(encoding="utf-8")))

    @app.post("/api/predict")
    async def predict(file: UploadFile = File(...),
                      tg_sid: Optional[str] = Cookie(default=None)) -> dict:
        raw = await file.read()
        if not raw:
            raise HTTPException(400, "空文件")
        if len(raw) > 15 * 1024 * 1024:
            raise HTTPException(413, "图片超过 15MB，请压缩后再上传")
        try:
            image = Image.open(io.BytesIO(raw)).convert("RGB")
        except (UnidentifiedImageError, OSError):
            raise HTTPException(400, "无法解析图片，请上传 JPG / PNG 格式")
        if min(image.size) < 32:
            raise HTTPException(400, "图片尺寸过小，至少 32×32")

        payload = build_payload(file.filename or "upload.jpg", image)
        payload["prediction_id"] = None

        # 登录用户：图片判重落库 + 写预测历史；未登录保持原行为（不写库）
        user = _current_user(tg_sid)
        if user is not None:
            saved = _save_upload(raw, file.filename or "upload.jpg")
            img = saved["image"]
            active = db.get_active_model()
            pred = db.add_prediction(
                user["id"],
                top1_class=payload["top1"]["class_name"],
                top1_prob=payload["top1"]["prob"],
                top3=payload["top3"],
                filename=file.filename or "upload.jpg",
                image_id=img["id"],
                sha256=img["sha256"],
                model_version=active["version"] if active else None,
                model_name=STATE["model_name"],
                inference_ms=payload["inference_ms"],
            )
            payload["prediction_id"] = pred["id"]
        return payload

    # ---------------------------------------------------------------- 图片访问（盲标 / 复审用）

    @app.get("/api/images/{image_id}/file")
    def image_file(image_id: int, tg_sid: Optional[str] = Cookie(default=None)) -> FileResponse:
        _require_user(tg_sid)
        path = db.get_image_path(image_id)
        if path is None or not Path(path).exists():
            raise HTTPException(404, "图片不存在")
        return FileResponse(path)

    # ---------------------------------------------------------------- Auth

    @app.post("/api/auth/register")
    def auth_register(body: _AuthRequest) -> JSONResponse:
        try:
            user = db.create_user(body.username, body.password, role="user")
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        sid = db.create_session(user["id"], ttl_seconds=AUTH_TTL_SEC)
        resp = JSONResponse({"ok": True, "user": user})
        resp.set_cookie(AUTH_COOKIE, sid, httponly=True, samesite="lax",
                        max_age=AUTH_TTL_SEC, path="/")
        return resp

    @app.post("/api/auth/login")
    def auth_login(body: _AuthRequest) -> JSONResponse:
        u = db.get_user_with_password(body.username)
        if not u or not db.verify_password(body.password, u.get("password", "")):
            raise HTTPException(401, "用户名或密码错误")
        sid = db.create_session(u["id"], ttl_seconds=AUTH_TTL_SEC)
        resp = JSONResponse({"ok": True, "user": db.get_user(body.username)})
        resp.set_cookie(AUTH_COOKIE, sid, httponly=True, samesite="lax",
                        max_age=AUTH_TTL_SEC, path="/")
        return resp

    @app.post("/api/auth/logout")
    def auth_logout(tg_sid: Optional[str] = Cookie(default=None)) -> JSONResponse:
        if tg_sid:
            db.delete_session(tg_sid)
        resp = JSONResponse({"ok": True})
        resp.delete_cookie(AUTH_COOKIE, path="/")
        return resp

    @app.get("/api/auth/me")
    def auth_me(tg_sid: Optional[str] = Cookie(default=None)) -> dict:
        db.cleanup_sessions()
        return {"user": _current_user(tg_sid)}

    # ---------------------------------------------------------------- 预测历史（user_id 隔离）

    @app.get("/api/predictions")
    def predictions_list(tg_sid: Optional[str] = Cookie(default=None),
                         limit: int = 20, offset: int = 0) -> dict:
        user = _require_user(tg_sid)
        return {"items": db.list_predictions(user["id"], limit=limit, offset=offset)}

    @app.get("/api/predictions/{prediction_id}")
    def prediction_get(prediction_id: int,
                       tg_sid: Optional[str] = Cookie(default=None)) -> dict:
        user = _require_user(tg_sid)
        item = db.get_prediction(prediction_id, user_id=user["id"])
        if item is None:
            raise HTTPException(404, "预测记录不存在")
        return item

    @app.delete("/api/predictions/{prediction_id}")
    def prediction_delete(prediction_id: int,
                          tg_sid: Optional[str] = Cookie(default=None)) -> dict:
        user = _require_user(tg_sid)
        ok = db.delete_prediction(prediction_id, user["id"])
        if not ok:
            raise HTTPException(404, "预测记录不存在")
        return {"ok": True}

    # ---------------------------------------------------------------- 模型登记与启停（管理员）

    @app.get("/api/models")
    def models_list() -> dict:
        # 只读模型列表公开（C 的模型页可能免登录访问）；登记 / 启停仅管理员
        return {"items": db.list_models(), "active": db.get_active_model()}

    @app.post("/api/models")
    def model_register(body: _RegisterModelRequest,
                       tg_sid: Optional[str] = Cookie(default=None)) -> dict:
        _require_admin(tg_sid)
        try:
            return db.register_model(body.version, body.model_name, body.ckpt_path,
                                     config_path=body.config_path, metrics=body.metrics)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/models/{version}/activate")
    def model_activate(version: str, tg_sid: Optional[str] = Cookie(default=None)) -> dict:
        _require_admin(tg_sid)
        try:
            return db.activate_model(version)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    # ---------------------------------------------------------------- 盲标 / 复审 / 统计 / 导出

    @app.get("/api/annotations/next")
    def annotations_next(tg_sid: Optional[str] = Cookie(default=None)) -> dict:
        _require_user(tg_sid)
        task = db.next_blind_task()
        if task is None:
            return {"task": None}
        # 契约：只含 task_id / image_id / image_url，绝不回传 original_label
        return {"task": task}

    @app.post("/api/annotations")
    def annotations_submit(body: _AnnotateRequest,
                           tg_sid: Optional[str] = Cookie(default=None)) -> dict:
        user = _require_user(tg_sid)
        try:
            return db.submit_annotation(body.task_id, body.label, note=body.note,
                                        annotator=user["username"])
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/annotations/conflicts")
    def annotations_conflicts(tg_sid: Optional[str] = Cookie(default=None),
                              limit: int = 200) -> dict:
        _require_admin(tg_sid)
        return {"items": db.list_conflicts(limit=limit)}

    @app.post("/api/annotations/{task_id}/review")
    def annotations_review(task_id: int, body: _ReviewRequest,
                           tg_sid: Optional[str] = Cookie(default=None)) -> dict:
        admin = _require_admin(tg_sid)
        try:
            return db.review_annotation(task_id, body.final_label,
                                        reviewer=admin["username"], note=body.note)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/annotations/stats")
    def annotations_stats(tg_sid: Optional[str] = Cookie(default=None),
                          dataset_name: str = db.DEFAULT_DATASET) -> dict:
        _require_user(tg_sid)
        try:
            return db.annotation_stats(dataset_name=dataset_name)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/export")
    def dataset_export(body: _ExportRequest,
                       tg_sid: Optional[str] = Cookie(default=None)) -> dict:
        _require_admin(tg_sid)
        try:
            return db.export_dataset(body.version_name, base_dataset=body.base_dataset)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")
    return app


def _bootstrap_data() -> None:
    """启动时初始化数据层：建表 → 迁移旧 users.json → 登记当前加载模型。"""
    info = db.init_db(seed_defaults=True)
    db.migrate_users_json()  # 幂等：已存在的账号跳过
    # 把当前加载的模型登记进 model_versions（默认不重复登记），并激活，供预测历史关联
    try:
        db.register_model(
            version="default",
            model_name=STATE["model_name"],
            ckpt_path=STATE["ckpt"],
            config_path=STATE.get("config_path", ""),
        )
    except ValueError:
        pass  # 已存在则跳过登记
    try:
        db.activate_model("default")
    except ValueError:
        pass
    print(f"数据层就绪：{info['db']}（seeded_users={info['seeded_users']}）")


def main() -> int:
    parser = argparse.ArgumentParser(description="TomatoGuard 前端与推理服务")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--ckpt", default="runs/e1b_resnet18_ft_r100_s42/best.pth")
    parser.add_argument("--device", default=None)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--reject-threshold", type=float, default=0.6)
    args = parser.parse_args()

    init_model(args.ckpt, args.config, args.device, args.reject_threshold)
    # jet 色表：Grad-CAM 热力图与 app.py 保持一致
    from matplotlib import colormaps

    STATE["cmap"] = colormaps["jet"]

    _bootstrap_data()

    static_dir = ROOT / "web" / "static"
    app = create_app(static_dir)

    import uvicorn

    print(f"TomatoGuard · http://{args.host}:{args.port}")
    print(f"模型 {STATE['model_name']}（{STATE['params_m']:.2f}M） · {STATE['device']} · {STATE['ckpt']}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
