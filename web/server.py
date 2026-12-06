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
import shutil
import sys
import tempfile
import threading
import time
import zipfile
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
from fastapi import Cookie, Depends, FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response  # noqa: E402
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
    decision: str = "approve"  # approve / reject
    note: str = ""


class _RegisterModelRequest(BaseModel):
    version: str
    model_name: str
    ckpt_path: str
    config_path: str = ""
    metrics: Optional[dict] = None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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


def _require_user_dep(tg_sid: Optional[str] = Cookie(default=None)) -> dict:
    """作为依赖先执行鉴权，避免未登录请求在解析 multipart 时先返回 422。"""
    return _require_user(tg_sid)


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
    # 契约写 /api/images/{id}/raw，A 的数据函数返回 /api/images/{id}/file，两个都支持

    def _serve_image(image_id: int, tg_sid: Optional[str]) -> FileResponse:
        _require_user(tg_sid)
        path = db.get_image_path(image_id)
        if path is None or not Path(path).exists():
            raise HTTPException(404, "图片不存在")
        return FileResponse(path)

    @app.get("/api/images/{image_id}/file")
    def image_file(image_id: int, tg_sid: Optional[str] = Cookie(default=None)) -> FileResponse:
        return _serve_image(image_id, tg_sid)

    @app.get("/api/images/{image_id}/raw")
    def image_raw(image_id: int, tg_sid: Optional[str] = Cookie(default=None)) -> FileResponse:
        return _serve_image(image_id, tg_sid)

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

    # ---------------------------------------------------------------- 预测历史（契约 5.6，user_id 隔离）

    @app.get("/api/history")
    def history_list(tg_sid: Optional[str] = Cookie(default=None),
                     limit: int = 20, offset: int = 0) -> dict:
        user = _require_user(tg_sid)
        items = [
            {
                "prediction_id": p["id"],
                "top1": {
                    "class_name": p["top1_class"],
                    "cn": CLASS_CN.get(p["top1_class"], p["top1_class"]),
                    "prob": p["top1_prob"],
                },
                "model": p["model_name"],
                "created_at": p["created_at"],
            }
            for p in db.list_predictions(user["id"], limit=limit, offset=offset)
        ]
        return {"ok": True, "items": items}

    @app.get("/api/history/{prediction_id}")
    def history_detail(prediction_id: int, tg_sid: Optional[str] = Cookie(default=None)) -> dict:
        user = _require_user(tg_sid)
        item = db.get_prediction(prediction_id)
        if item is None:
            raise HTTPException(404, "预测记录不存在")
        if int(item["user_id"]) != int(user["id"]):
            raise HTTPException(403, "无权查看他人的预测记录")
        try:
            top3 = json.loads(item.get("top3_json") or "[]")
        except (TypeError, ValueError):
            top3 = []
        return {
            "ok": True,
            "item": {
                "prediction_id": item["id"],
                "filename": item.get("filename") or "",
                "sha256": item.get("sha256"),
                "image_id": item.get("image_id"),
                "image_url": f"/api/images/{item['image_id']}/file" if item.get("image_id") else None,
                "top1": {
                    "class_name": item["top1_class"],
                    "cn": CLASS_CN.get(item["top1_class"], item["top1_class"]),
                    "prob": item["top1_prob"],
                },
                "top3": top3,
                "model": item.get("model_name") or "",
                "model_version": item.get("model_version"),
                "inference_ms": item.get("inference_ms"),
                "created_at": item["created_at"],
            },
        }

    @app.delete("/api/history/{prediction_id}")
    def history_delete(prediction_id: int, tg_sid: Optional[str] = Cookie(default=None)) -> dict:
        user = _require_user(tg_sid)
        item = db.get_prediction(prediction_id)
        if item is None:
            raise HTTPException(404, "预测记录不存在")
        if int(item["user_id"]) != int(user["id"]):
            raise HTTPException(403, "无权删除他人的预测记录")
        db.delete_prediction(prediction_id, user["id"])
        return {"ok": True}

    # ---------------------------------------------------------------- 模型登记与启停（契约 5.7）

    def _model_payload(row: dict) -> dict:
        try:
            metrics = json.loads(row.get("metrics_json") or "{}")
        except ValueError:
            metrics = {}
        return {
            "id": row["id"],
            "name": row["model_name"],
            "version": row["version"],
            "params_m": metrics.get("params_m"),
            "metrics": metrics,
            "active": bool(row["is_active"]),
            "created_at": row["created_at"],
        }

    @app.get("/api/models")
    def models_list() -> dict:
        return {"ok": True, "items": [_model_payload(m) for m in db.list_models()]}

    @app.post("/api/models")
    def model_register(body: _RegisterModelRequest,
                       tg_sid: Optional[str] = Cookie(default=None)) -> dict:
        _require_admin(tg_sid)
        try:
            row = db.register_model(body.version, body.model_name, body.ckpt_path,
                                    config_path=body.config_path, metrics=body.metrics)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"ok": True, "model": _model_payload(row)}

    @app.post("/api/models/{model_id}/activate")
    def model_activate(model_id: int, tg_sid: Optional[str] = Cookie(default=None)) -> dict:
        _require_admin(tg_sid)
        row = next((m for m in db.list_models() if int(m["id"]) == model_id), None)
        if row is None:
            raise HTTPException(404, "模型不存在")
        db.activate_model(row["version"])
        return {"ok": True, "active_id": model_id}

    # ---------------------------------------------------------------- 图片上传（契约 5.1）

    # ---------------------------------------------------------------- 图片列表 / 版本（契约 5.1）
    # 说明：C 岗前端（数据管理页）需要列表与版本接口；此处按契约字段补齐，
    # versions 目前没有独立版本表，按"同一 sha256 的去重记录 = 1 个版本"返回。

    def _image_item(row: dict) -> dict:
        rel = str(row.get("rel_path") or "")
        filename = rel.rsplit("/", 1)[-1]
        image_id = int(row["id"])
        return {
            "id": image_id,
            "filename": filename,
            "sha256": row.get("sha256"),
            "class_name": row.get("class_name"),
            "cn": CLASS_CN.get(row.get("class_name") or "", ""),
            "split": row.get("split"),
            "source": row.get("label_source") or "",
            "captured_at": None,
            "note": "",
            "size_bytes": row.get("size_bytes") or 0,
            "created_at": row.get("created_at"),
            "thumb_url": f"/api/images/{image_id}/file",
            "version_count": 1,
        }

    @app.get("/api/images", dependencies=[Depends(_require_user_dep)])
    def images_list(q: Optional[str] = None, class_name: Optional[str] = None,
                    split: Optional[str] = None, page: int = 1, page_size: int = 20) -> dict:
        page = max(1, int(page))
        page_size = max(1, min(200, int(page_size)))
        offset = (page - 1) * page_size
        rows = db.list_images(db.DEFAULT_DATASET, class_name=class_name, split=split, q=q,
                              limit=page_size, offset=offset)
        total = db.count_images(db.DEFAULT_DATASET, class_name=class_name, split=split, q=q)
        return {"ok": True, "items": [_image_item(r) for r in rows],
                "total": total, "page": page, "page_size": page_size}

    @app.get("/api/images/{image_id}", dependencies=[Depends(_require_user_dep)])
    def images_detail(image_id: int) -> dict:
        row = db.get_image(image_id)
        if row is None:
            raise HTTPException(404, "图片不存在")
        return {"ok": True, "item": _image_item(row)}

    @app.get("/api/images/{image_id}/versions", dependencies=[Depends(_require_user_dep)])
    def images_versions(image_id: int) -> dict:
        row = db.get_image(image_id)
        if row is None:
            raise HTTPException(404, "图片不存在")
        item = _image_item(row)
        # 无独立版本表：同一图片只保留一个版本记录，字段对齐契约，避免前端报错
        versions = [{
            "version": 1,
            "filename": item["filename"],
            "operator": item["source"] or "系统导入",
            "note": "同一 SHA-256 去重后的唯一版本",
            "created_at": item["created_at"],
            "thumb_url": item["thumb_url"],
        }]
        return {"ok": True, "items": versions}

    @app.post("/api/images", dependencies=[Depends(_require_user_dep)])
    async def images_upload(file: UploadFile = File(...),
                            source: Optional[str] = Form(default=None),
                            captured_at: Optional[str] = Form(default=None),
                            note: Optional[str] = Form(default=None)) -> dict:
        # 采集入口强制登录：匿名上传无归属人，会污染统计 / 导出 / 训练集（契约要求，匿名 401）
        raw = await file.read()
        if not raw:
            raise HTTPException(400, "空文件")
        if len(raw) > 15 * 1024 * 1024:
            raise HTTPException(413, "图片超过 15MB，请压缩后再上传")
        try:
            saved = db.save_image_bytes(raw, file.filename or "upload.jpg",
                                        label_source="人工标注", dataset_name=None, split="new")
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        img = saved["image"]
        return {"ok": True, "image_id": img["id"], "sha256": img["sha256"],
                "duplicated": bool(saved["duplicate"])}

    # ---------------------------------------------------------------- 盲标 / 复审 / 统计（契约 2、5.2-5.5）

    @app.get("/api/annotations/next")
    def annotations_next(tg_sid: Optional[str] = Cookie(default=None)) -> dict:
        _require_user(tg_sid)
        task = db.next_blind_task()
        if task is None:
            return {"ok": True, "task": None, "reason": "no_more"}
        # 契约：只含 task_id / image_id / image_url，绝不回传 original_label
        return {"ok": True, "task": task}

    @app.post("/api/annotations")
    def annotations_submit(body: _AnnotateRequest,
                           tg_sid: Optional[str] = Cookie(default=None)) -> dict:
        user = _require_user(tg_sid)
        try:
            res = db.submit_annotation(body.task_id, body.label, note=body.note,
                                       annotator=user["username"])
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if body.label in ("invalid", "uncertain"):
            result = body.label
        elif res["status"] == "passed":
            result = "agreed"
        else:
            result = "conflict"
        return {"ok": True, "annotation_id": res["task_id"], "result": result}

    @app.get("/api/annotations/conflicts")
    def annotations_conflicts(tg_sid: Optional[str] = Cookie(default=None),
                              limit: int = 200) -> dict:
        _require_admin(tg_sid)
        items = [
            {
                "annotation_id": r["task_id"],
                "image_id": r["image_id"],
                "image_url": r["image_url"],
                "original_label": r["original_label"],
                "blind_label": r["label"],
                "annotator": r["annotator_name"],
                "note": r["note"],
            }
            for r in db.list_conflicts(limit=limit)
        ]
        return {"ok": True, "items": items}

    @app.post("/api/annotations/{annotation_id}/review")
    def annotations_review(annotation_id: int, body: _ReviewRequest,
                           tg_sid: Optional[str] = Cookie(default=None)) -> dict:
        admin = _require_admin(tg_sid)
        final_label = body.final_label
        if body.decision == "reject":
            # 驳回：保留原标签，等于不改判
            cand = next((r for r in db.list_conflicts(limit=1000)
                         if int(r["task_id"]) == annotation_id), None)
            if cand is None:
                raise HTTPException(404, "冲突任务不存在或已复审")
            final_label = cand["original_label"]
        try:
            db.review_annotation(annotation_id, final_label,
                                 reviewer=admin["username"], note=body.note)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"ok": True, "annotation_id": annotation_id,
                "status": "approved" if body.decision != "reject" else "rejected"}

    @app.get("/api/annotations/stats")
    def annotations_stats(tg_sid: Optional[str] = Cookie(default=None)) -> dict:
        _require_user(tg_sid)
        ds = db.get_dataset(db.DEFAULT_DATASET)
        if ds is None:
            # 尚未导入数据：返回空态，避免前端统计区直接 500
            return {"ok": True, "dataset_id": None, "total_images": 0, "prelabeled": 0,
                    "tasks": 0, "submitted": 0, "pending": 0, "agreed": 0, "conflicts": 0,
                    "reviewed": 0, "corrected": 0, "invalid": 0, "uncertain": 0,
                    "by_class": [], "updated_at": _now_iso()}
        s = db.annotation_stats(db.DEFAULT_DATASET)
        return {
            "ok": True,
            "dataset_id": int(ds["id"]),
            "total_images": s["total_images"],
            "prelabeled": s["prelabeled"],
            "tasks": s["blind_done"] + s["pending"],
            "submitted": s["blind_done"],
            "pending": s["pending"],
            "agreed": s["matched"],
            "conflicts": s["conflict_pending"],
            "reviewed": s["reviewed"],
            "corrected": s["corrected"],
            # by_class：按已提交标注的类别分布统计（真实数据，不做估算）
            "invalid": s.get("invalid", 0),
            "uncertain": s.get("uncertain", 0),
            "by_class": s.get("by_class") or db.annotation_class_stats(db.DEFAULT_DATASET),
            "by_slot": s.get("by_slot", []),
            "agreement_rate": s.get("agreement_rate", 0.0),
            "updated_at": _now_iso(),
        }

    # ---------------------------------------------------------------- 数据集列表与导出（契约 3、4）

    def _dataset_items() -> list[dict]:
        items = []
        for d in db.list_datasets():
            name = d["name"]
            version = name.rsplit("-", 1)[-1] if "-" in name else ""
            items.append({
                "id": d["id"],
                "name": name,
                "version": version,
                "source": d["source"],
                "image_count": d["n_images"],
                "created_at": d["created_at"],
            })
        return items

    @app.get("/api/datasets")
    def datasets_list() -> dict:
        return {"ok": True, "items": _dataset_items()}

    @app.get("/api/datasets/{dataset_id}/export")
    def dataset_export(dataset_id: int, format: str = "zip", split: str = "train",
                       version: Optional[str] = None,
                       tg_sid: Optional[str] = Cookie(default=None)) -> Response:
        _require_admin(tg_sid)
        ds = next((d for d in db.list_datasets() if int(d["id"]) == dataset_id), None)
        if ds is None:
            raise HTTPException(404, "数据集不存在")
        if format == "csv" and split not in ("train", "val", "test"):
            raise HTTPException(400, "split 只能是 train / val / test")

        base = ds["name"]
        ver = version or f"{base}-export-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        tmp = Path(tempfile.mkdtemp(prefix="tg_export_"))
        try:
            info = db.export_dataset(ver, base_dataset=base, out_root=tmp)
            out_dir = Path(info["out_dir"])
            if format == "csv":
                target = out_dir / f"{split}.csv"
                return Response(
                    content=target.read_bytes(),
                    media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{ver}-{split}.csv"'},
                )
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
                for fname in ("train.csv", "val.csv", "test.csv", "meta.json"):
                    fpath = out_dir / fname
                    if fpath.exists():
                        zf.write(fpath, arcname=fname)
            return Response(
                content=buf.getvalue(),
                media_type="application/zip",
                headers={"Content-Disposition": f'attachment; filename="{ver}.zip"'},
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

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
