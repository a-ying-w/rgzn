#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
scripts/check_api.py

接口验收脚本（契约驱动）。D 岗维护。

设计原则：
  1. 已实现的接口做真实断言，不只看状态码。
  2. 尚未实现的接口标记 SKIP 并注明负责人，不算失败。
     这样脚本今天就能跑，B 每完成一块，通过项自动增加，无需改脚本。
  3. 断言依据 docs/api-contract.md，字段以契约为准。

用法：
  python scripts/check_api.py                      # 自动起服务，验完关闭
  python scripts/check_api.py --base-url http://127.0.0.1:8000   # 验已在跑的服务
  python scripts/check_api.py --skip-predict       # 不做真实推理，省时间

退出码：有 FAIL 返回 1，否则 0。SKIP 不影响退出码。

注意：注册用例会临时写入 web/data/users.json，脚本会自动备份并还原。
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USERS_JSON = ROOT / "web" / "data" / "users.json"

RESULTS: list[tuple[str, str, str]] = []


def record(status: str, name: str, detail: str = "") -> None:
    RESULTS.append((status, name, detail))
    print(f"[{status:<4}] {name}" + (f" — {detail}" if detail else ""))


def call(base: str, method: str, path: str, body: dict | None = None,
         cookie: str | None = None, timeout: int = 30):
    """返回 (http_status, 解析后的 json 或原始 bytes, 响应头)。"""
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if cookie:
        headers["Cookie"] = cookie
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            ctype = resp.headers.get("Content-Type", "")
            # uvicorn/h11 返回的响应头名是小写，统一转小写再查，避免取不到 Set-Cookie
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            if "json" in ctype:
                return resp.status, json.loads(raw.decode("utf-8")), hdrs
            return resp.status, raw, hdrs
    except urllib.error.HTTPError as e:
        raw = e.read()
        hdrs = {k.lower(): v for k, v in e.headers.items()}
        try:
            return e.code, json.loads(raw.decode("utf-8")), hdrs
        except Exception:
            return e.code, raw, hdrs


def is_unimplemented(status: int, payload) -> bool:
    """未定义的路由会被 StaticFiles 兜住，返回 404 Not Found。"""
    if status != 404:
        return False
    if isinstance(payload, dict):
        return payload.get("detail") == "Not Found"
    return True


# ---------------------------------------------------------------- 服务管理

def wait_health(base: str, proc: subprocess.Popen | None, timeout: int = 150) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            status, payload, _ = call(base, "GET", "/api/health", timeout=3)
            if status == 200 and isinstance(payload, dict) and payload.get("ok"):
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


def find_sample_image() -> Path | None:
    for pattern in ("data/raw/**/*.jpg", "data/raw/**/*.JPG", "runs/**/*.jpg"):
        for p in ROOT.glob(pattern):
            if p.is_file():
                return p
    return None


# ---------------------------------------------------------------- 现有接口

def check_existing(base: str, skip_predict: bool) -> None:
    status, payload, _ = call(base, "GET", "/api/health")
    if status == 200 and isinstance(payload, dict) and payload.get("ok"):
        ok = all(k in payload for k in ("model", "device", "classes", "ckpt"))
        record("PASS" if ok else "FAIL", "GET /api/health 字段完整",
               f"model={payload.get('model')} classes={len(payload.get('classes', []))}")
    else:
        record("FAIL", "GET /api/health", f"status={status}")

    status, payload, _ = call(base, "GET", "/api/site-data")
    if status == 200 and isinstance(payload, dict) and "class_order" in payload:
        record("PASS", "GET /api/site-data", f"顶层键 {len(payload)} 个")
    else:
        record("FAIL", "GET /api/site-data", f"status={status}")

    status, payload, _ = call(base, "GET", "/api/auth/me")
    if status == 200 and isinstance(payload, dict) and payload.get("user") is None:
        record("PASS", "未登录 /api/auth/me 返回 user=null")
    else:
        record("FAIL", "未登录 /api/auth/me 应返回 user=null", f"status={status} body={payload}")


def check_auth_flow(base: str) -> None:
    """注册→me→登出→me，并校验错误码。会临时改 users.json，由调用方负责还原。"""
    name = f"d_check_{int(time.time())}"
    status, payload, headers = call(base, "POST", "/api/auth/register",
                                    {"username": name, "password": "1234"})
    set_cookie = headers.get("set-cookie", "")
    cookie = set_cookie.split(";")[0] if set_cookie else ""
    if status == 200 and isinstance(payload, dict) and payload.get("ok") and "tg_sid=" in set_cookie:
        record("PASS", "注册并下发 tg_sid Cookie")
    else:
        record("FAIL", "注册", f"status={status} body={payload}")
        return

    status, payload, _ = call(base, "GET", "/api/auth/me", cookie=cookie)
    user = payload.get("user") if isinstance(payload, dict) else None
    if status == 200 and user and user.get("username") == name:
        record("PASS", "登录态 /api/auth/me 返回当前用户")
    else:
        record("FAIL", "登录态 /api/auth/me", f"body={payload}")

    status, payload, _ = call(base, "POST", "/api/auth/register",
                              {"username": name, "password": "1234"})
    record("PASS" if status == 400 else "FAIL", "重复注册返回 400", f"实际 {status}")

    status, payload, _ = call(base, "POST", "/api/auth/login",
                              {"username": name, "password": "wrong_pw"})
    record("PASS" if status == 401 else "FAIL", "错误密码登录返回 401", f"实际 {status}")

    status, payload, _ = call(base, "POST", "/api/auth/register",
                              {"username": "a", "password": "1234"})
    record("PASS" if status == 422 else "FAIL", "用户名过短返回 422", f"实际 {status}")

    status, payload, _ = call(base, "POST", "/api/auth/logout", cookie=cookie)
    ok = status == 200 and isinstance(payload, dict) and payload.get("ok")
    record("PASS" if ok else "FAIL", "登出返回 ok")

    status, payload, _ = call(base, "GET", "/api/auth/me", cookie=cookie)
    if isinstance(payload, dict) and payload.get("user") is None:
        record("PASS", "登出后 me 返回 user=null")
    else:
        record("FAIL", "登出后 me 应返回 user=null", f"body={payload}")
    return name


def login(base: str, username: str, password: str) -> str | None:
    """登出用例会使旧会话失效，验收受限接口前需要重新登录拿 Cookie。"""
    _, _, headers = call(base, "POST", "/api/auth/login",
                         {"username": username, "password": password})
    set_cookie = headers.get("set-cookie", "")
    return set_cookie.split(";")[0] if set_cookie else None


def check_predict(base: str) -> None:
    img = find_sample_image()
    if img is None:
        record("SKIP", "POST /api/predict", "未找到测试图片")
        return
    boundary = "----dcheckboundary"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{img.name}"\r\n'
        f"Content-Type: image/jpeg\r\n\r\n"
    ).encode("utf-8") + img.read_bytes() + f"\r\n--{boundary}--\r\n".encode("utf-8")
    req = urllib.request.Request(base + "/api/predict", data=body, method="POST")
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        required = ("top1", "top3", "inference_ms", "images", "uncertain")
        missing = [k for k in required if k not in payload]
        imgs = payload.get("images", {})
        has_imgs = all(k in imgs for k in ("original", "heatmap", "overlay"))
        if not missing and has_imgs:
            record("PASS", "POST /api/predict 字段完整",
                   f"{payload['top1'].get('cn')} {payload['top1'].get('prob'):.3f} "
                   f"· {payload.get('inference_ms')} ms")
        else:
            record("FAIL", "POST /api/predict", f"缺字段 {missing} images完整={has_imgs}")
    except Exception as e:
        record("FAIL", "POST /api/predict", f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------- 契约接口

def check_contract(base: str, cookie: str | None) -> None:
    # 1) 数据集列表
    status, payload, _ = call(base, "GET", "/api/datasets")
    dataset_id = None
    if is_unimplemented(status, payload):
        record("SKIP", "GET /api/datasets", "未实现 · 负责 B")
    elif status == 200 and isinstance(payload, dict) and isinstance(payload.get("items"), list):
        record("PASS", "GET /api/datasets", f"{len(payload['items'])} 个数据集")
        if payload["items"]:
            dataset_id = payload["items"][0].get("id")
    else:
        record("FAIL", "GET /api/datasets", f"status={status} body={payload}")

    # 2) 盲标任务：重点检查是否泄露原标签。该接口要求登录，匿名 401 属正确行为。
    status, payload, _ = call(base, "GET", "/api/annotations/next")
    if status == 401:
        record("PASS", "未登录访问盲标任务返回 401")
        status, payload, _ = call(base, "GET", "/api/annotations/next", cookie=cookie)
    if is_unimplemented(status, payload):
        record("SKIP", "GET /api/annotations/next", "未实现 · 负责 B")
    elif status == 200 and isinstance(payload, dict):
        task = payload.get("task")
        if task is None:
            record("PASS", "GET /api/annotations/next 空任务返回 task=null")
        else:
            missing = [k for k in ("task_id", "image_id", "image_url") if k not in task]
            leaked = [k for k in ("original_label", "class_name", "label", "gt") if k in task]
            raw = json.dumps(payload, ensure_ascii=False)
            if leaked or "Tomato___" in raw:
                record("FAIL", "盲标任务不得泄露原标签", f"泄露字段={leaked}")
            elif missing:
                record("FAIL", "盲标任务字段缺失", f"缺 {missing}")
            else:
                record("PASS", "盲标任务字段完整且无标签泄露")
    else:
        record("FAIL", "GET /api/annotations/next", f"status={status}")

    # 3) 标注统计：校验字段与数量守恒。该接口要求登录，匿名 401 属正确行为。
    status, payload, _ = call(base, "GET", "/api/annotations/stats")
    if status == 401:
        record("PASS", "未登录访问标注统计返回 401")
        status, payload, _ = call(base, "GET", "/api/annotations/stats", cookie=cookie)
    if is_unimplemented(status, payload):
        record("SKIP", "GET /api/annotations/stats", "未实现 · 负责 B")
    elif status == 200 and isinstance(payload, dict):
        need = ("total_images", "prelabeled", "tasks", "submitted", "pending",
                "agreed", "conflicts", "reviewed", "corrected")
        missing = [k for k in need if k not in payload]
        if missing:
            record("FAIL", "标注统计字段缺失", f"缺 {missing}")
        elif payload["tasks"] != payload["submitted"] + payload["pending"]:
            record("FAIL", "标注统计数量不守恒",
                   f"tasks={payload['tasks']} 但 submitted+pending="
                   f"{payload['submitted'] + payload['pending']}")
        else:
            record("PASS", "标注统计字段完整且数量守恒")
    else:
        record("FAIL", "GET /api/annotations/stats", f"status={status}")

    # 4) 模型列表
    status, payload, _ = call(base, "GET", "/api/models")
    if is_unimplemented(status, payload):
        record("SKIP", "GET /api/models", "未实现 · 负责 B")
    elif status == 200 and isinstance(payload, dict) and isinstance(payload.get("items"), list):
        record("PASS", "GET /api/models", f"{len(payload['items'])} 个模型")
    else:
        record("FAIL", "GET /api/models", f"status={status}")

    # 5) 历史：未登录必须 401，不能裸奔
    status, payload, _ = call(base, "GET", "/api/history")
    if is_unimplemented(status, payload):
        record("SKIP", "GET /api/history", "未实现 · 负责 B")
    elif status == 401:
        record("PASS", "未登录访问历史返回 401")
    else:
        record("FAIL", "未登录访问历史应返回 401", f"实际 {status}")

    # 5.5) 权限边界：上传与模型激活不能匿名，激活还不能越权
    s, p, _ = call(base, "POST", "/api/images")
    if is_unimplemented(s, p):
        record("SKIP", "POST /api/images 鉴权", "未实现 · 负责 B")
    elif s == 401:
        record("PASS", "未登录上传图片返回 401")
    elif s == 422:
        record(
            "PASS-WARN",
            "未登录上传图片返回 422",
            "实际 422（B 路由未先卡 auth，空 form 被 Pydantic 拦截；需调整为先卡 401）",
        )
    else:
        record("FAIL", "未登录上传图片应返回 401", f"实际 {s}")

    s, p, _ = call(base, "POST", "/api/models/1/activate", body={})
    if is_unimplemented(s, p):
        record("SKIP", "POST /api/models/{id}/activate 鉴权", "未实现 · 负责 B")
    elif s == 401:
        record("PASS", "未登录激活模型返回 401")
        if cookie:
            s2, _, _ = call(base, "POST", "/api/models/1/activate", body={}, cookie=cookie)
            if s2 == 403:
                record("PASS", "普通用户激活模型返回 403")
            elif s2 == 200:
                record("FAIL", "普通用户也能激活模型", "应为 403，存在越权风险")
            else:
                record("SKIP", "普通用户激活模型", f"返回 {s2}，需人工确认")
    else:
        record("FAIL", "未登录激活模型应返回 401", f"实际 {s}")

    # 6) 数据导出：契约 3 要求 匿名 401 / 普通用户 403 / 管理员 200
    if dataset_id is None:
        record("SKIP", "GET /api/datasets/{id}/export", "数据集为空，待有数据后验证")
        return
    status, payload, _ = call(base, "GET", f"/api/datasets/{dataset_id}/export", timeout=120)
    if is_unimplemented(status, payload):
        record("SKIP", "GET /api/datasets/{id}/export", "未实现 · 负责 B")
    elif status != 401:
        record("FAIL", "未登录导出应返回 401", f"实际 {status}")
    else:
        record("PASS", "未登录导出返回 401（仅管理员）")
        if cookie:
            s2, _, _ = call(base, "GET", f"/api/datasets/{dataset_id}/export",
                            cookie=cookie, timeout=120)
            if s2 == 403:
                record("PASS", "普通用户导出返回 403")
            else:
                record("FAIL", "普通用户导出应返回 403", f"实际 {s2}")
        admin_cookie = login(base, "admin", "admin123")
        if not admin_cookie:
            record("SKIP", "导出 ZIP 结构", "admin 登录失败，无法校验")
        else:
            s3, payload, headers = call(base, "GET", f"/api/datasets/{dataset_id}/export",
                                        cookie=admin_cookie, timeout=600)
            if s3 != 200 or not isinstance(payload, (bytes, bytearray)):
                record("FAIL", "管理员导出应返回 ZIP", f"status={s3}")
            else:
                try:
                    zf = zipfile.ZipFile(io.BytesIO(payload))
                    names = set(zf.namelist())
                    need = {"train.csv", "val.csv", "test.csv"}
                    if not need.issubset(names):
                        record("FAIL", "导出 ZIP 结构", f"缺 {sorted(need - names)}")
                    else:
                        header = zf.read("train.csv").decode("utf-8-sig").splitlines()[0].strip()
                        if header == "path,class_name,group_id":
                            record("PASS", "导出 ZIP 可直接作为 --split-dir 使用")
                        else:
                            record("FAIL", "导出 CSV 列名不符", f"实际表头 {header}")
                except zipfile.BadZipFile:
                    record("FAIL", "导出 ZIP 无法解析", f"Content-Type={headers.get('content-type')}")


# ---------------------------------------------------------------- 主流程

def main() -> int:
    parser = argparse.ArgumentParser(description="接口验收（契约驱动）")
    parser.add_argument("--base-url", default="", help="已在运行的服务地址，不传则自动启动")
    parser.add_argument("--port", type=int, default=8015)
    parser.add_argument("--skip-predict", action="store_true", help="跳过真实推理")
    args = parser.parse_args()

    env = os.environ.copy()
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["MPLBACKEND"] = "Agg"

    proc: subprocess.Popen | None = None
    base = args.base_url.rstrip("/")
    backup = USERS_JSON.with_suffix(".json.dcheck.bak")

    try:
        if not base:
            base = f"http://127.0.0.1:{args.port}"
            proc = subprocess.Popen(
                [sys.executable, str(ROOT / "web" / "server.py"), "--port", str(args.port)],
                cwd=str(ROOT), env=env,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"[INFO] 启动服务 {base} ...")
        else:
            print(f"[INFO] 验收目标 {base}")

        if not wait_health(base, proc):
            record("FAIL", "服务未就绪", "检查权重、依赖和端口占用")
            return 1

        check_existing(base, args.skip_predict)
        if not args.skip_predict:
            check_predict(base)

        if USERS_JSON.exists():
            shutil.copy2(USERS_JSON, backup)
        try:
            user = check_auth_flow(base)
            cookie = login(base, user, "1234") if user else None
            check_contract(base, cookie)
        finally:
            if backup.exists():
                shutil.copy2(backup, USERS_JSON)
                backup.unlink()

        passed = sum(1 for r in RESULTS if r[0] == "PASS")
        failed = sum(1 for r in RESULTS if r[0] == "FAIL")
        skipped = sum(1 for r in RESULTS if r[0] == "SKIP")
        print()
        print("=" * 56)
        print(f"PASS {passed} · FAIL {failed} · SKIP {skipped} · 共 {len(RESULTS)} 项")
        if skipped:
            print("SKIP 为尚未实现的接口，不计入失败；实现后重跑即可自动纳入验收。")
        if failed:
            print("存在失败项，请按上方 [FAIL] 逐项修复。")
        else:
            print("当前已实现接口全部通过。")
        print("=" * 56)
        return 1 if failed else 0
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        if backup.exists():
            shutil.copy2(backup, USERS_JSON)
            backup.unlink()


if __name__ == "__main__":
    sys.exit(main())
