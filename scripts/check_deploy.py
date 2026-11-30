"""D 岗部署验收脚本：一条命令确认这台机器能不能把 Web 服务跑起来。

    python scripts/check_deploy.py                    # 全量检查（会临时起服务）
    python scripts/check_deploy.py --skip-serve       # 只查环境、权重和静态资源
    python scripts/check_deploy.py --ckpt runs/e1b_resnet18_ft_r100_s42/best.pth

检查项：Python 版本 → Web 依赖 → 配置 → 权重文件与 SHA256 → 模型加载
        → 静态资源 → 服务启动与 /api/health → /api/predict 真实推理

全部通过返回 0，任一失败返回 1，可直接用于答辩演示或 CI。
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

# 本地 torch 与 matplotlib 同时加载会触发 OpenMP 重复链接，必须在 import torch 前设置
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

results: list[tuple[bool, str, str]] = []

WEB_MODULES = {
    "fastapi": "fastapi",
    "uvicorn": "uvicorn",
    "python-multipart": "multipart",
    "numpy": "numpy",
    "pillow": "PIL",
    "pyyaml": "yaml",
    "matplotlib": "matplotlib",
    "torch": "torch",
    "torchvision": "torchvision",
}


def check(ok: bool, name: str, detail: str = "") -> None:
    results.append((ok, name, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))


def skip(name: str, reason: str) -> None:
    print(f"[SKIP] {name} — {reason}")


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest().upper()


def expected_sha(ckpt: Path) -> str | None:
    """读取同目录 SHA256.txt 里记录的值（B 交付模型包时附带）。"""
    record = ckpt.parent / "SHA256.txt"
    if not record.exists():
        return None
    for line in record.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1].strip("*") == ckpt.name:
            return parts[0].upper()
    return None


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def probe_image(cfg: dict):
    """优先取真实测试集图片；找不到就用合成图，保证接口仍能验证。"""
    try:
        split_csv = Path(cfg["data"]["split_dir"]) / "test.csv"
        if split_csv.exists():
            from src.data.splits import resolve_color_root

            with split_csv.open(encoding="utf-8") as f:
                row = next(csv.DictReader(f))
            path = resolve_color_root(cfg["data"]["root"]) / row["path"]
            if path.exists():
                from PIL import Image

                return Image.open(path).convert("RGB"), f"真实图片 {path.name}"
    except Exception:  # noqa: BLE001 — 取不到真实图就退化为合成图
        pass

    from PIL import Image

    img = Image.new("RGB", (224, 224))
    px = img.load()
    for y in range(224):
        for x in range(224):
            px[x, y] = (x, y, (x + y) % 256)
    return img, "合成渐变图（未找到测试集图片，置信度低属正常）"


def http_json(url: str, timeout: float = 10) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def post_image(base: str, filename: str, img, timeout: float = 300) -> dict:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    boundary = "----tomato-check-deploy"
    body = b"".join(
        [
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode(),
            b"Content-Type: image/jpeg\r\n\r\n",
            buf.getvalue(),
            b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
    )
    req = urllib.request.Request(
        f"{base}/api/predict",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_health(base: str, timeout: float) -> dict:
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        try:
            data = http_json(f"{base}/api/health", timeout=3)
            if data.get("ok"):
                return data
        except Exception as error:  # noqa: BLE001 — 服务还没起来，继续等
            last = str(error)
        time.sleep(0.5)
    raise TimeoutError(f"{int(timeout)}s 内未就绪：{last}")


def main() -> int:
    parser = argparse.ArgumentParser(description="检查部署环境是否可用")
    parser.add_argument("--ckpt", default="runs/e1b_resnet18_ft_r100_s42/best.pth")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--skip-serve", action="store_true", help="不起服务，只查环境与权重")
    parser.add_argument("--timeout", type=float, default=180, help="等待服务就绪的秒数")
    args = parser.parse_args()

    print(f"仓库根目录：{ROOT}\n")

    # 1. Python 版本
    v = sys.version_info
    check(v[:2] >= (3, 10), "Python 版本", f"{v.major}.{v.minor}.{v.micro}")

    # 2. Web 依赖
    import importlib.util

    missing = [pkg for pkg, mod in WEB_MODULES.items() if importlib.util.find_spec(mod) is None]
    check(
        not missing,
        "Web 依赖齐全",
        f"缺少 {missing}，执行 pip install -r requirements-web.txt" if missing else f"{len(WEB_MODULES)} 个包",
    )
    if missing:
        print("\n依赖不全，后续检查无法继续。")
        return 1

    # 3. 配置
    from src.config import load_config

    config_path = ROOT / args.config
    try:
        cfg = load_config(str(config_path))
        classes = list(cfg["data"]["classes"])
        check(True, "配置文件可加载", f"{args.config}，{len(classes)} 类")
        check(len(classes) == 6, "类别数为 6", ", ".join(c.split("___")[-1] for c in classes))
    except Exception as error:  # noqa: BLE001
        check(False, "配置文件可加载", str(error))
        return 1

    # 4. 权重文件
    ckpt = (ROOT / args.ckpt) if not Path(args.ckpt).is_absolute() else Path(args.ckpt)
    if not ckpt.exists():
        check(False, "权重文件存在", f"缺少 {ckpt}，见 GitHub Release v1.0-e1b")
        return 1
    size_mb = ckpt.stat().st_size / 1e6
    check(size_mb > 1, "权重文件存在", f"{size_mb:.1f} MB")

    # 5. SHA256 校验（有记录才比）
    want = expected_sha(ckpt)
    if want is None:
        skip("权重 SHA256", "同目录没有 SHA256.txt")
    else:
        got = sha256_of(ckpt)
        check(got == want, "权重 SHA256", "一致" if got == want else f"期望 {want[:12]}… 实际 {got[:12]}…")

    # 6. 模型可加载
    try:
        import torch

        from src.models.build import build_model, count_parameters, guess_model_name, load_checkpoint

        name = guess_model_name(ckpt, cfg["model"]["name"])
        model = build_model(name, num_classes=len(classes), pretrained=False)
        load_checkpoint(model, ckpt)
        model.eval()
        params = count_parameters(model) / 1e6
        check(True, "模型可加载", f"{name} · {params:.2f}M 参数 · CPU")
        del model
        gc.collect()
    except Exception as error:  # noqa: BLE001
        check(False, "模型可加载", str(error))
        return 1

    # 7. 静态资源
    index_html = ROOT / "web" / "static" / "index.html"
    site_data = ROOT / "web" / "data" / "site_data.json"
    check(index_html.exists(), "前端首页存在", "web/static/index.html")
    check(
        site_data.exists(),
        "展示数据存在",
        "web/data/site_data.json" if site_data.exists() else "缺 site_data.json，先跑 scripts/build_web_data.py",
    )

    if args.skip_serve:
        print("\n已跳过服务检查（--skip-serve）")
        return _summary()

    # 8. 启动服务
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    log_path = Path(tempfile.gettempdir()) / "tomato_check_deploy.log"
    env = dict(os.environ)
    env.update({"KMP_DUPLICATE_LIB_OK": "TRUE", "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"})

    print(f"\n启动服务 {base} …")
    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                str(ROOT / "web" / "server.py"),
                "--host", "127.0.0.1",
                "--port", str(port),
                "--ckpt", str(ckpt),
            ],
            cwd=str(ROOT),
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
        )

    try:
        try:
            health = wait_health(base, args.timeout)
            check(True, "服务启动 /api/health", f"{health.get('model')} · {health.get('device')}")
        except Exception as error:  # noqa: BLE001
            check(False, "服务启动 /api/health", str(error))
            tail = log_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-8:]
            if tail:
                print("---- 服务日志 ----")
                print("\n".join(tail))
            return _summary()

        # 9. health 与实际权重一致
        same = Path(health.get("ckpt", "")).resolve() == ckpt.resolve()
        check(same, "health 报告的权重一致", health.get("ckpt", "?"))
        check(len(health.get("classes", [])) == 6, "health 返回 6 类")

        # 10. 首页可访问
        try:
            with urllib.request.urlopen(f"{base}/", timeout=10) as r:
                ok_page = r.status == 200 and "text/html" in r.headers.get("Content-Type", "")
            check(ok_page, "首页可访问", "/")
        except Exception as error:  # noqa: BLE001
            check(False, "首页可访问", str(error))

        # 11. 真实推理
        img, source = probe_image(cfg)
        try:
            payload = post_image(base, "probe.jpg", img)
            top1 = payload.get("top1") or {}
            valid_cls = top1.get("class_name") in classes
            valid_prob = 0.0 <= float(top1.get("prob", -1)) <= 1.0
            has_images = all(k in (payload.get("images") or {}) for k in ("original", "heatmap", "overlay"))
            check(
                payload.get("ok") and valid_cls and valid_prob,
                "/api/predict 返回合法结果",
                f"{top1.get('cn')} {float(top1.get('prob', 0)):.3f} · {payload.get('inference_ms')} ms · {source}",
            )
            check(has_images, "返回原图/热力图/叠加图")
            check(len(payload.get("top3") or []) == 3, "返回 top3")
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")[:200]
            check(False, "/api/predict 返回合法结果", f"HTTP {error.code} {body}")
        except Exception as error:  # noqa: BLE001
            check(False, "/api/predict 返回合法结果", str(error))
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    return _summary()


def _summary() -> int:
    failed = [r for r in results if not r[0]]
    print(f"\n{len(results) - len(failed)}/{len(results)} 项通过")
    if failed:
        print("失败项：" + "；".join(name for _, name, _ in failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
