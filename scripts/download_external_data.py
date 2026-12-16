"""下载外部测试数据集：PlantDoc（GitHub）+ Bangladesh（Mendeley）。

用法：
    python scripts/download_external_data.py            # 全部
    python scripts/download_external_data.py plantdoc   # 只下 PlantDoc
    python scripts/download_external_data.py bangladesh # 只下孟加拉

说明见 data/external/README.md。依赖标准库 + curl（Windows 自带）。

PlantDoc 仓库有 19 个番茄文件名含 '?'（Windows 非法），本地替换为 '_'。
本机直连 GitHub（raw/codeload/git pack 均 ~25KB/s，被限速）；
api.github.com 目录树接口正常，文件内容走第三方加速镜像（ghfast.top /
gh-proxy.com）多线程下载，每个文件用 GitHub 目录树里的 git blob SHA-1
逐个校验（防镜像返回错误内容/截断）。镜像不可用时回退 raw.githubusercontent。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import quote

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTERNAL = os.path.join(ROOT, "data", "external")

PLANTDOC_REPO = "pratikkayal/PlantDoc-Dataset"
PLANTDOC_BRANCH = "master"
# 番茄六分类共同类别（train 与 test 都取）
PLANTDOC_DIRS = (
    "train/Tomato Early blight leaf", "test/Tomato Early blight leaf",
    "train/Tomato Septoria leaf spot", "test/Tomato Septoria leaf spot",
    "train/Tomato leaf bacterial spot", "test/Tomato leaf bacterial spot",
    "train/Tomato leaf late blight", "test/Tomato leaf late blight",
    "train/Tomato mold leaf", "test/Tomato mold leaf",
    "train/Tomato leaf", "test/Tomato leaf",
)
IMG_EXT = {".jpg", ".jpeg", ".png"}
INVALID = re.compile(r'[?*:"<>|]')

RAW_BASE = f"https://raw.githubusercontent.com/{PLANTDOC_REPO}/{PLANTDOC_BRANCH}/"
MIRRORS = ("https://ghfast.top/", "https://gh-proxy.com/")

MENDELEY_ZIPS = {
    2: ("https://data.mendeley.com/public-api/zip/bpfd9cns5g/download/2",
        "677e32fad7fd3eb3e532e03c137bf570127b2448750d591a382650b9b8f426b1"),
    1: ("https://data.mendeley.com/public-api/zip/bpfd9cns5g/download/1", None),
}


def no_proxy_env() -> dict:
    return {k: v for k, v in os.environ.items() if "proxy" not in k.lower()}


def curl(args: list[str], timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(["curl", "--noproxy", "*", "-sS", "-f", "-L",
                           "--retry", "2", "--retry-delay", "2",
                           "--connect-timeout", "15", "-m", str(timeout), *args],
                          capture_output=True, env=no_proxy_env())


def sanitize(path: str) -> str:
    return os.path.join(*[INVALID.sub("_", s) for s in path.split("/")])


def blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def download_plantdoc() -> None:
    out = os.path.join(EXTERNAL, "plantdoc", "raw")
    api = f"https://api.github.com/repos/{PLANTDOC_REPO}/git/trees/{PLANTDOC_BRANCH}?recursive=1"
    r = curl([api])
    if r.returncode != 0:
        sys.exit("[plantdoc] GitHub API 失败: " + r.stderr.decode("utf-8", "ignore")[-200:])
    tree = json.loads(r.stdout)["tree"]
    files = [(e["sha"], e["path"]) for e in tree
             if e["type"] == "blob"
             and "/".join(e["path"].split("/")[:-1]) in PLANTDOC_DIRS
             and os.path.splitext(e["path"])[1].lower() in IMG_EXT]
    print(f"[plantdoc] {len(files)} 个文件")

    def fetch(sha: str, path: str) -> str | None:
        dest = os.path.join(out, sanitize(path))
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            data = open(dest, "rb").read()
            if blob_sha1(data) == sha:
                return None
            os.remove(dest)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        enc = "/".join(quote(seg, safe="") for seg in path.split("/"))
        tmp = dest + ".part"
        for base in (*MIRRORS, ""):
            src = base + RAW_BASE + enc
            if curl(["-o", tmp, src]).returncode == 0:
                data = open(tmp, "rb").read()
                if blob_sha1(data) == sha:
                    os.replace(tmp, dest)
                    return None
                os.remove(tmp)
            time.sleep(1)
        return f"{path}: 三个来源都失败或校验不过"

    fails, done = [], 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        for fut in as_completed([ex.submit(fetch, s, p) for s, p in files]):
            done += 1
            err = fut.result()
            if err:
                fails.append(err)
            if done % 50 == 0:
                print(f"[plantdoc] {done}/{len(files)}，失败 {len(fails)}")
    print(f"[plantdoc] 完成，失败 {len(fails)}")
    for msg in fails[:30]:
        print("  FAIL", msg)
    if fails:
        sys.exit(1)


def download_bangladesh() -> None:
    out = os.path.join(EXTERNAL, "bangladesh")
    os.makedirs(out, exist_ok=True)
    for ver, (url, sha) in MENDELEY_ZIPS.items():
        zpath = os.path.join(out, f"tomato_leaf_dataset_v{ver}.zip")
        if not os.path.exists(zpath) or os.path.getsize(zpath) == 0:
            print(f"[bangladesh] 下载 v{ver} ...")
            res = curl(["-o", zpath, url])
            if res.returncode != 0:
                print(f"[bangladesh] v{ver} 下载失败: {res.stderr.decode('utf-8', 'ignore')[:200]}")
                sys.exit(1)
        if sha:
            got = hashlib.sha256(open(zpath, "rb").read()).hexdigest()
            if got != sha:
                print(f"[bangladesh] v{ver} SHA-256 不匹配: {got}")
                sys.exit(1)
            print(f"[bangladesh] v{ver} SHA-256 校验通过")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(out)
        print(f"[bangladesh] v{ver} 已解压到 data/external/bangladesh/")


def main() -> None:
    targets = sys.argv[1:] or ["plantdoc", "bangladesh"]
    if "plantdoc" in targets:
        download_plantdoc()
    if "bangladesh" in targets:
        download_bangladesh()


if __name__ == "__main__":
    main()
