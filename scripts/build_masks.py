"""生成 E5 背景替换所需的叶片 mask 缓存（u2net）。

用法（仓库根目录）：
    python scripts/build_masks.py                  # 全量生成（可中断，自动续跑）
    python scripts/build_masks.py --retry-low      # 对 fg_ratio < 0.25 的样本用低阈值补跑
    python scripts/build_masks.py --splits train   # 只跑 train

产物：
    data/work/masks/<split>/<原文件名>.png   二值 mask（0/255）
    data/work/mask_qc.csv                   每张的 fg_ratio / fallback / retried

规则（与方案一致）：
    - 后处理：填洞 + 最大连通域 + 轻膨胀
    - fg_ratio < 0.25 视为 fallback，训练时跳过背景替换、保留原图
    - 依赖：rembg（u2net 权重首次运行自动下载）
"""

from __future__ import annotations

import argparse
import csv
import shutil
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
IMGROOT = ROOT / "data" / "raw" / "plantvillage"
OUT = ROOT / "data" / "work" / "masks"
QC = ROOT / "data" / "work" / "mask_qc.csv"
LOW_RATIO = 0.25
LOW_ALPHA = 8
MIN_RATIO = 0.12
MIN_GAIN = 0.10


def largest_cc(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    seen = np.zeros_like(mask)
    best, best_n = None, 0
    for y in range(h):
        for x in range(w):
            if mask[y, x] and not seen[y, x]:
                q = deque([(y, x)])
                seen[y, x] = 1
                comp = []
                while q:
                    cy, cx = q.popleft()
                    comp.append((cy, cx))
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = 1
                            q.append((ny, nx))
                if len(comp) > best_n:
                    best_n, best = len(comp), comp
    out = np.zeros_like(mask)
    if best:
        ys, xs = zip(*best)
        out[list(ys), list(xs)] = 1
    return out


def fill_holes(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    bg = np.zeros_like(mask)
    dq = deque()
    for x in range(w):
        for y in (0, h - 1):
            if not mask[y, x] and not bg[y, x]:
                bg[y, x] = 1
                dq.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if not mask[y, x] and not bg[y, x]:
                bg[y, x] = 1
                dq.append((y, x))
    while dq:
        y, x = dq.popleft()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and not mask[ny, nx] and not bg[ny, nx]:
                bg[ny, nx] = 1
                dq.append((ny, nx))
    return ((mask == 1) | (bg == 0)).astype(np.uint8)


def postprocess(m: np.ndarray) -> np.ndarray:
    m = largest_cc(fill_holes(m))
    m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5)))
    return np.asarray(Image.fromarray(m).filter(ImageFilter.MinFilter(3)))


def resolve(p: str) -> Path:
    p = Path(p)
    if p.is_absolute() and p.exists():
        return p
    for base in (IMGROOT / "raw" / "color", IMGROOT / "color", IMGROOT):
        c = base / p
        if c.exists():
            return c
    return p


def mask_name(rel_path: str) -> str:
    name = rel_path.replace("\\", "/").replace("/", "__").replace("..", "up")
    return name.rsplit(".", 1)[0] + ".png"


def make_session():
    from rembg import new_session

    return new_session("u2net", providers=["CPUExecutionProvider"])


def build(splits: tuple[str, ...]) -> None:
    from rembg import remove

    session = make_session()
    rows, t0, n = [], time.time(), 0
    for split in splits:
        csvp = SPLITS / f"{split}.csv"
        if not csvp.exists():
            raise FileNotFoundError(f"缺少划分文件: {csvp}")
        dst = OUT / split
        dst.mkdir(parents=True, exist_ok=True)
        with open(csvp, encoding="utf-8") as f:
            for rec in csv.DictReader(f):
                src = resolve(rec["path"])
                cached = dst / mask_name(rec["path"])
                if not src.exists():
                    rows.append(dict(split=split, path=rec["path"], mask="", fg_ratio="", fallback="", err="missing"))
                    continue
                if cached.exists():                        # 断点续跑
                    m = np.asarray(Image.open(cached))
                else:
                    cut = remove(Image.open(src).convert("RGB"), session=session, post_process_mask=True)
                    m = postprocess((np.array(cut.split()[-1]) > 16).astype(np.uint8))
                    Image.fromarray(m).save(cached)
                ratio = float((m > 0).mean())
                rows.append(dict(split=split, path=rec["path"], mask=str(cached.relative_to(ROOT)),
                                 fg_ratio=f"{ratio:.4f}", fallback=int(ratio < LOW_RATIO), err=""))
                n += 1
                if n % 500 == 0:
                    print(f"[{n}] {(time.time()-t0)/60:.1f} min, {(time.time()-t0)/n:.2f}s/img", flush=True)

    with open(QC, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["split", "path", "mask", "fg_ratio", "fallback", "err"])
        w.writeheader()
        w.writerows(rows)
    fb = sum(1 for r in rows if r["fallback"] == 1)
    print(f"done {n} masks in {(time.time()-t0)/60:.1f} min; fallback={fb} ({fb/max(n,1)*100:.1f}%); qc={QC}")


def retry_low() -> None:
    from rembg import remove

    rows = list(csv.DictReader(open(QC, encoding="utf-8-sig")))
    shutil.copyfile(QC, QC.with_name("mask_qc_v1.csv"))
    targets = [r for r in rows if float(r["fg_ratio"] or 1) < LOW_RATIO]
    print(f"待补 {len(targets)} 张")
    session = make_session()
    t0, fixed = time.time(), 0
    for i, r in enumerate(targets, 1):
        old = float(r["fg_ratio"])
        src = resolve(r["path"])
        if not src.exists():
            continue
        cut = remove(Image.open(src).convert("RGB"), session=session, post_process_mask=False)
        m = postprocess((np.array(cut.split()[-1]) > LOW_ALPHA).astype(np.uint8))
        new = float((m > 0).mean())
        r["old_ratio"] = f"{old:.4f}"
        if new >= MIN_RATIO and new - old >= MIN_GAIN:
            Image.fromarray(m).save(ROOT / r["mask"])
            r["fg_ratio"] = f"{new:.4f}"
            r["fallback"] = int(new < LOW_RATIO)
            r["retried"] = 1
            fixed += 1
        else:
            r["retried"] = 0
        if i % 100 == 0:
            print(f"[{i}/{len(targets)}] fixed={fixed} {time.time()-t0:.0f}s", flush=True)

    fields = ["split", "path", "mask", "fg_ratio", "fallback", "err", "old_ratio", "retried"]
    with open(QC, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            r.setdefault("old_ratio", "")
            r.setdefault("retried", "")
            w.writerow({k: r.get(k, "") for k in fields})
    fb = [r for r in rows if str(r["fallback"]) == "1"]
    print(f"done fixed={fixed} ({time.time()-t0:.1f}s); fallback={len(fb)} ({len(fb)/len(rows)*100:.1f}%)")
    print("by_class", dict(Counter(r["path"].replace("\\", "/").split("/")[-2] for r in fb)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*", default=["train", "val", "test"])
    ap.add_argument("--retry-low", action="store_true", help="对 fg_ratio<0.25 的样本用低阈值补跑")
    args = ap.parse_args()
    if args.retry_low:
        retry_low()
    else:
        build(tuple(args.splits))
