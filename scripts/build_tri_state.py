"""生成三态诊断图（normal / foreground / background），供解耦实验与 P9-检测 使用。

用法（仓库根目录）：
    python scripts/build_tri_state.py                  # 默认 test
    python scripts/build_tri_state.py --splits test --sample-per-class 8

产物约定：
    data/work/tri_state/normal/<split>/<class>/<stem>__normal.png
    data/work/tri_state/foreground/<split>/<class>/<stem>__foreground.png
    data/work/tri_state/background/<split>/<class>/<stem>__background.png
    data/work/tri_state/manifest.csv
        列：split,path,class,group_id,condition,out_path,mask_path,fg_ratio
    data/work/tri_state/<condition>_<split>.csv
        供 src.eval 直接读取，列：path,class_name,group_id

三态定义（与 docs/report-external-baseline-draft.md 表 5-2 对应）：
    normal      原图
    foreground  按 mask 抠出叶片，铺统一中性灰底（底色固定，避免引入新变量）
    background  保留背景，叶片区域用最近邻背景像素填补（scipy distance transform）

依赖：Pillow、numpy、pandas、scipy（不需要 cv2）
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
IMGROOT = ROOT / "data" / "raw" / "plantvillage"
MASKS = ROOT / "data" / "work" / "masks"
QC = ROOT / "data" / "work" / "mask_qc.csv"
OUT = ROOT / "data" / "work" / "tri_state"
NEUTRAL = (128, 128, 128)
CONDITIONS = ("normal", "foreground", "background")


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


def load_mask(path: Path, size: tuple[int, int]) -> np.ndarray:
    m = Image.open(path).convert("L")
    if m.size != size:
        m = m.resize(size, Image.NEAREST)
    return np.asarray(m) > 127


def make_foreground(img: Image.Image, leaf: np.ndarray) -> Image.Image:
    canvas = Image.new("RGB", img.size, NEUTRAL)
    canvas.paste(img, (0, 0), Image.fromarray((leaf * 255).astype(np.uint8)))
    return canvas


def make_background(img: Image.Image, leaf: np.ndarray) -> Image.Image:
    """叶片区域用周围背景扩散填补（拉普拉斯式扩散），避免最近邻产生的块状伪影。"""
    arr = np.asarray(img).astype(np.float32)
    h, w = leaf.shape
    # mask 略小于真实叶片，先外扩，避免叶缘残留一圈绿色被扩散进洞内
    leaf = ndimage.binary_dilation(leaf, iterations=max(3, int(0.02 * max(h, w))))
    if not (~leaf).any():
        return Image.new("RGB", img.size, NEUTRAL)

    # 最近邻取背景色填洞，再用与洞尺寸相称的大半径模糊抹平块状痕迹
    _, (iy, ix) = ndimage.distance_transform_edt(leaf, return_indices=True)
    filled = arr.copy()
    filled[leaf] = arr[iy[leaf], ix[leaf]]
    sigma = max(8.0, 0.05 * max(h, w))
    soft = ndimage.gaussian_filter(filled, sigma=(sigma, sigma, 0))
    edge = ndimage.gaussian_filter(leaf.astype(np.float32), sigma=2.0)[..., None]
    out = arr * (1 - edge) + soft * edge
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*", default=["test"])
    ap.add_argument("--sample-per-class", type=int, default=0, help=">0 时每类抽样")
    args = ap.parse_args()

    qc = pd.read_csv(QC)
    qc_map = {r.path: r for r in qc.itertuples()}
    rows = []
    for split in args.splits:
        with open(SPLITS / f"{split}.csv", encoding="utf-8") as f:
            recs = list(csv.DictReader(f))
        if args.sample_per_class > 0:
            picked, cnt = [], {}
            for r in recs:
                cls = r["class_name"]
                if cnt.get(cls, 0) < args.sample_per_class:
                    picked.append(r)
                    cnt[cls] = cnt.get(cls, 0) + 1
            recs = picked

        split_rows = []
        eval_rows = {cond: [] for cond in CONDITIONS}
        skipped = []
        for i, rec in enumerate(recs, 1):
            rel = rec["path"]
            cls = rec["class_name"]
            stem = Path(rel).stem
            src = resolve(rel)
            mask_path = MASKS / split / mask_name(rel)
            missing = []
            if not src.exists():
                missing.append(f"原图 {src}")
            if not mask_path.exists():
                missing.append(f"mask {mask_path}")
            if missing:
                skipped.append(f"{rel}（{'、'.join(missing)}）")
                continue

            img = Image.open(src).convert("RGB")
            leaf = load_mask(mask_path, img.size)
            fg_ratio = float(leaf.mean())
            for cond, maker in (
                ("normal", lambda im: im),
                ("foreground", lambda im: make_foreground(im, leaf)),
                ("background", lambda im: make_background(im, leaf)),
            ):
                dst_dir = OUT / cond / split / cls
                dst_dir.mkdir(parents=True, exist_ok=True)
                dst = dst_dir / f"{stem}__{cond}.png"
                if not dst.exists():
                    maker(img).save(dst)
                split_rows.append(
                    dict(
                        split=split,
                        path=rel,
                        **{"class": cls},
                        group_id=rec["group_id"],
                        condition=cond,
                        out_path=str(dst.relative_to(ROOT)),
                        mask_path=str(mask_path.relative_to(ROOT)),
                        fg_ratio=f"{fg_ratio:.4f}",
                    )
                )
                eval_rows[cond].append(
                    {
                        "path": dst.relative_to(OUT / cond).as_posix(),
                        "class_name": cls,
                        "group_id": rec["group_id"],
                    }
                )
            if i % 200 == 0:
                print(f"[{split}] {i}/{len(recs)}", flush=True)

        print(f"[{split}] input={len(recs)} success={len(recs) - len(skipped)} skipped={len(skipped)}")
        if skipped:
            examples = "；".join(skipped[:5])
            raise RuntimeError(
                f"[{split}] 三态生成不完整：{len(skipped)} 个样本缺原图或 mask。"
                f"示例：{examples}"
            )

        rows.extend(split_rows)
        for cond in CONDITIONS:
            pd.DataFrame(eval_rows[cond], columns=["path", "class_name", "group_id"]).to_csv(
                OUT / f"{cond}_{split}.csv", index=False
            )

    OUT.mkdir(parents=True, exist_ok=True)
    mf = OUT / "manifest.csv"
    pd.DataFrame(rows).to_csv(mf, index=False)
    print(f"done {len(rows)} images -> {mf}")


if __name__ == "__main__":
    main()
