"""背景替换合成管线（E5：检验背景依赖）。

流程：读 u2net mask → 随机取背景图 → 亮度/色温匹配 → 羽化合成。
约束：
  1. 只作用于 train split（val/test 永远不替换，否则评测失真）
  2. mask_qc.csv 中 fallback=1 的样本（前景占比 < 0.25）直接返回原图
  3. 概率 p 由配置控制（默认 0.5），其余样本保持原图
  4. 构造时校验 train.csv 覆盖率与 mask 文件存在性：path 对不上或 mask 丢失
     会静默变成"不替换"，所以直接报错，禁止静默失效

单独预览：python -m src.data.bg_replace --preview 12
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

DEFAULT_MASK_DIR = "data/work/masks"
DEFAULT_QC = "data/work/mask_qc.csv"
DEFAULT_GALLERY = "data/external/bg_gallery/backgrounds"


def _norm(p: str) -> str:
    return str(p).replace("\\", "/").lstrip("./")


class BackgroundReplacer:
    """可被 DataLoader 多进程 pickle 的合成器（内部只存路径，按需读图）。"""

    def __init__(
        self,
        mask_dir: str | Path,
        qc_csv: str | Path,
        gallery_dir: str | Path,
        prob: float = 0.5,
        feather: int = 3,
        luma_range: tuple[float, float] = (0.80, 1.25),
        blend: tuple[float, float] = (0.45, 0.80),
        min_ratio: float = 0.25,
        train_csv: str | Path | None = None,
    ):
        self.prob = prob
        self.feather = feather
        self.luma_range = luma_range
        self.blend = blend
        self.min_ratio = min_ratio

        import pandas as pd

        qc = pd.read_csv(qc_csv)
        qc["key"] = qc["path"].map(_norm)
        # fallback 或 mask 缺失 → 不替换
        usable = qc[(qc["fallback"].astype(int) == 0) & (qc["fg_ratio"].astype(float) >= min_ratio)]
        self.masks = dict(zip(usable["key"], usable["mask"].astype(str)))

        gal = Path(gallery_dir)
        # 递归取图：D 的图库按 field / soil / desktop 分目录，共 60 张
        self.gallery = sorted(
            str(p) for p in gal.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        ) if gal.exists() else []
        self._cache: dict[str, np.ndarray] = {}
        if not self.masks:
            raise ValueError(f"{qc_csv} 里没有可用 mask（fg_ratio >= {min_ratio} 且 fallback=0）")
        if not self.gallery:
            raise FileNotFoundError(f"背景图库为空: {gal}（放 60-100 张 .jpg/.png）")

        if train_csv is not None:
            train_paths = {_norm(p) for p in pd.read_csv(train_csv)["path"]}
            no_entry = train_paths - set(qc["key"])
            if len(no_entry) > 0.05 * max(len(train_paths), 1):
                sample = sorted(no_entry)[:3]
                raise ValueError(
                    f"mask_qc 覆盖率不足：train.csv {len(train_paths)} 条中 {len(no_entry)} 条"
                    f"在 {qc_csv} 找不到对应 path，示例: {sample}。"
                    "通常是 path 列格式不一致（相对路径 vs 绝对路径），"
                    "不匹配会让背景替换静默失效。"
                )
            gone = [m for m in self.masks.values() if not Path(m).is_file()]
            if gone:
                raise FileNotFoundError(
                    f"{len(gone)} 个 mask 文件不存在，例如 {gone[:3]}；"
                    "mask 列为绝对路径时换机器必须重新生成或重映射路径。"
                )

    # ---------- 内部工具 ----------
    def _load_bg(self, path: str, size: tuple[int, int], rng: random.Random) -> Image.Image:
        arr = self._cache.get(path)
        if arr is None:
            arr = np.asarray(Image.open(path).convert("RGB"))
            if len(self._cache) > 8:
                self._cache.clear()
            self._cache[path] = arr
        h, w = arr.shape[:2]
        target_w, target_h = size
        scale = max(target_w / w, target_h / h) * rng.uniform(1.0, 1.25)
        nw, nh = max(target_w, int(w * scale)), max(target_h, int(h * scale))
        im = Image.fromarray(arr).resize((nw, nh), Image.BILINEAR)
        x = rng.randint(0, nw - target_w)
        y = rng.randint(0, nh - target_h)
        im = im.crop((x, y, x + target_w, y + target_h))
        if rng.random() < 0.5:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        return im

    def _match_light(self, bg: Image.Image, leaf_mean: np.ndarray, rng: random.Random) -> Image.Image:
        arr = np.asarray(bg).astype(np.float32)
        bg_mean = arr.reshape(-1, 3).mean(axis=0)
        leaf_luma = float(leaf_mean @ np.array([0.299, 0.587, 0.114]))
        bg_luma = float(bg_mean @ np.array([0.299, 0.587, 0.114]))
        gain = np.clip(leaf_luma / max(bg_luma, 1.0), *self.luma_range)
        alpha = rng.uniform(*self.blend)                       # 匹配强度
        arr = arr * (1.0 + alpha * (gain - 1.0))
        # 轻微色温偏移，避免背景过冷/过暖
        temp = rng.uniform(-0.06, 0.06)
        arr[..., 0] *= 1.0 + temp
        arr[..., 2] *= 1.0 - temp
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    # ---------- 对外接口 ----------
    def __call__(self, img: Image.Image, rel_path: str, rng: random.Random | None = None) -> Image.Image:
        rng = rng or random
        key = _norm(rel_path)
        mask_path = self.masks.get(key)
        if mask_path is None or rng.random() > self.prob:
            return img
        mask = Image.open(mask_path).convert("L")
        if mask.size != img.size:
            mask = mask.resize(img.size, Image.NEAREST)
        alpha = np.asarray(mask).astype(np.float32) / 255.0
        if alpha.mean() < self.min_ratio:
            return img
        ys, xs = np.nonzero(alpha > 0.5)
        if len(xs) == 0:
            return img
        leaf_mean = np.asarray(img).reshape(-1, 3)[
            np.flatnonzero(alpha.reshape(-1) > 0.5)
        ].mean(axis=0)

        bg = self._load_bg(rng.choice(self.gallery), img.size, rng)
        bg = self._match_light(bg, leaf_mean, rng)
        a = Image.fromarray((alpha * 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(self.feather)
        )
        return Image.composite(img, bg, a)


def build_bg_replacer(cfg: dict) -> BackgroundReplacer | None:
    """从配置构造合成器；未启用返回 None。"""
    bc = cfg.get("data", {}).get("bg_replace") or {}
    if not bc.get("enabled"):
        return None
    return BackgroundReplacer(
        mask_dir=bc.get("mask_dir", DEFAULT_MASK_DIR),
        qc_csv=bc.get("qc_csv", DEFAULT_QC),
        gallery_dir=bc.get("gallery_dir", DEFAULT_GALLERY),
        prob=float(bc.get("prob", 0.5)),
        feather=int(bc.get("feather", 3)),
        train_csv=Path(cfg.get("data", {}).get("split_dir", "data/splits")) / "train.csv",
    )


def _preview(n: int, out: str) -> None:
    import pandas as pd

    qc = pd.read_csv(DEFAULT_QC)
    usable = qc[(qc["fallback"].astype(int) == 0) & (qc["fg_ratio"].astype(float) >= 0.25)]
    pick = usable.sample(n=min(n, len(usable)), random_state=7)
    rep = BackgroundReplacer(DEFAULT_MASK_DIR, DEFAULT_QC, DEFAULT_GALLERY, prob=1.0)
    rng = random.Random(7)

    cell, lab, pad = 180, 18, 6
    cols = 4
    rows = (len(pick) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (cell * 2 + pad) + pad, rows * (cell + lab + pad) + pad), (255, 255, 255))
    dr = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 12)
    except Exception:
        font = ImageFont.load_default()
    root = Path("data/raw/plantvillage/raw/color")
    for k, (_, row) in enumerate(pick.iterrows()):
        rel = str(row["path"]).replace("\\", "/")
        src = Path(rel) if rel.startswith("D:") else root / rel
        img = Image.open(src).convert("RGB")
        out_img = rep(img, rel, rng)
        x = pad + (k % cols) * (cell * 2 + pad)
        y = pad + (k // cols) * (cell + lab + pad)
        for j, im in enumerate((img, out_img)):
            t = im.copy(); t.thumbnail((cell, cell))
            sheet.paste(t, (x + j * cell, y + lab))
        dr.text((x + 2, y + 2), f"fg={float(row['fg_ratio']):.2f}", fill=(30, 30, 30), font=font)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(f"saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=int, default=0)
    ap.add_argument("--out", default="data/work/seg_check/bg_replace_preview.png")
    args = ap.parse_args()
    if args.preview:
        _preview(args.preview, args.out)
