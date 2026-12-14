"""PlantDoc 标签噪声抽查：分层抽样生成带标注的拼图，人工核对后记录结果。

用法：
    python scripts/spot_check_plantdoc.py [--per-class 17] [--seed 42]

输出：outputs/external/spotcheck/sheet_NN.jpg（5×5 拼图，文件名标在图上）
把核对结论写回 data/external/README.md。
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
EXT_CSV = ROOT / "data" / "splits" / "external_plantdoc.csv"
PLANTDOC_ROOT = ROOT / "data" / "external" / "plantdoc" / "raw"
OUT_DIR = ROOT / "outputs" / "external" / "spotcheck"
THUMB = 224
PAD = 22
COLS = 5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=17)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(EXT_CSV)
    rng = random.Random(args.seed)
    picks = []
    for cls, sub in df.groupby("class_name"):
        n = min(args.per_class, len(sub))
        picks.extend(rng.sample(list(sub["path"]), n))
    picks.sort()
    print(f"sampled {len(picks)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = (len(picks) + COLS - 1) // COLS
    for sheet_i in range((len(picks) + COLS * COLS - 1) // (COLS * COLS)):
        chunk = picks[sheet_i * COLS * COLS:(sheet_i + 1) * COLS * COLS]
        n_rows = (len(chunk) + COLS - 1) // COLS
        sheet = Image.new("RGB", (COLS * THUMB, n_rows * (THUMB + PAD)), "white")
        draw = ImageDraw.Draw(sheet)
        for k, rel in enumerate(chunk):
            r, c = divmod(k, COLS)
            try:
                with Image.open(PLANTDOC_ROOT / rel) as im:
                    im = im.convert("RGB").resize((THUMB, THUMB))
                sheet.paste(im, (c * THUMB, r * (THUMB + PAD)))
            except Exception as e:  # noqa: BLE001
                draw.text((c * THUMB + 4, r * (THUMB + PAD) + 4), f"ERR {e}", fill="red")
            label = rel.split("/", 2)[2] if rel.count("/") >= 2 else rel
            cls = rel.split("/")[1]
            draw.text((c * THUMB + 2, r * (THUMB + PAD) + THUMB + 4),
                      f"{sheet_i}-{k} {cls[:28]}", fill="black")
            draw.text((c * THUMB + 2, r * (THUMB + PAD) + THUMB + 10), label[:34], fill="gray")
        out = OUT_DIR / f"sheet_{sheet_i:02d}.jpg"
        sheet.save(out, quality=88)
        print("wrote", out.relative_to(ROOT))
    pd.DataFrame({"path": picks}).to_csv(OUT_DIR / "sampled.csv", index=False)


if __name__ == "__main__":
    main()
