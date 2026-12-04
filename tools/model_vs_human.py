"""模型 vs 人工标注一致性对比。

对数据库里所有已提交盲标（A/B/C/D 槽位）跑一遍模型推理，输出：
  - 人工 vs 数据集原始标签（人工准确率）
  - 模型 vs 数据集原始标签（模型准确率）
  - 模型 vs 人工（人机一致率）

用法：
  python tools/model_vs_human.py
  python tools/model_vs_human.py --out data/exports/model_vs_human.json
"""
from __future__ import annotations

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.data.transforms import build_eval_transform  # noqa: E402
from src.models.build import (  # noqa: E402
    build_model,
    guess_model_name,
    load_checkpoint,
)
import web.db as db  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="模型 vs 人工标注一致性对比")
    ap.add_argument("--ckpt", default="runs/e1b_resnet18_ft_r100_s42/best.pth")
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="data/exports/model_vs_human.json")
    args = ap.parse_args()

    cfg = load_config(str(ROOT / args.config))
    dcfg = cfg["data"]
    classes: list[str] = dcfg["classes"]
    ckpt = Path(args.ckpt) if Path(args.ckpt).is_absolute() else ROOT / args.ckpt
    if not ckpt.is_file():
        print(f"权重不存在：{ckpt}")
        return 1

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(
        guess_model_name(ckpt, cfg["model"]["name"]),
        num_classes=len(classes),
        pretrained=False,
    )
    load_checkpoint(model, ckpt)
    model.to(device).eval()
    tf = build_eval_transform(
        image_size=dcfg["image_size"],
        resize_size=dcfg["resize_size"],
        mean=dcfg.get("mean"),
        std=dcfg.get("std"),
    )

    with sqlite3.connect(str(Path(db.DEFAULT_DB))) as conn:
        rows = conn.execute(
            """
            SELECT a.assignee, a.original_label, a.label, a.status, i.abs_path
            FROM annotations a JOIN images i ON i.id = a.image_id
            WHERE a.submitted_at IS NOT NULL
            ORDER BY a.assignee, a.id
            """
        ).fetchall()

    results: list[dict] = []
    skipped = 0
    for assignee, orig, label, status, abs_path in rows:
        if label in (None, "", "invalid", "uncertain"):
            skipped += 1
            continue
        path = Path(abs_path)
        if not path.is_file():
            skipped += 1
            continue
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            skipped += 1
            continue
        x = tf(img).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
        pred = classes[int(probs.argmax())]
        results.append({
            "assignee": assignee,
            "original": orig,
            "human": label,
            "model": pred,
            "model_conf": round(float(probs.max()), 4),
            "human_vs_original": label == orig,
            "model_vs_original": pred == orig,
            "model_vs_human": pred == label,
        })

    def rate(key: str, subset=None) -> float:
        rs = subset if subset is not None else results
        return round(sum(1 for r in rs if r[key]) / len(rs), 4) if rs else 0.0

    by_slot: dict[str, dict] = {}
    for slot in sorted({r["assignee"] for r in results}):
        rs = [r for r in results if r["assignee"] == slot]
        by_slot[slot] = {
            "n": len(rs),
            "human_vs_original": rate("human_vs_original", rs),
            "model_vs_original": rate("model_vs_original", rs),
            "model_vs_human": rate("model_vs_human", rs),
        }

    out = {
        "ckpt": str(ckpt),
        "device": str(device),
        "n": len(results),
        "skipped": skipped,
        "human_vs_original": rate("human_vs_original"),
        "model_vs_original": rate("model_vs_original"),
        "model_vs_human": rate("model_vs_human"),
        "by_slot": by_slot,
        "human_errors": [
            {
                "assignee": r["assignee"],
                "original": r["original"],
                "human": r["human"],
                "model": r["model"],
                "model_conf": r["model_conf"],
                "model_agrees_original": r["model_vs_original"],
            }
            for r in results if not r["human_vs_original"]
        ],
    }

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"样本 {out['n']} 张（跳过 {out['skipped']}）")
    print(f"人工 vs 原始标签 : {out['human_vs_original']:.2%}")
    print(f"模型 vs 原始标签 : {out['model_vs_original']:.2%}")
    print(f"模型 vs 人工     : {out['model_vs_human']:.2%}")
    print()
    print("分槽位：")
    for slot, s in by_slot.items():
        print(f"  {slot}: n={s['n']}  人工={s['human_vs_original']:.2%}  "
              f"模型={s['model_vs_original']:.2%}  人机一致={s['model_vs_human']:.2%}")
    print()
    print(f"人工判错明细 {len(out['human_errors'])} 条（其中模型支持原始标签 "
          f"{sum(1 for e in out['human_errors'] if e['model_agrees_original'])} 条）")
    print(f"已写入 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
