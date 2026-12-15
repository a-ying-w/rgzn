"""外部测试集评测：用外部 CSV + 外部图像目录直接跑 best.pth（不依赖 data/splits/test.csv）。

用法：
  python scripts/eval_external.py \\
      --config configs/e2c_aug_strong.yaml \\
      --ckpt runs/e2c_resnet18_ft_r100_s42/best.pth \\
      --split-csv data/splits/external_plantdoc.csv \\
      --data-root data/external/plantdoc/raw \\
      --run-name e2c_resnet18_ft_r100_s42_plantdoc

产物：outputs/external/eval/<run_name>/eval.json，并更新 outputs/external/eval/summary.csv。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import load_with_overrides
from src.data.dataset import LeafDataset
from src.data.transforms import build_eval_transform
from src.models.build import build_model
from src.train import evaluate, set_seed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split-csv", default="data/splits/external_plantdoc.csv")
    ap.add_argument("--data-root", default="data/external/plantdoc/raw")
    ap.add_argument("--dataset", default="plantdoc")
    ap.add_argument("--exp-id", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--out-dir", default="outputs/external/eval")
    ap.add_argument("--no-summary", action="store_true")
    args = ap.parse_args()

    cfg = load_with_overrides(args.config, args.set)
    dcfg = cfg["data"]
    set_seed(int(cfg.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    class_names = list(ckpt["class_names"])
    if list(dcfg["classes"]) != class_names:
        raise ValueError("配置里的 data.classes 顺序与 ckpt 的 class_names 不一致")

    # 结构与预训练模型完全相同，权重由 ckpt 覆写，pretrained=False 避免触发下载
    model = build_model(ckpt["arch"], num_classes=int(ckpt["num_classes"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)

    eval_tf = build_eval_transform(
        image_size=dcfg["image_size"],
        resize_size=dcfg["resize_size"],
        mean=dcfg.get("mean"),
        std=dcfg.get("std"),
    )
    ds = LeafDataset(
        args.split_csv,
        args.data_root,
        class_names,
        transform=eval_tf,
        variant=dcfg.get("variant", "color"),
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size or int(cfg["train"]["batch_size"]),
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    metrics = evaluate(model, loader, nn.CrossEntropyLoss(), device, cfg, class_names)

    exp_id = args.exp_id or cfg.get("exp_id") or ckpt_path.parent.name.split("_")[0]
    run_name = args.run_name or f"{ckpt_path.parent.name}_{args.dataset}"
    out_dir = Path(args.out_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "run_name": run_name,
        "exp_id": exp_id,
        "dataset": args.dataset,
        "split_csv": str(args.split_csv),
        "data_root": str(args.data_root),
        "n": len(ds),
        "ckpt": str(ckpt_path),
        "arch": ckpt["arch"],
        "pretrained": bool(ckpt["pretrained"]),
        "class_names": class_names,
        "metrics": metrics,
    }
    (out_dir / "eval.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    short = [c.split("___")[-1] for c in class_names]
    row = {
        "run_name": run_name,
        "exp_id": exp_id,
        "dataset": args.dataset,
        "ckpt": str(ckpt_path),
        "n": len(ds),
        "acc": round(metrics["acc"], 4),
        "macro_f1": round(metrics["macro_f1"], 4),
        "macro_recall": round(metrics["macro_recall"], 4),
        "worst_class": metrics.get("worst_class", ""),
        "worst_recall": round(metrics["worst_recall"], 4),
    }
    for c, s in zip(class_names, short):
        row[f"precision_{s}"] = round(metrics["per_class_precision"][c], 4)
        row[f"recall_{s}"] = round(metrics["per_class_recall"][c], 4)

    if not args.no_summary:
        summary_path = Path(args.out_dir) / "summary.csv"
        new = pd.DataFrame([row])
        if summary_path.exists():
            old = pd.read_csv(summary_path)
            old = old[old["run_name"] != run_name]
            new = pd.concat([old, new], ignore_index=True)
        new.sort_values("run_name").to_csv(summary_path, index=False)
        print(f"[eval_external] summary -> {summary_path}")

    print(
        f"[eval_external] {run_name} n={len(ds)} "
        f"acc={metrics['acc']:.4f} macroF1={metrics['macro_f1']:.4f}"
    )
    print(f"{'class':<22}{'precision':>10}{'recall':>8}{'f1':>8}")
    for c, s in zip(class_names, short):
        p = metrics["per_class_precision"][c]
        r = metrics["per_class_recall"][c]
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        print(f"{s:<22}{p:>10.4f}{r:>8.4f}{f1:>8.4f}")


if __name__ == "__main__":
    main()
