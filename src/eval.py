"""评测入口：拿已训好的 best.pth 在指定 split / 扰动下重算指标（D 的 E3/E4 用）。

用法：
  python -m src.eval --config configs/base.yaml --ckpt runs/e0_resnet18_ft_r100_s42/best.pth
  python -m src.eval --config configs/base.yaml --ckpt runs/.../best.pth \\
      --corruption blur --severity 3 --exp-id e3 --run-name e3_resnet18_ft_r100_s42_blur3

产物：runs/<run_name>/eval.json + predictions.csv，并 append 一行到 results.csv。
外部集示例：
  python -m src.eval --ckpt runs/e1b_resnet18_ft_r100_s42/best.pth --model-name E1B \
      --split-csv data/splits/external_plantdoc.csv --data-root data/external/plantdoc/raw
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import load_with_overrides
from src.data.dataset import LeafDataset
from src.data.transforms import build_corrupted_eval_transform, build_eval_transform
from src.models.build import build_model
from src.train import evaluate, set_seed
from src.utils.table import append_row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument(
        "--data-root", default=None, help="覆盖 data.root（等价于 --set data.root=...）"
    )
    ap.add_argument("--split-csv", default=None, help="直接指定评测 CSV，默认读取 split_dir/<split>.csv")
    ap.add_argument("--ckpt", required=True, help="runs/<run_name>/best.pth")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--corruption", default=None, help="brightness | rotation | blur")
    ap.add_argument("--severity", type=int, default=0)
    ap.add_argument("--exp-id", default=None)
    ap.add_argument("--model-name", default=None, help="结果中的模型名，如 E1B / E2C")
    ap.add_argument("--condition", default="normal", choices=["normal", "foreground", "background"])
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--no-append", action="store_true")
    args = ap.parse_args()

    cfg = load_with_overrides(args.config, args.set)
    if args.data_root is not None:
        cfg["data"]["root"] = args.data_root
    set_seed(int(cfg.get("seed", 42)))
    # 评测固定 cuDNN 算法，避免 benchmark 重新选算法导致边界样本波动。
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    class_names = list(ckpt["class_names"])
    num_classes = int(ckpt["num_classes"])

    model = build_model(
        ckpt["arch"], num_classes=num_classes, pretrained=bool(ckpt["pretrained"])
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    corruption = args.corruption if args.severity > 0 else None
    dcfg = cfg["data"]
    transform_args = dict(
        image_size=dcfg["image_size"],
        resize_size=dcfg["resize_size"],
        mean=dcfg.get("mean"),
        std=dcfg.get("std"),
    )
    if corruption:
        eval_tf = build_corrupted_eval_transform(corruption, args.severity, **transform_args)
    else:
        eval_tf = build_eval_transform(**transform_args)
    split_csv = Path(args.split_csv) if args.split_csv else Path(dcfg["split_dir"]) / f"{args.split}.csv"
    dataset = LeafDataset(
        split_csv,
        dcfg["root"],
        class_names,
        transform=eval_tf,
        subset_ratio=cfg["train"].get("subset_ratio", 1.0) if args.split == "train" else 1.0,
        seed=int(cfg.get("seed", 42)),
        variant=dcfg.get("variant", "color"),
    )
    num_workers = dcfg.get("num_workers", 4)
    loader = DataLoader(
        dataset,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
        persistent_workers=num_workers > 0,
    )
    criterion = nn.CrossEntropyLoss()
    metrics, outputs = evaluate(
        model, loader, criterion, device, cfg, class_names, return_outputs=True
    )

    exp_id = args.exp_id or cfg.get("exp_id") or ckpt_path.parent.name.split("_")[0]
    model_name = args.model_name or exp_id.upper()
    cond = "clean" if corruption is None else f"{corruption}{args.severity}"
    run_name = args.run_name or f"{ckpt_path.parent.name}_eval_{cond}"
    if args.run_name is None and args.split_csv:
        run_name = f"{ckpt_path.parent.name}_eval_{split_csv.stem}_{cond}"
    if args.run_name is None and args.condition != "normal":
        run_name = f"{run_name}_{args.condition}"
    run_dir = Path(cfg.get("output_dir", "runs")) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for i, (_, row) in enumerate(dataset.df.iterrows()):
        record = {
            "model_name": model_name,
            "image_path": row["path"],
            "true_label": class_names[int(outputs["y_true"][i])],
            "pred_label": class_names[int(outputs["y_pred"][i])],
            "condition": args.condition,
            "group_id": row["group_id"],
        }
        record.update(
            {
                f"confidence_{name}": float(outputs["probabilities"][i, j])
                for j, name in enumerate(class_names)
            }
        )
        records.append(record)
    pd.DataFrame(records).to_csv(run_dir / "predictions.csv", index=False, encoding="utf-8")

    out = {
        "run_name": run_name,
        "exp_id": exp_id,
        "model_name": model_name,
        "ckpt": str(ckpt_path),
        "ckpt_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        "arch": ckpt["arch"],
        "pretrained": bool(ckpt["pretrained"]),
        "split": args.split,
        "split_csv": str(split_csv),
        "split_csv_sha256": hashlib.sha256(split_csv.read_bytes()).hexdigest(),
        "condition": args.condition,
        "corruption": "clean" if corruption is None else corruption,
        "severity": args.severity if corruption else 0,
        "class_names": class_names,
        "metrics": metrics,
        "cfg": cfg,
    }
    (run_dir / "eval.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"[eval] {run_name} split={args.split} csv={split_csv} condition={args.condition} "
        f"acc={metrics['acc']:.4f} macroF1={metrics['macro_f1']:.4f} n={len(records)}"
    )

    if not args.no_append:
        append_row(
            "results/results.csv",
            {
                "exp_id": exp_id,
                "model": ckpt["arch"],
                "pretrained": bool(ckpt["pretrained"]),
                "aug": cfg["train"].get("aug", "basic"),
                "seed": int(cfg.get("seed", 42)),
                "data_ratio": float(cfg["train"].get("subset_ratio", 1.0)),
                "split": args.split,
                "corruption": "clean" if corruption is None else corruption,
                "severity": args.severity if corruption else 0,
                "acc": round(metrics["acc"], 4),
                "macro_f1": round(metrics["macro_f1"], 4),
                "params_m": round(params_m, 2),
                "notes": (
                    f"eval from {ckpt_path.parent.name} model_name={model_name} "
                    f"variant={dcfg.get('variant', 'color')} condition={args.condition} csv={split_csv}"
                ),
            },
        )


if __name__ == "__main__":
    main()
