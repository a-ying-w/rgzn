"""E5 背景依赖实验：三套定量一键评测 + 方案 v2.3 成功口径判定（D 用）。

用法（仓库根目录）：
    python scripts/eval_bg_exp.py --ckpt runs/e5a_resnet18_ft_r100_s42/best.pth --model-name e5a
    python scripts/eval_bg_exp.py --ckpt runs/e5a_resnet18_ft_r100_s42/best.pth --model-name e5a \\
        --label "e5a（C 组）"

依次用统一入口 src.eval（--no-append，不污染 results.csv）跑：
    1) PV color      runs/<prefix>_eval_clean
    2) PV segmented  runs/<prefix>_eval_segmented_clean（--set data.variant=segmented）
    3) PlantDoc 613  runs/<prefix>_eval_external_plantdoc_clean
最后对照 E1B 基线输出表 5-1 行与判定：
    gain >= +5 点 且 PV color Macro-F1 跌幅 <= 1 点 -> 成功达标
    gain >= +3 点 且 PV color Macro-F1 跌幅 <= 1 点 -> 方向有效（未达 5 点目标，需三态一致确认）
    其余 -> 未达标
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E1B_PREFIX = "e1b_resnet18_ft_r100_s42"


def run_eval(args: argparse.Namespace, run_name: str, extra: list[str]) -> dict:
    cmd = [
        sys.executable, "-m", "src.eval",
        "--config", args.config,
        "--ckpt", args.ckpt,
        "--model-name", args.model_name,
        "--exp-id", args.exp_id,
        "--run-name", run_name,
        "--no-append",
        *extra,
    ]
    print("[eval_bg] $", " ".join(cmd), flush=True)
    env = {**os.environ, "KMP_DUPLICATE_LIB_OK": "TRUE", "PYTHONIOENCODING": "utf-8"}
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    return json.loads((ROOT / "runs" / run_name / "eval.json").read_text(encoding="utf-8"))


def load_metrics(rel: str) -> dict:
    p = ROOT / rel
    if not p.exists():
        sys.exit(f"缺少 E1B 基线: {rel}（请先生成 E1B 三套定量 eval.json）")
    return json.loads(p.read_text(encoding="utf-8"))["metrics"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="待评测权重，如 runs/e5a_.../best.pth")
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--exp-id", default=None, help="默认取 ckpt 目录名首段，如 e5a")
    ap.add_argument("--model-name", default=None, help="写入 eval.json 的模型名，默认 exp_id 大写")
    ap.add_argument("--run-prefix", default=None, help="runs/<prefix>_eval_* 前缀，默认 ckpt 目录名")
    ap.add_argument("--label", default=None, help="输出表格行的模型标签，默认 exp_id")
    args = ap.parse_args()

    ckpt_dir = Path(args.ckpt).parent.name
    args.exp_id = args.exp_id or ckpt_dir.split("_")[0]
    args.model_name = args.model_name or args.exp_id.upper()
    prefix = args.run_prefix or ckpt_dir
    label = args.label or args.exp_id

    color = run_eval(args, f"{prefix}_eval_clean", ["--split", "test", "--set", "data.num_workers=0"])
    seg = run_eval(
        args,
        f"{prefix}_eval_segmented_clean",
        ["--split", "test", "--set", "data.variant=segmented", "data.num_workers=0"],
    )
    pd_eval = run_eval(
        args,
        f"{prefix}_eval_external_plantdoc_clean",
        [
            "--split-csv", "data/splits/external_plantdoc.csv",
            "--data-root", "data/external/plantdoc/raw",
            "--set", "data.num_workers=0",
        ],
    )
    c, s, p = color["metrics"], seg["metrics"], pd_eval["metrics"]

    b_color = load_metrics(f"runs/{E1B_PREFIX}_eval_clean/eval.json")
    b_pd = load_metrics(f"runs/{E1B_PREFIX}_eval_external_plantdoc_clean/eval.json")
    gain = (p["macro_f1"] - b_pd["macro_f1"]) * 100
    color_delta = (c["macro_f1"] - b_color["macro_f1"]) * 100
    if gain >= 5.0 and color_delta >= -1.0:
        verdict = "成功达标"
    elif gain >= 3.0 and color_delta >= -1.0:
        verdict = "方向有效（未达 5 点目标，需三态诊断方向一致确认）"
    else:
        verdict = "未达标"

    print("\n[eval_bg] 结果")
    print(f"  PV color     Acc {c['acc']:.4f} / Macro-F1 {c['macro_f1']:.4f}"
          f"（E1B {b_color['acc']:.4f} / {b_color['macro_f1']:.4f}，Δ {color_delta:+.2f} 点）")
    print(f"  PV segmented Acc {s['acc']:.4f} / Macro-F1 {s['macro_f1']:.4f}")
    print(f"  PlantDoc     Acc {p['acc']:.4f} / Macro-F1 {p['macro_f1']:.4f}"
          f"（E1B {b_pd['acc']:.4f} / {b_pd['macro_f1']:.4f}，提升 {gain:+.2f} 点）")
    print(f"  判定：{verdict}")
    print("\n表 5-1 行（可直接贴报告）：")
    print(f"| {label} | {c['acc']:.4f} / {c['macro_f1']:.4f} | {s['acc']:.4f} / {s['macro_f1']:.4f}"
          f" | {p['acc']:.4f} / {p['macro_f1']:.4f} | {gain:+.2f} | {color_delta:+.2f}（F1） | {verdict} |")


if __name__ == "__main__":
    main()
