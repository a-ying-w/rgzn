"""三态诊断补充统计（D）：预测类别分布、置信度/熵、normal→background 翻转。

输入为统一入口 src.eval 在三态上的 predictions.csv：
    runs/<prefix>_eval_tristate_{normal,foreground,background}/predictions.csv

用法（仓库根目录）：
    python scripts/tri_state_diag.py \
        --model e1b=e1b_resnet18_ft_r100_s42 --model e5a=e5a_resnet18_ft_r100_s42 \
        --out-md outputs/external/eval/tri_state_diag.md \
        --out-json outputs/external/eval/tri_state_diag.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

CONDITIONS = ["normal", "foreground", "background"]
KEY_RE = re.compile(r"__(?:normal|foreground|background)\.png$", re.IGNORECASE)


def add_key(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["key"] = df["image_path"].astype(str).str.replace(KEY_RE, "", regex=True)
    if df["key"].duplicated().any():
        dup = df.loc[df["key"].duplicated(), "key"].head(3).tolist()
        raise ValueError(f"predictions.csv 存在重复 key: {dup}")
    return df


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> float:
    f1s = []
    for c in classes:
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        denom = 2 * tp + fp + fn
        f1s.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(f1s))


def condition_stats(df: pd.DataFrame, classes: list[str]) -> dict:
    prob_cols = [f"confidence_{c}" for c in classes]
    probs = df[prob_cols].to_numpy(dtype=np.float64)
    probs = np.clip(probs, 1e-12, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    y_true = df["true_label"].to_numpy()
    y_pred = df["pred_label"].to_numpy()
    conf = probs.max(axis=1)
    entropy = -(probs * np.log2(probs)).sum(axis=1)
    correct = y_pred == y_true

    def fused_mean(mask):
        return float(conf[mask].mean()) if mask.any() else None

    counts = {c: int((y_pred == c).sum()) for c in classes}
    total = int(len(df))
    per_class_recall = {}
    for c in classes:
        mask = y_true == c
        per_class_recall[c] = float(correct[mask].mean()) if mask.any() else None

    return {
        "n": total,
        "acc": float(correct.mean()),
        "macro_f1": macro_f1(y_true, y_pred, classes),
        "mean_conf": float(conf.mean()),
        "median_conf": float(np.median(conf)),
        "mean_conf_correct": fused_mean(correct),
        "mean_conf_wrong": fused_mean(~correct),
        "mean_entropy_bits": float(entropy.mean()),
        "mean_norm_entropy": float((entropy / np.log2(len(classes))).mean()),
        "conf_ge_0.9_rate": float((conf >= 0.9).mean()),
        "pred_counts": counts,
        "pred_pct": {c: counts[c] / total * 100.0 for c in classes},
        "per_class_recall": per_class_recall,
    }


def flip_stats(base: pd.DataFrame, target: pd.DataFrame, classes: list[str], a: str, b: str) -> dict:
    merged = base.merge(
        target[["key", "true_label", "pred_label", "group_id"]],
        on="key",
        how="inner",
        suffixes=(f"_{a}", f"_{b}"),
        validate="one_to_one",
    )
    if len(merged) != len(base) or len(merged) != len(target):
        raise ValueError(f"{a}/{b} key 对齐失败: base={len(base)} target={len(target)} merged={len(merged)}")
    if not (merged[f"true_label_{a}"] == merged[f"true_label_{b}"]).all():
        raise ValueError(f"{a}/{b} true_label 不一致")
    pred_a = merged[f"pred_label_{a}"].to_numpy()
    pred_b = merged[f"pred_label_{b}"].to_numpy()
    true = merged[f"true_label_{a}"].to_numpy()
    changed = pred_a != pred_b
    correct_a = pred_a == true
    correct_b = pred_b == true
    transitions = {}
    for ca in classes:
        row = {}
        for cb in classes:
            n = int(((pred_a == ca) & (pred_b == cb)).sum())
            if n:
                row[cb] = n
        if row:
            transitions[ca] = row
    return {
        "n": int(len(merged)),
        "changed": int(changed.sum()),
        "changed_rate": float(changed.mean()),
        "unchanged": int((~changed).sum()),
        "both_correct": int((correct_a & correct_b).sum()),
        "correct_to_wrong": int((correct_a & ~correct_b).sum()),
        "wrong_to_correct": int((~correct_a & correct_b).sum()),
        "both_wrong": int((~correct_a & ~correct_b).sum()),
        "transitions": transitions,
    }


def fmt_pct(x: float | None, digits: int = 1) -> str:
    return "-" if x is None else f"{x:.{digits}f}%"


def render_markdown(results: dict, classes: list[str], run_dirs: dict) -> str:
    lines = ["# 三态诊断补充统计（D）", ""]
    lines.append("数据：test 1403 张 × normal / foreground / background，统一入口 `src.eval --no-append` 产出 `predictions.csv`。")
    lines.append("置信度 = softmax 最大概率；熵 = 全部六类 softmax 的香农熵（bit），归一化熵 = H / log2(6)。")
    lines.append("")
    lines.append("## 1. 逐状态指标与置信度 / 熵")
    lines.append("")
    lines.append("| 模型 | 状态 | N | Acc | Macro-F1 | 平均置信度 | 中位置信度 | 平均熵(bit) | 归一化熵 | 置信度≥0.9 | 答对平均置信 | 答错平均置信 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, model in results.items():
        for cond in CONDITIONS:
            s = model["conditions"][cond]
            lines.append(
                "| {label} | {cond} | {n} | {acc:.4f} | {f1:.4f} | {mc:.4f} | {med:.4f} | {h:.3f} | {nh:.3f} | {hi} | {mcc} | {mcw} |".format(
                    label=label,
                    cond=cond,
                    n=s["n"],
                    acc=s["acc"],
                    f1=s["macro_f1"],
                    mc=s["mean_conf"],
                    med=s["median_conf"],
                    h=s["mean_entropy_bits"],
                    nh=s["mean_norm_entropy"],
                    hi=fmt_pct(s["conf_ge_0.9_rate"] * 100),
                    mcc=("-" if s["mean_conf_correct"] is None else f"{s['mean_conf_correct']:.4f}"),
                    mcw=("-" if s["mean_conf_wrong"] is None else f"{s['mean_conf_wrong']:.4f}"),
                )
            )
    lines.append("")
    lines.append("## 2. 预测类别分布（数量 / 占比）")
    lines.append("")
    lines.append("| 模型 | 状态 | " + " | ".join(classes) + " |")
    lines.append("|---|---|" + "---:|" * len(classes))
    for label, model in results.items():
        for cond in CONDITIONS:
            s = model["conditions"][cond]
            cells = [f"{s['pred_counts'][c]} / {s['pred_pct'][c]:.1f}%" for c in classes]
            lines.append(f"| {label} | {cond} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("## 3. 翻转统计（按同一图片 key 对齐）")
    lines.append("")
    lines.append("| 模型 | 对比 | N | 预测变化数 | 变化率 | 都不变且都对 | 对→错 | 错→对 | 前后都错 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for label, model in results.items():
        for pair_name, f in model["flips"].items():
            lines.append(
                f"| {label} | {pair_name} | {f['n']} | {f['changed']} | {f['changed_rate']*100:.2f}% | "
                f"{f['both_correct']} | {f['correct_to_wrong']} | {f['wrong_to_correct']} | {f['both_wrong']} |"
            )
    lines.append("")
    lines.append("## 4. normal → background 预测类别转移矩阵")
    lines.append("")
    for label, model in results.items():
        f = model["flips"]["normal→background"]
        lines.append(f"### {label}")
        lines.append("")
        lines.append("| normal \\ background | " + " | ".join(classes) + " |")
        lines.append("|---|" + "---:|" * len(classes))
        for ca in classes:
            row = [str(f["transitions"].get(ca, {}).get(cb, 0)) for cb in classes]
            lines.append(f"| {ca} | " + " | ".join(row) + " |")
        lines.append("")
    lines.append("## 5. 产物路径")
    lines.append("")
    for label, conds in run_dirs.items():
        for cond, rel in conds.items():
            lines.append(f"- {label} {cond}: `{rel}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="label=prefix，如 e1b=e1b_resnet18_ft_r100_s42")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out-md", default="outputs/external/eval/tri_state_diag.md")
    ap.add_argument("--out-json", default="outputs/external/eval/tri_state_diag.json")
    args = ap.parse_args()

    models = []
    for item in args.model:
        if "=" not in item:
            raise SystemExit(f"--model 需要 label=prefix: {item}")
        label, prefix = item.split("=", 1)
        models.append((label, prefix))

    results = {}
    run_dirs = {}
    classes = None
    for label, prefix in models:
        dfs = {}
        for cond in CONDITIONS:
            run_rel = f"{prefix}_eval_tristate_{cond}"
            path = Path(args.runs_dir) / run_rel / "predictions.csv"
            if not path.exists():
                raise SystemExit(f"缺少 {path}")
            df = add_key(pd.read_csv(path))
            prob_cols = [c for c in df.columns if c.startswith("confidence_")]
            cols = [c[len("confidence_"):] for c in prob_cols]
            if classes is None:
                classes = cols
            elif cols != classes:
                raise SystemExit(f"{path} 类别列顺序不一致")
            dfs[cond] = df
            run_dirs.setdefault(label, {})[cond] = str(path)

        counts = {cond: len(dfs[cond]) for cond in CONDITIONS}
        if len(set(counts.values())) != 1:
            raise SystemExit(f"{label} 三态样本数不一致: {counts}")
        keys0 = set(dfs["normal"]["key"])
        for cond in CONDITIONS[1:]:
            if set(dfs[cond]["key"]) != keys0:
                raise SystemExit(f"{label} normal/{cond} 的 key 集合不一致")

        model_res = {
            "prefix": prefix,
            "n": len(dfs["normal"]),
            "conditions": {cond: condition_stats(dfs[cond], classes) for cond in CONDITIONS},
            "flips": {
                "normal→foreground": flip_stats(dfs["normal"], dfs["foreground"], classes, "n", "f"),
                "normal→background": flip_stats(dfs["normal"], dfs["background"], classes, "n", "b"),
                "foreground→background": flip_stats(dfs["foreground"], dfs["background"], classes, "f", "b"),
            },
        }
        results[label] = model_res

    out = {"classes": classes, "models": results}
    md = render_markdown(results, classes, run_dirs)
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text(md, encoding="utf-8")
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
