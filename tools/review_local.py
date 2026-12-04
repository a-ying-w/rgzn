"""本地复审工具：逐条处理 conflict 标注，落最终标签。

用途：盲标产生冲突后（人工标签与数据集原始标签不一致），由**非原标注者**查看图片
后决定采信哪个标签，写入 annotations.final_label，状态置为 reviewed。

启动：python tools/review_local.py --slot D

规则：
- 只列出 annotator_name 不是自己的冲突任务（不能复审自己标的）。
- 每按一条会把图片用系统默认看图程序打开，看完在终端里选择。
- 选择「保持原标签」表示核验后确认数据集标签正确，不修改数据，只留痕。

快捷键：
    1-6  采信这个类别（会覆盖数据集原始标签）
    k    保持数据集原始标签（不修改，只记录已复审）
    i    该图为无效图，训练时剔除
    u    无法判断，训练时剔除
    s    跳过本条
    q    退出，已提交的保留
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import web.db as db  # noqa: E402

LABELS = [
    ("Tomato___Bacterial_spot", "细菌性斑点病"),
    ("Tomato___Early_blight", "早疫病"),
    ("Tomato___Late_blight", "晚疫病"),
    ("Tomato___Leaf_Mold", "叶霉病"),
    ("Tomato___Septoria_leaf_spot", "斑枯病"),
    ("Tomato___healthy", "健康"),
]
NAME = dict(LABELS)
NAME.update({"invalid": "无效图", "uncertain": "不确定"})


def cn(label: str | None) -> str:
    return NAME.get(label or "", label or "(空)")


def load_conflicts(slot: str, dataset: str) -> list[dict]:
    """待复审列表，排除自己标注的。"""
    items = db.list_conflicts(dataset, limit=1000)
    return [c for c in items if (c.get("annotator_name") or "") != slot]


def open_image(image_id: int) -> str | None:
    path = db.get_image_path(image_id)
    if not path or not Path(path).is_file():
        return None
    try:
        os.startfile(path)  # type: ignore[attr-defined]
    except Exception:
        pass
    return str(path)


def ask() -> str:
    while True:
        ans = input("  选择 [1-6]采信类别 / k保持原标签 / i无效 / u不确定 / s跳过 / q退出：").strip().lower()
        if ans in {"1", "2", "3", "4", "5", "6", "k", "i", "u", "s", "q"}:
            return ans
        print("  无效输入，请重试。")


def main() -> int:
    parser = argparse.ArgumentParser(description="本地复审工具")
    parser.add_argument("--slot", default="D", choices=list(db.SLOT_NAMES))
    parser.add_argument("--dataset", default=db.DEFAULT_DATASET)
    parser.add_argument("--no-open", action="store_true", help="不自动打开图片，只打印路径")
    args = parser.parse_args()

    items = load_conflicts(args.slot, args.dataset)
    if not items:
        print(f"没有待复审的冲突任务（槽位 {args.slot}）。")
        return 0

    print(f"槽位 {args.slot} 可复审 {len(items)} 条冲突（已排除自己标注的）")
    print("图片会用系统默认看图程序打开，看完回终端选择。\n")

    done = corrected = 0
    for idx, c in enumerate(items, 1):
        print("=" * 70)
        print(f"[{idx}/{len(items)}] 任务 {c['task_id']} · 图片 {c['image_id']}")
        print(f"  数据集原始标签：{cn(c['original_label'])}")
        print(f"  盲标人工标签  ：{cn(c['label'])}")
        print(f"  原标注人      ：{c.get('annotator_name') or '(未记录)'}")
        if c.get("note"):
            print(f"  标注备注      ：{c['note']}")

        path = None if args.no_open else open_image(int(c["image_id"]))
        if path is None:
            path = db.get_image_path(int(c["image_id"]))
        print(f"  图片路径      ：{path or '(找不到图片文件)'}")
        if path is None or not Path(path).is_file():
            print("  警告：图片文件不存在，无法判断，建议跳过。")

        ans = ask()
        if ans == "q":
            print("\n已退出。")
            break
        if ans == "s":
            print("  已跳过。")
            continue

        if ans == "k":
            final_label, note = c["original_label"], "复审：核验后采信数据集原始标签"
        elif ans == "i":
            final_label, note = "invalid", "复审：认定为无效图，训练时剔除"
        elif ans == "u":
            final_label, note = "uncertain", "复审：无法判断，训练时剔除"
        else:
            final_label = LABELS[int(ans) - 1][0]
            if final_label == c["original_label"]:
                note = "复审：核验后采信数据集原始标签"
            else:
                note = f"复审：由「{cn(c['original_label'])}」改为「{cn(final_label)}」"

        try:
            out = db.review_annotation(int(c["task_id"]), final_label, reviewer=args.slot, note=note)
        except Exception as exc:  # noqa: BLE001
            print(f"  提交失败：{exc}")
            continue
        done += 1
        corrected += 1 if out["corrected"] else 0
        print(f"  已提交 → 最终标签：{cn(final_label)}" + ("（已修正）" if out["corrected"] else "（保持原标签）"))

    left = len(load_conflicts(args.slot, args.dataset))
    print("=" * 70)
    print(f"本次复审 {done} 条，其中修正 {corrected} 条；当前仍有 {left} 条待你复审。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
