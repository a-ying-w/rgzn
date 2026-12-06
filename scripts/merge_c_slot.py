"""把 C 槽位标注（按 sha256 对齐）合并进权威库。

用法（在持有权威库的机器上执行）：
    python scripts/merge_c_slot.py --csv data/exports/c_slot_annotations.csv
    python scripts/merge_c_slot.py --csv ... --db web/data/tomato.db --dry-run

只更新 assignee='C' 且当前为 pending 的盲标行，不动 A/B/D 的已有结果，
因此可以在各自库上安全重复执行（幂等）。
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from web import db  # noqa: E402

SLOT = "C"


def main() -> int:
    ap = argparse.ArgumentParser(description="合并 C 槽位标注到权威库")
    ap.add_argument("--csv", default=str(ROOT / "data" / "exports" / "c_slot_annotations.csv"))
    ap.add_argument("--db", default=None, help="目标库路径，默认 web/data/tomato.db")
    ap.add_argument("--slot", default=SLOT)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    path = Path(args.csv)
    if not path.is_file():
        raise SystemExit(f"找不到 CSV: {path}")

    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"读取 {path.name}: {len(rows)} 行")

    conn_cm = db.connect(args.db) if args.db else db.connect()
    matched = updated = skipped = missing = 0

    with conn_cm as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for r in rows:
            sha = (r.get("sha256") or "").strip()
            label = (r.get("label") or "").strip()
            if not sha or not label:
                skipped += 1
                continue
            img = conn.execute("SELECT id FROM images WHERE sha256 = ?", (sha,)).fetchone()
            if img is None:
                missing += 1
                continue
            ann = conn.execute(
                "SELECT id, assignee, status FROM annotations WHERE image_id = ? AND assignee = ?",
                (int(img["id"]), args.slot),
            ).fetchone()
            if ann is None:
                missing += 1
                continue
            matched += 1
            if ann["status"] != "pending":
                skipped += 1
                continue
            matched_flag = int(label == (r.get("original_label") or ""))
            if not args.dry_run:
                conn.execute(
                    "UPDATE annotations SET label = ?, match_result = ?, status = ?, note = ?,"
                    " annotator_name = ?, submitted_at = ? WHERE id = ?",
                    (label, matched_flag, "passed" if matched_flag else "conflict",
                     r.get("note", ""), r.get("annotator", ""), r.get("submitted_at") or now,
                     int(ann["id"])),
                )
            updated += 1

    print(f"按 sha256 命中 {matched} 条 / 写入 {updated} 条 / 跳过 {skipped} / 未找到 {missing}")
    if args.dry_run:
        print("（dry-run，未写库）")
        return 0

    s = db.annotation_stats(db.DEFAULT_DATASET)
    for x in s["by_slot"]:
        print(f"  {x['assignee']}: submitted={x['submitted']} pending={x['pending']} conflicts={x['conflicts']}")
    print(f"  总一致率: {s['agreement_rate']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
