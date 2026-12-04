"""把别人机器上的标注结果合并进本地库。

场景：库文件不入 Git，每人在自己机器上标注。
     B 标完 45 条后，把他的 web/data/tomato.db 发过来，
     用本脚本只合并 B 槽位的 annotations，不覆盖本地其他人的复审结果。

匹配键用 images.sha256（不同机器 images.id 自增顺序可能不同，不能按 id 合并）。

用法：
  # 先预览
  python tools/merge_annotations.py --from-db D:\\path\\to\\B\\tomato.db --slot B --dry-run

  # 确认无误后写入
  python tools/merge_annotations.py --from-db D:\\path\\to\\B\\tomato.db --slot B

  # 一次合并多个槽位
  python tools/merge_annotations.py --from-db xxx.db --slot B --slot C
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import web.db as db  # noqa: E402


def load_slot_annotations(conn: sqlite3.Connection, slot: str) -> list[dict]:
    """从源库按 assignee 取已提交的标注，附 sha256。"""
    rows = conn.execute(
        """
        SELECT a.image_id, a.dataset_id, a.assignee, a.original_label, a.label,
               a.match_result, a.status, a.annotator_name, a.note,
               a.created_at, a.submitted_at, i.sha256
        FROM annotations a
        JOIN images i ON i.id = a.image_id
        WHERE a.assignee = ? AND a.submitted_at IS NOT NULL
        """,
        (slot,),
    ).fetchall()
    keys = [
        "image_id", "dataset_id", "assignee", "original_label", "label",
        "match_result", "status", "annotator_name", "note", "created_at",
        "submitted_at", "sha256",
    ]
    return [dict(zip(keys, r)) for r in rows]


def merge_slot(
    dst: sqlite3.Connection, src_rows: list[dict], slot: str, *, dry_run: bool
) -> dict:
    sha_to_dst = {
        row[0]: row[1]
        for row in dst.execute(
            "SELECT sha256, id FROM images WHERE sha256 IS NOT NULL AND sha256 != ''"
        )
    }

    matched, missing_sha, no_annotation_row = 0, 0, 0
    previews: list[dict] = []
    pending_updates: list[tuple] = []

    for r in src_rows:
        sha = r["sha256"]
        dst_image_id = sha_to_dst.get(sha)
        if not dst_image_id:
            missing_sha += 1
            continue

        target = dst.execute(
            "SELECT id, status FROM annotations WHERE image_id = ? AND assignee = ?",
            (dst_image_id, slot),
        ).fetchone()
        if not target:
            no_annotation_row += 1
            continue

        target_id, target_status = target
        matched += 1
        if len(previews) < 5:
            previews.append({
                "sha256": sha[:12],
                "dst_image_id": dst_image_id,
                "local_status": target_status,
                "incoming_label": r["label"],
                "incoming_status": r["status"],
            })
        pending_updates.append((
            r["label"], r["match_result"], r["status"], r["annotator_name"],
            r["note"], r["created_at"], r["submitted_at"], target_id,
        ))

    if not dry_run and pending_updates:
        dst.execute("BEGIN")
        dst.executemany(
            """
            UPDATE annotations
               SET label = ?, match_result = ?, status = ?, annotator_name = ?,
                   note = ?, created_at = ?, submitted_at = ?
             WHERE id = ?
            """,
            pending_updates,
        )
        dst.commit()

    return {
        "slot": slot,
        "source_submitted": len(src_rows),
        "matched": matched,
        "missing_sha_in_local": missing_sha,
        "local_row_not_found": no_annotation_row,
        "updated": 0 if dry_run else len(pending_updates),
        "mode": "dry-run" if dry_run else "applied",
        "previews": previews,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="合并他人机器的标注结果到本地库")
    ap.add_argument("--from-db", required=True, help="源库路径（如 B 的 tomato.db）")
    ap.add_argument("--slot", action="append", required=True,
                    help="要合并的槽位，可重复：--slot B --slot C")
    ap.add_argument("--db", help="本地目标库，默认 web.db.DEFAULT_DB")
    ap.add_argument("--dry-run", action="store_true", help="只预览不写入")
    args = ap.parse_args()

    src_path = Path(args.from_db)
    dst_path = Path(args.db) if args.db else Path(db.DEFAULT_DB)
    if not src_path.is_file():
        print(f"源库不存在：{src_path}")
        return 1
    if not dst_path.is_file():
        print(f"本地库不存在：{dst_path}")
        return 1

    src = sqlite3.connect(str(src_path))
    dst = sqlite3.connect(str(dst_path))

    results = []
    for slot in args.slot:
        rows = load_slot_annotations(src, slot)
        if not rows:
            results.append({"slot": slot, "source_submitted": 0,
                            "msg": "源库该槽位没有已提交标注"})
            continue
        results.append(merge_slot(dst, rows, slot, dry_run=args.dry_run))

    src.close()
    dst.close()

    print(json.dumps(results, ensure_ascii=False, indent=2))
    if args.dry_run:
        print("\n[DRY-RUN] 未写入。确认无误后去掉 --dry-run 再跑一次。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
