"""导出 C 槽位标注为可合并的 CSV（按 sha256 对齐），并回滚联调时写入的测试行。"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from web import db

OUT = ROOT / "data" / "exports" / "c_slot_annotations.csv"
OUT.parent.mkdir(parents=True, exist_ok=True)

with db.connect() as conn:
    # 1) 清理联调脚本写入的测试行（备注含"联调"，回到 pending）
    probes = conn.execute(
        "SELECT id, task_no, assignee, status, note, annotator_name FROM annotations WHERE note LIKE '%联调%'"
    ).fetchall()
    print(f"联调测试行: {len(probes)}")
    for p in probes:
        print(f"  id={p['id']} slot={p['assignee']} status={p['status']} note={p['note']}")
    if probes:
        conn.execute(
            "UPDATE annotations SET status='pending', label=NULL, final_label=NULL, match_result=NULL,"
            " note='', annotator_name='', annotator_id=NULL, submitted_at=NULL WHERE note LIKE '%联调%'"
        )
        print("  -> 已回滚为 pending")

    # 2) 导出 C 槽位已提交的行（按 sha256 对齐，跨库可用）
    rows = conn.execute(
        """
        SELECT a.task_no, i.sha256, i.rel_path, a.original_label, a.label, a.status,
               a.note, a.annotator_name, a.submitted_at
        FROM annotations a JOIN images i ON a.image_id = i.id
        WHERE a.assignee = 'C' AND a.status != 'pending'
        ORDER BY a.task_no
        """
    ).fetchall()

print(f"C 槽位已提交: {len(rows)}")

with OUT.open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["task_no", "sha256", "rel_path", "original_label", "label", "status", "note", "annotator", "submitted_at"])
    for r in rows:
        w.writerow([r["task_no"], r["sha256"], r["rel_path"], r["original_label"], r["label"],
                    r["status"], r["note"], r["annotator_name"], r["submitted_at"]])

agg = {}
for r in rows:
    agg[r["status"]] = agg.get(r["status"], 0) + 1
print(f"写出: {OUT.relative_to(ROOT)}  ({len(rows)} 行)")
print(f"状态分布: {agg}")

print("\n回滚后统计:")
s = db.annotation_stats()
for x in s["by_slot"]:
    print(f"  {x['assignee']}: submitted={x['submitted']} pending={x['pending']} conflicts={x['conflicts']}")
