"""批量修复 images.abs_path 的机器前缀。

场景：A 电脑建库（abs_path= C:\\Users\\王迎\\project\\...），
     拷到 B 电脑后（D:\\projects\\ai\\plant\\...）图片全裂。

rel_path 只存后半段（Tomato_xxx/file.JPG），中间固定目录不在 rel_path 里。

用法 1：auto 模式（推荐）
  自动识别旧前缀 → 替换为本机 ROOT 下的同一段目录。
  python tools/fix_image_paths.py --auto

用法 2：手动替换
  python tools/fix_image_paths.py --old-prefix "C:\\Users\\王迎\\project" \\
                                  --new-prefix "D:\\projects\\ai\\plant"

用法 3：dry-run 预览（推荐先跑这个看结果）
  python tools/fix_image_paths.py --auto --dry-run
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import web.db as db  # noqa: E402


def db_path(cli_arg: str | None) -> Path:
    return Path(cli_arg) if cli_arg else Path(db.DEFAULT_DB)


def auto_prefix(conn: sqlite3.Connection) -> tuple[str, Counter]:
    """从现有 abs_path 反推最常见的 old_prefix，以及统计每个前缀出现次数。

    old_prefix 定义为 abs_path 中在 rel_path 之前的部分（去掉最后的文件名）。
    """
    rows = conn.execute(
        "SELECT abs_path, rel_path FROM images WHERE abs_path IS NOT NULL "
        "AND abs_path != '' AND rel_path IS NOT NULL AND rel_path != ''"
    ).fetchall()

    pref_counter: Counter = Counter()
    for ap, rp in rows:
        ap_norm = ap.replace("/", "\\")
        rp_norm = rp.replace("/", "\\")
        if ap_norm.endswith(rp_norm):
            prefix = ap_norm[: -len(rp_norm)]
            if prefix.endswith("\\"):
                prefix = prefix[:-1]
            pref_counter[prefix] += 1

    top = pref_counter.most_common(1)
    if not top:
        return "", pref_counter
    return top[0][0], pref_counter


def auto_fix(conn: sqlite3.Connection, root: Path, *, dry_run: bool) -> dict:
    old_prefix, pref_counter = auto_prefix(conn)
    if not old_prefix:
        return {"ok": False, "msg": "无法从数据库推断旧前缀"}

    rows = conn.execute(
        "SELECT abs_path, rel_path FROM images WHERE abs_path IS NOT NULL "
        "AND abs_path != '' AND rel_path IS NOT NULL AND rel_path != '' LIMIT 100"
    ).fetchall()

    new_prefix = str(root / "data" / "raw" / "plantvillage" / "raw" / "color")
    if Path(new_prefix).is_dir():
        pass  # good
    else:
        # fallback: just use root, and assume existing abs_path root is enough
        pass

    fixable = 0
    sample_new_paths = []
    for ap, rp in rows:
        if ap.replace("/", "\\").startswith(old_prefix + "\\"):
            new_ap = new_prefix + "\\" + rp.replace("/", "\\")
            fixable += 1
            if len(sample_new_paths) < 3:
                sample_new_paths.append((ap[:70], new_ap[:70], Path(new_ap).is_file()))

    total = conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]
    fixable_all = conn.execute(
        "SELECT COUNT(*) FROM images WHERE abs_path LIKE ?",
        (old_prefix.replace("\\", "\\\\") + "%",),
    ).fetchone()[0]

    if dry_run:
        return {
            "ok": True,
            "mode": "auto-dry-run",
            "total_rows": total,
            "detected_old_prefix": old_prefix,
            "detected_new_prefix": new_prefix,
            "fixable_rows": fixable_all,
            "top_prefixes": pref_counter.most_common(5),
            "previews": sample_new_paths,
        }

    # apply
    old_norm = old_prefix.replace("/", "\\")
    new_norm = new_prefix.replace("/", "\\")

    # SQLite UPDATE via REPLACE
    # abs_path starts with old_prefix, swap to new_prefix
    conn.execute("BEGIN")
    # escape \ for LIKE
    escaped_old = old_norm.replace("\\", "\\\\")
    conn.execute(
        "UPDATE images SET abs_path = ? || SUBSTR(abs_path, LENGTH(?) + 2) "
        "WHERE abs_path LIKE ?",
        (new_norm + "\\", old_norm, escaped_old + "\\%"),
    )
    affected = conn.total_changes
    conn.commit()

    after = conn.execute(
        "SELECT COUNT(*) FROM images WHERE abs_path LIKE ?",
        (escaped_old + "%",),
    ).fetchone()[0]

    return {
        "ok": True,
        "mode": "auto-applied",
        "old_prefix": old_norm,
        "new_prefix": new_norm,
        "rows_updated": affected,
        "remaining_broken_prefix": after,
    }


def manual_fix(
    conn: sqlite3.Connection, old: str, new: str, *, dry_run: bool
) -> dict:
    old_n = old.replace("/", "\\")
    new_n = new.replace("/", "\\")
    escaped = old_n.replace("\\", "\\\\")
    total = conn.execute("SELECT COUNT(*) FROM images").fetchone()[0]
    affected = conn.execute(
        "SELECT COUNT(*) FROM images WHERE abs_path LIKE ?",
        (escaped + "%",),
    ).fetchone()[0]

    if dry_run:
        sample = conn.execute(
            "SELECT abs_path FROM images WHERE abs_path LIKE ? LIMIT 3",
            (escaped + "%",),
        ).fetchall()
        return {
            "ok": True,
            "mode": "manual-dry-run",
            "total_rows": total,
            "would_update": affected,
            "previews": [r[0][:80] for r in sample],
        }

    conn.execute("BEGIN")
    conn.execute(
        "UPDATE images SET abs_path = REPLACE(abs_path, ?, ?) WHERE abs_path LIKE ?",
        (old_n, new_n, escaped + "%"),
    )
    updated = conn.total_changes
    conn.commit()
    return {
        "ok": True,
        "mode": "manual-applied",
        "old_prefix": old_n,
        "new_prefix": new_n,
        "rows_updated": updated,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="批量修复 images.abs_path 机器前缀")
    ap.add_argument("--auto", action="store_true",
                    help="自动识别旧前缀 → 用本机 ROOT 重建")
    ap.add_argument("--old-prefix", help="旧前缀 (如 C:\\Users\\王迎\\project)")
    ap.add_argument("--new-prefix", help="新前缀 (如 D:\\projects\\ai\\plant)")
    ap.add_argument("--db", help="SQLite 路径，默认 web.db.DEFAULT_DB")
    ap.add_argument("--dry-run", action="store_true",
                    help="只预览不写入")
    args = ap.parse_args()

    if not args.auto and not (args.old_prefix and args.new_prefix):
        ap.error("必须指定 --auto 或同时指定 --old-prefix + --new-prefix")

    path = db_path(args.db)
    if not path.is_file():
        print(f"数据库不存在：{path}")
        return 1

    conn = sqlite3.connect(str(path))
    if args.auto:
        out = auto_fix(conn, ROOT, dry_run=args.dry_run)
    else:
        out = manual_fix(conn, args.old_prefix, args.new_prefix, dry_run=args.dry_run)
    conn.close()

    import json
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
