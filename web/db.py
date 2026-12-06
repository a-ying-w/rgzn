"""TomatoGuard 数据层（A 岗交付）。

统一 SQLite 连接层与业务数据函数：users / sessions / datasets / images /
dataset_images / annotations / predictions / model_versions。

约定：
- 所有人共用同一个 .db 文件（默认 web/data/tomato.db，可用环境变量
  TOMATOGUARD_DB 或函数参数 db_path 覆盖）。
- B 只调用本模块的函数，不直接写 SQL；C 只消费返回的字段。
- 图片本体在磁盘，数据库只保存相对路径、SHA-256 与元数据。

字段说明与函数签名见 web/db_contract.md。

命令行：
    python web/db.py init                 # 建表 + 默认账号
    python web/db.py import               # 导入 data/splits 的 9350 张（SHA-256 去重）
    python web/db.py blind --per-class 30 # 每类抽 30 张，共 180 张盲标任务
    python web/db.py assign               # 补齐盲标槽位（A/B/C/D 轮转）
    python web/db.py schema               # 输出建表 SQL（供文档画 ER 图）
    python web/db.py stats                # 标注统计
    python web/db.py conflicts            # 待复审列表
    python web/db.py export --name pv-v2  # 导出新数据版本（不覆盖 data/splits）
    python web/db.py summary              # 全库概览
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import os
import random
import secrets
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "web" / "data" / "tomato.db"
UPLOAD_DIR = ROOT / "web" / "data" / "uploads"
DEFAULT_DATASET = "plantvillage-v1"
DEFAULT_SPLITS = ROOT / "data" / "splits"
DEFAULT_RAW = ROOT / "data" / "raw" / "plantvillage"
DEFAULT_EXPORT_ROOT = ROOT / "data" / "exports"

CLASSES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___healthy",
]
EXTRA_LABELS = ["invalid", "uncertain"]
VALID_LABELS = set(CLASSES) | set(EXTRA_LABELS)
LABEL_SOURCES = ("PlantVillage预标注", "人工标注")
SPLITS = ("train", "val", "test", "new")
SESSION_TTL = 7 * 24 * 3600

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE CHECK(length(username) BETWEEN 2 AND 32),
    password TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'user' CHECK(role IN ('user', 'admin')),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    sid TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
CREATE INDEX IF NOT EXISTS idx_sessions_expire ON sessions(expires_at);

CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    source TEXT NOT NULL DEFAULT '',
    note TEXT NOT NULL DEFAULT '',
    parent_id INTEGER REFERENCES datasets(id),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sha256 TEXT NOT NULL UNIQUE CHECK(length(sha256) = 64),
    rel_path TEXT NOT NULL,
    abs_path TEXT NOT NULL DEFAULT '',
    class_name TEXT CHECK(class_name IS NULL OR class_name IN
        ('Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight',
         'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___healthy')),
    group_id TEXT NOT NULL DEFAULT '',
    split TEXT NOT NULL DEFAULT 'new' CHECK(split IN ('train', 'val', 'test', 'new')),
    label_source TEXT NOT NULL DEFAULT '人工标注'
        CHECK(label_source IN ('PlantVillage预标注', '人工标注')),
    origin_dataset_id INTEGER REFERENCES datasets(id),
    size_bytes INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_images_class ON images(class_name);
CREATE INDEX IF NOT EXISTS idx_images_split ON images(split);
CREATE INDEX IF NOT EXISTS idx_images_origin ON images(origin_dataset_id);

CREATE TABLE IF NOT EXISTS dataset_images (
    dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    split TEXT NOT NULL CHECK(split IN ('train', 'val', 'test', 'new')),
    class_name TEXT CHECK(class_name IS NULL OR class_name IN
        ('Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight',
         'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___healthy')),
    group_id TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (dataset_id, image_id)
);
CREATE INDEX IF NOT EXISTS idx_dataset_images_image ON dataset_images(image_id);

CREATE TABLE IF NOT EXISTS annotations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    task_no INTEGER NOT NULL DEFAULT 0,
    assignee TEXT NOT NULL DEFAULT '',
    original_label TEXT NOT NULL,
    label TEXT CHECK(label IS NULL OR label IN
        ('Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight',
         'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___healthy',
         'invalid', 'uncertain')),
    final_label TEXT CHECK(final_label IS NULL OR final_label IN
        ('Tomato___Bacterial_spot', 'Tomato___Early_blight', 'Tomato___Late_blight',
         'Tomato___Leaf_Mold', 'Tomato___Septoria_leaf_spot', 'Tomato___healthy',
         'invalid', 'uncertain')),
    match_result INTEGER CHECK(match_result IS NULL OR match_result IN (0, 1)),
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK(status IN ('pending', 'passed', 'conflict', 'reviewed')),
    annotator_id INTEGER REFERENCES users(id),
    annotator_name TEXT NOT NULL DEFAULT '',
    reviewer_id INTEGER REFERENCES users(id),
    reviewer_name TEXT NOT NULL DEFAULT '',
    note TEXT NOT NULL DEFAULT '',
    review_note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    submitted_at TEXT,
    reviewed_at TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_annotations_task ON annotations(dataset_id, image_id);
CREATE INDEX IF NOT EXISTS idx_annotations_status ON annotations(status);
CREATE INDEX IF NOT EXISTS idx_annotations_image ON annotations(image_id);

CREATE TABLE IF NOT EXISTS model_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    version TEXT NOT NULL UNIQUE CHECK(length(version) > 0),
    model_name TEXT NOT NULL,
    ckpt_path TEXT NOT NULL,
    config_path TEXT NOT NULL DEFAULT '',
    metrics_json TEXT NOT NULL DEFAULT '{}',
    is_active INTEGER NOT NULL DEFAULT 0 CHECK(is_active IN (0, 1)),
    created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_model_active ON model_versions(is_active) WHERE is_active = 1;

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    image_id INTEGER REFERENCES images(id) ON DELETE SET NULL,
    filename TEXT NOT NULL DEFAULT '',
    sha256 TEXT,
    top1_class TEXT NOT NULL,
    top1_prob REAL NOT NULL,
    top3_json TEXT NOT NULL DEFAULT '[]',
    model_version TEXT REFERENCES model_versions(version),
    model_name TEXT NOT NULL DEFAULT '',
    inference_ms REAL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_predictions_user ON predictions(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_predictions_image ON predictions(image_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _db_path(db_path: str | Path | None = None) -> Path:
    if db_path:
        return Path(db_path)
    env = os.environ.get("TOMATOGUARD_DB")
    return Path(env) if env else DEFAULT_DB


@contextlib.contextmanager
def connect(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """打开连接（自动建父目录、外键、WAL）；退出时提交。"""
    path = _db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _row(row: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(row) if row is not None else None


def _rows(rows: Any) -> list[dict[str, Any]]:
    return [dict(r) for r in rows]


SLOT_NAMES = ("A", "B", "C", "D")


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, ddl: str) -> bool:
    cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
    if column in cols:
        return False
    conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")
    return True


def _backfill_assignees_conn(conn: sqlite3.Connection, slots: tuple[str, ...] = SLOT_NAMES) -> int:
    rows = conn.execute("SELECT id, assignee FROM annotations ORDER BY id").fetchall()
    updated = 0
    for idx, r in enumerate(rows):
        if r["assignee"]:
            continue
        conn.execute("UPDATE annotations SET assignee = ? WHERE id = ?",
                     (slots[idx % len(slots)], int(r["id"])))
        updated += 1
    return updated


def backfill_assignees(slots: tuple[str, ...] = SLOT_NAMES, *, db_path=None) -> dict[str, Any]:
    """给未分配的盲标任务补齐槽位：按任务顺序轮转 A/B/C/D（幂等）。"""
    with connect(db_path) as conn:
        _ensure_column(conn, "annotations", "assignee", "TEXT NOT NULL DEFAULT ''")
        updated = _backfill_assignees_conn(conn, slots)
        counts = {s: 0 for s in slots}
        for r in conn.execute("SELECT assignee, COUNT(*) AS n FROM annotations GROUP BY assignee"):
            if r["assignee"] in counts:
                counts[r["assignee"]] = int(r["n"])
    return {"updated": updated, "by_slot": counts}


# ---------------------------------------------------------------- 建表 / 账号


def init_db(db_path: str | Path | None = None, seed_defaults: bool = True) -> dict[str, Any]:
    """建表（幂等）。seed_defaults=True 时写入 admin/admin123、user/user123。"""
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)
        migrated = _ensure_column(conn, "annotations", "assignee", "TEXT NOT NULL DEFAULT ''")
        assigned = _backfill_assignees_conn(conn)
        created = 0
        if seed_defaults:
            if conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
                for name, pwd, role in (("admin", "admin123", "admin"), ("user", "user123", "user")):
                    conn.execute(
                        "INSERT INTO users (username, password, role, created_at) VALUES (?, ?, ?, ?)",
                        (name, hash_password(pwd), role, _now()),
                    )
                    created += 1
        return {"ok": True, "db": str(_db_path(db_path)), "seeded_users": created,
                "migrated_assignee": migrated, "assigned_tasks": assigned}


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)
    return f"pbkdf2_sha256$120000${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, iters, salt_hex, dk_hex = stored.split("$")
        if algo != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iters))
        return secrets.compare_digest(dk.hex(), dk_hex)
    except Exception:
        return False


def _public_user(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    return {
        "id": row["id"],
        "username": row["username"],
        "role": row["role"],
        "created_at": row["created_at"],
    }


def create_user(username: str, password: str, role: str = "user", *, db_path=None) -> dict[str, Any]:
    """新建用户。role 只能是 user 或 admin；用户名重复抛 ValueError。"""
    if role not in ("user", "admin"):
        raise ValueError("role 只能是 user 或 admin")
    if not 2 <= len(username) <= 32:
        raise ValueError("用户名长度必须在 2~32 之间")
    if not 4 <= len(password) <= 64:
        raise ValueError("密码长度必须在 4~64 之间")
    with connect(db_path) as conn:
        try:
            cur = conn.execute(
                "INSERT INTO users (username, password, role, created_at) VALUES (?, ?, ?, ?)",
                (username, hash_password(password), role, _now()),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError("该用户名已被占用") from exc
        return _public_user(conn.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone())


def get_user(username: str, *, db_path=None) -> dict[str, Any] | None:
    with connect(db_path) as conn:
        return _public_user(conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone())


def get_user_with_password(username: str, *, db_path=None) -> dict[str, Any] | None:
    """仅供登录校验使用，包含 password 字段。"""
    with connect(db_path) as conn:
        return _row(conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone())


def list_users(*, db_path=None) -> list[dict[str, Any]]:
    with connect(db_path) as conn:
        return _rows(conn.execute("SELECT id, username, role, created_at FROM users ORDER BY id"))


def create_session(user_id: int, ttl_seconds: int = SESSION_TTL, *, db_path=None) -> str:
    sid = secrets.token_urlsafe(32)
    now = datetime.now(timezone.utc)
    with connect(db_path) as conn:
        conn.execute(
            "INSERT INTO sessions (sid, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
            (sid, user_id, now.isoformat(timespec="seconds"), (now + timedelta(seconds=ttl_seconds)).timestamp()),
        )
    return sid


def get_session_user(sid: str, *, db_path=None) -> dict[str, Any] | None:
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT u.id, u.username, u.role, u.created_at, s.expires_at "
            "FROM sessions s JOIN users u ON u.id = s.user_id WHERE s.sid = ?",
            (sid,),
        ).fetchone()
        if row is None:
            return None
        if row["expires_at"] < datetime.now(timezone.utc).timestamp():
            conn.execute("DELETE FROM sessions WHERE sid = ?", (sid,))
            return None
        data = _public_user(row)
        data["expires_at"] = row["expires_at"]
        return data


def delete_session(sid: str, *, db_path=None) -> bool:
    with connect(db_path) as conn:
        return conn.execute("DELETE FROM sessions WHERE sid = ?", (sid,)).rowcount > 0


def cleanup_sessions(*, db_path=None) -> int:
    with connect(db_path) as conn:
        return conn.execute(
            "DELETE FROM sessions WHERE expires_at < ?", (datetime.now(timezone.utc).timestamp(),)
        ).rowcount


# ---------------------------------------------------------------- 数据集 / 图片


def create_dataset(name: str, source: str = "", note: str = "", parent_id: int | None = None,
                   *, db_path=None) -> dict[str, Any]:
    with connect(db_path) as conn:
        try:
            cur = conn.execute(
                "INSERT INTO datasets (name, source, note, parent_id, created_at) VALUES (?, ?, ?, ?, ?)",
                (name, source, note, parent_id, _now()),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"数据集 {name} 已存在") from exc
        return dict(conn.execute("SELECT * FROM datasets WHERE id = ?", (cur.lastrowid,)).fetchone())


def get_dataset(name: str, *, db_path=None) -> dict[str, Any] | None:
    with connect(db_path) as conn:
        return _row(conn.execute("SELECT * FROM datasets WHERE name = ?", (name,)).fetchone())


def list_datasets(*, db_path=None) -> list[dict[str, Any]]:
    with connect(db_path) as conn:
        return _rows(conn.execute(
            "SELECT d.*, (SELECT COUNT(*) FROM dataset_images di WHERE di.dataset_id = d.id) AS n_images "
            "FROM datasets d ORDER BY d.id"
        ))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _color_dir(root: Path) -> Path:
    for cand in (root / "raw" / "color", root / "color", root):
        if cand.is_dir():
            return cand
    return root


def _ensure_dataset(conn: sqlite3.Connection, name: str, source: str, note: str,
                    parent_id: int | None = None) -> int:
    row = conn.execute("SELECT id FROM datasets WHERE name = ?", (name,)).fetchone()
    if row:
        return int(row["id"])
    cur = conn.execute(
        "INSERT INTO datasets (name, source, note, parent_id, created_at) VALUES (?, ?, ?, ?, ?)",
        (name, source, note, parent_id, _now()),
    )
    return int(cur.lastrowid)


def import_plantvillage(root: str | Path | None = None, splits_dir: str | Path | None = None,
                        dataset_name: str = DEFAULT_DATASET, limit: int | None = None,
                        verbose: bool = True, *, db_path=None) -> dict[str, Any]:
    """导入 PlantVillage 预标注数据（幂等，按 SHA-256 去重）。

    读取 data/splits/{train,val,test}.csv（path,class_name,group_id），
    逐张计算 SHA-256 并写入 images + dataset_images；来源标为 PlantVillage预标注。
    完全相同的图片只入一条 images（跨集合的重复行会被跳过并计数）。
    """
    raw_root = Path(root) if root else DEFAULT_RAW
    color = _color_dir(raw_root)
    splits = Path(splits_dir) if splits_dir else DEFAULT_SPLITS
    if not color.is_dir():
        raise FileNotFoundError(f"找不到图片根目录 {color}，先按 README §2 拉取 PlantVillage")
    if not (splits / "train.csv").exists():
        raise FileNotFoundError(f"找不到 {splits / 'train.csv'}")

    stats = {"dataset": dataset_name, "rows": 0, "inserted": 0, "existing": 0,
             "duplicates": 0, "missing": 0, "dataset_links": 0}
    with connect(db_path) as conn:
        dataset_id = _ensure_dataset(
            conn, dataset_name, "PlantVillage公开数据集",
            "9350 张番茄叶片，标签为公开数据集预标注",
        )
        pending = 0
        seen_sha: set[str] = set()
        for split in ("train", "val", "test"):
            csv_path = splits / f"{split}.csv"
            if not csv_path.exists():
                continue
            with csv_path.open(encoding="utf-8", newline="") as fh:
                for rec in csv.DictReader(fh):
                    if limit is not None and stats["rows"] >= limit:
                        break
                    stats["rows"] += 1
                    rel = rec["path"]
                    src = color / rel
                    if not src.exists():
                        stats["missing"] += 1
                        continue
                    sha = _sha256_file(src)
                    if sha in seen_sha:
                        stats["duplicates"] += 1
                        continue
                    seen_sha.add(sha)
                    cur = conn.execute(
                        "INSERT OR IGNORE INTO images "
                        "(sha256, rel_path, abs_path, class_name, group_id, split, label_source, "
                        " origin_dataset_id, size_bytes, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, 'PlantVillage预标注', ?, ?, ?)",
                        (sha, rel, str(src), rec["class_name"], rec["group_id"], split,
                         dataset_id, src.stat().st_size, _now()),
                    )
                    if cur.rowcount == 0:
                        row = conn.execute("SELECT id FROM images WHERE sha256 = ?", (sha,)).fetchone()
                        image_id = int(row["id"])
                        stats["existing"] += 1
                    else:
                        stats["inserted"] += 1
                        image_id = int(cur.lastrowid)
                    link = conn.execute(
                        "INSERT OR IGNORE INTO dataset_images (dataset_id, image_id, split, class_name, group_id) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (dataset_id, image_id, split, rec["class_name"], rec["group_id"]),
                    )
                    stats["dataset_links"] += link.rowcount
                    pending += 1
                    if pending >= 500:
                        conn.commit()
                        pending = 0
                        if verbose:
                            print(f"  {stats['rows']} rows...", flush=True)
                if limit is not None and stats["rows"] >= limit:
                    break
            if limit is not None and stats["rows"] >= limit:
                break
        conn.commit()
        stats["total_images"] = conn.execute(
            "SELECT COUNT(*) FROM dataset_images WHERE dataset_id = ?", (dataset_id,)
        ).fetchone()[0]
    if verbose:
        print(json.dumps(stats, ensure_ascii=False), flush=True)
    return stats


def save_image_bytes(data: bytes, filename: str, *, class_name: str | None = None,
                     label_source: str = "人工标注", dataset_name: str | None = None,
                     split: str = "new", db_path=None) -> dict[str, Any]:
    """保存上传图片：算 SHA-256 → 去重 → 落盘 web/data/uploads/<前2位>/<sha>.<ext> → 入库。

    返回 {duplicate, image}；duplicate=True 时 image 为已存在的记录。
    """
    if label_source not in LABEL_SOURCES:
        raise ValueError(f"label_source 只能是 {LABEL_SOURCES}")
    if class_name is not None and class_name not in CLASSES:
        raise ValueError("class_name 必须是六个训练类别之一")
    if split not in SPLITS:
        raise ValueError(f"split 只能是 {SPLITS}")
    sha = hashlib.sha256(data).hexdigest()
    ext = Path(filename or "").suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
        ext = ".jpg"
    dest = UPLOAD_DIR / sha[:2] / f"{sha}{ext}"

    with connect(db_path) as conn:
        existing = conn.execute("SELECT * FROM images WHERE sha256 = ?", (sha,)).fetchone()
        duplicate = existing is not None
        if not duplicate:
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.write_bytes(data)
            origin_id = None
            if dataset_name:
                origin_id = conn.execute("SELECT id FROM datasets WHERE name = ?", (dataset_name,)).fetchone()
                origin_id = int(origin_id["id"]) if origin_id else None
            cur = conn.execute(
                "INSERT INTO images (sha256, rel_path, abs_path, class_name, group_id, split, label_source, "
                "origin_dataset_id, size_bytes, created_at) VALUES (?, ?, ?, ?, '', ?, ?, ?, ?, ?)",
                (sha, dest.relative_to(ROOT).as_posix(), str(dest), class_name, split, label_source,
                 origin_id, len(data), _now()),
            )
            image_id = int(cur.lastrowid)
        else:
            image_id = int(existing["id"])
            if class_name and existing["class_name"] is None:
                conn.execute("UPDATE images SET class_name = ? WHERE id = ?", (class_name, image_id))

        if dataset_name:
            ds = conn.execute("SELECT id FROM datasets WHERE name = ?", (dataset_name,)).fetchone()
            if ds is None:
                raise ValueError(f"数据集 {dataset_name} 不存在")
            image = conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
            conn.execute(
                "INSERT OR IGNORE INTO dataset_images (dataset_id, image_id, split, class_name, group_id) "
                "VALUES (?, ?, ?, ?, ?)",
                (int(ds["id"]), image_id, split, class_name or image["class_name"], image["group_id"]),
            )
        return {"duplicate": duplicate, "image": _row(conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone())}


def get_image(image_id: int, *, db_path=None) -> dict[str, Any] | None:
    with connect(db_path) as conn:
        return _row(conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone())


def get_image_path(image_id: int, *, db_path=None) -> str | None:
    with connect(db_path) as conn:
        row = conn.execute("SELECT rel_path, abs_path FROM images WHERE id = ?", (image_id,)).fetchone()
    if row is None:
        return None
    if row["abs_path"] and Path(row["abs_path"]).exists():
        return row["abs_path"]
    return str(ROOT / row["rel_path"])


def update_image_class(image_id: int, class_name: str, *, db_path=None) -> dict[str, Any] | None:
    """class_name 必须是六个训练类别之一。"""
    if class_name not in CLASSES:
        raise ValueError("class_name 必须是六个训练类别之一")
    with connect(db_path) as conn:
        conn.execute("UPDATE images SET class_name = ? WHERE id = ?", (class_name, image_id))
        conn.execute("UPDATE dataset_images SET class_name = ? WHERE image_id = ?", (class_name, image_id))
        return _row(conn.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone())


def list_images(dataset_name: str | None = None, *, class_name: str | None = None,
                split: str | None = None, q: str | None = None,
                limit: int = 100, offset: int = 0,
                db_path=None) -> list[dict[str, Any]]:
    sql = "SELECT i.* FROM images i"
    params: list[Any] = []
    if dataset_name:
        sql += (" JOIN dataset_images di ON di.image_id = i.id "
                "JOIN datasets d ON d.id = di.dataset_id AND d.name = ?")
        params.append(dataset_name)
    where = []
    if class_name:
        where.append("i.class_name = ?")
        params.append(class_name)
    if split:
        where.append("i.split = ?")
        params.append(split)
    if q:
        where.append("i.rel_path LIKE ?")
        params.append(f"%{q}%")
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY i.id LIMIT ? OFFSET ?"
    params += [limit, offset]
    with connect(db_path) as conn:
        return _rows(conn.execute(sql, params))


def count_images(dataset_name: str | None = None, *, class_name: str | None = None,
                 split: str | None = None, q: str | None = None,
                 db_path=None) -> int:
    """与 list_images 同样的过滤条件，返回总数（分页用）。"""
    sql = "SELECT COUNT(*) FROM images i"
    params: list[Any] = []
    if dataset_name:
        sql += (" JOIN dataset_images di ON di.image_id = i.id "
                "JOIN datasets d ON d.id = di.dataset_id AND d.name = ?")
        params.append(dataset_name)
    where = []
    if class_name:
        where.append("i.class_name = ?")
        params.append(class_name)
    if split:
        where.append("i.split = ?")
        params.append(split)
    if q:
        where.append("i.rel_path LIKE ?")
        params.append(f"%{q}%")
    if where:
        sql += " WHERE " + " AND ".join(where)
    with connect(db_path) as conn:
        return int(conn.execute(sql, params).fetchone()[0])


def annotation_class_stats(dataset_name: str = DEFAULT_DATASET, *, db_path=None) -> list[dict[str, Any]]:
    """按标注结果统计类别分布（只统计已提交且标签属于六类的记录）。"""
    with connect(db_path) as conn:
        ds = conn.execute("SELECT id FROM datasets WHERE name = ?", (dataset_name,)).fetchone()
        if ds is None:
            return []
        rows = conn.execute(
            "SELECT label AS class_name, COUNT(*) AS count FROM annotations "
            "WHERE dataset_id = ? AND label IS NOT NULL AND label IN "
            "(?, ?, ?, ?, ?, ?) GROUP BY label ORDER BY count DESC, label",
            (int(ds["id"]), *CLASSES),
        ).fetchall()
        return [{"class_name": r["class_name"], "count": int(r["count"])} for r in rows]


# ---------------------------------------------------------------- 盲标 / 复审 / 统计


def create_blind_tasks(dataset_name: str = DEFAULT_DATASET, per_class: int = 30, seed: int = 42,
                       *, db_path=None) -> dict[str, Any]:
    """按类别分层抽样做盲标任务（默认每类 30 张共 180 张）。

    只把 image_id 与 original_label 写入 annotations，任务下发时不返回原标签。
    重复调用是幂等的：已存在的任务不会重复创建。
    """
    rng = random.Random(seed)
    created = 0
    with connect(db_path) as conn:
        ds = conn.execute("SELECT id FROM datasets WHERE name = ?", (dataset_name,)).fetchone()
        if ds is None:
            raise ValueError(f"数据集 {dataset_name} 不存在，先运行 import")
        dataset_id = int(ds["id"])
        attempt = 0
        for cls in CLASSES:
            ids = [int(r["image_id"]) for r in conn.execute(
                "SELECT image_id FROM dataset_images WHERE dataset_id = ? AND class_name = ? ORDER BY image_id",
                (dataset_id, cls),
            )]
            picked = rng.sample(ids, min(per_class, len(ids)))
            for image_id in picked:
                cur = conn.execute(
                    "INSERT OR IGNORE INTO annotations "
                    "(image_id, dataset_id, original_label, assignee, status, created_at) "
                    "VALUES (?, ?, ?, ?, 'pending', ?)",
                    (image_id, dataset_id, cls, SLOT_NAMES[attempt % len(SLOT_NAMES)], _now()),
                )
                created += cur.rowcount
                attempt += 1
        _backfill_assignees_conn(conn)
        total = conn.execute(
            "SELECT COUNT(*) FROM annotations WHERE dataset_id = ?", (dataset_id,)
        ).fetchone()[0]
        pending = conn.execute(
            "SELECT COUNT(*) FROM annotations WHERE dataset_id = ? AND status = 'pending'", (dataset_id,)
        ).fetchone()[0]
        by_slot = {s: 0 for s in SLOT_NAMES}
        for r in conn.execute(
            "SELECT assignee, COUNT(*) AS n FROM annotations WHERE dataset_id = ? GROUP BY assignee",
            (dataset_id,),
        ):
            if r["assignee"] in by_slot:
                by_slot[r["assignee"]] = int(r["n"])
    return {"dataset": dataset_name, "per_class": per_class, "created": created,
            "total_tasks": total, "pending": pending, "by_slot": by_slot}


def next_blind_task(dataset_name: str = DEFAULT_DATASET, *, assignee: str | None = None,
                    db_path=None) -> dict[str, Any] | None:
    """取下一张待盲标任务。响应只含 task_id / image_id / image_url，不含原标签。

    传 assignee（A/B/C/D）时只返回该槽位的任务；不传则全局取（兼容旧调用）。
    """
    sql = ("SELECT a.id AS task_id, a.image_id FROM annotations a "
           "JOIN datasets d ON d.id = a.dataset_id "
           "WHERE d.name = ? AND a.status = 'pending'")
    params: list[Any] = [dataset_name]
    if assignee:
        sql += " AND a.assignee = ?"
        params.append(assignee)
    sql += " ORDER BY a.id LIMIT 1"
    with connect(db_path) as conn:
        row = conn.execute(sql, params).fetchone()
        if row is None:
            return None
        return {
            "task_id": int(row["task_id"]),
            "image_id": int(row["image_id"]),
            "image_url": f"/api/images/{int(row['image_id'])}/file",
        }


def submit_annotation(task_id: int, label: str, note: str = "", annotator: str | None = None,
                      *, db_path=None) -> dict[str, Any]:
    """提交盲标：与原始标签比对，一致→passed，不一致或无法确定→conflict（待复审）。

    响应不回传原标签，避免影响后续盲标。
    """
    if label not in VALID_LABELS:
        raise ValueError("label 必须是六个训练类别之一，或 invalid / uncertain")
    with connect(db_path) as conn:
        ann = conn.execute("SELECT * FROM annotations WHERE id = ?", (task_id,)).fetchone()
        if ann is None:
            raise ValueError(f"任务 {task_id} 不存在")
        if ann["status"] != "pending":
            raise ValueError(f"任务 {task_id} 已提交（状态 {ann['status']}）")
        matched = int(label == ann["original_label"])
        status = "passed" if matched else "conflict"
        user_id, user_name = None, ""
        if annotator:
            u = conn.execute("SELECT id, username FROM users WHERE username = ?", (annotator,)).fetchone()
            if u:
                user_id, user_name = int(u["id"]), u["username"]
            else:
                user_name = annotator
        submitted = _now()
        conn.execute(
            "UPDATE annotations SET label = ?, match_result = ?, status = ?, note = ?, "
            "annotator_id = ?, annotator_name = ?, submitted_at = ? WHERE id = ?",
            (label, matched, status, note, user_id, user_name, submitted, task_id),
        )
        return {"task_id": task_id, "image_id": int(ann["image_id"]), "status": status,
                "submitted_at": submitted}


def list_conflicts(dataset_name: str | None = DEFAULT_DATASET, limit: int = 200, *, db_path=None) -> list[dict[str, Any]]:
    """待复审列表（管理员视图，包含原标签与人工标签）。"""
    sql = ("SELECT a.id AS task_id, a.image_id, a.original_label, a.label, a.note, "
           "a.annotator_name, a.submitted_at, i.rel_path, d.name AS dataset "
           "FROM annotations a JOIN images i ON i.id = a.image_id "
           "JOIN datasets d ON d.id = a.dataset_id WHERE a.status = 'conflict'")
    params: list[Any] = []
    if dataset_name:
        sql += " AND d.name = ?"
        params.append(dataset_name)
    sql += " ORDER BY a.id LIMIT ?"
    params.append(limit)
    with connect(db_path) as conn:
        rows = _rows(conn.execute(sql, params))
    for r in rows:
        r["image_url"] = f"/api/images/{r['image_id']}/file"
    return rows


def review_annotation(task_id: int, final_label: str, reviewer: str | None = None, note: str = "",
                      *, db_path=None) -> dict[str, Any]:
    """复审冲突任务，落最终标签（六个训练类别，或 invalid / uncertain 表示剔除）。"""
    if final_label not in VALID_LABELS:
        raise ValueError("final_label 必须是六个训练类别之一，或 invalid / uncertain")
    with connect(db_path) as conn:
        ann = conn.execute("SELECT * FROM annotations WHERE id = ?", (task_id,)).fetchone()
        if ann is None:
            raise ValueError(f"任务 {task_id} 不存在")
        if ann["status"] != "conflict":
            raise ValueError(f"任务 {task_id} 当前状态为 {ann['status']}，只有 conflict 可复审")
        reviewer_id, reviewer_name = None, ""
        if reviewer:
            u = conn.execute("SELECT id, username FROM users WHERE username = ?", (reviewer,)).fetchone()
            if u:
                reviewer_id, reviewer_name = int(u["id"]), u["username"]
            else:
                reviewer_name = reviewer
        reviewed = _now()
        conn.execute(
            "UPDATE annotations SET final_label = ?, status = 'reviewed', reviewer_id = ?, "
            "reviewer_name = ?, review_note = ?, reviewed_at = ? WHERE id = ?",
            (final_label, reviewer_id, reviewer_name, note, reviewed, task_id),
        )
        return {"task_id": task_id, "image_id": int(ann["image_id"]), "status": "reviewed",
                "final_label": final_label, "corrected": bool(final_label != ann["original_label"]),
                "reviewed_at": reviewed}


def annotation_stats(dataset_name: str = DEFAULT_DATASET, *, db_path=None) -> dict[str, Any]:
    """真实统计：预标注、已盲标、一致、待复审、已复审、修正数、一致率。"""
    with connect(db_path) as conn:
        ds = conn.execute("SELECT id FROM datasets WHERE name = ?", (dataset_name,)).fetchone()
        if ds is None:
            raise ValueError(f"数据集 {dataset_name} 不存在")
        did = int(ds["id"])
        total = conn.execute("SELECT COUNT(*) FROM dataset_images WHERE dataset_id = ?", (did,)).fetchone()[0]
        prelabeled = conn.execute(
            "SELECT COUNT(*) FROM dataset_images di JOIN images i ON i.id = di.image_id "
            "WHERE di.dataset_id = ? AND i.label_source = 'PlantVillage预标注'", (did,)
        ).fetchone()[0]
        blind_done = conn.execute(
            "SELECT COUNT(*) FROM annotations WHERE dataset_id = ? AND submitted_at IS NOT NULL", (did,)
        ).fetchone()[0]
        matched = conn.execute(
            "SELECT COUNT(*) FROM annotations WHERE dataset_id = ? AND match_result = 1", (did,)
        ).fetchone()[0]
        conflicts = conn.execute(
            "SELECT COUNT(*) FROM annotations WHERE dataset_id = ? AND status = 'conflict'", (did,)
        ).fetchone()[0]
        reviewed = conn.execute(
            "SELECT COUNT(*) FROM annotations WHERE dataset_id = ? AND status = 'reviewed'", (did,)
        ).fetchone()[0]
        corrected = conn.execute(
            "SELECT COUNT(*) FROM annotations WHERE dataset_id = ? AND status = 'reviewed' "
            "AND final_label IS NOT NULL AND final_label != original_label", (did,)
        ).fetchone()[0]
        pending = conn.execute(
            "SELECT COUNT(*) FROM annotations WHERE dataset_id = ? AND status = 'pending'", (did,)
        ).fetchone()[0]
        by_slot = _rows(conn.execute(
            "SELECT assignee, COUNT(*) AS total, "
            "SUM(CASE WHEN submitted_at IS NOT NULL THEN 1 ELSE 0 END) AS submitted, "
            "SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END) AS pending, "
            "SUM(CASE WHEN match_result = 1 THEN 1 ELSE 0 END) AS matched, "
            "SUM(CASE WHEN status = 'conflict' THEN 1 ELSE 0 END) AS conflicts, "
            "SUM(CASE WHEN status = 'reviewed' THEN 1 ELSE 0 END) AS reviewed "
            "FROM annotations WHERE dataset_id = ? GROUP BY assignee ORDER BY assignee", (did,)
        ))
    return {
        "dataset": dataset_name,
        "total_images": total,
        "prelabeled": prelabeled,
        "blind_done": blind_done,
        "matched": matched,
        "conflict_pending": conflicts,
        "reviewed": reviewed,
        "corrected": corrected,
        "pending": pending,
        "agreement_rate": round(matched / blind_done, 4) if blind_done else 0.0,
        "by_slot": by_slot,
    }


def export_dataset(version_name: str, base_dataset: str = DEFAULT_DATASET, *,
                   out_root: str | Path | None = None, db_path=None) -> dict[str, Any]:
    """把 base_dataset 导出一份新数据版本（含复审修正），不覆盖 data/splits。

    产出 <out_root>/<version_name>/{train,val,test}.csv（path,class_name,group_id）
    与 meta.json；同时登记 datasets 记录。最终标签为 invalid / uncertain 的图片会被剔除，
    未复审的 conflict 不导出（pending 按原标签正常导出）。
    """
    if not version_name.strip():
        raise ValueError("version_name 不能为空")
    out_root = Path(out_root) if out_root else DEFAULT_EXPORT_ROOT
    out_dir = out_root / version_name
    with connect(db_path) as conn:
        ds = conn.execute("SELECT * FROM datasets WHERE name = ?", (base_dataset,)).fetchone()
        if ds is None:
            raise ValueError(f"数据集 {base_dataset} 不存在")
        base_id = int(ds["id"])
        rows = _rows(conn.execute(
            "SELECT di.split, di.class_name, di.group_id, di.image_id, i.rel_path, "
            "a.final_label, a.status AS ann_status "
            "FROM dataset_images di JOIN images i ON i.id = di.image_id "
            "LEFT JOIN annotations a ON a.dataset_id = di.dataset_id AND a.image_id = di.image_id "
            "WHERE di.dataset_id = ? ORDER BY di.image_id",
            (base_id,),
        ))

    by_split: dict[str, list[dict[str, str]]] = {"train": [], "val": [], "test": []}
    excluded = corrected = unreviewed = 0
    for r in rows:
        if r["ann_status"] == "conflict":
            unreviewed += 1
            continue
        label = r["class_name"]
        if r["ann_status"] == "reviewed" and r["final_label"]:
            if r["final_label"] in EXTRA_LABELS:
                excluded += 1
                continue
            if r["final_label"] != label:
                label = r["final_label"]
                corrected += 1
        if r["split"] not in by_split:
            continue
        by_split[r["split"]].append({"path": r["rel_path"], "class_name": label, "group_id": r["group_id"] or ""})

    out_dir.mkdir(parents=True, exist_ok=True)
    shas: dict[str, str] = {}
    for split, items in by_split.items():
        target = out_dir / f"{split}.csv"
        with target.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["path", "class_name", "group_id"])
            writer.writeheader()
            writer.writerows(items)
        shas[split] = _sha256_file(target)
    meta = {
        "version": version_name,
        "created_at": _now(),
        "base_dataset": base_dataset,
        "n_images": sum(len(v) for v in by_split.values()),
        "split_sizes": {k: len(v) for k, v in by_split.items()},
        "excluded": excluded,
        "excluded_unreviewed_conflict": unreviewed,
        "corrected": corrected,
        "sha256": shas,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    with connect(db_path) as conn:
        dataset_id = _ensure_dataset(
            conn, version_name, "PlantVillage预标注+人工复审",
            f"由 {base_dataset} 导出，剔除 invalid/uncertain，修正 {corrected} 张", base_id,
        )
        conn.execute("DELETE FROM dataset_images WHERE dataset_id = ?", (dataset_id,))
        for split, items in by_split.items():
            for it in items:
                image = conn.execute("SELECT id, group_id FROM images WHERE rel_path = ?", (it["path"],)).fetchone()
                if image is None:
                    continue
                conn.execute(
                    "INSERT OR IGNORE INTO dataset_images (dataset_id, image_id, split, class_name, group_id) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (dataset_id, int(image["id"]), split, it["class_name"], it["group_id"]),
                )
    return {"ok": True, "out_dir": str(out_dir), **meta}


# ---------------------------------------------------------------- 模型 / 预测


def register_model(version: str, model_name: str, ckpt_path: str, config_path: str = "",
                   metrics: dict[str, Any] | str | None = None, *, db_path=None) -> dict[str, Any]:
    """登记模型版本（默认不启用）。version 重复抛 ValueError。"""
    if not version.strip():
        raise ValueError("version 不能为空")
    metrics_json = metrics if isinstance(metrics, str) else json.dumps(metrics or {}, ensure_ascii=False)
    with connect(db_path) as conn:
        try:
            cur = conn.execute(
                "INSERT INTO model_versions (version, model_name, ckpt_path, config_path, metrics_json, "
                "is_active, created_at) VALUES (?, ?, ?, ?, ?, 0, ?)",
                (version, model_name, ckpt_path, config_path, metrics_json, _now()),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"模型版本 {version} 已存在") from exc
        return dict(conn.execute("SELECT * FROM model_versions WHERE id = ?", (cur.lastrowid,)).fetchone())


def list_models(*, db_path=None) -> list[dict[str, Any]]:
    with connect(db_path) as conn:
        return _rows(conn.execute("SELECT * FROM model_versions ORDER BY id"))


def activate_model(version: str, *, db_path=None) -> dict[str, Any]:
    with connect(db_path) as conn:
        row = conn.execute("SELECT id FROM model_versions WHERE version = ?", (version,)).fetchone()
        if row is None:
            raise ValueError(f"模型版本 {version} 不存在")
        conn.execute("UPDATE model_versions SET is_active = 0 WHERE is_active = 1")
        conn.execute("UPDATE model_versions SET is_active = 1 WHERE version = ?", (version,))
        return dict(conn.execute("SELECT * FROM model_versions WHERE version = ?", (version,)).fetchone())


def get_active_model(*, db_path=None) -> dict[str, Any] | None:
    with connect(db_path) as conn:
        return _row(conn.execute("SELECT * FROM model_versions WHERE is_active = 1").fetchone())


def add_prediction(user_id: int, top1_class: str, top1_prob: float,
                   top3: list[dict[str, Any]] | str | None = None, *, filename: str = "",
                   image_id: int | None = None, sha256: str | None = None,
                   model_version: str | None = None, model_name: str = "",
                   inference_ms: float | None = None, db_path=None) -> dict[str, Any]:
    top3_json = top3 if isinstance(top3, str) else json.dumps(top3 or [], ensure_ascii=False)
    with connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO predictions (user_id, image_id, filename, sha256, top1_class, top1_prob, "
            "top3_json, model_version, model_name, inference_ms, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (user_id, image_id, filename, sha256, top1_class, float(top1_prob), top3_json,
             model_version, model_name, inference_ms, _now()),
        )
        return _row(conn.execute("SELECT * FROM predictions WHERE id = ?", (cur.lastrowid,)).fetchone())


def _prediction(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    try:
        data["top3"] = json.loads(data.get("top3_json") or "[]")
    except ValueError:
        data["top3"] = []
    return data


def list_predictions(user_id: int, limit: int = 20, offset: int = 0, *, db_path=None) -> list[dict[str, Any]]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM predictions WHERE user_id = ? ORDER BY id DESC LIMIT ? OFFSET ?",
            (user_id, limit, offset),
        ).fetchall()
    return [_prediction(r) for r in rows]


def get_prediction(prediction_id: int, user_id: int | None = None, *, db_path=None) -> dict[str, Any] | None:
    with connect(db_path) as conn:
        if user_id is None:
            row = conn.execute("SELECT * FROM predictions WHERE id = ?", (prediction_id,)).fetchone()
        else:
            row = conn.execute(
                "SELECT * FROM predictions WHERE id = ? AND user_id = ?", (prediction_id, user_id)
            ).fetchone()
    return _prediction(row) if row else None


def delete_prediction(prediction_id: int, user_id: int, *, db_path=None) -> bool:
    with connect(db_path) as conn:
        return conn.execute(
            "DELETE FROM predictions WHERE id = ? AND user_id = ?", (prediction_id, user_id)
        ).rowcount > 0


# ---------------------------------------------------------------- 迁移 / 概览


def migrate_users_json(path: str | Path | None = None, *, db_path=None) -> dict[str, Any]:
    """把旧 web/data/users.json 的账号迁移进 users 表（仅补充缺失用户，不覆盖已有）。"""
    src = Path(path) if path else ROOT / "web" / "data" / "users.json"
    if not src.exists():
        return {"ok": True, "migrated": 0, "skipped": 0, "reason": "users.json 不存在"}
    users = json.loads(src.read_text(encoding="utf-8"))
    migrated = skipped = 0
    with connect(db_path) as conn:
        for name, u in users.items():
            if conn.execute("SELECT 1 FROM users WHERE username = ?", (name,)).fetchone():
                skipped += 1
                continue
            conn.execute(
                "INSERT INTO users (username, password, role, created_at) VALUES (?, ?, ?, ?)",
                (name, u.get("password", ""), u.get("role", "user"), u.get("created_at") or _now()),
            )
            migrated += 1
    return {"ok": True, "migrated": migrated, "skipped": skipped}


def db_summary(*, db_path=None) -> dict[str, Any]:
    with connect(db_path) as conn:
        tables = ["users", "sessions", "datasets", "images", "dataset_images",
                  "annotations", "model_versions", "predictions"]
        counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}
        datasets = _rows(conn.execute(
            "SELECT d.id, d.name, d.source, d.parent_id, "
            "(SELECT COUNT(*) FROM dataset_images di WHERE di.dataset_id = d.id) AS n_images "
            "FROM datasets d ORDER BY d.id"
        ))
    return {"db": str(_db_path(db_path)), "counts": counts, "datasets": datasets}


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TomatoGuard 数据层（A 岗）")
    parser.add_argument("--db", default=None, help="数据库路径（默认 web/data/tomato.db）")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init", help="建表 + 默认账号")
    p = sub.add_parser("import", help="导入 data/splits 的 PlantVillage 预标注图片")
    p.add_argument("--root", default=None)
    p.add_argument("--splits", default=None)
    p.add_argument("--dataset", default=DEFAULT_DATASET)
    p.add_argument("--limit", type=int, default=None)
    p = sub.add_parser("blind", help="创建盲标任务")
    p.add_argument("--dataset", default=DEFAULT_DATASET)
    p.add_argument("--per-class", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    sub.add_parser("assign", help="补齐盲标槽位分配")
    sub.add_parser("schema", help="输出建表 SQL")
    p = sub.add_parser("stats", help="标注统计")
    p.add_argument("--dataset", default=DEFAULT_DATASET)
    p = sub.add_parser("conflicts", help="待复审列表")
    p.add_argument("--dataset", default=DEFAULT_DATASET)
    p = sub.add_parser("export", help="导出新数据版本")
    p.add_argument("--name", required=True)
    p.add_argument("--base", default=DEFAULT_DATASET)
    p.add_argument("--out", default=None)
    sub.add_parser("summary", help="全库概览")
    sub.add_parser("migrate-users", help="迁移 users.json")

    args = parser.parse_args(argv)
    db = args.db
    if args.cmd == "init":
        out = init_db(db)
    elif args.cmd == "import":
        out = import_plantvillage(args.root, args.splits, args.dataset, args.limit, True, db_path=db)
    elif args.cmd == "blind":
        out = create_blind_tasks(args.dataset, args.per_class, args.seed, db_path=db)
    elif args.cmd == "assign":
        out = backfill_assignees(db_path=db)
    elif args.cmd == "schema":
        print(SCHEMA.strip())
        return 0
    elif args.cmd == "stats":
        out = annotation_stats(args.dataset, db_path=db)
    elif args.cmd == "conflicts":
        out = list_conflicts(args.dataset, db_path=db)
    elif args.cmd == "export":
        out = export_dataset(args.name, args.base, out_root=args.out, db_path=db)
    elif args.cmd == "summary":
        out = db_summary(db_path=db)
    elif args.cmd == "migrate-users":
        out = migrate_users_json(db_path=db)
    else:  # pragma: no cover
        parser.error("未知子命令")
        return 2
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
