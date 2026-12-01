-- TomatoGuard SQLite schema（由 web/db.py 的 SCHEMA 生成，勿手改）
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
