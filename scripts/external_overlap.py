"""PlantDoc（外部测试集）× PlantVillage（训练数据）感知哈希查重。

与建划分时同口径（src/data/dedupe.py, max_dist=8）：

- 输入：data/splits/{train,val,test}.csv（PV，root 读 meta.json）
        data/external/plantdoc/raw/（614 张，12 个目录映射到六分类）
- 输出：
    data/splits/external_plantdoc.csv          外部测试集（列同 PV: path,class_name,group_id）
    outputs/external/plantdoc_pv_matches.csv   跨集匹配对（dist<=max_dist），用于决定剔除口径
    outputs/external/plantdoc_internal_pairs.csv  PlantDoc 内部近似对（含跨类，辅助标签噪声抽查）
    outputs/external/phash_cache_pv.csv / phash_cache_plantdoc.csv  哈希缓存

用法：
    python scripts/external_overlap.py [--max-dist 8] [--workers 8]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dedupe import assign_group_ids, hamming_pairs, phash  # noqa: E402

SPLIT_DIR = ROOT / "data" / "splits"
EXTERNAL_DIR = ROOT / "outputs" / "external"
PLANTDOC_ROOT = ROOT / "data" / "external" / "plantdoc" / "raw"

PLANTDOC_CLASSES = {
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato leaf": "Tomato___healthy",
}
IMG_EXTS = {".jpg", ".jpeg", ".png"}


def hash_many(items: list[tuple[str, Path]], workers: int, tag: str) -> dict[str, int]:
    def one(item):
        rel, abspath = item
        with Image.open(abspath) as im:
            return rel, phash(im)

    out: dict[str, int] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for rel, h in ex.map(one, items):
            out[rel] = h
            done += 1
            if done % 1000 == 0:
                print(f"  [{tag}] hashed {done}/{len(items)}", flush=True)
    return out


def load_pv() -> tuple[pd.DataFrame, dict[str, int]]:
    meta = json.loads((SPLIT_DIR / "meta.json").read_text(encoding="utf-8"))
    root = ROOT / meta["root"]
    frames = []
    for split in ("train", "val", "test"):
        df = pd.read_csv(SPLIT_DIR / f"{split}.csv")
        df["split"] = split
        frames.append(df)
    pv = pd.concat(frames, ignore_index=True)

    cache = EXTERNAL_DIR / "phash_cache_pv.csv"
    if cache.exists():
        cached = pd.read_csv(cache)
        got = dict(zip(cached["path"], cached["phash"]))
        todo = [r for r in pv["path"].unique() if r not in got]
    else:
        got, todo = {}, list(pv["path"].unique())
    if todo:
        print(f"[pv] hashing {len(todo)} ...", flush=True)
        items = [(rel, root / rel) for rel in todo]
        got.update(hash_many(items, workers=8, tag="pv"))
        pd.DataFrame({"path": list(got), "phash": list(got.values())}).to_csv(cache, index=False)
    pv["phash"] = pv["path"].map(got)
    return pv, root


def load_plantdoc() -> pd.DataFrame:
    rows = []
    for d, cls in PLANTDOC_CLASSES.items():
        for sub in ("train", "test"):
            folder = PLANTDOC_ROOT / sub / d
            for f in sorted(folder.iterdir()):
                if f.suffix.lower() in IMG_EXTS:
                    rows.append({"path": f"{sub}/{d}/{f.name}", "class_name": cls,
                                 "abs": str(f)})
    df = pd.DataFrame(rows)

    cache = EXTERNAL_DIR / "phash_cache_plantdoc.csv"
    if cache.exists():
        cached = pd.read_csv(cache)
        got = dict(zip(cached["path"], cached["phash"]))
    else:
        got = {}
    todo = [r for r in df["path"] if r not in got]
    if todo:
        print(f"[plantdoc] hashing {len(todo)} ...", flush=True)
        m = df.set_index("path")["abs"]
        got.update(hash_many([(p, Path(m[p])) for p in todo], workers=8, tag="plantdoc"))
        pd.DataFrame({"path": list(got), "phash": list(got.values())}).to_csv(cache, index=False)
    df["phash"] = df["path"].map(got)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-dist", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)

    pv, _root = load_pv()
    pd_df = load_plantdoc()
    print(f"[cross] pv={len(pv)} plantdoc={len(pd_df)} max_dist={args.max_dist}", flush=True)

    pd_paths = pd_df["path"].tolist()
    pd_vals = pd_df["phash"].to_numpy(dtype=np.uint64)
    pv_paths = pv["path"].tolist()
    pv_vals = pv["phash"].to_numpy(dtype=np.uint64)
    combined = np.concatenate([pd_vals, pv_vals])
    n_pd = len(pd_vals)

    pairs = []
    for i, j in hamming_pairs(combined, args.max_dist):
        if i < n_pd <= j:  # plantdoc i 对 pv j
            ii, jj = int(i), int(j) - n_pd
            dist = bin(int(pd_vals[ii]) ^ int(pv_vals[jj])).count("1")
            pairs.append((pd_paths[ii], pv_paths[jj], pv["split"].iloc[jj], dist))
    match = pd.DataFrame(pairs, columns=["plantdoc_path", "pv_path", "pv_split", "dist"])
    match = match.sort_values("dist").reset_index(drop=True)
    match.to_csv(EXTERNAL_DIR / "plantdoc_pv_matches.csv", index=False)
    n_dup_pd = match["plantdoc_path"].nunique()
    print(f"[cross] 匹配对 {len(match)}，涉及 PlantDoc 图 {n_dup_pd}/{n_pd}", flush=True)

    # 与 PV 近重复（dist <= max_dist）的 PlantDoc 图从外部测试集剔除，避免泄漏
    leaked = set(match["plantdoc_path"])
    if leaked:
        print("[cross] 剔除泄漏图:", *sorted(leaked), sep="\n  ", flush=True)
    pd_df = pd_df[~pd_df["path"].isin(leaked)].reset_index(drop=True)
    pd_paths = pd_df["path"].tolist()
    pd_vals = pd_df["phash"].to_numpy(dtype=np.uint64)

    # PlantDoc 内部分组（按类，同建划分口径）
    recs = pd_df[["path", "class_name", "phash"]].to_dict("records")
    gmap = assign_group_ids(recs, max_dist=args.max_dist)
    pd_df["group_id"] = pd_df["path"].map(gmap)
    n_dup_internal = int((pd_df.groupby("group_id").size() > 1).sum())
    print(f"[internal] 多成员组 {n_dup_internal} 个", flush=True)

    # 内部近似对（含跨类，辅助标签噪声检查）
    all_pairs = []
    for i, j in hamming_pairs(pd_vals, args.max_dist):
        ii, jj = int(i), int(j)
        dist = bin(int(pd_vals[ii]) ^ int(pd_vals[jj])).count("1")
        all_pairs.append((pd_paths[ii], pd_paths[jj], dist))
    ip = pd.DataFrame(all_pairs, columns=["path_a", "path_b", "dist"])
    ip["class_a"] = ip["path_a"].map(pd_df.set_index("path")["class_name"])
    ip["class_b"] = ip["path_b"].map(pd_df.set_index("path")["class_name"])
    ip["same_class"] = ip["class_a"] == ip["class_b"]
    ip.sort_values(["same_class", "dist"]).to_csv(
        EXTERNAL_DIR / "plantdoc_internal_pairs.csv", index=False)
    print(f"[internal] 近似对 {len(ip)}，其中跨类 {int((~ip['same_class']).sum())}", flush=True)

    out_csv = SPLIT_DIR / "external_plantdoc.csv"
    pd_df[["path", "class_name", "group_id"]].sort_values("path").to_csv(out_csv, index=False)
    print(f"[out] {out_csv.relative_to(ROOT)}  ({len(pd_df)} 行)", flush=True)


if __name__ == "__main__":
    main()
