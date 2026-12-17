"""对真实场景图片逐张诊断：预测 Top-3 + Grad-CAM 叠加图。

    python scripts/diagnose_realworld.py --dir "C:/Users/28238/Desktop/番茄叶片病害" \
        --out runs/_realworld_eval

文件名即真实类别（中文），映射见 TRUE_LABEL_MAP；无法识别的文件名不参与对错统计。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from src.config import load_config  # noqa: E402
from src.data.transforms import build_eval_transform  # noqa: E402
from src.models.build import build_model, guess_model_name, load_checkpoint  # noqa: E402
from src.models.gradcam import GradCAM, denormalize, overlay_cam  # noqa: E402

TRUE_LABEL_MAP = {
    "叶霉病": "Tomato___Leaf_Mold",
    "晚疫病": "Tomato___Late_blight",
    "早疫病": "Tomato___Early_blight",
    "细菌性斑点": "Tomato___Bacterial_spot",
    "健康": "Tomato___healthy",
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def true_label_of(stem: str) -> str | None:
    for key, cls in TRUE_LABEL_MAP.items():
        if key in stem:
            return cls
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--out", default="runs/_realworld_eval")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--ckpt", default="runs/e1b_resnet18_ft_r100_s42/best.pth")
    parser.add_argument("--reject-threshold", type=float, default=0.6)
    args = parser.parse_args()

    cfg = load_config(args.config)
    dcfg = cfg["data"]
    classes: list[str] = dcfg["classes"]
    mean = dcfg.get("mean") or [0.485, 0.456, 0.406]
    std = dcfg.get("std") or [0.229, 0.224, 0.225]
    tf = build_eval_transform(
        image_size=dcfg["image_size"], resize_size=dcfg["resize_size"], mean=mean, std=std
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(guess_model_name(args.ckpt, cfg["model"]["name"]), len(classes), pretrained=False)
    load_checkpoint(model, args.ckpt)
    model.to(device).eval()
    cam_engine = GradCAM(model)

    files = sorted(p for p in Path(args.dir).iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    tiles = []
    for idx, path in enumerate(files, start=1):
        image = Image.open(path).convert("RGB")
        x = tf(image).unsqueeze(0).to(device)
        with torch.enable_grad():
            cam, probs = cam_engine.explain(x)
        rgb = denormalize(x[0], mean, std)
        overlay = overlay_cam(rgb, cam)

        order = np.argsort(probs)[::-1]
        top3 = [{"class_name": classes[int(i)], "prob": float(probs[int(i)])} for i in order[:3]]
        true_cls = true_label_of(path.stem)
        result = {
            "file": path.name,
            "size": list(image.size),
            "true_class": true_cls,
            "top1": top3[0],
            "top3": top3,
            "uncertain": top3[0]["prob"] < args.reject_threshold,
            "correct": (top3[0]["class_name"] == true_cls) if true_cls else None,
        }
        rows.append(result)

        stem = f"{idx:02d}"
        Image.fromarray(overlay).save(out_dir / f"{stem}_overlay.jpg", quality=90)
        Image.fromarray((rgb * 255).astype(np.uint8)).save(out_dir / f"{stem}_input.jpg", quality=90)

        tile = Image.new("RGB", (448, 244), "white")
        tile.paste(Image.fromarray((rgb * 255).astype(np.uint8)), (0, 20))
        tile.paste(Image.fromarray(overlay), (224, 20))
        draw = ImageDraw.Draw(tile)
        label = f"#{idx} {path.name.encode('ascii', 'replace').decode()}"
        pred = f"pred={top3[0]['class_name']} {top3[0]['prob']:.1%}"
        draw.text((4, 4), pred, fill="black")
        tiles.append(tile)

    sheet = Image.new("RGB", (448, 244 * len(tiles)), "white")
    for i, tile in enumerate(tiles):
        sheet.paste(tile, (0, 244 * i))
    sheet.save(out_dir / "contact_sheet.jpg", quality=90)

    (out_dir / "results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"{'#':<3}{'file':<22}{'true':<26}{'pred':<26}{'prob':>7}  {'ok':<3}{'uncertain'}")
    for i, r in enumerate(rows, start=1):
        acc = "-" if r["correct"] is None else ("Y" if r["correct"] else "N")
        print(
            f"{i:<3}{r['file']:<22}{str(r['true_class'] or '-'):<26}"
            f"{r['top1']['class_name']:<26}{r['top1']['prob']:>6.1%}  {acc:<3}{r['uncertain']}"
        )
    judged = [r for r in rows if r["correct"] is not None]
    if judged:
        n_ok = sum(1 for r in judged if r["correct"])
        print(f"\n判对 {n_ok}/{len(judged)}；输出目录 {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())