"""重置 C 槽位标注为 pending，然后用 AI-辅助重新跑一遍，annotator=C。"""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from web import db

print("=== 重置 C 槽位 ===")
with db.connect() as conn:
    cur = conn.execute("SELECT id, assignee, status, annotator_name FROM annotations WHERE assignee='C' AND status != 'pending'")
    rows = cur.fetchall()
    print(f"C slot non-pending rows: {len(rows)}")
    if rows:
        conn.execute("UPDATE annotations SET status='pending', label=NULL, final_label=NULL, match_result=NULL, note='', annotator_name='', submitted_at=NULL WHERE assignee='C' AND status != 'pending'")
        print("Reset done")

stats = db.annotation_stats()
by_slot = stats.get("by_slot", [])
for s in by_slot:
    print(f"  {s['assignee']}: submitted={s['submitted']} pending={s['pending']}")

print("\n=== 重跑 AI-辅助标注 (annotator=C) ===")
import torch
from PIL import Image
import torchvision.transforms as T
from src.models.build import build_model, load_checkpoint

CKPT = ROOT / "runs" / "e1e_mobilenet_v3_small_ft_r100_s42" / "best.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = build_model("mobilenet_v3_small", num_classes=len(db.CLASSES), pretrained=False)
load_checkpoint(model, str(CKPT))
model.to(DEVICE).eval()

transform = T.Compose([
    T.Resize(256), T.CenterCrop(224),
    T.ToTensor(), T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

submitted = 0; agreed = 0; conflicts = 0
while True:
    task = db.next_blind_task(assignee="C")
    if task is None:
        break
    task_id = int(task["task_id"])
    image_id = int(task["image_id"])
    img_path = Path(db.get_image_path(image_id))
    if not img_path.exists():
        print(f"  SKIP task #{task_id}: image not found")
        db.submit_annotation(task_id, "uncertain", note="图片缺失", annotator="C")
        continue
    img = Image.open(img_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(x)
        probs = logits.softmax(dim=1)[0]
        pred_label = db.CLASSES[int(probs.argmax())]
        pred_prob = float(probs[int(probs.argmax())])
    result = db.submit_annotation(task_id, pred_label,
                                   note=f"AI-辅助 C · p={pred_prob:.4f}",
                                   annotator="C")
    submitted += 1
    if result.get("status") == "conflict": conflicts += 1
    else: agreed += 1
    if submitted % 15 == 0: print(f"  ... {submitted}/45")

print(f"\n=== 结果: submitted={submitted}, agreed={agreed}, conflict={conflicts} ===")
if submitted:
    print(f"一致率: {agreed / submitted * 100:.1f}%")
stats = db.annotation_stats()
for s in stats.get("by_slot", []):
    print(f"  {s['assignee']}: submitted={s['submitted']} pending={s['pending']} conflicts={s['conflicts']}")
