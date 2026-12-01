"""本地盲标小工具（A 岗临时用，不依赖 B 的 server.py）。

启动：python tools/annotate_local.py --slot A
浏览器打开 http://127.0.0.1:8765/ ，逐张选类别即可，提交直接写入 web/data/tomato.db。
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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

GUIDE = {
    "Tomato___Bacterial_spot": "叶片出现小而多的暗褐色圆斑，周围常有黄色晕圈，严重时斑点连片、穿孔。",
    "Tomato___Early_blight": "多从下部老叶开始，褐色圆斑有明显同心轮纹（像靶心），斑外常带黄化。",
    "Tomato___Late_blight": "不规则水浸状暗绿/褐色大斑，扩展快、边缘不明显，潮湿时叶背有白色霉层。",
    "Tomato___Leaf_Mold": "叶正面淡黄绿色斑，叶背有灰褐至紫褐色绒状霉层（关键看叶背）。",
    "Tomato___Septoria_leaf_spot": "大量小而圆的灰白色斑，中央浅灰、边缘深褐，斑内可见黑色小点。",
    "Tomato___healthy": "叶面均匀绿色，无斑点、黄化、霉层或破损。",
    "invalid": "不是番茄叶片、严重失焦/遮挡、或非植物图片。",
    "uncertain": "有病斑但六类特征都不典型，或画质不足以判断——直接标不确定，不算错。",
}


def _ref_examples(slot: str, dataset: str) -> list[dict]:
    """每类取 2 张不在该槽位任务里的示例图，供参考。"""
    out = []
    with db.connect() as conn:
        ds = conn.execute("SELECT id FROM datasets WHERE name = ?", (dataset,)).fetchone()
        if ds is None:
            return out
        for cls, name in LABELS:
            ids = [int(r[0]) for r in conn.execute(
                "SELECT di.image_id FROM dataset_images di WHERE di.dataset_id = ? AND di.class_name = ? "
                "AND di.image_id NOT IN (SELECT image_id FROM annotations WHERE assignee = ?) "
                "ORDER BY di.image_id LIMIT 2", (int(ds["id"]), cls, slot))]
            out.append({"label": cls, "name": name, "desc": GUIDE[cls], "images": ids})
    out.append({"label": "invalid", "name": "无效图", "desc": GUIDE["invalid"], "images": []})
    out.append({"label": "uncertain", "name": "不确定", "desc": GUIDE["uncertain"], "images": []})
    return out

PAGE = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>盲标 - __SLOT__</title>
<style>
 body{font-family:system-ui,"Microsoft YaHei";margin:0;background:#111;color:#eee;display:flex;flex-direction:column;align-items:center}
 header{padding:10px;font-size:14px;color:#aaa}
 img{max-width:min(92vw,900px);max-height:62vh;object-fit:contain;background:#000;border-radius:8px}
 .btns{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:12px;width:min(92vw,900px)}
 button{padding:14px 8px;font-size:15px;border:0;border-radius:8px;background:#2d6cdf;color:#fff;cursor:pointer}
 button.alt{background:#555} button:disabled{opacity:.4;cursor:default}
 input{width:min(92vw,900px);padding:8px;margin-bottom:8px;border-radius:6px;border:1px solid #444;background:#222;color:#eee}
 #done{display:none;font-size:20px;padding:40px;text-align:center;line-height:1.8}
 #guide{display:none;width:min(94vw,1100px);max-height:38vh;overflow:auto;background:#1b1b1b;border:1px solid #333;border-radius:8px;padding:10px;margin-bottom:8px}
 #guide .card{display:flex;gap:10px;align-items:flex-start;padding:8px;border-bottom:1px solid #2a2a2a}
 #guide img{width:90px;height:70px;object-fit:cover;border-radius:4px;background:#000}
 #guide b{color:#7fb2ff} #guide p{margin:2px 0;font-size:12px;color:#ccc;line-height:1.5}
 #toggle{position:fixed;right:14px;top:10px;background:#444;padding:6px 12px;font-size:13px;border-radius:6px;border:0;color:#fff;cursor:pointer}
</style></head><body>
<button id="toggle">参考图鉴</button>
<header><b>__SLOT__</b> 的盲标 · 剩余 <span id="left">-</span> 张 · 快捷键 1-6 / I / U</header>
<div id="guide"></div>
<img id="img" alt="loading">
<input id="note" placeholder="备注（可选）">
<div class="btns" id="btns"></div>
<div id="done">🎉 全部完成，可以去群里同步了<br><small id="done2"></small></div>
<script>
const SLOT="__SLOT__";
const LABELS=__LABELS__;
let cur=null, busy=false;
const btns=document.getElementById('btns');
LABELS.forEach(([v,n],i)=>{
  const b=document.createElement('button'); b.textContent=(i+1)+'. '+n; b.onclick=()=>submit(v); btns.appendChild(b);
});
[['invalid','无效图(I)'],['uncertain','不确定(U)']].forEach(([v,n])=>{
  const b=document.createElement('button'); b.className='alt'; b.textContent=n; b.onclick=()=>submit(v); btns.appendChild(b);
});
async function next(){
  busy=true;
  const r=await fetch('/api/next?slot='+SLOT).then(r=>r.json());
  busy=false;
  if(r.done){document.getElementById('img').style.display='none';document.getElementById('note').style.display='none';
    btns.style.display='none';document.getElementById('done').style.display='block';
    document.getElementById('done2').textContent='该槽位暂无待标任务';return;}
  cur=r; document.getElementById('left').textContent=r.left;
  document.getElementById('img').src='/img/'+r.image_id;
  document.getElementById('note').value='';
}
async function submit(label){
  if(!cur||busy) return; busy=true;
  const note=document.getElementById('note').value;
  const res=await fetch('/api/submit',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({task_id:cur.task_id,label,note})}).then(r=>r.json());
  busy=false;
  if(res.error){alert(res.error);return;}
  next();
}
document.addEventListener('keydown',e=>{
  if(e.target.tagName==='INPUT') return;
  const k=e.key.toLowerCase();
  if(k>='1'&&k<='6') submit(LABELS[+k-1][0]);
  else if(k==='i') submit('invalid');
  else if(k==='u') submit('uncertain');
});
document.getElementById('toggle').onclick=async()=>{
  const g=document.getElementById('guide');
  if(g.dataset.loaded){g.style.display=g.style.display==='block'?'none':'block';return;}
  const refs=await fetch('/ref?slot='+SLOT).then(r=>r.json());
  g.innerHTML=refs.map(r=>`<div class="card">${r.images.map(id=>`<img src="/refimg/${id}">`).join('')}
    <div><b>${r.name}</b><p>${r.desc}</p></div></div>`).join('');
  g.dataset.loaded='1'; g.style.display='block';
};
next();
</script></body></html>
"""


def make_handler(slot: str, dataset: str):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _image(self, image_id: int):
            path = db.get_image_path(image_id)
            if not path or not Path(path).is_file():
                self.send_error(404)
                return
            data = Path(path).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.startswith("/api/next"):
                task = db.next_blind_task(dataset, assignee=slot)
                stats = db.annotation_stats(dataset)
                left = next((r["pending"] for r in stats["by_slot"] if r["assignee"] == slot), 0)
                if task is None:
                    self._json({"done": True})
                else:
                    self._json({**task, "left": left})
            elif self.path == "/ref" or self.path.startswith("/ref?"):
                self._json(_ref_examples(slot, dataset))
            elif self.path.startswith("/img/") or self.path.startswith("/refimg/"):
                self._image(int(self.path.rsplit("/", 1)[-1]))
            elif self.path in ("/", "/index.html"):
                html = (PAGE.replace("__SLOT__", slot)
                            .replace("__LABELS__", json.dumps(LABELS, ensure_ascii=False)))
                body = html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404)

        def do_POST(self):
            if not self.path.startswith("/api/submit"):
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
            try:
                out = db.submit_annotation(int(payload["task_id"]), payload["label"],
                                           payload.get("note", ""), annotator=slot)
            except Exception as exc:  # noqa: BLE001
                self._json({"error": str(exc)}, 400)
                return
            self._json(out)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="本地盲标工具")
    parser.add_argument("--slot", default="A", choices=list(db.SLOT_NAMES))
    parser.add_argument("--dataset", default=db.DEFAULT_DATASET)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    db.init_db()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.slot, args.dataset))
    print(f"http://127.0.0.1:{args.port}/  slot={args.slot}")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
