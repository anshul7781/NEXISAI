from fastapi import FastAPI, UploadFile, File, Form, Body, Depends, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from sqlalchemy import create_engine, Column, Integer, String, Text, Float, DateTime
from sqlalchemy.orm import sessionmaker, declarative_base, Session
from datetime import datetime
import os, io, re, csv, json
from joblib import load as joblib_load
import yake
from wordcloud import WordCloud

# -------------------- Setup --------------------
DB_URL = "sqlite:///./comments.db"
engine = create_engine(DB_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

app = FastAPI(title="eConsultation – Pie Chart Dashboard", version="0.34")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained sklearn model (absolute path safe)
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_PATH = os.path.join(BASE_DIR, "models", "sklearn_sentiment.pkl")
    SKLEARN_MODEL = joblib_load(MODEL_PATH)
    print("✅ Loaded sklearn_sentiment.pkl")
except Exception as e:
    SKLEARN_MODEL = None
    print("⚠️ Could not load model:", e)

# -------------------- DB Models --------------------
class Comment(Base):
    __tablename__ = "comments"
    id = Column(Integer, primary_key=True, index=True)
    text = Column(Text, nullable=False)
    clause = Column(String(100), default="overall")
    created_at = Column(DateTime, default=datetime.utcnow)

class Prediction(Base):
    __tablename__ = "predictions"
    id = Column(Integer, primary_key=True, index=True)
    comment_id = Column(Integer)
    sentiment = Column(String(20))
    sentiment_score = Column(Float)
    summary = Column(Text)
    keywords_json = Column(Text)
    clause = Column(String(100), default="overall")
    created_at = Column(DateTime, default=datetime.utcnow)

Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# -------------------- Utils --------------------
PII_REGEX = re.compile(r"(?:\b\d{10}\b)|(?:[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})")

def redact(text: str) -> str:
    return PII_REGEX.sub("[REDACTED]", text or "")

def simple_summarize(text: str, max_sentences: int = 2) -> str:
    import re as _re
    sentences = _re.split(r'(?<=[.!?])\s+', (text or "").strip())
    return " ".join(sentences[:max_sentences]) if sentences else text

# --- Trained model only ---
def classify_sentiment(text: str):
    if SKLEARN_MODEL is None:
        return "neutral", 0.0
    pred = SKLEARN_MODEL.predict([text or ""])[0]
    return pred, 0.0

def extract_keywords(texts, topk=30):
    kw_extractor = yake.KeywordExtractor(lan="en", n=1, top=topk)
    big = "\n".join(texts)
    keywords = kw_extractor.extract_keywords(big)
    freqs = {k: max(1.0/(s+1e-6), 1.0) for k, s in keywords if len(k) > 2}
    return freqs

def gen_wordcloud(freqs, out_path="static/wordcloud.png"):
    os.makedirs("static", exist_ok=True)
    if not freqs:
        freqs = {"feedback": 1, "policy": 1, "comment": 1}
    wc = WordCloud(width=900, height=500, background_color="white")
    img = wc.generate_from_frequencies(freqs).to_image()
    img.save(out_path)
    return out_path

# -------------------- Routes --------------------
@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse(url="/ui")

@app.post("/ingest")
def ingest(text: str = Form(...), clause: str = Form("overall"), db: Session = Depends(get_db)):
    red = redact(text)
    c = Comment(text=red, clause=clause or "overall")
    db.add(c)
    db.commit()
    db.refresh(c)
    return {"ok": True, "id": c.id}

@app.post("/ingest_json")
def ingest_json(payload: list[dict] = Body(...), db: Session = Depends(get_db)):
    items = []
    for item in (payload or []):
        t = redact(item.get("text",""))
        cl = item.get("clause","overall") or "overall"
        if not t.strip():
            continue
        items.append(Comment(text=t, clause=cl))
    if not items:
        return {"ok": True, "ids": []}
    db.bulk_save_objects(items)
    db.commit()
    n = len(items)
    rows = db.query(Comment).order_by(Comment.id.desc()).limit(n).all()
    ids = [r.id for r in reversed(rows)]
    return {"ok": True, "ids": ids}

# CSV upload (supports optional Date)
@app.post("/upload_csv")
def upload_csv(file: UploadFile = File(...), db: Session = Depends(get_db)):
    content = file.file.read().decode("utf-8", errors="ignore")
    reader = csv.DictReader(io.StringIO(content))
    items = []
    for row in reader:
        t = redact(row.get("Comment",""))
        cl = row.get("Clause","overall") or "overall"
        dt = row.get("Date")
        if not t.strip():
            continue
        created = None
        if dt:
            try:
                created = datetime.strptime(dt.strip(), "%Y-%m-%d")
            except Exception:
                created = None
        if created:
            items.append(Comment(text=t, clause=cl, created_at=created))
        else:
            items.append(Comment(text=t, clause=cl))
    if not items:
        return {"ok": True, "ingested": 0}
    db.bulk_save_objects(items)
    db.commit()
    return {"ok": True, "ingested": len(items)}

@app.post("/analyze")
def analyze(db: Session = Depends(get_db)):
    comments = db.query(Comment).all()
    db.query(Prediction).delete()
    db.commit()

    texts = []
    for c in comments:
        label, score = classify_sentiment(c.text)
        summ = simple_summarize(c.text)
        kw = yake.KeywordExtractor(lan="en", n=1, top=5).extract_keywords(c.text or "")
        kw_json = json.dumps([k for k, s in kw])
        p = Prediction(comment_id=c.id, sentiment=label, sentiment_score=score, summary=summ, keywords_json=kw_json, clause=c.clause)
        db.add(p)
        texts.append(c.text or "")
    db.commit()

    freqs = extract_keywords(texts, topk=30)
    gen_wordcloud(freqs, out_path="static/wordcloud.png")
    return {"ok": True, "processed": len(texts)}

@app.get("/metrics")
def metrics(db: Session = Depends(get_db)):
    preds = db.query(Prediction).all()
    summary = {"positive":0, "neutral":0, "negative":0}
    by_clause = {}
    for p in preds:
        summary[p.sentiment] += 1
        by_clause.setdefault(p.clause, {"positive":0, "neutral":0, "negative":0, "count":0})
        by_clause[p.clause][p.sentiment] += 1
        by_clause[p.clause]["count"] += 1
    return {"overall": summary, "by_clause": by_clause, "total": len(preds)}

@app.get("/comments")
def list_comments(db: Session = Depends(get_db)):
    preds = db.query(Prediction).all()
    data = []
    for p in preds:
        c = db.query(Comment).filter(Comment.id == p.comment_id).first()
        if not c:
            continue
        data.append({
            "id": c.id,
            "text": c.text,
            "clause": c.clause,
            "sentiment": p.sentiment,
            "score": round(p.sentiment_score, 3),
            "summary": p.summary,
            "keywords": json.loads(p.keywords_json or "[]"),
            "created_at": c.created_at.isoformat()
        })
    return {"items": data}

@app.get("/wordcloud")
def wordcloud_image():
    path = "static/wordcloud.png"
    if not os.path.exists(path):
        return JSONResponse({"error": "Run /analyze first to generate wordcloud.png"}, status_code=400)
    return FileResponse(path, media_type="image/png")

# Clickable word cloud map (generated on demand to avoid changing existing flow)
@app.get("/wordcloud_map")
def wordcloud_map(db: Session = Depends(get_db)):
    try:
        comments = db.query(Comment).all()
        texts = [(c.text or "") for c in comments]
        freqs = extract_keywords(texts, topk=30)
        wc = WordCloud(width=900, height=500, background_color="white")
        wc.generate_from_frequencies(freqs)
        layout = getattr(wc, "layout_", []) or []
        words = []
        for item in layout:
            try:
                (word, _freq), font_size, position, orientation, _color = item
                x, y = position
                words.append({
                    "text": word,
                    "font_size": int(font_size),
                    "x": int(x),
                    "y": int(y),
                    "orientation": int(orientation or 0)
                })
            except Exception:
                continue
        return JSONResponse({"width": 900, "height": 500, "words": words})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

# Keyword-filtered comments for clicks on word cloud
@app.get("/comments_by_keyword")
def comments_by_keyword(word: str, db: Session = Depends(get_db)):
    w = (word or "").strip()
    if not w:
        return {"items": [], "word": w, "count": 0}
    w_low = w.lower()
    preds = db.query(Prediction).all()
    data = []
    for p in preds:
        c = db.query(Comment).filter(Comment.id == p.comment_id).first()
        if not c:
            continue
        text = c.text or ""
        try:
            kws = json.loads(p.keywords_json or "[]")
        except Exception:
            kws = []
        if (w_low in text.lower()) or any((k or "").lower() == w_low for k in kws):
            data.append({
                "id": c.id,
                "text": c.text,
                "clause": c.clause,
                "sentiment": p.sentiment,
                "score": round(p.sentiment_score, 3),
                "summary": p.summary,
                "keywords": kws,
                "created_at": c.created_at.isoformat()
            })
    return {"items": data, "word": w, "count": len(data)}

# Clear all data
@app.post("/clear")
def clear_all(db: Session = Depends(get_db)):
    db.query(Prediction).delete()
    db.query(Comment).delete()
    db.commit()
    return {"ok": True, "message": "All comments and predictions cleared."}

# -------------------- Dashboard --------------------
@app.get("/ui", response_class=HTMLResponse)
def ui():
    html = '''
    <!doctype html>
    <html>
    <head>
      <meta charset="utf-8">
      <title>eConsultation – Pie Chart Dashboard</title>
      <style>
        :root{
          --bg:#0f172a;         /* slate-900 */
          --card:#111827;       /* gray-900 */
          --muted:#9ca3af;      /* gray-400 */
          --border:#1f2937;     /* gray-800 */
          --pos:#22c55e;        /* green-500 */
          --neu:#a3a3a3;        /* neutral-400 */
          --neg:#ef4444;        /* red-500 */
          --accent:#6366f1;     /* indigo-500 */
        }
        *{box-sizing:border-box}
        body { font-family: Inter, system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin: 0; padding: 24px; background: radial-gradient(1200px 600px at 10% 10%, #0b1225, var(--bg)); color: #e5e7eb; }
        h1 { margin: 0 0 18px; font-weight: 700; letter-spacing: .2px; }
        .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; align-items: start; }
        .card { background: linear-gradient(180deg, rgba(255,255,255,0.04), rgba(255,255,255,0.02)); border: 1px solid var(--border); border-radius: 16px; padding: 16px 16px 18px; box-shadow: 0 10px 30px rgba(0,0,0,.35), inset 0 1px 0 rgba(255,255,255,0.03); backdrop-filter: blur(3px); }
        h2 { margin: 4px 0 12px; font-size: 18px; font-weight: 700; }
        table { width: 100%; border-collapse: collapse; border-radius: 12px; overflow: hidden; }
        th, td { border-bottom: 1px solid var(--border); padding: 10px 8px; text-align: left; vertical-align: top;}
        th { color: #cbd5e1; background: rgba(255,255,255,0.02); }
        td { color: #e5e7eb; }
        .pill { display:inline-block; padding:3px 10px; border-radius:999px; color:#0b1225; font-size:12px; font-weight:700; letter-spacing:.2px; box-shadow: inset 0 -1px 0 rgba(255,255,255,0.4), 0 2px 6px rgba(0,0,0,.35); }
        .positive { background: var(--pos); }
        .neutral  { background: var(--neu); color:#0f172a; }
        .negative { background: var(--neg); }
        .row { display:flex; gap:10px; align-items:center; flex-wrap: wrap; }
        button { padding:10px 14px; border-radius: 10px; border:1px solid var(--border); background: #0b1225; color:#e5e7eb; cursor:pointer; box-shadow: 0 8px 20px rgba(0,0,0,.3), inset 0 1px 0 rgba(255,255,255,.06); }
        button:hover { transform: translateY(-1px); transition:.2s; border-color:#334155; }
        input[type=file] { padding:6px; color:#e5e7eb; }
        textarea { width: 100%; background:#0b1225; color:#e5e7eb; border:1px solid var(--border); border-radius: 10px; padding: 10px; }
        .muted { color: var(--muted); }
        canvas { max-width:100%; }
        #clearBtn { background: linear-gradient(180deg, #ef4444, #b91c1c); border: none; color:#fff; }
        #analyzeBtn { background: linear-gradient(180deg, #22c55e, #15803d); border:none; color: #02100a; }
        #csvBtn, #ingestBtn { background: linear-gradient(180deg, #6366f1, #4338ca); border:none; }
        .card-hero { display:grid; grid-template-columns: 1.2fr 1fr; gap:20px; }
        @media (max-width: 960px){ .grid { grid-template-columns: 1fr; } .card-hero{ grid-template-columns: 1fr; } }
      </style>
      <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    </head>
    <body>
      <h1>eConsultation – Dashboard</h1>
      <div class="grid">
        <div class="card card-hero">
          <div>
            <h2>Upload / Ingest</h2>
            <div id="uploadForm">
              <textarea id="bulk" rows="8" placeholder='Enter one comment per line (use ::Clause to tag clause)'></textarea><br><br>
              <div class="row">
                <button type="button" id="ingestBtn">Ingest</button>
                <span id="uploadMsg" class="muted"></span>
              </div>
            </div>
            <hr style="border-color:var(--border)"/>
            <h3>CSV Upload</h3>
            <p class="muted">CSV headers: <b>Comment, Clause</b> (optional: <b>Date</b> as YYYY-MM-DD)</p>
            <div class="row">
              <input type="file" id="csvFile" accept=".csv"/>
              <button id="csvBtn">Upload CSV</button>
              <span id="csvMsg" class="muted"></span>
            </div>
            <hr style="border-color:var(--border)"/>
            <div class="row">
              <button id="analyzeBtn">Run Analysis</button>
              <button id="clearBtn">Clear All Data</button>
              <span id="analyzeMsg" class="muted"></span>
              <span id="clearMsg" class="muted"></span>
            </div>
          </div>

          <div>
            <h2>Sentiment Totals (3D-style Pie)</h2>
            <canvas id="pieChart" width="420" height="320"></canvas>
            <p class="muted">Overall distribution of Positive / Neutral / Negative comments.</p>
          </div>
        </div>

        <div class="card">
          <h2>Overall Word Cloud</h2>
          <img id="wc" src="/wordcloud" onerror="this.src='';" style="max-width:100%; border-radius:10px; box-shadow:0 12px 30px rgba(0,0,0,.35)"/>
          <p class="muted">(Run analysis to generate)</p>
        </div>

        <div class="card" style="grid-column: 1 / span 2;">
          <h2>Comments (with AI)</h2>
          <table id="tbl"><thead><tr><th>ID</th><th>Clause</th><th>Sentiment</th><th>Summary</th><th>Text</th></tr></thead><tbody></tbody></table>
        </div>
      </div>

      <script>
        // ----- Fancy "3D" Doughnut plugin (subtle shadow & depth) -----
        const doughnutShadow = {
          id: 'doughnutShadow',
          beforeDraw(chart, args, options){
            const {ctx, chartArea:{left, top, right, bottom, width, height}} = chart;
            ctx.save();
            // soft inner shadow ellipse to give depth
            const cx = (left + right) / 2;
            const cy = (top + bottom) / 2 + 6; // slight vertical offset for "tilt"
            const rx = Math.min(width, height) * 0.28;
            const ry = rx * 0.22;

            const g = ctx.createRadialGradient(cx, cy, 6, cx, cy, rx*1.1);
            g.addColorStop(0, 'rgba(0,0,0,0.18)');
            g.addColorStop(1, 'rgba(0,0,0,0.02)');

            ctx.beginPath();
            ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI*2);
            ctx.fillStyle = g;
            ctx.fill();
            ctx.restore();
          }
        };

        // ----- Buttons / Actions -----
        document.getElementById('ingestBtn').addEventListener('click', async ()=>{
          const raw = document.getElementById('bulk').value.trim();
          if(!raw){
            document.getElementById('uploadMsg').innerText = 'Nothing to ingest.';
            return;
          }
          const items = raw.split('\\n').map(line => {
            const parts = line.split('::');
            return { text: (parts[0]||'').trim(), clause: (parts[1]||'overall').trim() }
          });
          document.getElementById('uploadMsg').innerText = 'Uploading...';
          try {
            const res = await fetch('/ingest_json', {
              method:'POST',
              headers:{'Content-Type':'application/json'},
              body: JSON.stringify(items)
            });
            const js = await res.json();
            document.getElementById('uploadMsg').innerText = 'Ingested ' + (js.ids?.length || 0) + ' comments';
          } catch (err) {
            document.getElementById('uploadMsg').innerText = 'Failed: ' + err.message;
          }
        });

        document.getElementById('csvBtn').addEventListener('click', async ()=>{
          const fileInput = document.getElementById('csvFile');
          if(!fileInput.files.length){ document.getElementById('csvMsg').innerText='Pick a CSV first.'; return; }
          const fd = new FormData();
          fd.append('file', fileInput.files[0]);
          document.getElementById('csvMsg').innerText = 'Uploading CSV...';
          try{
            const res = await fetch('/upload_csv', { method:'POST', body: fd });
            if(!res.ok){ const t = await res.text(); throw new Error(t); }
            const js = await res.json();
            document.getElementById('csvMsg').innerText = 'CSV ingested: ' + js.ingested + ' rows';
          }catch(e){
            document.getElementById('csvMsg').innerText = 'CSV upload failed: ' + e.message;
          }
        });

        document.getElementById('analyzeBtn').addEventListener('click', async ()=>{
          document.getElementById('analyzeMsg').innerText = 'Analyzing...';
          const res = await fetch('/analyze', { method:'POST' });
          const js = await res.json();
          document.getElementById('analyzeMsg').innerText = 'Processed: ' + (js.processed || 0);
          document.getElementById('wc').src = '/wordcloud?ts=' + Date.now();
          await loadMetrics();
          await loadComments();
        });

        document.getElementById('clearBtn').addEventListener('click', async ()=>{
          if(!confirm("Are you sure you want to delete ALL comments and predictions?")) return;
          document.getElementById('clearMsg').innerText = 'Clearing...';
          const res = await fetch('/clear', { method:'POST' });
          const js = await res.json();
          document.getElementById('clearMsg').innerText = js.message || 'Cleared!';
          // refresh UI
          await loadMetrics();
          await loadComments();
          document.getElementById('wc').src = '';
        });

        // ----- Data loaders -----
        async function loadMetrics(){
          const r = await fetch('/metrics');
          const js = await r.json();

          // Pie from overall counts
          const overall = js.overall || {positive:0, neutral:0, negative:0};
          const data = [overall.positive||0, overall.neutral||0, overall.negative||0];

          const ctx = document.getElementById('pieChart').getContext('2d');

          // Make a subtle radial gradient per slice (for depth)
          function makeGrad(c1, c2){
            const g = ctx.createRadialGradient(160,120,10, 180,120,220);
            g.addColorStop(0, c1);
            g.addColorStop(1, c2);
            return g;
          }

          const bg = [
            makeGrad('#34d399','#15803d'),  // positive
            makeGrad('#d1d5db','#6b7280'),  // neutral
            makeGrad('#f87171','#b91c1c')   // negative
          ];

          // Destroy existing chart if any (avoid overlay when re-analyzing)
          if(window.__pieChartRef){ window.__pieChartRef.destroy(); }

          window.__pieChartRef = new Chart(ctx, {
            type: 'doughnut',
            plugins: [doughnutShadow],
            data: {
              labels: ['Positive','Neutral','Negative'],
              datasets: [{
                data: data,
                backgroundColor: bg,
                borderColor: 'rgba(255,255,255,0.12)',
                borderWidth: 2,
                hoverOffset: 10
              }]
            },
            options: {
              cutout: '58%',           // hole size (doughnut)
              rotation: -0.6,          // slight tilt for 3D feel
              responsive: true,
              plugins: {
                legend: { position: 'bottom', labels: { color: '#e5e7eb', padding: 16 } },
                tooltip: { callbacks: {
                  label: function(context){
                    const total = data.reduce((a,b)=>a+b,0) || 1;
                    const val = context.parsed || 0;
                    const pct = ((val/total)*100).toFixed(1);
                    return ` ${context.label}: ${val} (${pct}%)`;
                  }
                } }
              },
              animation: {
                animateRotate: true,
                animateScale: true
              }
            }
          });
        }

        async function loadComments(){
          const r = await fetch('/comments');
          const js = await r.json();
          const tbody = document.querySelector('#tbl tbody');
          tbody.innerHTML = '';
          js.items.forEach(row => {
            const tr = document.createElement('tr');
            const sentClass = row.sentiment;
            tr.innerHTML = `<td>${row.id}</td>
                            <td>${row.clause}</td>
                            <td><span class="pill ${sentClass}">${row.sentiment}</span> (${row.score})</td>
                            <td>${row.summary}</td>
                            <td>${row.text}</td>`;
            tbody.appendChild(tr);
          });
        }

        // initial loads
        loadMetrics().catch(()=>{});
        loadComments().catch(()=>{});

        // ----- Clickable Word Cloud (overlay + filtering) -----
        (function(){
          const img = document.getElementById('wc');
          if(!img) return;

          let overlay = null;
          let mapData = null;

          async function ensureMap(){
            try{
              const r = await fetch('/wordcloud_map');
              const js = await r.json();
              if(js && js.words){ mapData = js; return js; }
            }catch(e){ /* ignore */ }
            return null;
          }

          function wrapImageIfNeeded(){
            if(img.parentElement && img.parentElement.id === 'wcWrap') return img.parentElement;
            const wrap = document.createElement('div');
            wrap.id = 'wcWrap';
            wrap.style.position = 'relative';
            wrap.style.display = 'inline-block';
            img.parentNode.insertBefore(wrap, img);
            wrap.appendChild(img);
            return wrap;
          }

          function scale(){
            const w = (mapData && mapData.width) || img.naturalWidth || img.clientWidth || 900;
            const h = (mapData && mapData.height) || img.naturalHeight || img.clientHeight || 500;
            const sx = (img.clientWidth||w) / w;
            const sy = (img.clientHeight||h) / h;
            return {sx, sy};
          }

          function createOverlay(){
            const wrap = wrapImageIfNeeded();
            if(overlay && overlay.parentElement===wrap) return overlay;
            if(overlay && overlay.parentElement) overlay.parentElement.removeChild(overlay);
            overlay = document.createElement('canvas');
            overlay.style.position = 'absolute';
            overlay.style.left = '0';
            overlay.style.top = '0';
            overlay.style.width = '100%';
            overlay.style.height = '100%';
            overlay.style.pointerEvents = 'auto';
            overlay.width = img.clientWidth || img.naturalWidth || 900;
            overlay.height = img.clientHeight || img.naturalHeight || 500;
            wrap.appendChild(overlay);
            return overlay;
          }

          function resizeOverlay(){
            if(!overlay) return;
            overlay.width = img.clientWidth || overlay.width;
            overlay.height = img.clientHeight || overlay.height;
          }

          function pickWord(px, py){
            if(!mapData) return null;
            const {sx, sy} = scale();
            let best = null, bestD = Infinity;
            for(const w of mapData.words){
              const cx = w.x*sx;
              const cy = w.y*sy;
              const r = (w.font_size||12) * Math.min(sx, sy) * 0.9;
              const dx = px - cx, dy = py - cy;
              const d = dx*dx + dy*dy;
              if(d < bestD){ bestD = d; best = w; }
            }
            if(!best) return null;
            const thr = Math.pow((best.font_size||12)*Math.min(sx,sy), 2);
            return bestD <= thr ? best : null;
          }

          async function filterByWord(word){
            try{
              const span = document.getElementById('analyzeMsg');
              if(span){
                span.innerText = 'Filter: "' + word + '" — click to clear';
                span.style.cursor='pointer';
                span.onclick = async ()=>{
                  span.innerText='';
                  span.style.cursor='';
                  span.onclick=null;
                  await loadComments();
                };
              }
              const r = await fetch('/comments_by_keyword?word=' + encodeURIComponent(word));
              const js = await r.json();
              const tbody = document.querySelector('#tbl tbody');
              tbody.innerHTML = '';
              (js.items||[]).forEach(row => {
                const tr = document.createElement('tr');
                const sentClass = row.sentiment;
                tr.innerHTML = `<td>${row.id}</td>
                                <td>${row.clause}</td>
                                <td><span class="pill ${sentClass}">${row.sentiment}</span> (${row.score})</td>
                                <td>${row.summary}</td>
                                <td>${row.text}</td>`;
                tbody.appendChild(tr);
              });
            }catch(e){ /* ignore */ }
          }

          function attachInteractions(){
            if(!overlay) return;
            const ctx = overlay.getContext('2d');
            function drawHover(target){
              ctx.clearRect(0,0,overlay.width,overlay.height);
              if(!target) return;
              const {sx, sy} = scale();
              const cx = target.x*sx, cy = target.y*sy;
              const r = (target.font_size||12)*Math.min(sx,sy)*0.6;
              ctx.strokeStyle='rgba(99,102,241,0.9)';
              ctx.lineWidth=2;
              ctx.beginPath(); ctx.arc(cx,cy,r,0,Math.PI*2); ctx.stroke();
            }
            overlay.addEventListener('mousemove', (ev)=>{
              const rect = overlay.getBoundingClientRect();
              const hit = pickWord(ev.clientX-rect.left, ev.clientY-rect.top);
              overlay.style.cursor = hit ? 'pointer' : 'default';
              drawHover(hit);
            });
            overlay.addEventListener('click', (ev)=>{
              const rect = overlay.getBoundingClientRect();
              const hit = pickWord(ev.clientX-rect.left, ev.clientY-rect.top);
              if(hit){ filterByWord(hit.text); }
            });
            window.addEventListener('resize', ()=>{ resizeOverlay(); });
          }

          async function init(){
            const map = await ensureMap();
            if(!map) return;
            createOverlay();
            attachInteractions();
          }

          function delayedInit(){ setTimeout(init, 50); }
          if(img.complete){ delayedInit(); } else { img.addEventListener('load', delayedInit); }
          // Re-init after analysis refresh changes src
          img.addEventListener('load', ()=>{
            if(overlay && overlay.parentElement){ overlay.parentElement.removeChild(overlay); overlay=null; }
            delayedInit();
          });
        })();

        // ----- Interactive Search & Filter (natural language) -----
        (function(){
          // Create search UI just above the comments table
          const tbl = document.getElementById('tbl');
          if(!tbl) return;
          const wrap = document.createElement('div');
          wrap.id = 'searchBar';
          wrap.style.display = 'flex';
          wrap.style.alignItems = 'center';
          wrap.style.gap = '10px';
          wrap.style.margin = '10px 0 12px';

          const input = document.createElement('input');
          input.type = 'text';
          input.placeholder = 'Search e.g. "clause 7 negative comments"';
          input.id = 'searchInput';
          input.style.flex = '1';
          input.style.padding = '10px 12px';
          input.style.borderRadius = '10px';
          input.style.border = '1px solid var(--border)';
          input.style.background = '#0b1225';
          input.style.color = '#e5e7eb';

          const clearBtn = document.createElement('button');
          clearBtn.textContent = 'Clear';
          clearBtn.style.padding = '10px 12px';
          clearBtn.style.borderRadius = '10px';
          clearBtn.style.border = '1px solid var(--border)';
          clearBtn.style.background = '#0b1225';
          clearBtn.style.color = '#e5e7eb';

          const info = document.createElement('span');
          info.id = 'searchInfo';
          info.className = 'muted';
          info.textContent = '';

          const parentCard = tbl.closest('.card');
          if(parentCard){ parentCard.insertBefore(wrap, tbl); }
          wrap.appendChild(input);
          wrap.appendChild(clearBtn);
          wrap.appendChild(info);

          // Cache for all comments to enable instant filtering
          let cache = null; // { items: [...] }
          let cacheTs = 0;

          async function getAllComments(){
            if(cache && (Date.now() - cacheTs) < 30000){ // 30s cache
              return cache;
            }
            const r = await fetch('/comments');
            const js = await r.json();
            cache = js; cacheTs = Date.now();
            return js;
          }

          function setCacheStale(){ cache=null; cacheTs=0; }
          // When data changes, mark cache stale
          const ingestBtn = document.getElementById('ingestBtn');
          const csvBtn = document.getElementById('csvBtn');
          const analyzeBtn = document.getElementById('analyzeBtn');
          const clearAllBtn = document.getElementById('clearBtn');
          [ingestBtn, csvBtn, analyzeBtn, clearAllBtn].forEach(el => {
            if(el) el.addEventListener('click', ()=> setCacheStale());
          });

          // Parser for simple natural phrases
          function parseQuery(q){
            const out = { clause: null, sentiment: null, terms: [] };
            if(!q) return out;
            const s = q.trim().toLowerCase();
            // sentiment keywords
            const sentMap = {
              positive: 'positive', pos: 'positive', good: 'positive', great: 'positive', happy: 'positive',
              negative: 'negative', neg: 'negative', bad: 'negative', poor: 'negative', unhappy: 'negative',
              neutral: 'neutral', neu: 'neutral', ok: 'neutral', average: 'neutral', meh: 'neutral'
            };
            // extract clause phrase after the word 'clause'
            const tokens = s.split(/\s+/);
            let i = 0;
            while(i < tokens.length){
              const t = tokens[i];
              if(t === 'clause'){
                let j = i + 1; const parts = [];
                while(j < tokens.length){
                  const u = tokens[j];
                  if(u in sentMap || u === 'comments' || u === 'comment') break;
                  parts.push(u); j++;
                }
                if(parts.length){ out.clause = parts.join(' ').trim(); }
                i = j; continue;
              }
              if(t in sentMap){ out.sentiment = sentMap[t]; i++; continue; }
              // treat leftover tokens as search terms (ignore filler words)
              if(!['show','me','all','the','of','with','and','or','comments','comment'].includes(t)){
                out.terms.push(t);
              }
              i++;
            }
            return out;
          }

          function rowMatches(row, f){
            if(f.clause){
              if(!(row.clause||'').toLowerCase().includes(f.clause)) return false;
            }
            if(f.sentiment){
              if((row.sentiment||'').toLowerCase() !== f.sentiment) return false;
            }
            if(f.terms && f.terms.length){
              const blob = ((row.text||'') + ' ' + (row.summary||'') + ' ' + (row.keywords||[]).join(' ')).toLowerCase();
              for(const term of f.terms){ if(!blob.includes(term)) return false; }
            }
            return true;
          }

          function renderRows(rows){
            const tbody = document.querySelector('#tbl tbody');
            tbody.innerHTML = '';
            rows.forEach(row => {
              const tr = document.createElement('tr');
              const sentClass = row.sentiment;
              tr.innerHTML = `<td>${row.id}</td>
                              <td>${row.clause}</td>
                              <td><span class="pill ${sentClass}">${row.sentiment}</span> (${row.score})</td>
                              <td>${row.summary}</td>
                              <td>${row.text}</td>`;
              tbody.appendChild(tr);
            });
          }

          async function applySearch(){
            const q = input.value;
            if(!q.trim()){
              info.textContent = '';
              // show full list
              try{
                const js = await getAllComments();
                renderRows(js.items||[]);
              }catch(_){}
              return;
            }
            const filter = parseQuery(q);
            try{
              const js = await getAllComments();
              const items = (js.items||[]).filter(r => rowMatches(r, filter));
              renderRows(items);
              const parts = [];
              if(filter.clause) parts.push(`clause:"${filter.clause}"`);
              if(filter.sentiment) parts.push(filter.sentiment);
              if(filter.terms.length) parts.push(filter.terms.join(' '));
              info.textContent = `Filtered ${items.length} ${items.length===1?'row':'rows'} (${parts.join(' · ')})`;
            }catch(e){ info.textContent = 'Search failed'; }
          }

          function debounce(fn, ms){
            let t=null; return function(){ const ctx=this, args=arguments; clearTimeout(t); t=setTimeout(()=>fn.apply(ctx,args), ms); };
          }

          const debounced = debounce(applySearch, 180);
          input.addEventListener('input', debounced);
          input.addEventListener('keydown', (e)=>{ if(e.key==='Enter'){ e.preventDefault(); applySearch(); }});
          clearBtn.addEventListener('click', ()=>{ input.value=''; applySearch(); });
        })();
      </script>
    </body>
    </html>
    '''
    return HTMLResponse(html)
