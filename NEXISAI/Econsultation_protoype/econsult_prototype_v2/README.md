# eConsultation Prototype v2

**What’s new vs v1**
- Redirect `/` to `/ui` so the dashboard opens directly
- No more favicon 404s
- Much faster ingest (`/ingest_json`) with bulk insert + single commit
- Better UI messages and error handling (no more endless loading)
- **CSV Upload** support (headers: `Comment, Clause`)
- Same simple AI: VADER sentiment, naive summaries, YAKE keywords, WordCloud

## Run

```bash
pip install -r requirements.txt
python -m nltk.downloader vader_lexicon
uvicorn backend.app:app --reload
```

Open: http://127.0.0.1:8000  (auto-redirects to /ui)
