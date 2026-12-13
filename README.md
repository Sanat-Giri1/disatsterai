# DisasterAssist Nepal

Web-based RAG chatbot for Nepal disaster awareness (text + voice), powered by Claude.

## Structure
```
server.py         FastAPI backend (POST /api/chat) + serves the web page
static/index.html Chat website (text, mic input, read-aloud; works on mobile)
src/config.py     Settings
src/ingest.py     Documents -> chunks -> embeddings -> ChromaDB
src/rag.py        Query rewriting, retrieval, cited answer generation
data/raw/         Put your PDFs here
docs/sources.md   Where to find documents
tests/            Evaluation questions
```

## Run
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add your ANTHROPIC_API_KEY
# put PDFs in data/raw/
python -m src.ingest
uvicorn server:app --reload
```
Open http://localhost:8000 (use Chrome or Edge for voice input).

## Deploy (free options)
Render or Railway: build `pip install -r requirements.txt`,
start `uvicorn server:app --host 0.0.0.0 --port $PORT`.
Set ANTHROPIC_API_KEY as an environment variable and run the ingest step once.
