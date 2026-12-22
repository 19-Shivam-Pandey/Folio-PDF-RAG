# PDF-RAG — Simple Guide

Upload PDFs, ask questions in plain English (typos are OK), get answers with page citations.

---

## 1. Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11 |
| Web server | FastAPI + Uvicorn (local only, 127.0.0.1) |
| Database | SQLite + FTS5 (keyword search index) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-dim vectors) |
| Keyword search | SQLite FTS5 with BM25 ranking (Porter stemming) |
| Fusion | Reciprocal Rank Fusion (RRF) — combines vector + keyword ranks |
| Reranker | Cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` (local) |
| PDF parsing | PyMuPDF + pypdf (text PDFs) |
| OCR | Windows built-in OCR (for scanned/image pages) |
| LLM (answers) | NVIDIA Nemotron (`nvidia/nemotron-3.5-lightning-30b-a3b`) — or local Qwen GGUF |
| HTTP client | httpx |
| Config | python-dotenv (`.env` file) |

---

## 2. Architecture (how a question flows)

```
UPLOAD TIME
  PDF → extract text → detect sections and recursively split into 800-token parents
      → embed children (200 tokens, up to 30 overlap) → store text + vector + metadata in SQLite
      → build FTS5 keyword index

ASK TIME
  Question
    -> resolve references in the current search scope or answer a recall request locally
    → fix spelling mistakes (fuzzy correction against your documents)
    → embed the question
    → HYBRID RETRIEVAL:
         vector search (cosine similarity, cutoff 0.28)
       + keyword search (BM25 / FTS5)
       → RRF fusion of both rankings
       → cross-encoder reranks the shortlist → top 4 children
       → expand unique eligible parents and retain child citations
    → ANSWER (RAG_ANSWER_STYLE=generative):
         LLM writes a concise answer using only those passages,
         cites them as [n], or says "I could not find the answer"
       → sources (document name + page) returned with the answer
```

Key design rules:
- Answers are **grounded** — only text from your PDFs, never outside knowledge.
- If the passages don't contain the answer, it **abstains** instead of guessing.
- Every answer carries **document name + page number** citations.

---

## 3. .env Setup

```bat
copy .env.example .env     (Windows)
```

Then edit `.env`. The important lines:

### Choose a provider (API key or not)

**Option A — No API key, offline (works instantly):**
```env
RAG_PROVIDER=offline
RAG_ANSWER_STYLE=extractive
```
No key needed. Answers are verified quotes from the PDF (extractive).

**Option B — NVIDIA API key (recommended, free tier available):**
```env
RAG_PROVIDER=nvidia
RAG_LLM_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b
RAG_API_KEY=nvapi-xxxxxxxxxxxxxxxx
RAG_ANSWER_STYLE=generative
```
- Get a key at https://build.nvidia.com (sign up → API Keys).
- `generative` = natural written answers with citations.

**Option C — Groq API key:**
```env
RAG_PROVIDER=groq
RAG_API_KEY=gsk_xxxxxxxxxxxxxxxx
RAG_LLM_MODEL=llama-3.3-70b-versatile
RAG_ANSWER_STYLE=generative
```

**Option D — Any OpenAI-style API:**
```env
RAG_PROVIDER=compatible
RAG_API_BASE=https://your-server.com/v1
RAG_API_KEY=your-key
RAG_LLM_MODEL=your-model-name
```

**Option E — Local Qwen (no API key, needs a GGUF file):**
```env
RAG_PROVIDER=local
RAG_LLM_MODEL=C:/absolute/path/to/qwen.gguf
```
- Uses the Qwen GGUF fully offline (CPU, ~2.5 GB RAM).
- If `RAG_PROVIDER=nvidia` but the API fails, `RAG_HOSTED_FALLBACK=local`
  automatically falls back to this Qwen file.

### Other settings (defaults are fine)

| Variable | Default | Meaning |
|---|---|---|
| `RAG_RETRIEVAL` | `hybrid` | `hybrid` = vector + keyword; `dense` = vector only |
| `RAG_PARENT_SIZE` | `800` | maximum tokens per parent |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `200` / `30` | chunk size in tokens / overlap |
| `RAG_TOP_K` | `4` | passages retrieved per question |
| `RAG_MIN_SCORE` | `0.28` | minimum cosine similarity |
| `RAG_DB_PATH` | `rag.sqlite3` | database file |
| `RAG_CACHE` | `memory` | answer cache (`memory` / `redis` / `off`) |
| `RAG_OCR` | `auto` | OCR for scanned pages on Windows |

> ⚠️ Never share `.env` — it contains your API key.

---

## 4. How to Run

```bat
cd PDF-RAG
pip install -r requirements.txt
copy .env.example .env
notepad .env            &:: edit it (Option A/B/C/D/E above)
python -m app
```

Then open **http://127.0.0.1:8000** in your browser.

Optional flags:
```bat
python -m app --port 8001                 :: different port
python -m app --db mydocs.sqlite3         :: separate library
python -m app --qwen C:\models\qwen.gguf  :: force local Qwen (validated)
```

Run the tests:
```bat
python -m pytest tests/ -q
```

---

## 5. Continue a chat

Use **Recent chats** in the library to reopen earlier questions and their source buttons. **New chat** starts a separate thread that can refer to earlier topics. Try "What was my last question?" or ask about the second item after a bulleted list.

Restart with the same SQLite path, browser profile and URL. Changing from `localhost` to `127.0.0.1` or switching ports changes the browser storage. Use the same document, page and section filters to see matching history. Up to 40 exchanges are saved per browser key. **Clear memory** removes saved chats for this key across all filters. Deleting a document clears all saved chats for the library.

See [conversation memory](docs/conversation-memory.md) for a reproducible example.

## 6. API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/documents` | upload a PDF (multipart `file`) |
| GET | `/documents` | list uploaded documents |
| GET | `/documents/{id}/chunks` | view indexed chunks |
| DELETE | `/documents/{id}` | remove a document |
| POST | `/chat` | ask a question `{"question": "..."}` |
| POST | `/memory/history` | retrieve saved exchanges for a private `memory_id` and optional filters |
| POST | `/memory/clear` | erase that key's saved chats for this database |
| GET | `/health` | status, provider, retrieval mode, answer style |

---

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `Invalid RAG configuration` | your `.env` has a bad value — compare with `.env.example` |
| `reindex_required` | Upload originals into a fresh SQLite library after changing chunk settings. |
| Answers say "could not find" | question may genuinely be absent; try rephrasing |
| API 401/403 | wrong/expired `RAG_API_KEY` |
| Want answers without any key | set `RAG_PROVIDER=offline` |
