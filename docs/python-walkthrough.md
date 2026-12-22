# Folio | Python walkthrough

**Start with one question.** What is the hotel reimbursement limit and when must I submit travel expense claims?

The answer needs two independent facts. [Travel](../samples/travel.pdf) gives the limit on page 2. [Expenses](../samples/expenses.pdf) gives the deadline on page 1. Follow the question through the application, then remove one source and see why the whole answer changes.

Sections 1 and 2 trace a two-document answer. Section 7 covers the browser. Sections 3 through 6, 9 and 10 link definitions to their source files. Start with the [README](../README.md) for setup or try the [cross-chat example](conversation-memory.md) for a second runnable lesson.

## 1. Run a two-document experiment

Start in the directory containing `app`, `rag_core` and `samples`. Use Python 3.11 with the project dependencies and the existing MiniLM cache. The example uses the default retrieval settings. Run the block as one program from that directory. For example, save it as lesson.py in the project root and run `python lesson.py`. It uses a temporary SQLite file and sends requests to FastAPI in the same process. It leaves your normal library alone.

```python
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient
from app.main import create_app
from rag_core import RagService

question = ("What is the hotel reimbursement limit and when must I "
            "submit travel expense claims?")

with TemporaryDirectory() as folder:
    rag = RagService(db_path=Path(folder) / "lesson.sqlite3")
    rag.settings = replace(rag.settings, provider="offline")
    with TestClient(create_app(rag)) as api:
        for name in ("travel.pdf", "expenses.pdf"):
            data = (Path("samples") / name).read_bytes()
            upload = api.post("/documents", files={"file": (name, data, "application/pdf")})
            upload.raise_for_status()
            print(name, upload.json()["chunks"])

        response = api.post("/chat", json={"question": question})
        response.raise_for_status()
        result = response.json()
        print(result["answer"])
        refs = {s["document"]: s for s in result["sources"]}
        assert {name: s["page"] for name, s in refs.items()} == {
            "travel.pdf": 2, "expenses.pdf": 1
        }

        hotel = refs["travel.pdf"]
        route = "/documents/" + hotel["document_id"]
        preview = api.get(route + "/chunks").json()
        cited = next(c for c in preview["items"] if c["chunk_id"] == hotel["chunk_id"])
        assert "USD 180" in cited["text"]
        assert api.delete(route).status_code == 204
        assert api.get(route + "/chunks").status_code == 404

        again = api.post("/chat", json={"question": question}).json()
        print(again["answer"])
        assert [ref["document"] for ref in again["sources"]] == ["expenses.pdf"]
        assert "Part 1." in again["answer"]
```

Expected output with the bundled samples and defaults

```text
travel.pdf 2
expenses.pdf 2
The hotel reimbursement limit is USD 180 per night including taxes. [travel.pdf, p. 2]
Submit travel expense claims within 14 calendar days after returning from a trip. [expenses.pdf, p. 1]
Part 1. I could not find the answer in the supplied documents.
Submit travel expense claims within 14 calendar days after returning from a trip. [expenses.pdf, p. 1]
```

**What the Python is doing.** The two `with` blocks close the test client and dispose of the temporary database. The `replace` call creates a copy of the frozen settings for this service. A dictionary comprehension makes each source easy to find by name in this particular example. In a library with duplicate filenames, use `document_id` instead. The generator expression inside `next` finds the exact cited chunk, even if several chunks have the same page number.

## 2. Trace the request

### How a question gets its context

`RagService.ask` resolves the filters before loading history. With a private `memory_id`, `ConversationStore.history` reads the matching scope from SQLite. Without one, `AnswerCache.recent` looks up a short window by session. `active_turns` prefers the selected thread. A new thread starts with recent context, and reopening an older one excludes unrelated conversations that began later.

`interpret` can answer a recall request directly or turn "What are its risks?" into a question that names the prior subject. Only the resolved question enters routing and the exact answer cache. The user sees the original wording in **Recent chats**. After checking that the library version and cited rows still match, the service saves the turn. See [the memory guide](conversation-memory.md) for retention, privacy and API calls.

### Query planning

After the exact cache check, `RagService._uncached` obtains permitted pages and the tokenizer's spelling guard. In `always` mode `_planned` builds a query plan before searching. In `weak` mode it reuses earlier rankings and only embeds pending searches after evidence gates fail. For a known list, the page-local heading matcher can return the section directly. `QueryPlan` is a frozen Python dataclass. Its corrected text, intent, expansion candidates, subquestions, protected terms and optional glossary expansion are internal. No generated text enters a source quotation. Follow [the query comparison](../evaluation/query_modes.py) to see how to isolate planning latency from end-to-end time.

### Watch a cache hit

Send the same JSON twice, copying the first returned `conversation_id` into the second request. Read `X-Cache` and `X-Answer-Mode` from the HTTP responses. The first call runs `RagService._uncached`. A repeat in that session checks the SQLite epoch and source rows, then reuses the serialized answer without scanning pages. The original source buttons still point to real chunk IDs. Add a `page_to` of 1 inside `filters` to see why a new scope requires another search. After deletion the epoch changes even for a service that is already running in a different process.

The tables below include request filters, the Redis transport, optional scan extraction and regression tests. The Windows OCR helper is a PowerShell script. Python supplies the generated PNG path through a child process environment variable. The helper loads Windows Runtime types, waits for bitmap decoding and recognition, and emits JSON lines with word rectangles. The temporary file is discarded on exit.

### From bytes to vectors

1. The browser posts the PDF in the multipart field `file`. FastAPI supplies an `UploadFile`. The route applies any configured file size limit and hands it to `RagService.ingest`.
2. The extractor returns a filename, page count and `(page, text)` pairs. `page_parents` groups content within sections. Recursive splitting creates smaller child passages with source offsets for search. Each sample page fits in a single child.
3. MiniLM creates a 384-dimensional vector per chunk. For each two-page file the encoder returns a matrix with shape `(2, 384)`. One stored float32 vector occupies 384 × 4 = 1,536 bytes. SQLite inserts the document, parents, child passages and vectors in a single transaction.
4. The question takes the same path through MiniLM. `encode([question])[0]` selects the one vector from a one-row matrix. Each vector is normalized to length one, so `vector @ query` gives cosine similarity. Higher scores mean closer matches. A score is not a probability that the text answers the question.

### What actually ranked

These historical values measure the full question as a single vector. The current service embeds each clause separately in one batch, then interleaves their rankings. These are dense-stage values from the two-file experiment on this workstation. IDs depend on insertion order. A fresh database and the upload order in section 1 produced the following results.

| Rank | File and physical page | Chunk ID | Cosine score | Evidence used |
|---:|---|---:|---:|---|
| 1 | travel.pdf, p. 2 | 2 | 0.6527 | Hotel limit |
| 2 | expenses.pdf, p. 1 | 3 | 0.5158 | Filing deadline |
| 3 | expenses.pdf, p. 2 | 4 | 0.3376 | None |
| 4 | travel.pdf, p. 1 | 1 | 0.3151 | None |

BM25, fusion and the cross-encoder also returned IDs 2, 3, 4 and 1 in that order on this run. All four chunks cleared the default 0.28 cutoff. The top-four limit retained them all. The evidence splitter produced 64 candidate text fragments, including headings. The English selector chose **positions 6 and 22** in that zero-based list. They came from **chunk IDs 2 and 3**. Those numbers serve different purposes.

| Identifier | Scope | Why it matters |
|---|---|---|
| `document_id` | One uploaded copy | Same-named uploads can be deleted separately. |
| `page` | One-based physical page | A reader can open the cited PDF page. |
| `chunk_id` | SQLite passage row | The preview highlights the exact passage. |
| Candidate position | This question only | Selects a sentence from the current list. Local prompt positions start at 1. Internal list indices start at 0. |
| `conversation_id` | One thread | Reopens a particular thread and scopes the answer cache. |
| `memory_id` | Browser or API client | Allows recent turns to persist across threads within the same library and search scope. |

### From ranked fragments to an answer

The phrase “and when” separates two clauses. For the first, the normalized content terms are `hotel`, `reimbursement` and `limit`. For the second they are `submit`, `travel`, `expense` and `claim`. The time question also needs a time cue. “14 calendar days” provides it. A question about the **number of claims** needs a count tied to claims instead.

```text
POST /chat
  chat -> RagService.ask -> scope + version -> active_turns -> interpret
                         -> recall / clarify / route
                         -> resolved question cache -> _uncached on a miss
                         -> exact heading and bullet lookup if available
                         -> otherwise MiniLM + FTS5 -> RRF -> reranker
  expand eligible parents -> answer -> evidence -> selection -> stored text and source records
  Index.still_indexed + version check -> save turn -> response
  click source -> GET /documents/{id}/chunks -> match chunk_id
```

| Mode | What selects the text | What happens on failure |
|---|---|---|
| `offline` (default) | Deterministic English matching | Missing support for a recognized clause returns the no-answer sentence and no sources. |
| `local` | Local Qwen proposes positions after the English check | Unsupported questions skip generation. Invalid selections or generation errors use the extractive result. |
| `nvidia`, `groq` or `compatible` | A hosted model can select evidence or generate a cited answer, depending on `RAG_ANSWER_STYLE`. | Configured fallback and validation rules apply. This lesson uses offline extraction. |

In a prior five-question sample check, Qwen passed validation on two supported questions. The other three used extraction. See the [verified two-document answer](local-qwen.png) and [QA record](QA.md). The application can establish which stored sentence it displayed. It cannot prove every interpretation of that sentence or reconcile conflicting policies.

**Why deletion changes the result.** The delete transaction removes the travel document and its two passage rows. A subsequent search still finds expenses, but only the deadline is supported. Folio identifies the missing first part and still quotes the deadline. Asking just “When are travel expense claims due?” still works.

**Try a controlled change.** Ask the same question with `"filters": {"page_to": 1}` before deleting anything. The hotel limit is on page 2 and falls outside the search. Inspect the remaining citation and remove the filter to restore the full answer.

## 3. HTTP entry points and request handling

Each heading links to a source file. Lines refer to the definition in this release. A dotted name identifies a method or a function defined inside another function. The tables list names and arguments as written in the code. Python supplies `self` on an instance and `cls` on a class method.

### [app/__init__.py](../app/__init__.py)

Marks the HTTP package. Its docstring describes the layer. Importing the package alone does not construct a server.

### [app/__main__.py](../app/__main__.py)

This is what Python executes for `python -m app`. The `if __name__ == "__main__"` guard prevents a second startup if another module imports it.

| Definition | Lines | Role |
|---|---:|---|
| `warmup(rag)` | 14–22 | Primes the cached encoder and optional Qwen in the background. A failure leaves request-time loading available. |
| `main()` | 25–46 | Parses the local checkpoint and output path and measures the same labeled cases under all three modes. |

### [app/main.py](../app/main.py)

FastAPI decorators register callables. The nested handlers belong to the particular app being built. The module-level `app = create_app()` exposes an ASGI object for imports. ASGI is the interface between the Python web application and its server or test client.

| Definition | Lines | Role |
|---|---:|---|
| `_validation_response(exc: RequestValidationError)` | 21–29 | Extracts the first validation error and its field path. Returns JSON with code `invalid_input` and status 422. |
| `create_app(rag=None)` | 32–95 | Builds the API, stores the injected service and lock on `app.state`, registers the handlers below, mounts `/static` and includes the router. Disables the interactive documentation pages. The machine-readable schema remains at `/openapi.json`. |
| `async create_app.lifespan(application)` | 39–42 | Constructs the service at FastAPI startup when one was not injected. Invalid settings prevent serving requests. |
| `async create_app.on_rag_error(request: Request, exc: RagError)` | 55–61 | Maps the domain exception's status, code and safe detail to HTTP without logging the question or document content. |
| `async create_app.on_validation_error(request: Request, exc: RequestValidationError)` | 64–65 | Delegates malformed JSON and request-schema failures to `_validation_response`. |
| `async create_app.on_http_error(request: Request, exc: StarletteHTTPException)` | 68–73 | Preserves Starlette's status and headers for errors such as an unknown URL. The JSON code is `http_error`. |
| `async create_app.on_unexpected(request: Request, exc: Exception)` | 76–81 | Logs only the HTTP method and exception class, then returns a generic 500 response. |
| `async create_app.local_content(request: Request, call_next)` | 84–91 | Awaits the next handler, then adds `no-store`, content type protection and a same-origin content policy. This middleware does not authenticate users. |

### [app/deps.py](../app/deps.py)

FastAPI evaluates `Depends(get_rag)` for service-backed routes. The app owns the service instance, so separate test apps can isolate their databases.

| Definition | Lines | Role |
|---|---:|---|
| `get_rag(request: Request)` | 12–17 | Acquires the app's lock and creates a service only if one was not injected. Returns the existing instance on later requests. The lock covers initialization, leaving model access to the encoder and generator locks. |

### [app/schemas.py](../app/schemas.py)

Pydantic parses the JSON body before a route receives it.

| Definition | Lines | Role |
|---|---:|---|
| `class SearchFilters(BaseModel)` | 10–15 | Accepts strict optional scope fields and rejects unknown names. |
| `class ChatRequest(BaseModel)` | 18–22 | Accepts a question, optional thread and memory IDs, and optional search filters. |
| `class MemoryRequest(BaseModel)` | 25–26 | Requires the private browser key for a memory operation. |
| `class HistoryRequest(MemoryRequest)` | 29–30 | Requests turns for a private key and optional search filters. |

### [app/routes.py](../app/routes.py)

`router` groups the handlers. Plain `def` routes let FastAPI run blocking PDF and inference work in its worker pool. `ROOT` is derived from the module location, so samples resolve independently of the shell's working directory.

| Definition | Lines | Role |
|---|---:|---|
| `home()` | 20–21 | `GET /` returns the bundled HTML. The browser requests CSS and JavaScript through the static mount. |
| `sample(filename: str)` | 25–28 | `GET /samples/{filename}` serves only the three named sample files. Reading a sample does not index it. The browser uploads those bytes in a separate request. |
| `upload_document(file: UploadFile=File(...), rag: RagService=Depends(get_rag))` | 32–35 | `POST /documents` takes multipart field `file`, reads at most the configured size plus one byte or the full upload if unlimited and passes name, bytes and media type to `ingest`. Success returns 201. This is an application limit after multipart parsing. |
| `list_documents(rag: RagService=Depends(get_rag))` | 39–40 | `GET /documents` returns the indexed metadata list without text or vectors. |
| `list_document_chunks(document_id: str, rag: RagService=Depends(get_rag))` | 44–46 | `GET /documents/{document_id}/chunks` wraps the service list as `items` and `total`. Each item includes the exact stored text, page and chunk ID. Missing IDs return 404. |
| `delete_document(document_id: str, rag: RagService=Depends(get_rag))` | 50–52 | `DELETE /documents/{document_id}` calls the service and returns an empty 204 on success. A repeated delete returns 404. |
| `chat(payload: ChatRequest, response: Response, rag: RagService=Depends(get_rag))` | 57–67 | Passes both IDs and filters to the service and exposes answer, cache and query diagnostics. |
| `history(payload: HistoryRequest, rag: RagService=Depends(get_rag))` | 71–72 | Returns saved questions, answers and citations in chronological order. |
| `clear_memory(payload: MemoryRequest, rag: RagService=Depends(get_rag))` | 76–78 | Removes saved turns across scopes for one key and returns HTTP 204. |
| `health(rag: RagService=Depends(get_rag))` | 82–84 | `GET /health` reports `ok` and the configured provider. The request can initialize a service, but does not test an embedding, run Qwen or verify an external account. |

## 4. Service, ingestion and retrieval

### [rag_core/config.py](../rag_core/config.py)

`ROOT` points to the project root. The defaults name MiniLM and a proposed NVIDIA model. See the [README](../README.md) for configuration values.

| Definition | Lines | Role |
|---|---:|---|
| `class RagError(Exception)` | 15–20 | A service exception exposing `status_code`, `code` and `detail`. The API turns these into a stable error response. |
| `RagError.__init__(self, status_code, code, detail)` | 16–20 | Stores those three fields and initializes the parent exception with the safe detail. |
| `class Settings` | 24–142 | A frozen dataclass carrying `db`, `model`, `top_k`, `min_score`, `provider`, `llm`, API base, hidden key and preload flag. The embedding model and the answering model are independent. |
| `Settings.chunk_profile(self)` | 55–56 | Identifies the chunking configuration used to build the index. |
| `Settings.max_bytes(self)` | 59–60 | Converts the configured MiB limit into a byte count. Zero disables the limit. |
| `Settings.read(cls, db_path)` | 63–142 | Class method that reads configuration, resolves the database path, accepts 1–12 results and finite thresholds from 0 to 1, and validates the provider name. A supplied database path takes precedence. Invalid retrieval values or an unknown provider raise 422. |

### [rag_core/__init__.py](../rag_core/__init__.py)

The package exports `RagService`, `RagError` and `MAX_BYTES`. This file coordinates the work. It is a useful starting point when debugging a request.

| Definition | Lines | Role |
|---|---:|---|
| `operation(name)` | 32–45 | A context manager. Code inside `with operation(...)` runs at `yield`. It logs completion or failure, preserves domain errors and maps specified storage, file and conversion errors to `index_error` (503). |
| `class RagService` | 48–337 | The synchronous interface shared by FastAPI and direct Python callers. It owns one configuration, encoder and index. |
| `RagService.__init__(self, db_path=None)` | 49–57 | Reads settings and opens or initializes the database. The encoder is constructed without loading weights. |
| `RagService.ingest(self, filename: str, data: bytes, content_type: str \| None=None)` | 59–78 | Validates argument types and the optional upload size limit. Converts parser failures to `invalid_pdf` (400), encodes the passages in page order and calls `Index.add`. Oversized uploads raise `too_large` (413). No index write occurs if encoding fails. |
| `RagService.list_documents(self)` | 80–82 | Returns a list of document records. Each contains `document_id`, `filename`, `pages`, `chunks` and `status`. |
| `RagService.list_chunks(self, document_id: str)` | 84–89 | Returns the document's indexed passages, raising `not_found` if none exist. Successful ingestion guarantees at least one passage. |
| `RagService.delete(self, document_id: str)` | 91–96 | Returns `True` after one affected document row. If the ID was absent, raises `not_found` (404). |
| `RagService._planned(self, index, original, normalized, pages, key, previous=None)` | 98–129 | Keep all rewrites upstream of verification and rerank against the original. |
| `RagService._search(self, index, original, normalized, pages, key)` | 131–184 | One retrieval per independent request. Interleave ranks for the joint answer. |
| `RagService._partial(self, index, parts, lists)` | 186–196 | Return citations for supported clauses and identify missing parts. |
| `RagService._lane(self, key)` | 198–199 | Selects a lock to coordinate requests sharing a browser key or temporary session. |
| `RagService.history(self, memory_id, filters=None)` | 201–208 | Resolves the search scope and strips internal subjects before returning saved turns. |
| `RagService.clear_memory(self, memory_id)` | 210–214 | Serializes a clear operation with this browser's requests. |
| `RagService.ask(self, question: str, conversation_id: str \| None=None, filters=None, *, memory_id=None)` | 216–271 | Validates input, resolves prior context, routes the question, checks citations and saves the turn. |
| `RagService._invalidated(session)` | 274–277 | Returns an unsupported answer without citations after a concurrent library change. |
| `RagService._answered(self, index, question, session_key, decision)` | 279–289 | Checks the cache using the resolved wording and returns a pending key on a miss. |
| `RagService._overview(self, index, decision, pages, tokenizer)` | 291–317 | Builds summaries or compares subjects using separate sets of scoped evidence. |
| `RagService._uncached(self, index, question, key, decision)` | 319–337 | Routes scoped questions to section lookup, overview or ranked retrieval. |

### [rag_core/ingest.py](../rag_core/ingest.py)

Documents are parsed in memory with pypdf. File size, page and character limits default to zero, which disables them. The library has no document-count cap. Large PDF uploads are still constrained by available RAM, disk space and processing time.

| Definition | Lines | Role |
|---|---:|---|
| `class InvalidPDF(ValueError)` | 14–15 | A `ValueError` subclass that distinguishes invalid input from storage failures. It inherits its constructor. |
| `extract(name, mime, data, *, max_pages=0, max_chars=0, size=200, overlap=30, model=DEFAULT_MODEL, details=None, scans=None, parents=None, parent_size=800)` | 18–134 | Routes PDFs page by page, plain text directly and standalone images through OCR. Keeps physical page and scan metadata aligned with chunk IDs. |
| `extract.append_text(page, body, metadata=None)` | 27–44 | Keep native, agreed and review-only text in separate chunks. |
| `extract.append_scan(page, result)` | 46–51 | Groups neighboring lines by agreement so uncertain text cannot enter a searchable passage. |

### [rag_core/embeddings.py](../rag_core/embeddings.py)

MiniLM maps text to a normalized vector. Query and document vectors must occupy the same coordinate system.

| Definition | Lines | Role |
|---|---:|---|
| `class Encoder` | 10–41 | Holds the model name, the lazily loaded Sentence Transformer and a per-instance lock. |
| `Encoder.__init__(self, name)` | 11–14 | Sets `model` to `None`. This keeps list and delete calls independent of model-loading latency. |
| `Encoder.encode(self, texts)` | 16–41 | Resolves a local directory or cached snapshot, loads on CPU with local files only, disables remote code and token use, then encodes a list to a normalized NumPy matrix. Rejects invalid dimensions, a wrong row count, non-finite values or zero vectors. Reports `embedding_error` (503) on failure. |

### [rag_core/index_store.py](../rag_core/index_store.py)

SQLite is both the metadata store and the vector store. `documents` has one row per upload. `passages` stores a document foreign key, physical page, text and vector bytes under an auto-incremented `chunk_id`.

| Definition | Lines | Role |
|---|---:|---|
| `class IndexFailure(Exception)` | 13–14 | Signals incompatible models or unusable vector data. `operation` translates this exception to a service error. |
| `class Index` | 17–364 | A small exact-search store. Instances retain a database path and embedding model identifier, opening connections per operation. |
| `Index.__init__(self, path, model, profile='structure-v2:800:200:30')` | 18–88 | Creates the relational and FTS5 indexes. Initializes trigger-based synchronization, backfills keyword search and retains existing documents. |
| `Index.version(self)` | 90–92 | Reads the SQLite change token for cache invalidation across service instances. |
| `Index.scoped(self, scope)` | 94–99 | Copies the index handle with a request-local scope without changing the shared service. |
| `Index.body(self)` | 102–103 | Chooses original or heading-clipped text in scoped SELECT queries. |
| `Index.lexical(self, question, limit)` | 105–121 | Uses literal terms, Porter stemming and BM25 to find keyword candidates with document and page metadata. |
| `Index.expand_parents(self, hits)` | 123–181 | Expand only final ranked children, once per parent and in first-hit order. |
| `Index.contextual(self, rows)` | 183–193 | Adds short metadata to temporary reranker input only. |
| `Index.neighbors(self, rows)` | 195–211 | One adjacent chunk each way, same document, physical page and heading. |
| `Index.connect(self)` | 213–218 | Opens a connection with named rows and foreign keys enabled. SQLite needs the foreign-key setting on every connection for cascading deletes. |
| `Index.check_compatible(self, transaction=None)` | 220–234 | Rejects old or mismatched chunk profiles and embedding models on search and insertion. Prevents mixed libraries. |
| `Index.add(self, filename, pages, passages, vectors, details=None, scans=None, parents=None)` | 236–270 | Allocates a UUID, begins an immediate transaction and rejects mixed embedding models. Inserts the document and little-endian float32 vectors together. `zip(..., strict=True)` catches unequal passage and vector counts. Exceptions roll back the transaction. |
| `Index._insert_parents(db, document_id, parents)` | 273–280 | Writes parent context and associates it with the searchable child passages. |
| `Index.documents(self)` | 282–285 | Reads metadata in insertion order and reports every committed record as `indexed`. There is no pending queue. |
| `Index.chunks(self, doc_id)` | 287–303 | Fetches one document's chunk ID, page and text in chunk order. Vector bytes stay on the server. |
| `Index.delete(self, doc_id)` | 305–307 | Deletes the parent by ID and returns the row count. `ON DELETE CASCADE` removes its passages and embeddings in the same transaction. |
| `Index.uses_ocr(self, sources)` | 309–313 | Mark OCR citations without changing the public source fields. |
| `Index.still_indexed(self, sources)` | 315–324 | Checks chunk, document, filename and page together in a fresh read snapshot after generation. |
| `Index.text_pages(self)` | 326–337 | Reads indexed text from the current model index and groups chunks by document and physical page. |
| `Index.search(self, query, top_k, threshold)` | 339–364 | Joins documents and passages. For each row it checks the model, reads the float32 vector, checks its norm and takes a dot product. It filters at `min_score`, sorts descending and returns up to `top_k` hits. Equal scores preserve chunk order. The full scan trades speed at scale for transparent ranking. |

## 5. Answer selection and local inference

### [rag_core/answers.py](../rag_core/answers.py)

Exact list questions can use indexed heading lookup before embedding. Other questions use the configured dense or hybrid path. `UNKNOWN` is the no-answer sentence. `STOP`, `TIME` and `NUMBER` support the English rules. `PROVIDERS` and `SYSTEM` define the hosted endpoints and selection instructions.

| Definition | Lines | Role |
|---|---:|---|
| `_completion(settings, system, context, failure)` | 33–65 | POST one chat completion and return the raw message content. |
| `hosted(settings, question, items)` | 68–84 | For an explicitly selected provider, sends the question and numbered candidate texts using HTTPX. The requested JSON has one `ids` array with up to five zero-based integers. Rejects malformed or out-of-range selections, removes duplicates and maps provider failures to 502. A valid ID proves the quote exists. The hosted path relies on the provider for relevance and does not rerun the local English gate. |
| `generate(settings, question, items)` | 95–104 | Requests a generated answer and checks the returned evidence references. |
| `cited_ids(text, count)` | 107–114 | Inline [n] references that point at a provided passage, in order. |
| `answer(settings, question, hits, reranker=None)` | 117–193 | Dispatches to extraction, local selection or hosted selection. No candidates or no selected IDs yields the unknown sentence and an empty list. Otherwise it builds one line per stored quote, adds `[document, p. page]` and deduplicates the source records. A source includes `document`, `document_id`, `page` and `chunk_id`. |
| `section_query(question)` | 203–211 | Normalizes short requests into a heading candidate while retaining meaningful modifiers such as non. |
| `section_answer(target, pages)` | 214–271 | Joins overlapping page chunks and returns the matching list with source IDs, or yields control to vector search. |
| `excerpt_answer(items, mode)` | 274–284 | Render only validated, verbatim evidence for comparisons and overviews. |

### [rag_core/local_qwen.py](../rag_core/local_qwen.py)

Qwen is a selector. It receives a short numbered list and generates positions. The application remains responsible for rendering every claim and citation.

| Definition | Lines | Role |
|---|---:|---|
| `_model(path)` | 21–23 | Caches one loaded model/tokenizer pair by path with `lru_cache(maxsize=1)`. The CLI preloads the model unless disabled. Direct service calls load it on first use. Changing the file at the same path requires restarting to clear the cached instance. |
| `warm_model(model_path)` | 26–30 | Loads the same local Qwen cache under the generation lock to avoid duplicate initialization. |
| `_generate(path, question, quotes)` | 33–53 | Serializes access with a lock and disables gradient work. Builds the prompt, rejects inputs over 1,024 tokens, generates greedily for up to three tokens per candidate plus one and requires an end-of-sequence token. Returns the decoded selection text. |
| `_validate(reply, candidates, question, items, approved=None)` | 56–68 | Accepts one to five comma-separated positions, converts one-based positions to zero-based candidate indices and maps those to evidence IDs. It runs `offline` on just those sentences. Every question part must be covered and every selected sentence used. A verified alternative can change the order or choice of sentences. |
| `select(model_path, question, items, required, semantic=False)` | 71–104 | Receives the extractive IDs as `required`. If empty it abstains before inference. It ranks sentences by term overlap, retains the required evidence and fills up to five candidate slots. It uses the extractive result for invalid paths, suspicious delimiters, excessive text, generation errors or rejected selections. |
| `rewrite(model_path, question, spelling, abbreviations)` | 107–134 | Decode a short query plan locally under the same lock as evidence selection. |
| `parse_rewrite(reply, question, spelling)` | 137–152 | Project model lines into a bounded plan. Reject prose and malformed requests. |

### [rag_core/_qwen_weights.py](../rag_core/_qwen_weights.py)

This is a narrow data reader for the checkpoint specified in the README. It supports one known file layout. The CLI and reader check compatibility. A matching digest cannot establish the original publisher.

| Definition | Lines | Role |
|---|---:|---|
| `_decode(b, kind)` | 18–44 | Expands batches of packed weights. FP32 is read directly. Q8_0 applies a scale to signed bytes, Q5_0 combines a bit field with low nibbles, and Q6_K and Q4_K use group scales. The resulting float32 values feed PyTorch. This conversion concerns language-model weights, separate from SQLite's MiniLM vectors. |
| `_header(data)` | 47–72 | Parses the verified GGUF byte stream. Builds metadata and a tensor directory with reversed shape order, type and relative offset. Rounds the data start up to a 32-byte boundary. |
| `_header.number(fmt)` | 50–51 | Uses `struct` to read one little-endian numeric field from the shared stream. |
| `_header.string()` | 53–54 | Reads a 64-bit length and decodes that many bytes as UTF-8. |
| `_header.value(t)` | 56–62 | Dispatches supported metadata types. Arrays read a type and length, then call `value` recursively. |
| `_name(key)` | 75–86 | Maps GGUF keys into the parameter names used by the installed Qwen2 implementation. For example, `blk.0.attn_q.weight` maps to `model.layers.0.self_attn.q_proj.weight`. |
| `load(path)` | 89–126 | Requires the pinned size and SHA-256 digest. Reads metadata, constructs the tokenizer and Qwen2 model using the installed Transformers classes, verifies tensor names and shapes, and copies decoded weights in bounded batches. Rejects incomplete checkpoints. Returns the evaluated CPU model and tokenizer. |

## 6. Tests and what they prove

### [tests/test_workflow.py](../tests/test_workflow.py)

Start here to see how `TestClient` exercises real inference without listening on a TCP port. Pytest parameterization runs the same workflow in two modes.

| Definition | Lines | Role |
|---|---:|---|
| `ask(client, question, expected)` | 30–47 | Posts a question with a known conversation ID, checks the response fields and expected source pairs, then fetches each cited chunk. It checks the expected fact and that the answer line comes from that passage. |
| `test_policy_workflow(tmp_path, mode, monkeypatch)` | 51–128 | Uses a temporary database, exercises invalid input followed by three valid uploads, and checks questions, citation previews, delete, SQLite cleanup and reopening. The offline run adds harder negatives. The local run requires `QWEN_TEST_FILE` and verifies that at least one model selection was genuinely accepted. |
| `test_policy_workflow.observe(*args)` | 64–67 | Wraps the real validator, records acceptance and passes the original result back unchanged. This prevents a run where every answer used fallback from masquerading as a successful Qwen evaluation. |

### [tests/test_handoff.py](../tests/test_handoff.py)

This sequence changes the contents of the library while asking the same questions. It tests whether the answer depends on the documents actually present.

| Definition | Lines | Role |
|---|---:|---|
| `test_handoff_api(tmp_path)` | 20–98 | Starts empty, adds two policies, checks the missing expense deadline, then adds expenses and verifies the loan-plus-deadline answer. Deletes equipment, checks the combined question again and verifies surviving and missing chunks with a fresh service. |
| `test_grounding_edges(question, text, expected)` | 107–117 | Checks that a price cannot answer a time question and that amounts stay attached across wrapped lines and a chunk boundary. |

### [tests/test_grounding.py](../tests/test_grounding.py)

These tests isolate the sentence rules by supplying candidate passages directly. An embedding failure cannot obscure the reason for a bad selection.

| Definition | Lines | Role |
|---|---:|---|
| `test_question_type(filename, question, want)` | 20–29 | Extracts real sample pages and checks six questions about count, location and time. It distinguishes deadlines and floor numbers from object counts. |
| `test_counted_object(line, expected)` | 38–43 | Uses four short statements to distinguish a number of laptops from the number of weeks or a floor number. |

### [tests/test_regression.py](../tests/test_regression.py)

These checks use small fixtures and deliberate failures. `service` replaces the encoder with a fixed-vector lambda for storage tests. It is unsuitable for judging semantic search.

| Definition | Lines | Role |
|---|---:|---|
| `blank(pages, encrypted=False, add_text=False)` | 21–31 | Builds a PDF in memory with a chosen number of blank pages, optional real text and optional fixture encryption. |
| `service(tmp_path)` | 35–40 | Pytest fixture that creates an isolated service in offline mode. Its lambda returns one `[1.0, 0.0]` row per input text. |
| `client(service)` | 44–46 | Fixture that injects that service into `create_app` and yields a TestClient within a context manager. |
| `test_validation_and_recovery(client, name, data, kind)` | 56–60 | Sends nine invalid PDF cases. Each must leave the library empty and allow a later valid upload. |
| `test_limits_and_schema(client)` | 63–69 | Checks the no-limit default, 422 for invalid payloads and the `/ask` alias on an empty index. |
| `test_duplicate_names_and_physical_page(client)` | 72–80 | Uploads two same-named files with a leading blank page, deletes one and verifies the other ID still cites page 2. |
| `test_overlap_and_sentences()` | 83–94 | Checks the frozen legacy splitter for word coverage and maximum window size for 400 lengths, exact overlap in a punctuation-free example and the boundary before a price. |
| `test_store_corruption_and_atomicity(service)` | 97–107 | Induces mismatched row counts to verify rollback, then replaces embeddings with zeros and expects `index_error`. |
| `test_delete_during_selection(service)` | 110–118 | Simulates another writer deleting the selected document before the response. The final source check must suppress stale evidence. |
| `test_delete_during_selection.concurrent_delete(*args)` | 112–116 | Obtains a real selection, deletes the document through a second service and returns the now-stale result to the first service. |
| `test_verified_selection_and_fallback(tmp_path)` | 121–141 | Supplies invalid model replies, a valid reversed selection and an exception. Checks fallback, reordering, and that a partially supported question avoids generation. |
| `test_ui_contract(client)` | 144–149 | Checks HTML, local assets, a sample, the API schema and 404s for unserved paths. Actual browser interactions are recorded separately in the QA report. |
| `test_list_sections(service, question, want, avoid)` | 159–171 | Checks exact heading selection in both directions, overlap, source IDs, deletion and avoidance of unnecessary model inference. |
| `test_modifier_mismatch(line, question)` | 178–180 | Rejects plain sentences with the opposite functional or non-functional modifier. |
| `test_model_configuration(tmp_path, monkeypatch)` | 183–220 | Uses a temporary configuration and a mocked client to check provider routing, overrides, key handling and invalid URLs. |
| `test_alternate_requests(service, question)` | 228–235 | Checks that spelling and phrasing variants return identical cited results for a hyphenated list. |
| `test_general_wording(service)` | 238–250 | Checks unrelated vocabulary, two documents with the same heading, a mistyped price query, an unknown and a greeting. |
| `test_ambiguous_terms(service)` | 253–257 | Ensures a typo with two equally close corrections cannot silently select either fact. |
| `test_greetings(client, greeting)` | 261–264 | Exercises short and stretched greetings via FastAPI and checks for usage help, no citations and a stable conversation ID. |
| `test_greeting_with_question(service)` | 267–275 | Checks that a greeting leaves the question intact, that spelling repair respects equivalent word forms and that an unrelated longer word does not trigger a greeting. |
| `test_long_pdf_and_optional_limits(client, service, monkeypatch)` | 278–303 | Checks long uploads, physical page numbering, optional limits, cleanup and invalid configuration. |
| `test_large_and_multiple_pdfs(client, service, monkeypatch, tmp_path)` | 306–321 | Verifies that an upload larger than 10 MiB and further documents can be indexed with default settings. |

### [tests/test_delivery.py](../tests/test_delivery.py)

These checks connect the packaged instructions to the behavior a reviewer will see.

| Definition | Lines | Role |
|---|---:|---|
| `test_documentation_links_and_config()` | 18–33 | Checks local links, checkpoint digest, no-answer text, configuration names and required OpenAPI routes. |
| `test_readme_api_examples(tmp_path)` | 36–54 | Parses the three README JSON examples and compares them against a real MiniLM workflow. Only the random document ID is substituted. |
| `test_service_errors_are_safe(tmp_path, failure)` | 58–75 | Triggers an unavailable encoder and a missing database directory. Checks the 503 codes, absence of private paths in the response and an empty library after failed embedding. |

## 7. Follow the browser and the rest of the package

### Browser actions

[app/static/index.html](../app/static/index.html) supplies the document library, file picker, question composer, chat log, preview dialog and inline illustrations. [app/static/styles.css](../app/static/styles.css) handles layout, focus, scrolling, the narrow-screen drawer and reduced motion. [app/static/app.js](../app/static/app.js) connects those controls to the API.

| Action | JavaScript to follow | Observable result |
|---|---|---|
| Open the workspace | `start`, `modeLabel`, `sync`, `render` | Reads health and documents. Shows the configured mode and enables prompts appropriate to the filenames present. |
| Upload files | Picker and drag/drop handlers, `upload`, `lock`, `notify` | Sends one multipart request per file. Sample loading fetches local PDF bytes first. It reports errors and retains the successful uploads. |
| Ask a question | Form submit and key handlers, `ask`, `bottom` | Posts JSON, keeps the returned conversation ID and creates one button per source. Enter submits. Shift+Enter inserts a line break. |
| Open a new chat | `reset`, `rememberView` | Starts a blank thread with the same private memory key. |
| Resume a thread | `refreshHistory`, `renderHistory`, `showChat` | Loads chats for the active filters and rebuilds source buttons. |
| Clear memory | `memoryRequest`, `reset` | Deletes the browser key's chats across scopes after confirmation. |
| Inspect a source | `preview`, `dialog` | Fetches indexed passages, finds the cited chunk and highlights it. This view displays extracted text. |
| Remove a file | `confirmDelete`, `render`, `reset` | Deleting a document clears all saved chats for the library and refreshes the displayed list. |
| Navigate on mobile | `drawer`, resize and keyboard handlers | Moves focus into the library. Tab cycles inside it. Escape closes a dialog first, then the drawer. |
| Build the page safely | `$`, `el`, `icon`, `button`, `request` | Locates nodes, builds controls, inserts text with `textContent` and turns unsuccessful HTTP responses into visible errors. |

### Other files

- [requirements-core.txt](../requirements-core.txt) pins the parser, spelling matcher, configuration loader, numerical, model and HTTP client packages. [requirements.txt](../requirements.txt) includes those pins plus FastAPI, Uvicorn, multipart support and pytest. There is no frontend build step.
- [.env.example](../.env.example) shows the per-project settings. Copy it to `.env`, choose an answering provider and restart the service. Process variables override file values.
- [.gitignore](../.gitignore) excludes runtime databases, model files, environments, caches, secrets files and build artifacts from normal Git tracking. The release ZIP is assembled from an explicit file list.
- [travel.pdf](../samples/travel.pdf), [expenses.pdf](../samples/expenses.pdf) and [equipment.pdf](../samples/equipment.pdf) are fictional policies. Use [questions.md](../samples/questions.md) for expected results and page numbers.
- [README.md](../README.md) explains launch commands and API examples. [architecture.md](architecture.md) explains the design choices. [QA.md](QA.md) separates actual model runs, failure simulations and untested paths. This walkthrough explains how the implementation connects them.
- [desktop.png](desktop.png), [mobile.png](mobile.png), [answer.png](answer.png), [preview.png](preview.png) and [local-qwen.png](local-qwen.png) show the interface, source preview and local-model result. They are documentation assets and are never indexed by the app.

## 8. Debug a wrong or missing answer

| Symptom | First inspection | What to look for |
|---|---|---|
| A valid-looking PDF fails | `extract`, then the upload response | Empty text, encryption, size, type or page limits. Windows automatically reads scanned pages when available. |
| A fact disappears | Preview the document, then inspect `Index.search` | If the words are absent from the preview, investigate extraction. If present, check retrieval rank, threshold and model compatibility. |
| A relevant passage was retrieved but no answer appeared | `evidence`, then `offline` | The page may mention the topic without supplying the requested amount, place or deadline. A paraphrase may also fail literal term matching. |
| A correct answer appears in local mode | `local_qwen._validate` and `test_policy_workflow.observe` | Check whether Qwen selected the text or the service used fallback. Output quality alone cannot distinguish them. |
| An error replaces the answer | `operation` and the FastAPI exception handlers | 400/413/422 indicate input problems, 409 a library requiring re-indexing, 404 a missing record, 503 an index or embedding failure and 502 a hosted provider failure. HTTP 200 with empty sources is an abstention. |

**A short explanation for a live demo.** “I keep each passage on one physical page. MiniLM scores semantic similarity. BM25 finds terms. We combine the ranks and use a local cross-encoder to reorder the shortlist. The service then checks the evidence needed for each part of the question. In local LLM mode, Qwen can select supporting sentences, and Python verifies that selection before displaying stored quotes with page references. I can inspect the passage, remove its document and repeat the question to demonstrate that the source really mattered.”


## 9. Token chunking, hybrid retrieval and evaluation references

### [evaluation/__init__.py](../evaluation/__init__.py)

Package marker for the isolated comparison tools.

### [evaluation/legacy.py](../evaluation/legacy.py)

| Definition | Lines | Role |
|---|---:|---|
| `chunks(text, size=110, overlap=20)` | 5–26 | Yields only the text of the token windows for callers that do not need their metadata. |

### [evaluation/run.py](../evaluation/run.py)

| Definition | Lines | Role |
|---|---:|---|
| `index_samples(rag, legacy)` | 22–33 | Ingests the labeled fictional corpus using either the original word splitter or a configured token profile. |
| `evaluate(rag, question, expected)` | 36–90 | Runs the actual service and checks expected facts, complete evidence sentences, source IDs, ranks and pages. |
| `evaluate.timed(*args)` | 39–43 | Times the real retrieval function including the preceding normalization and query encoding, excluding answer selection. |
| `summarize(rows)` | 93–108 | Aggregates rates across known questions separately from abstention accuracy, and measures latency across all cases. |
| `main()` | 111–150 | Parses the local checkpoint and output path and measures the same labeled cases under all three modes. |

### [rag_core/chunking.py](../rag_core/chunking.py)

| Definition | Lines | Role |
|---|---:|---|
| `load_tokenizer(model)` | 16–39 | Resolves a local tokenizer and subtracts special tokens from the smallest known model limit. Caches the result. |
| `validate(model, size, overlap)` | 42–46 | Confirms that the configured overlap and token budget fit the embedding model before indexing. |
| `class Child` | 50–53 | Represents a searchable passage within a parent. |
| `class Parent` | 57–61 | Groups child passages with their surrounding source text. |
| `heading(line)` | 72–89 | Infers numbered or short title lines while skipping obvious running headers and punctuation. |
| `sections(text)` | 92–120 | Hard section cuts precede packing, including headings followed by lists. |
| `_units(lo, hi, levels, limit)` | 123–135 | Descend only into oversized blocks. Return the ends of indivisible units. |
| `_windows(text, tokenizer, limit, overlap=0)` | 138–192 | Pack recursive paragraph, list, sentence, word and token units into spans. |
| `page_parents(text, size=200, overlap=30, model=DEFAULT_MODEL, parent_size=800)` | 195–203 | Splits a page at structural boundaries and recursively partitions oversized sections. |
| `page_chunks(text, size, overlap, model, parent_size=800)` | 206–209 | Exposes the child passages for callers that only need searchable text. |
| `chunks(text, size=200, overlap=30, model=DEFAULT_MODEL, parent_size=800)` | 212–214 | Yields only the text of the token windows for callers that do not need their metadata. |

### [rag_core/retrieval.py](../rag_core/retrieval.py)

Compatibility imports for `Reranker`, `fuse` and `retrieve`. See the retrieval modules in section 10.

### [tests/test_retrieval.py](../tests/test_retrieval.py)

| Definition | Lines | Role |
|---|---:|---|
| `test_fusion()` | 16–21 | Checks one vote per list, stable ordering, ties, empty rankings and overlap between search channels. |
| `test_backfill_and_delete(tmp_path)` | 24–43 | Simulates adding FTS5 to an older index and confirms that cascaded deletion clears keyword matches. |
| `test_hybrid_rescue_and_order(tmp_path)` | 46–65 | Makes an exact keyword match fail the dense cutoff, verifies that fusion recovers it and checks reranking. |
| `test_rank_fallback(tmp_path)` | 68–78 | Checks absent model and invalid scores while preserving the fused order. |
| `test_definition_quality()` | 81–88 | Rejects headings, question echoes and indirect mentions as definitions. |
| `test_settings(monkeypatch)` | 91–98 | Checks retrieval configuration, disabled reranking and invalid modes. |
| `test_real_cross_encoder()` | 102–108 | Requires a real cached cross-encoder to promote a clear definition over decoys. |
| `test_paraphrases(tmp_path, question)` | 115–124 | Exercises five different requests for the same cited definition. |
| `test_rewrite_safety(tmp_path)` | 127–137 | Checks that near-spellings and changed qualifiers do not turn into supported statements. |

### [tests/test_tokens.py](../tests/test_tokens.py)

| Definition | Lines | Role |
|---|---:|---|
| `ids(text)` | 21–22 | Counts content tokens with the actual MiniLM tokenizer and omits the special tokens. |
| `test_budget_overlap_and_boundaries(size, overlap)` | 26–45 | Verifies size, overlap, metadata counts, page isolation and model limits across all three profiles. |
| `test_rule_integrity_and_fallback()` | 48–61 | Covers short pages, currency, dates, long sentences and token-level splitting without spaces. |
| `test_config_validation(monkeypatch, key, value)` | 68–72 | Checks invalid chunk, overlap, retrieval depth and score settings. |
| `test_metadata_and_incompatibility(tmp_path, monkeypatch)` | 75–104 | Checks persisted source metadata, mismatched profiles, legacy indexes, source integrity and deletion. |
| `test_model_failures_and_untrusted_text(tmp_path)` | 107–127 | Checks provider failures, untrusted instructions, unsupported questions and invalid hosted IDs. |
| `test_semantic_policy_api(tmp_path)` | 130–150 | Uses real local embedding and reranking weights to exercise policy paraphrases, near misses and source pages through FastAPI. |
| `test_missing_qualifier()` | 153–159 | Ensures even a high semantic score cannot override a missing qualifier in a near-identical phrase. |

See [benchmark methods and results](evaluation.md), [labels](../evaluation/labels.json), [baseline](../evaluation/before.json) and [all four runs](../evaluation/results.json). The longer [fieldwork](../samples/fieldwork.pdf) and [archive](../samples/archives.pdf) policies force multiple chunks per page.


### [rag_core/cache.py](../rag_core/cache.py)

| Definition | Lines | Role |
|---|---:|---|
| `redis_command(port, *parts)` | 18–36 | Minimal bounded RESP2 transport for GET, SET EX and DEL on loopback. |
| `class AnswerCache` | 39–138 | Stores session-scoped exact answers and protects concurrent requests using striped locks. |
| `AnswerCache.__init__(self, settings)` | 41–51 | Initializes the per-process signing secret, memory mirror, TTL, small topic store and locks. |
| `AnswerCache.key(self, *fields)` | 53–55 | Hashes the settings, scope, session, library change token and resolved question into opaque cache identifiers. |
| `AnswerCache.remote(self, *args)` | 57–65 | Skips disabled Redis. On a transport error, uses memory and waits 15 seconds before trying Redis again. |
| `AnswerCache.get(self, key)` | 67–82 | Checks local expiry and the Redis message signature before restoring answer text, references and mode. |
| `AnswerCache.put(self, key, answer, refs, mode)` | 84–96 | Serializes only bounded responses, evicts the oldest entry and optionally writes to Redis with an expiry. |
| `AnswerCache.recent(self, key)` | 98–101 | Reads temporary conversation context for a client without a persistent memory key. |
| `AnswerCache.remember(self, key, turn)` | 103–112 | Retains a bounded, short-lived window of recent turns for a session. |
| `AnswerCache.transformation(self, key, build)` | 114–130 | Cache immutable plans separately. The caller holds the session's query lock. |
| `AnswerCache.clear(self)` | 132–138 | Invalidates topics, local answers and only this instance's Redis entries after mutations. |

### [rag_core/ocr.py](../rag_core/ocr.py)

| Definition | Lines | Role |
|---|---:|---|
| `_read(image)` | 18–37 | Runs the installed Windows OCR engine on one temporary, size-bounded PNG and reads word boxes. |
| `recognize(image)` | 40–57 | Compares readings at two scales and marks agreed lines eligible for search. |
| `substantial_image(data, number)` | 60–67 | Ignore tiny decorations on pages with usable native text. |
| `image_scan(data, suffix, mime)` | 70–80 | Checks file type, frames and pixel limits and applies EXIF orientation. |
| `scan_page(data, number, native)` | 83–101 | Render the physical page once. Remove lines already present as native text. |

### [rag_core/scope.py](../rag_core/scope.py)

| Definition | Lines | Role |
|---|---:|---|
| `class Scope` | 10–56 | Holds the immutable document, physical page and heading restrictions for a request. |
| `Scope.__post_init__(self)` | 17–26 | Rejects invalid field types, blank names and reversed ranges. |
| `Scope.sql(self)` | 28–41 | Builds parameterized constraints shared by dense, BM25 and citation checks. Excludes preview-only scans. |
| `Scope.clip(self, body, title)` | 43–56 | Keeps lines under the selected heading within a multi-section chunk. |
| `resolve(question, filters, index)` | 65–93 | Intersects the explicit directive with API filters and resolves unique filenames to IDs. |

### [tests/test_scope_cache.py](../tests/test_scope_cache.py)

| Definition | Lines | Role |
|---|---:|---|
| `rag(tmp_path)` | 17–22 | Supplies an isolated index and fixed vectors to separate logic from model quality. |
| `add(rag, name='one.pdf', amount=10)` | 25–29 | Creates a two-page fictional fixture with a controlled amount and headings. |
| `test_conflicting_documents(rag)` | 32–38 | Exposes both citations when the same rule gives different amounts. |
| `test_missing_subject(rag)` | 41–45 | Guards against selecting a different product with a high cross-encoder score. |
| `test_partial_and_instruction(rag)` | 48–53 | Requires an explicit unsupported part and suppresses a malicious evidence line. |
| `test_scoped_http(rag, retrieval)` | 57–79 | Runs both retrieval modes through document, page, duplicate and section constraints. |
| `test_section_clipping(rag)` | 82–86 | Checks scoped text isolation when two headings share one short chunk. |
| `test_parent_scope(rag)` | 89–98 | Verifies that adjacent context stays within one page. |
| `test_windows_scans(rag)` | 101–149 | Runs real Windows OCR on fictional scans, EXIF rotation and a mixed PDF, then checks deletion. |
| `test_outage_and_cooldown(rag)` | 152–165 | Simulates rate limiting and verifies the bounded fallback and cooldown. |
| `test_cache_workflow(rag)` | 168–190 | Checks HTTP cache hits without retrieval, isolation and cross-service invalidation. |
| `test_cache_single_flight_and_expiry(rag)` | 193–205 | Confirms concurrent repeats share a single search and an expired answer is recomputed. |
| `test_redis_adapter_offline(rag)` | 208–237 | Checks expiry commands, signature verification, fallback and scoped deletion with simulated Redis. |
| `test_redis_adapter_offline.simulated(port, cmd, key, *args)` | 212–221 | Simulates the Redis command contract with a dictionary. Does not connect to Redis. |
| `test_redis_protocol()` | 240–252 | Checks RESP2 bytes, loopback and malformed responses with a simulated socket. |
| `test_config(tmp_path, monkeypatch, key, value)` | 257–261 | Rejects invalid cache settings before opening the library. |
| `test_topic_version(rag)` | 264–273 | Checks that follow-ups resolve only in a compatible scope while the document remains indexed. |
| `test_protect_known_word(rag)` | 276–279 | Checks that a known tokenizer word is never rewritten into a different transposition. |
| `test_previous_library_and_cache_off(rag, monkeypatch)` | 282–303 | Simulate a prior token index, reopen it and confirm its content is unchanged. |
| `test_native_routing(rag)` | 306–321 | Native PDF and UTF-8 input must not start the OCR subprocess. |
| `test_disagreement_is_preview_only(rag)` | 324–338 | A second reading with a different amount cannot become cited evidence. |
| `test_query_cache_before_llm(rag)` | 341–363 | Exact hits skip planning. Plan hits survive eviction of just the final answer. |
| `test_query_strategies_and_fusion(rag)` | 366–388 | Original and safe variants enter search. The original governs ranking and support. |
| `test_query_constraints(original, variant)` | 401–404 | Changing constraints must invalidate model search suggestions. |
| `test_scoped_glossary_and_compound(rag)` | 407–426 | Reject competing definitions and unsupported generated subquestions. |
| `test_parse_local_plan()` | 429–439 | Only independent, question-shaped model lines can enter plan validation. |
| `test_scoped_expansion_and_original(rag)` | 442–459 | Only the indexed long form can bridge the original acronym and its evidence. |
| `test_planning_config(monkeypatch, tmp_path)` | 462–474 | Use weak mode with the local provider, reject invalid settings and allow overrides. |

### [evaluation/query_modes.py](../evaluation/query_modes.py)

| Definition | Lines | Role |
|---|---:|---|
| `measure(rag, question, expected)` | 40–71 | Times a complete uncached request and checks the expected factual text, source page and cited chunk. |
| `measure.timed(*args)` | 44–49 | Times real Qwen query generation while preserving the original return value and errors. |
| `main()` | 74–104 | Parses the local checkpoint and output path and measures the same labeled cases under all three modes. |

### [rag_core/understanding.py](../rag_core/understanding.py)

| Definition | Lines | Role |
|---|---:|---|
| `class QueryPlan` | 18–24 | Carries trusted query text, candidate searches, intent, protected constraints and explicit clause structure. |
| `plan(settings, original, normalized, pages)` | 27–77 | Generate a guarded structured plan or use the conservative local parse. |

## 10. Conversation memory, routing and additional tests

### [rag_core/context_validator.py](../rag_core/context_validator.py)

| Definition | Lines | Role |
|---|---:|---|
| `_source(hit, start, end)` | 8–19 | Associates evidence with the original passage used for a citation. |
| `references(source)` | 22–27 | Expand a multi-child citation without exposing internal offsets to clients. |
| `evidence(hits)` | 30–55 | Joins some broken lines, splits on punctuation and likely headings, normalizes whitespace and removes duplicate sentences within each document page. Returns `(quote, source)` pairs. The source retains the chunk ID even though the model sees only a short sentence. |
| `terms(text)` | 64–76 | Lowercases the text, removes common function words, simplifies some plurals and normalizes approval variants. Returns a set, so word order is lost. This explains both useful matches and possible false positives. |
| `counted_phrase(part)` | 89–112 | Builds a pattern for a number next to the requested object or unit. For a question about a count of claims, `14 calendar days` describes time and supplies no claim count. Returns `None` when no count is requested. |
| `has_location(quote)` | 115–119 | Removes misleading phrases such as “returning from” before testing for location cues. A travel deadline alone cannot establish where to file. |
| `conflict(ids, items)` | 122–132 | Compares numeric values when the surrounding statements are identical. |
| `direction_matches(question, quote)` | 135–137 | Checks whether evidence supports the direction of a relationship in the question. |
| `offline(question, items)` | 140–187 | Splits recognized compound questions into at most five parts. For each it requires content terms, additional information and applicable cues such as a date, amount, count, reason or location. It takes the first suitable candidate for each part and deduplicates IDs. A limited second split handles “what … and the …”. If any part fails, the entire selection is empty. |
| `semantic_support(question, items, reranker)` | 190–253 | Scores retrieved sentences for paraphrases, requiring a strong score and margin plus applicable quantity, time and qualifier checks for each clause. |
| `highlights(hits, subject='', limit=4)` | 256–275 | Select short, distinct excerpts. A scoped overview samples across pages. |

### [rag_core/conversation_manager.py](../rag_core/conversation_manager.py)

| Definition | Lines | Role |
|---|---:|---|
| `resolve_followup(question, subject)` | 18–38 | Return the standalone wording and whether to retain the previous topic. |
| `grounded_subject(question, sources, intent, mode='')` | 41–56 | Extracts a single subject from a supported question about one document. |
| `active_turns(history, session)` | 59–67 | Continue an existing thread first. A new thread starts with recent context. |
| `interpret(question, turns)` | 70–120 | Return standalone question, retained subject and optional local recall. |

### [rag_core/intent_classifier.py](../rag_core/intent_classifier.py)

| Definition | Lines | Role |
|---|---:|---|
| `classify(question)` | 18–48 | Identifies the type of question before retrieval. |

### [rag_core/memory.py](../rag_core/memory.py)

| Definition | Lines | Role |
|---|---:|---|
| `owner_key(memory_id)` | 14–17 | Validates the private key and hashes it for SQLite lookups. |
| `class ConversationStore` | 20–69 | Save recent turns only for clients supplying a private memory ID. |
| `ConversationStore.__init__(self, index)` | 23–35 | Creates the history table, lookup index and document deletion trigger. |
| `ConversationStore.history(self, owner, scope)` | 37–44 | Return newest first. Library edits never provide evidence via history. |
| `ConversationStore.append(self, owner, scope, session, version, turn)` | 46–65 | Verifies the library version before saving a turn and pruning old records. |
| `ConversationStore.clear(self, owner)` | 67–69 | Removes one key's history across all scopes. |

### [rag_core/query_decomposer.py](../rag_core/query_decomposer.py)

| Definition | Lines | Role |
|---|---:|---|
| `clauses(question)` | 10–22 | Separates explicit independent subquestions before batched embedding. |
| `comparison(question)` | 25–44 | Recognize two named sides. Leave ambiguous multi-way comparisons intact. |

### [rag_core/query_rewriter.py](../rag_core/query_rewriter.py)

| Definition | Lines | Role |
|---|---:|---|
| `definitions(question, pages)` | 20–34 | Expand only an unambiguous long form printed in the scoped documents. |
| `expand_glossary(normalized, glossary)` | 37–40 | Adds an expansion found in the scoped source text. |
| `protected(question)` | 43–46 | Records polarity, modifiers, quantities and entity-like words before comparing a candidate paraphrase. |
| `safe_variant(text, question)` | 49–62 | Only allow bounded questions with matching literal constraints and a shared subject. |
| `normalize_question(question, pages, tokenizer=None)` | 65–124 | Removes common command phrasing, then compares longer words with the active PDF vocabulary. Only limited transpositions or omitted letters with a unique nearest match are repaired. Definition framing is normalized without rewriting arbitrary nouns. |

### [rag_core/query_router.py](../rag_core/query_router.py)

| Definition | Lines | Role |
|---|---:|---|
| `class Route` | 11–14 | Carries the detected intent, subjects and optional clarification. |
| `route(question)` | 17–33 | Selects a request path and enforces the compound question limit. |
| `section_targets(question, intent)` | 36–52 | Probe the exact heading first, then a short procedure heading if applicable. |

### [rag_core/reranker.py](../rag_core/reranker.py)

| Definition | Lines | Role |
|---|---:|---|
| `class Reranker` | 11–71 | Holds the tokenizer, a cached cross-encoder and a lock for CPU inference. |
| `Reranker.__init__(self, name)` | 12–16 | Stores the selected model name, unloaded state and synchronization primitives. |
| `Reranker.load(self)` | 18–34 | Loads a one-score classifier from cached safetensors with remote code and networking disabled. |
| `Reranker.score(self, question, candidates)` | 36–42 | Tokenizes query and candidate pairs and calculates raw relevance logits under inference mode. |
| `Reranker.scores(self, question, candidates)` | 44–64 | Serializes loading and inference, checks for invalid scores and signals a safe fallback on failure. |
| `Reranker.rank(self, question, candidates)` | 66–71 | Sorts candidates by descending score or preserves the fused order when inference cannot run. |

### [rag_core/retriever.py](../rag_core/retriever.py)

| Definition | Lines | Role |
|---|---:|---|
| `fuse(*rankings, k=60)` | 4–16 | Adds reciprocal ranks per distinct passage in each list, with one-based ranks, a constant of 60 and stable ties. |
| `retrieve(index, settings, reranker, question, query, original=None)` | 19–31 | Combines lexical and semantic candidates. The original question guides the second pass before the final top-k cut. |

### [tests/test_answer_style.py](../tests/test_answer_style.py)

| Definition | Lines | Role |
|---|---:|---|
| `hit()` | 16–18 | Creates a candidate source for an answer test. |
| `hosted_cfg(**extra)` | 21–25 | Creates provider settings for isolated answer tests. |
| `stub_post(content)` | 29–34 | Replaces the hosted HTTP call with a controlled response. |
| `test_generative_success_cites_passages()` | 37–45 | Checks generative success cites passages. |
| `test_generative_model_abstention()` | 48–51 | Checks generative model abstention. |
| `test_generative_failure_falls_back_to_quotes()` | 54–60 | Checks generative failure falls back to quotes. |
| `test_generative_failure_raises_when_configured()` | 63–68 | Checks generative failure raises when configured. |
| `test_generative_answers_without_deterministic_support()` | 71–79 | Checks generative answers without deterministic support. |
| `test_generative_uncited_answer_is_rejected()` | 82–85 | Checks generative uncited answer is rejected. |
| `test_substitution_typo_reaches_retrieval(tmp_path)` | 88–104 | Checks substitution typo reaches retrieval. |
| `test_substitution_typo_reaches_retrieval.spy(rows)` | 95–97 | Records the search invoked for a misspelled question. |
| `test_health_reports_mode(tmp_path)` | 107–111 | Checks health reports mode. |

### [tests/test_conversation_memory.py](../tests/test_conversation_memory.py)

| Definition | Lines | Role |
|---|---:|---|
| `service(path)` | 18–23 | Creates an isolated library with deterministic test embeddings. |
| `rag(tmp_path)` | 27–31 | Creates an isolated library with deterministic test embeddings. |
| `test_reopen_new_chat_and_switch_threads(rag)` | 34–44 | Checks restart persistence and thread-specific follow-ups. |
| `test_memory_recall_does_not_call_models(rag)` | 47–55 | Blocks model calls and checks local question and answer recall. |
| `test_comparison_and_recap(rag)` | 58–65 | Checks two-topic comparison and recall of earlier questions. |
| `test_list_context_across_chats(rag)` | 68–74 | Resolves an ordinal and switches between requirement types. |
| `test_memory_scope_owner_and_clear(rag)` | 77–97 | Verifies key and filter isolation, invalid IDs and selective clearing. |
| `test_retention_and_library_changes(rag)` | 100–113 | Checks eviction, document addition and library-wide deletion behavior. |
| `test_unkeyed_session_does_not_persist(rag)` | 116–122 | Confirms temporary context disappears after restart. |
| `test_failed_followup_never_supplies_missing_evidence(rag)` | 125–128 | Ensures an unsupported follow-up cannot create a new fact. |

### [tests/test_parent_child.py](../tests/test_parent_child.py)

| Definition | Lines | Role |
|---|---:|---|
| `count(text)` | 16–17 | Counts tokens to check passage budgets. |
| `test_hard_sections_and_recursive_windows()` | 20–39 | Checks hard sections and recursive windows. |
| `rag(tmp_path, monkeypatch)` | 43–51 | Supplies an isolated index and fixed vectors to separate logic from model quality. |
| `test_expand_after_ranking_and_cite_correct_child(rag, mode)` | 59–80 | Checks expand after ranking and cite correct child. |
| `test_cross_child_quote_and_delete(rag)` | 83–96 | Checks cross child quote and delete. |
| `test_ineligible_sibling_never_expands(rag)` | 99–108 | Checks ineligible sibling never expands. |
| `test_profile_change_and_reopen(rag, monkeypatch)` | 111–124 | Checks profile change and reopen. |
| `test_invalid_parent_budget(rag, monkeypatch, bad)` | 128–131 | Checks invalid parent budget. |

### [tests/test_query_understanding.py](../tests/test_query_understanding.py)

| Definition | Lines | Role |
|---|---:|---|
| `rag(tmp_path)` | 18–28 | Supplies an isolated index and fixed vectors to separate logic from model quality. |
| `test_intent(question, intent)` | 44–45 | Checks intent. |
| `test_independent_clauses_and_bound(rag)` | 48–57 | Checks independent clauses and bound. |
| `test_scoped_conversation_and_headers(rag)` | 60–79 | Checks scoped conversation and headers. |
| `test_comparison(rag, question)` | 87–95 | Checks comparison. |
| `test_summary_is_scoped_and_filtered(rag)` | 98–107 | Checks summary is scoped and filtered. |
| `test_typed_support_and_direction(rag)` | 110–115 | Checks typed support and direction. |
| `test_glossary_without_qwen(rag)` | 118–126 | Checks glossary without qwen. |
| `test_related_clauses_use_local_subject(rag)` | 129–133 | Checks related clauses use local subject. |
| `test_heading_routes(rag)` | 136–143 | Checks heading routes. |
| `test_location_phrasing_and_time(rag)` | 146–151 | Checks location phrasing and time. |
