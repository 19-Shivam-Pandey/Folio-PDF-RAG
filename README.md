# Folio | PDF question answering

Upload PDFs, UTF-8 TXT files or PNG/JPEG images, ask about one or several policies and click a citation to inspect the exact indexed passage. FastAPI serves the web interface and the API. SQLite holds the library across restarts. The default mode extracts sentences. **Select local Qwen for the offline LLM demonstration.**

Follow the [Python walkthrough](docs/python-walkthrough.md) to run a two-document example, inspect retrieval scores and trace every class and function to its source lines.

## Run on this Windows workstation

Use Python 3.11 in the project root. Adjust the example path to your checkout. The local weights are separate from the ZIP. The installed Python environment and cached MiniLM model were used during validation.

```powershell
Set-Location -LiteralPath "$HOME\OneDrive\Documents\Skydive\PDF-RAG"
python -m app --db rag-structure-v2.sqlite3 --port 8000
```

Open [Folio on loopback](http://127.0.0.1:8000/), select **Load sample PDFs**, then try the combined hotel and expense question. Click a source to inspect its page. Delete travel.pdf and repeat the question. The answer should mark the first part unknown and still cite the filing deadline. Use Ctrl+C to stop. Add `--port 8001` for a different port.

For the LLM demo on this workstation, run `python -m app --qwen "$HOME\Downloads\RattleGraph\local-llm\qwen.gguf"` or configure local mode below. Neither local mode needs an account. The CLI starts loading MiniLM in the background, then Qwen if enabled. Early uploads and ordinary questions can still wait a minute or more on a cold CPU. Exact bullet-list headings can be read from an existing index immediately. Qwen only selects evidence, and some requests fall back to the English extractive algorithm. The mode indicator reports the configured mode, not whether a specific selection passed validation.

### Asking questions

Try "Show me the emergency procedures" or "What are the emergency procedures?" A matching bullet section returns the list with page citations. Folio can correct small spelling mistakes using the indexed vocabulary. Ambiguous spellings and unusual layouts can still cause misses.

The library is shared across questions. Check the document name on each citation. Exact list lookups skip model inference. Other queries still use embeddings and may invoke the configured model. Background loading moves cold-start work earlier. CPU time still depends on the computer and document size.

### Setup on a different machine

1. Use Python 3.11 and an isolated environment. The direct dependencies are in [requirements.txt](requirements.txt) and [requirements-core.txt](requirements-core.txt). In an environment authorized for package installation, the usual commands are `python -m venv .venv` and `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` (PyPI). Use that interpreter for subsequent commands. For offline setup use an approved local wheelhouse and pip's `--no-index --find-links` options.
2. Supply an existing Hugging Face cache or a local Sentence Transformers snapshot of `sentence-transformers/all-MiniLM-L6-v2`, including its tokenizer, pooling module and weights. Use `RAG_EMBED_MODEL` to point to a local directory. There is no automatic model download.
3. Optional LLM mode uses the exact Qwen2.5-0.5B-Instruct GGUF v3 file tested here. The adapter reads weights and the embedded vocabulary as data through NumPy, PyTorch and Transformers. It runs no model-supplied code. Tested with torch 2.11.0, transformers 5.2.0, tokenizers 0.22.2 and huggingface-hub 1.5.0. Allow about 2.5 GB for float32 parameters plus working memory. The checkpoint SHA-256 is `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`. This identifies the compatible file. Its original distribution source was not independently verified. Other GGUF conversions are unsupported. The local CLI rejects mismatched weights. A missing or failed optional generator in the service falls back to extraction.

**Local prerequisites.** The embedding model directory must include its tokenizer JSON and model limits. SQLite must support FTS5. For the semantic tests and full paraphrase handling, the cached reranker described below is also required. No runtime package or model downloads are performed.

## Structure-aware recursive parent and child chunks

Folio splits each page at inferred headings and keeps native text and OCR groups separate. Oversized sections split recursively at paragraphs, list items, sentences, words and finally token offsets. The splitter packs these units into parents of up to 800 tokens and children of up to 200 tokens. Children can share up to 30 tokens within one parent. Short sections can form a single child. Heading detection uses extracted text and can miss layout-only cues.

MiniLM and FTS5 index the children. After ranking, the service expands matching children to their parent once, provided every sibling is visible within the active filters. The answer cites the child or children containing the supporting text. The chunks endpoint exposes `parent_id`, `parent_token_count`, `start_char` and `end_char`. Character offsets are relative to the parent and the end is exclusive.

**Existing libraries.** The default index profile is `structure-v2:800:200:30`. A different profile or model returns 409 `reindex_required` on search and insertion. Listing, preview and deletion remain available. Preserve existing databases. Start with `python -m app --db rag-structure-v2.sqlite3` and upload the originals that are missing from the new library. Use the same flag on subsequent starts or set `RAG_DB_PATH` to that file.

## Search and reranking

Ordinary questions use hybrid retrieval by default. MiniLM finds semantic matches. SQLite FTS5 finds keyword matches with BM25. Reciprocal rank fusion combines those lists. A local cross-encoder reads the original question together with each shortlisted passage and ranks the passages again. Exact bulleted section requests still use direct heading lookup. The app preserves physical page and chunk IDs.

Use a Python SQLite build with FTS5. For neural reranking, supply a cached `cross-encoder/ms-marco-MiniLM-L-6-v2` snapshot with tokenizer, config and safetensors weights. A missing or incompatible snapshot leaves fusion active and logs a warning. The app does not fetch models. Changing retrieval mode or the reranker requires a restart. The first startup backfills keyword search from existing passages without uploading PDFs again.

To compare modes, keep the same files and questions. Use `RAG_RETRIEVAL=dense` for cosine search alone, `RAG_RETRIEVAL=hybrid` and `RAG_RERANK_MODEL=off` for fusion alone, or the defaults for all stages. Run the tests on the same CPU after warming the models. Check that the quote answers the question as well as matching the page.

## Automatic text and image routing

Use **Upload files** for all formats. Plain text and readable PDF content go directly to the existing splitter and search pipeline. A TXT file or standalone image has one logical page. Scanned pages keep their physical PDF page numbers. On mixed pages Folio also checks substantial embedded images and drops readings already present as native text. Tiny decorations usually skip OCR.

Folio reads a scan twice at different resolutions. Matching text containing at least three words is eligible for search. Ambiguous fragments remain visible only in preview. Answers using a recognized passage show **OCR** in the browser and carry the `X-Source-Text: ocr` header. Two matching readings can still be wrong. The same engine is used twice. Table and chart relationships require manual verification.

## Search scope and repeated questions

Expand **Search filters** above the input. Select a document by filename and ID, a physical page interval or an exact indexed heading. The API accepts an optional nested `filters` object with `document_id`, `filename`, `page_from`, `page_to` and `section_heading`. For example, try `Search only travel.pdf, pages 2-4. What is the hotel reimbursement limit?` Duplicate names require selecting a document ID. A missing file or excluded page returns no evidence. Reset filters explicitly after deleting a selected document.

### Conversation memory

**New chat** opens a blank thread and keeps context from earlier chats in the same browser, library and search scope. Open **Library / Recent chats** to resume a thread with its citations. Refreshing the page or restarting Folio with the same database restores the active chat. Use the same browser profile, hostname and port.

Try asking "What is cycling?" about a document on cycling. Select **New chat**, then ask "What are its benefits?" Folio uses the prior subject to search the document again. Ask "What was my last question?" for local recall. See the [walkthrough and API examples](docs/conversation-memory.md).

![A follow-up in a new Folio chat with a source button for each answer](docs/memory.png)

**Storage and deletion.** Folio saves up to 40 recent question and answer pairs per browser key in the local SQLite library. **Clear memory** deletes this browser's saved chats across filters and leaves documents intact. Deleting any document clears all saved chats in this library. A new chat alone keeps memory. On a shared machine, clear memory before leaving.

**Answer cache.** An exact repeat in a thread can skip embedding, retrieval, reranking and generation. `X-Cache` reports `memory-hit`, `redis-hit`, `miss`, `bypass` or `invalidated`. `X-Answer-Mode` identifies how Folio answered. Setting `RAG_CACHE=off` disables answer caching. It does not erase saved conversations.

### Query understanding

English intent routing runs automatically on both `/chat` and `/ask`. The response body stays the same. Inspect `X-Query-Intent` for the detected intent, `X-Query-Mode` for optional planning and `X-Answer-Mode` for the answer path.

| Example | Behavior |
|---|---|
| What is cycling? Then ask "What are its benefits?" | Resolves the subject from recent chats in the same scope. Asks for clarification when the subject is missing. |
| Compare functional and non-functional requirements | Looks up both sides independently and labels missing evidence. |
| Summarize this document | Returns up to four cited excerpts from one document. Select a file when multiple documents are in scope. |
| How do I reset my password? | Tries matching procedure headings and then searches passages. |
| What is the hotel limit and when are expense claims due? | Retrieves each independent question and checks for missing parts. The limit is five questions per request. |

Comparisons and summaries use local excerpts or matching bullet sections, even with hosted generation enabled. A document overview samples distinct sentences across the selected text and may omit important details. The rules handle common English phrasing and two named comparison subjects. For ambiguous follow-ups, repeat the subject. A different scope, document deletion or the retention limit can make a previous subject unavailable.

The [router](rag_core/query_router.py) uses the [intent classifier](rag_core/intent_classifier.py) and [decomposer](rag_core/query_decomposer.py). The [conversation manager](rag_core/conversation_manager.py) resolves references before the answer cache lookup. The [rewriter](rag_core/query_rewriter.py) preserves constraints and can expand an acronym if its long form is unambiguous in the selected documents. The [retriever](rag_core/retriever.py), [reranker](rag_core/reranker.py) and [context validator](rag_core/context_validator.py) handle passage selection and evidence checks. Run `python -m pytest -q tests/test_query_understanding.py` for focused examples.

#### Optional local Qwen planning

Set `RAG_QUERY_MODE` before restarting Folio.

| Value | When Qwen helps plan the search |
|---|---|
| `off` | Use the built-in rules and skip Qwen planning. Default outside the local provider when unset. |
| `weak` | Once after local retrieval and validation find insufficient evidence. Default for local Qwen. |
| `always` | Before standard retrieval on uncached questions with documents in scope. |

The planner uses `RAG_LOCAL_MODEL` if set, otherwise the local provider's `RAG_LLM_MODEL`. It never uses a hosted endpoint. Use the supported checkpoint below. Missing or invalid output leaves the original search available. Exact-answer hits skip planning. Plan caching is separate, in RAM, with the same TTL, session, library and filter scope. Each query keeps its original wording during reranking. Generated text can suggest additional searches but never authorizes a claim.

Run the comparison on the bundled fictional policies with an unused output path.

```powershell
python -m evaluation.query_modes --qwen "$HOME\Downloads\RattleGraph\local-llm\qwen.gguf" --output my-query-benchmark.json
```

See the [comparison and limitations](docs/evaluation.md) and [implementation notes](docs/architecture.md).

### Optional Redis

Use only a trusted, isolated, nonpersistent Redis instance on 127.0.0.1. Once approved and running, set `RAG_CACHE=redis`, `RAG_REDIS_PORT=6379` and `RAG_CACHE_TTL=300` in your own environment, then restart Folio. Try two identical questions with one conversation ID and inspect the second response header. The adapter speaks RESP2 using Python sockets. It requires no additional Python package. Redis receives exact answer text, file and citation metadata, and keyed records with opaque identifiers. Use fictional material for testing. Do not enable this on a shared computer or a Redis service with replication or persistence. It has no Redis authentication, TLS or cross-worker cache sharing. Memory mirrors successful entries and covers outages. A memory hit does not demonstrate a Redis hit. Set `RAG_CACHE=off` to bypass answer caching. See [QA](docs/QA.md) for what was exercised.

### Optional processing

- `RAG_CONTEXT=true` adds filename and heading context to the neural reranker, then allows a bounded same-page search of neighboring chunks if direct evidence is weak. It leaves stored embeddings unchanged.
- `RAG_OCR=auto` is the default. Windows uses the locally installed OCR language engine for scanned pages and PNG/JPEG uploads. `off` disables new OCR work. `windows` explicitly requests Windows OCR. Windows dependencies include Pillow 12.3.0 and PyMuPDF 1.28.2. The OCR path accepts files up to 12 MiB, at most ten rendered PDF pages or one image up to 12 megapixels. The OCR engine supplies word boxes without a confidence score. Review amounts and names against the original. Older preview-only uploads require re-uploading to run both readings.
- Hosted providers require separate authorization for the endpoint and document excerpts. `RAG_TIMEOUT_SECONDS` defaults to 45. `RAG_HOSTED_FALLBACK=error` preserves explicit 502 errors. Select `local` with `RAG_LOCAL_MODEL` pointing to the verified GGUF to try Qwen then extraction on failure, or `extractive` to use only verified sentences. A valid empty selection stays unknown.

## Configuration

Use [the template](.env.example) to create a project-root `.env` if one does not already exist. In PowerShell run `if (!(Test-Path .env)) { Copy-Item .env.example .env }`. Edit it, stop the current server and restart with `python -m app`. Existing process variables override the file. The CLI flags `--db` and `--qwen` take precedence. A change to the answering model does not require PDF re-upload.

- For the fastest local answers select `RAG_PROVIDER=offline`. For the supported offline LLM select `RAG_PROVIDER=local` and set `RAG_LLM_MODEL` to its absolute GGUF path. On Windows use single quotes or forward slashes in the file.
- For NVIDIA or Groq set `RAG_PROVIDER=nvidia` or `RAG_PROVIDER=groq`, fill in `RAG_LLM_MODEL` and `RAG_API_KEY`, and leave `RAG_API_BASE` empty.
- For another OpenAI-compatible Chat Completions endpoint use the following format. Replace the example address and model. Supply the key if required. The client posts to the full URL or appends `/chat/completions` to a base URL. It expects a chat response whose message contains JSON passage IDs. APIs with different request or response formats need a separate adapter.

```dotenv
RAG_PROVIDER=compatible
RAG_API_BASE=https://example.invalid/v1
RAG_LLM_MODEL=your-model-id
RAG_API_KEY=
```

**Keep keys private.** The ZIP and Git exclude `.env`. This directory may sync through OneDrive, so prefer a process variable for real keys. The application does not substitute shell variables inside `.env`. Only use a trusted endpoint approved for the document contents. Hosted requests send the question and retrieved excerpts.

| Variable | Default | Meaning |
|---|---|---|
| RAG_DB_PATH | rag.sqlite3 | Relative to the application root or absolute. Override with `--db`. Parent directory must exist. |
| RAG_EMBED_MODEL | sentence-transformers/all-MiniLM-L6-v2 | Cached ID or local directory. Use a fresh database and re-ingest when changing embeddings. |
| RAG_PARENT_SIZE | 800 | Parent context budget in tokens, between the child size and 4096 |
| RAG_CHUNK_SIZE | 200 | Embedded child tokens, at most 254 for the default encoder |
| RAG_CHUNK_OVERLAP | 30 | Target shared tokens from zero to one less than the size |
| RAG_RETRIEVAL | hybrid | hybrid or dense |
| RAG_RERANK_MODEL | cross-encoder/ms-marco-MiniLM-L-6-v2 | Cached ID, local directory or off |
| RAG_TOP_K | 4 | Maximum final evidence chunks, 1â€“12 |
| RAG_MIN_SCORE | 0.28 | Minimum cosine similarity for vector candidates only, 0â€“1 |
| RAG_PROVIDER | offline | offline, local, nvidia, groq or compatible |
| RAG_LLM_MODEL | provider dependent | Absolute GGUF path for local mode, hosted model name otherwise. `--qwen` overrides the provider and path for that run. |
| RAG_API_BASE | unset | For compatible mode only. HTTPS or plain HTTP on loopback. |
| RAG_API_KEY | unset | Bearer key for the selected API. Leave blank for a keyless compatible endpoint. |
| RAG_ANSWER_STYLE | extractive | extractive quotes or generative cited free-text (hosted providers only) |
| RAG_MAX_PAGES | 0 | Maximum pages per PDF. Zero disables this limit. |
| RAG_MAX_CHARS | 0 | Maximum extracted characters per PDF. Zero disables this limit. |
| RAG_MAX_FILE_MB | 0 | Maximum upload size in MiB. Zero disables this limit. |
| RAG_PRELOAD | true | Set false for lazy CLI loading on memory-constrained machines. |
| NVIDIA_API_KEY, GROQ_API_KEY | unset | Only for the respective opt-in hosted adapter |

NVIDIA defaults to the proposed `nvidia/nemotron-3.5-lightning-30b-a3b`. Groq requires an explicit model. Both require provider access, can incur charges and send questions and retrieved text off the machine. Neither hosted service nor its current model availability has been live-tested. Keep real credentials outside the repository. The alternative multilingual BGE-M3 model was not evaluated.

**Privacy.** Use fictional or approved documents. Keep the server on loopback. There is no authentication. The default database sits alongside the code, so OneDrive may synchronize indexed text and embeddings. Choose a non-synced location via `--db` where appropriate. The server retains indexed content, temporary exact answers and one short subject per active scope. It discards the original uploaded file. Deleting a record removes its active chunks and vectors, not backups or copies downloaded separately.

## How answers are grounded

The response body is unchanged. Check the HTTP `X-Answer-Mode` header or the label above the answer. `section` and `help` bypass generation. `extractive` uses directly matched sentences. `semantic-extractive` uses the sentence reranker for paraphrases. `local-qwen` means Qwen selected verified evidence. `extractive-fallback` means its selection was rejected or bypassed. `provider-error-fallback` means local inference failed but verified evidence was available. Hosted selections report the provider name and provider errors return 502. `generated` means a hosted model wrote a free-text answer citing passage numbers (`RAG_ANSWER_STYLE=generative`); only cited or deterministically verified passages become sources, uncited output is rejected, and an abstention returns `unknown`. `unknown` returns the no-answer sentence with empty sources.

The model selects evidence IDs. The server quotes the stored sentences and validates document IDs, chunk IDs, filenames and pages. This limits invented wording. It cannot prove relevance or detect every misleading instruction or conflicting policy. Semantic support uses local cross-encoder scores and conservative checks for answer type, margin and missing modifiers. Without the cached reranker, lexical grounding still works but paraphrase coverage is reduced. Do not send sensitive documents to a hosted provider.

## API examples

Run these against a running local instance from the project root in PowerShell. The upload field is `file`. Each request takes one PDF.

```powershell
$base = 'http://127.0.0.1:8000'
$doc = curl.exe -s -F "file=@samples/travel.pdf;type=application/pdf" "$base/documents" | ConvertFrom-Json
Invoke-RestMethod "$base/documents"
$body = @{question='What is the hotel reimbursement limit?'; conversation_id='demo'} | ConvertTo-Json
Invoke-RestMethod "$base/chat" -Method Post -ContentType 'application/json' -Body $body
Invoke-RestMethod "$base/documents/$($doc.document_id)/chunks"
Invoke-RestMethod "$base/documents/$($doc.document_id)" -Method Delete
```

Example upload (201) and chat (200), with illustrative IDs.

```json
{"document_id":"b12451f81b144dada0696cf911155f87","filename":"travel.pdf","pages":2,"chunks":2,"status":"indexed"}
```

```json
{
  "answer": "The hotel reimbursement limit is USD 180 per night including taxes. [travel.pdf, p. 2]",
  "sources": [{"document":"travel.pdf","document_id":"b12451f81b144dada0696cf911155f87","page":2,"chunk_id":2}],
  "conversation_id":"demo"
}
```

An unsupported question returns HTTP 200.

```json
{"answer":"I could not find the answer in the supplied documents.","sources":[],"conversation_id":"demo"}
```

`POST /ask` is an alias for `POST /chat`. Return `conversation_id` to stay in a thread. For persistent history supply a separate private `memory_id` and reuse it across chats. `POST /memory/history` lists matching turns and `POST /memory/clear` removes this key's history. See the [API guide](docs/conversation-memory.md) for request examples.

`GET /documents` lists documents. `GET /documents/{id}/chunks` returns items and a total. `DELETE /documents/{id}` returns 204 or 404. `GET /health` reports the configured provider and service status. The API schema is available at `/openapi.json`.

Errors include `code` and `detail`. Invalid, blank and encrypted PDFs return 400. Image-only PDFs require the Windows OCR runtime. There is no application cap on document count, file size, pages or extracted characters by default. The browser uploads selected PDFs one at a time. If you enable a size cap, larger uploads return 413. Set nonnegative integers in the project .env and restart the server to apply changes. Large PDFs take more time and memory to parse and index. Blank or oversized questions (over 2,000 characters) return 422. Index and embedding failures return 503. Invalid hosted provider responses return 502.

## Evaluation

See the [measured comparison](docs/evaluation.md) for all four chunk configurations and the earlier application. Run from the project root using an unused output path. The default benchmark is extractive. To reproduce the local Qwen run use

```powershell
python -m evaluation.run --qwen "$HOME\Downloads\RattleGraph\local-llm\qwen.gguf" --output my-evaluation.json
```

The evaluator reads five fictional sample PDFs and [fixed labels](evaluation/labels.json). It indexes them into temporary SQLite databases and requires the cached reranker. The [development records](evaluation/development.json) and [separate question set results](evaluation/heldout-after.json) predate the parent and child index. Add `--heldout` for the ten-question comparison.

## Validation

Run `python -m pytest -q` from the root. Set `RAG_TEST_RERANK=1` to require the local cross-encoder test. Set `RAG_TEST_OCR=1` on a Windows machine with the optional OCR runtime and packages to exercise real scan processing. The normal suite uses real cached MiniLM and skips the optional Qwen case unless `QWEN_TEST_FILE` points to the matching checkpoint. To run the complete local suite in one child process without changing system configuration, use

```powershell
python -c "import os, pathlib, pytest; os.environ['RAG_TEST_RERANK']='1'; os.environ['QWEN_TEST_FILE']=str(pathlib.Path.home()/'Downloads/RattleGraph/local-llm/qwen.gguf'); raise SystemExit(pytest.main(['-q','-s']))"
```

For parser, API error and storage checks set `RAG_RERANK_MODEL=off` and use `python -m pytest -q tests/test_regression.py`. Test databases are temporary. See [QA results](docs/QA.md), [architecture and design](docs/architecture.md) and [sample questions](samples/questions.md).

See the [file change list](docs/changes.md) for the contents of this update.
