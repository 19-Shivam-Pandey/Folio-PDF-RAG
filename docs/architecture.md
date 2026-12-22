# Architecture and design

## Request flow

```text
Browser or API client
       |
       v
FastAPI   app/main.py, routes.py, deps.py
       |
       v
RagService    rag_core/__init__.py
  |-- ingest  -> ingest.extract -> Encoder -> Index.add ----> SQLite
  |-- list, preview, delete -------------------------------> SQLite
  |-- resolve scope + library version -> read recent turns -> local recall
  |-- resolve references -> route question -> exact session cache
  |-- exact list heading -> indexed page and matching bullets -> source check
  +-- other questions -> MiniLM cosine + SQLite FTS5 BM25
                              |
                         rank fusion -> local cross-encoder
                              |
                              v
                  expand eligible parents once
                              |
                  sentence candidates + child source IDs
                              |
                 extractive / Qwen / hosted selector
                              |
                     stored quotes + page references
                              |
                      recheck indexed chunk IDs
```

## Design choices

**Startup.** Settings load once for each service from the project-root `.env` and process variables. The CLI can preload the CPU encoder and optional Qwen on a background thread. The same locks protect startup and requests. A failed warmup leaves the ordinary on-demand path available. The compatible API adapter accepts a base URL or a Chat Completions endpoint, keeps keys out of settings representations and disables redirects.

**Question matching.** A greeting returns short usage help and no citations. For PDF questions, the service removes common conversational prefixes and collects words from the active index. It compares unfamiliar words with that vocabulary using RapidFuzz Damerau-Levenshtein distance. The service protects words recognized by the MiniLM tokenizer and words present in the selected document vocabulary. Lowercase words with six to nine letters allow one edit, longer words up to 32 letters allow two. This heuristic can still miss uncommon names. The original question goes to semantic retrieval first. Definition requests are normalized. A tied nearest match stays unchanged. Letter substitutions are blocked, and repairs are limited to reordered letters or a missing letter in a long word. The first letter and negative prefix must agree. This can still select the wrong near-spelling or miss a synonym. Rebuilding vocabulary avoids stale terms after deletion, at the cost of scanning indexed text for each question.

**Section lookup.** A short list request first searches bullet-bearing SQLite pages for an exact heading, folding punctuation and spacing while preserving modifiers. It joins adjacent overlapping chunks on the same physical page, stops at the next recognized heading and cites the contributing chunks. This avoids a model call for clear list matches. It is a small-library scan with no cross-page stitching. Repeated titles, irregular bullets and PDF footers can be ambiguous. If several pages match, each list is labeled with its document and page. Ordinary questions continue through vector search.

**Ingestion.** Each native page or OCR group splits at inferred section boundaries. The splitter recursively subdivides oversized blocks by paragraph, list item, sentence, word and token boundaries. It packs units into non-overlapping parents of up to 800 tokens and children of up to 200 tokens with a target overlap of 30 inside a parent. MiniLM token counts and character offsets refer to original substrings.

**Metadata and upgrades.** SQLite stores parent text in `parent_passages` and child vectors in `passages`. The `child_links` table maps each chunk ID to its parent and exact character range. Inserts and cascading deletions are transactional. The profile includes the algorithm version and all three budgets. New writes and searches reject mismatched profiles or embedding models.

**Retrieval.** Each query produces two candidate lists of depth `max(12, 2 * top_k)`. The normalized MiniLM vector uses a full cosine scan with a 0.28 default cutoff. [SQLite FTS5](https://www.sqlite.org/fts5.html) ranks literal query terms with BM25, ascending, using English Porter stemming. A keyword match can rescue a passage below the cosine cutoff. An external-content FTS table uses passage IDs. A one-time rebuild and insert, update and delete triggers keep it aligned with the SQL rows. Document deletion cascades to both indexes.

**Fusion and reranking.** [Reciprocal rank fusion](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/rag/rag-information-retrieval) sums `1 / (60 + rank)` using one-based ranks, one vote per list and passage. The first candidate depth of fused hits goes to a [cross-encoder](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html) with the original question. Pairs are bounded to 384 tokens. The local model emits one relevance logit per pair. Highest scores win, and ties keep fusion order. Failure or disabled reranking preserves fusion order. By default four passages proceed to evidence selection. Scores measure relevance and do not establish factual support.

**Grounding.** The ranked children expand to unique parents in first-hit order. A filtered or clipped sibling prevents expansion. Matching sentences map back to their child IDs, including multiple IDs for a sentence that crosses a child boundary. The service validates quantities, locations and time cues, suppresses FAQ prompts and obvious instruction fragments, and checks citations against the scoped index before returning an answer. See the [evaluation](evaluation.md) for limitations.

**Operations.** Inserts commit atomically after embedding. A foreign key cascades deletion to passages and vectors. Before returning an answer the service checks that cited chunks still exist. SQLite preserves the library across restarts. Database deletion is logical and does not erase backups. Keep the single-user server on loopback and use non-sensitive PDFs. There is no authentication or PDF parser isolation.

**Next work.** Extend the blind evaluation to unseen documents and more adversarial examples. Add parser resource isolation, then evaluate confidence-scored OCR, multilingual embeddings and a larger instruction model on approved test material. Exact search scales linearly. Consider a vector index once measured latency justifies it.

## Conversation state

[ConversationStore](../rag_core/memory.py) stores a hash of the browser key, resolved scope, conversation ID and serialized turn. The browser keeps the private key and last view in local storage. A request without a key uses a bounded in-process session instead. Conversation writes do not advance the library version or invalidate unrelated answer caches.

1. Resolve the filename, document, page range and section. Acquire a process-local lock for the memory owner or temporary session.
2. Select recent turns in that scope. An existing chat uses its own turns and the context available when it started. A new chat can refer to earlier chats. A direct recall request uses stored text and rechecks any source IDs.
3. [Interpret the reference](../rag_core/conversation_manager.py) before routing and cache lookup. Use the resolved wording in the answer key. Ordinary PDF questions still require a fresh search or a validated exact cache hit.
4. Verify the library version before writing. A transaction checks it again and trims the oldest entries. SQLite keeps up to 40 turns per browser key and 4,096 total in one library. Deleting a document clears saved chats in the same transaction. Clearing a browser's memory leaves other keys and all documents intact.

The app assumes a single local user and one server worker. Memory IDs are bearer secrets. The transcript is readable in SQLite, and local backups or sync tools can retain copies. See [retention and API examples](conversation-memory.md).

## Request boundaries and invalidation

A scoped view shares the database path and model, while each request owns its immutable Scope. SQL binds document and page constraints before candidate limits. For a section filter a SQLite function clips visible evidence to recognized lines. Both search branches retain full-chunk scoring statistics, so other sections can influence ranks on a short multi-heading page. Only clipped text reaches the reranker and selector. Headers are heuristic. Scope is a search constraint, never an access-control mechanism. Duplicate filenames return 409 unless an ID uniquely selects the file. An optional context experiment adds up to 48 filename and 80 heading characters at reranking time and inspects up to four same-page neighbors on a weak single question. The quotes and existing MiniLM input are unchanged.

Each request hashes its original case-sensitive question after greeting and scope parsing, the session ID, model and configuration, scope and a random library version. SQLite triggers rotate the version in the same transaction as document, passage, metadata or scan changes. A second version read and an indexed lookup for each citation protect against deletion during generation. The app clears its own entries on upload or deletion. Other processes cannot reuse an old version. Previously written remote keys from a crashed process expire by TTL. This is logical invalidation, not secure erasure.

The answer cache is bounded to 256 entries of up to 64 KiB with a five-minute default lifetime. Striped locks coalesce concurrent identical requests. The optional Redis adapter stores a signed JSON payload under an opaque key using SET EX, GET and targeted DEL. The per-process signing key never leaves RAM. No pickle deserialization, shared global flush or automatic Redis installation is involved. The process also keeps a memory copy for outages. Redis is optional redundancy for a single process here. It adds a round trip and provides no demonstrated speedup over memory. A failed connection opens a 15-second cooldown. Cached responses retain their original answering mode. Provider errors and partial replies are excluded. There is no inferred equivalence between differently phrased questions. A separate bounded map retains at most 128 recent subjects for short follow-ups. A new chat or library version starts with no subject.

## OCR and providers

The optional [Windows helper](../rag_core/windows_ocr.ps1) reads a generated PNG via WinRT and returns ordered lines and word rectangles in normalized image coordinates. JPEG EXIF orientation and contrast are normalized. Mixed pages are rendered locally and compared with native text to suppress duplicates. Plain UTF-8 files enter the native pipeline as one page. On Windows the service examines raster images on native pages when a single image covers at least 8% of the page. It runs the same OCR engine at two scales and accepts matching lines of at least three words after filtering some table-like sequences. Adjacent lines with the same review status are chunked together. The first chunk in a group has word rectangles. Every chunk retains its eligibility. The scope predicate excludes uncertain readings from vector and lexical candidates, headings, neighbors and citation checks. The HTTP response labels OCR citations separately from the answering mode. Images beyond the OCR budget on native pages are skipped. This heuristic can miss small captions or agree on the same error twice. Native PDF extraction uses the original page numbers. Reading order, table associations and amounts still need manual review. There is no reliable structural table or diagram inference.

The hosted path has one HTTP attempt per selection, a configurable timeout, a cooldown for 429 or 503 responses with integer Retry-After support and no credential rotation. Other Retry-After formats use a 60-second default. No automatic retry loop is enabled. A verified local fallback can be selected explicitly. Local generation proposes evidence IDs and cannot supply free-form claims. Optional query planning uses the same pinned local model and has a separate configuration switch.

## Operating limits and rollback

Use one worker on loopback. Logs record operation duration, mode, cache result, error codes and unavailable models. They omit questions, document text and credentials. This prototype lacks identity and authorization, multi-tenant isolation, parser sandboxing, automated backups, metrics collection, rate enforcement and secure deletion. Configure limits before testing larger uploads. The OCR subprocess timeout does not isolate native PDF parsing.

Stop writers, back up the original database with SQLite backup or make a closed-file copy including any sidecars, and test the upgrade on a copy. Existing token-v1 profiles retain their chunks. Startup adds the epoch and scan tables and change triggers. For a different profile or model use a separate database and re-upload originals. Never manually relabel old embeddings. For rollback stop the new process and reopen the saved original database with the earlier code. Do not use the old release against an OCR-enabled database because it does not exclude review-only text.

## Query understanding

The exact cache and follow-up resolution sit ahead of model planning. The `off` setting preserves the hybrid path with deterministic spelling checks, heading lookup and clause splitting. `always` plans on uncached questions with a nonempty scope. `weak` calls the planner only after the local answer gates find no complete evidence. Greetings, empty scopes and direct section matches avoid the weak retry. Hosted failures do not trigger weak query retries.

`QueryPlan` contains a corrected query, intent, up to two expansion candidates, subquestions, protected terms and an optional glossary expansion. The small local Qwen receives the user's question, the deterministic spelling hint and scoped acronym definitions. It proposes short search questions under the local model lock. Python converts those lines into a bounded structured plan and validates the response. A direct JSON-generation experiment failed validation on the small checkpoint. A correction can become canonical only when its content terms match the trusted spelling hint. Model suggestions may propose search terms. The deterministic parser controls clause boundaries and order. The model cannot add a subtopic as an answer obligation. An acronym expansion requires a unique matching long form and initials from the active scope. Ambiguous definitions are left alone.

For a planned search, encode the remaining queries together, retrieve through the same scoped dense and lexical stores and fuse passage ranks by chunk ID. Existing rankings are reused on a weak retry. Rerank a bounded union against the original question. Preserve a leading hit for each explicit subquestion. Verify quotes against the original, the deterministic normalization or a unique printed abbreviation expansion. Never use generated paraphrases as evidence. Final source and library checks precede answer caching. Protected terms include polarity, numeric literals, several common units and modifiers, and recognizable names. This is a conservative English heuristic. It cannot guarantee that every paraphrase has identical meaning.

The separate in-memory transformation cache holds up to 128 immutable plans using the exact answer key and TTL. It is cleared on upload and deletion. Errors are not saved as successful transformations. A repeated answer can bypass both the planner and retrieval. `X-Query-Mode` reports bypass, rules, rules-fallback, qwen, qwen-no-expansion or plan-hit. `X-Answer-Mode` still reports the final selector. No external planner is called. The protocol is documented by [the planner](../rag_core/understanding.py) and [the comparison](../evaluation/query_modes.py).
