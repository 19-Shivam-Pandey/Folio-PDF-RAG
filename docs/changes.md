# Release files

## Conversation memory and retrieval updates

- Added [persistent chat storage](../rag_core/memory.py), scoped follow-up resolution and history and clearing endpoints. The sidebar restores recent chats, including source buttons. Existing databases gain the history table when the service opens.
- Added [query routing](../rag_core/query_router.py), intent detection, safe query rewriting, independent subquestions and evidence checks. The browser API still returns `answer`, `sources` and `conversation_id`.
- Added [recursive parents and children](../rag_core/chunking.py). Changing from the older token index requires re-ingesting the originals. The memory update itself works with a `structure-v2` library.
- Added [conversation examples](conversation-memory.md), a [browser screenshot](memory.png) and tests for [memory](../tests/test_conversation_memory.py), [routing](../tests/test_query_understanding.py) and [retrieval](../tests/test_parent_child.py). See [QA](QA.md) for verification.

## Earlier package records

All paths are relative to the project root. The assignment PDF, private configuration, local model caches and user databases are outside the ZIP. Existing upload limit settings remain supported.

## Modified for automatic routing and query planning

- `.env.example`
- `README.md`
- `app/routes.py`
- `app/static/app.js`
- `app/static/index.html`
- `docs/QA.md`
- `docs/architecture.md`
- `docs/changes.md`
- `docs/evaluation.md`
- `docs/python-walkthrough.md`
- `evaluation/run.py`
- `rag_core/__init__.py`
- `rag_core/cache.py`
- `rag_core/config.py`
- `rag_core/index_store.py`
- `rag_core/ingest.py`
- `rag_core/local_qwen.py`
- `rag_core/ocr.py`
- `rag_core/scope.py`
- `requirements-core.txt`
- `samples/questions.md`
- `tests/test_scope_cache.py`

## Added

- `evaluation/query-results.json`
- `evaluation/query_modes.py`
- `rag_core/understanding.py`

## Packaged deliverable

Folio-PDF-RAG.zip contains 66 distribution files, including unchanged files, under PDF-RAG/. It excludes the archive itself.

## Previous release

# Release files

All paths are relative to the project root. The assignment PDF, private configuration, local model caches and user databases are outside the ZIP. Existing upload limit settings remain supported.

## Modified

- `.env.example`
- `README.md`
- `app/routes.py`
- `app/schemas.py`
- `app/static/app.js`
- `app/static/index.html`
- `app/static/styles.css`
- `docs/QA.md`
- `docs/architecture.md`
- `docs/changes.md`
- `docs/evaluation.md`
- `docs/python-walkthrough.md`
- `evaluation/run.py`
- `rag_core/__init__.py`
- `rag_core/answers.py`
- `rag_core/config.py`
- `rag_core/index_store.py`
- `rag_core/ingest.py`
- `rag_core/retrieval.py`
- `samples/questions.md`
- `tests/test_handoff.py`
- `tests/test_workflow.py`

## Added

- `evaluation/development.json`
- `evaluation/heldout-after.json`
- `evaluation/heldout-before.json`
- `evaluation/heldout-repeat.json`
- `evaluation/heldout.json`
- `rag_core/cache.py`
- `rag_core/ocr.py`
- `rag_core/scope.py`
- `rag_core/windows_ocr.ps1`
- `tests/test_scope_cache.py`

## Packaged deliverable

Folio-PDF-RAG.zip contains 63 distribution files, including unchanged files, under PDF-RAG/. It excludes the archive itself.
