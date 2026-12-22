# Conversation memory

**New chat** opens a blank conversation. Folio can still use the most recent subject in the same library and search scope. To continue a particular discussion, select it under **Recent chats** in the Library panel. Its questions, answers and citation buttons reappear.

## Try it with a short document

Upload the fictional Activities file from the [sample questions](../samples/questions.md). Start with all filters cleared.

| Action | Expected result |
|---|---|
| Ask "What is cycling?" | A definition with a citation |
| Select **New chat** and ask "What are its risks?" | Folio searches for the risks of cycling and cites the passage about fatigue. |
| Ask "What was my last question?" | Folio repeats the wording of your follow-up. |
| Refresh, or restart Folio with the same database and reopen the same URL | The active thread and its citations return. |
| Start another chat about swimming, then reopen the first cycling thread | "What are its benefits?" refers to cycling again. |
| Select **Clear memory** and confirm | Saved chats disappear across all filters for this browser key. The file stays indexed. |

Follow-ups use English patterns. A supported definition or section can establish a subject. "Compare them" uses two recent distinct subjects. "What was the second one?" refers to the previous section list. "What did we discuss?" lists up to six recent questions. If the topic is unclear, name it explicitly. A new factual question still needs evidence in the selected documents.

## Use the API

Generate one private `memory_id` per user or browser with `secrets.token_hex(16)`. Reuse it across requests. Omit `conversation_id` to start a new thread, or send an earlier response's `conversation_id` to continue that thread. Without `memory_id`, only short-lived, in-process context is available when you reuse `conversation_id`.

Run this example from the project root with the dependencies and local embedding model available. It uses a temporary library and the offline answer provider.

```python
from dataclasses import replace
from pathlib import Path
from secrets import token_hex
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient
from app.main import create_app
from rag_core import RagService

with TemporaryDirectory() as folder:
    rag = RagService(Path(folder) / "demo.sqlite3")
    rag.settings = replace(rag.settings, provider="offline", query_mode="off")
    rag.ingest("Activities.txt", b"Cycling is physical exercise. The risks of cycling include fatigue.")
    identity = {"memory_id": token_hex(16)}
    with TestClient(create_app(rag)) as api:
        first = api.post("/chat", json={**identity, "question": "What is cycling?"}).json()
        second = api.post("/chat", json={**identity, "question": "What are its risks?"}).json()
        assert first["conversation_id"] != second["conversation_id"]
        assert "fatigue" in second["answer"] and second["sources"]
        history = api.post("/memory/history", json=identity).json()
        assert len(history) == 2
        recall = api.post("/ask", json={**identity, "conversation_id": first["conversation_id"],
                                         "question": "What was my last question?"})
        assert recall.headers["X-Answer-Mode"] == "memory"
        assert "What is cycling?" in recall.json()["answer"]
        assert api.post("/memory/clear", json=identity).status_code == 204
        assert api.post("/memory/history", json=identity).json() == []
```

Both `POST /chat` and `POST /ask` return the existing answer, sources and conversation ID. Local recall sets `X-Query-Intent` and `X-Answer-Mode` to `memory`. For `POST /memory/history`, supply the same `filters` as the question, including document, page range or section where applicable. The result is a chronological list of turns in that scope. `POST /memory/clear` takes only the key and clears all scopes for that key.

## Storage and privacy

- Use the same browser profile and URL. Switching between `localhost` and `127.0.0.1`, changing ports or clearing site data can disconnect you from saved chats. Older conversations from before this feature cannot be recovered.
- Browser storage holds the key, active thread and filters. SQLite stores questions, answers and citations in plain text with a hash of the key. Protect the database and any synced copies. Anyone with the key and server access can read or clear that history. Folio is intended for trusted local use.
- Each key retains up to 40 question and answer pairs across threads and scopes. The library retains up to 4,096 pairs overall. Older turns expire first. Answers that would push the saved turn over 64 KiB get a placeholder.
- Adding a document keeps history. **Deleting any document clears every saved chat in that library**, including other browser keys. Clear memory before clearing browser data or leaving a shared device. Answer caches and backups have separate lifetimes.
- Local recall skips generation. If a hosted provider is enabled, a resolved question can contain a previous subject. Folio does not send the full saved transcript to the provider.

See the [conversation resolver](../rag_core/conversation_manager.py), [SQLite store](../rag_core/memory.py) and [regression tests](../tests/test_conversation_memory.py).
