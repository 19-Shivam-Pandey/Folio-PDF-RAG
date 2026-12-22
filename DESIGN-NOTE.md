# Design Note

## Chunking
Folio recognizes headings per page and recursively splits oversized sections by paragraph, list item, sentence, word and token boundaries. The default profile `structure-v2:800:200:30` stores parents of up to 800 tokens, embeds children of up to 200 tokens and targets a 30-token child overlap. Only visible parents expand after ranking. Character offsets map each cited sentence back to the supporting children. Changing a budget requires a fresh index.

## Embedding / model choices
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` — 384-dim, local, fast on CPU, strong on English policy/FAQ phrasing. Trade-offs: English-centric, 256-token window (hence chunk cap); BGE-M3 was considered for multilingual but not evaluated.
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` — high precision on a small shortlist, small enough to run per request on CPU.
- **Answer LLM:** hosted Nemotron via NVIDIA (or Groq / any OpenAI-compatible endpoint); `RAG_PROVIDER=offline` needs no key; `RAG_PROVIDER=local` uses a Qwen GGUF fully offline; hosted calls fall back to local Qwen automatically when `RAG_HOSTED_FALLBACK=local`.

## Retrieval strategy
**Hybrid by default:** dense cosine search (cutoff 0.28, depth ≥ 2×top_k) runs in parallel with SQLite FTS5/BM25 (Porter-stemmed, stopwords filtered), and the two rankings are merged with **Reciprocal Rank Fusion (k=60)** before cross-encoder reranking to the final 4 passages. The keyword leg catches exact identifiers and rare terms whose cosine score sits below the cutoff; the dense leg catches paraphrases. Query typos are corrected (single-edit fuzzy match against the document vocabulary, guarded by unique-closest, first-letter and polarity checks) *before* retrieval so misspelled questions still hit.

## Conversation memory
Browser clients send a random memory key and a separate thread ID. A bounded SQLite history keeps recent turns across restarts. The resolver can fill in a subject, compare two recent topics, repeat a prior answer or identify a numbered item in a previous list. A document follow-up still needs evidence from the current search scope. Local recall reads saved exchanges directly. The [memory guide](docs/conversation-memory.md) covers retention, clearing and API use.

## Grounding
Every claim must come from retrieved text. Extractive mode only emits sentences that pass a deterministic term gate (offline) or a reranker-thresholded semantic check, and hosted models in that mode may return *only* exactly the verified sentence set. Generative mode (`RAG_ANSWER_STYLE=generative`) lets the hosted model write free text but requires `[n]` citations; the server maps citations to stored chunks, rejects uncited output, and returns an abstention when the context lacks the answer. Quote text is filtered for prompt-injection patterns, and cross-document conflicts are surfaced rather than silently merged.

## Known limitations
English-only heuristics; the single-sentence gate in extractive mode can abstain when an answer spans sentences; 200-token chunks can split long facts (mitigated by overlap and neighbor options); no table/layout structure survives extraction; BM25 OR-matching admits weak candidates (the reranker compensates but adds latency); hosted answers depend on provider availability and add cost/latency; OCR is Windows-only and heuristic; there is no authentication (loopback-only by design).

## What I would improve next
Evaluate layout-aware table extraction, multilingual embeddings and answer faithfulness on longer documents.
