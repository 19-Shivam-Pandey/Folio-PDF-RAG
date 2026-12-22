# QA record

## Conversation memory and parent retrieval

The Windows Python 3.11 run passed **169 tests** with the cached cross-encoder and local Qwen enabled. The optional live Windows OCR test was skipped. No hosted provider or live Redis was required.

- The [memory suite](../tests/test_conversation_memory.py) covers cross-chat references, thread switching, restart, comparison, previous list items, scope and browser-key isolation, bounded retention, clearing and deletion. It checks that direct recall makes no inference call and that missing evidence stays unsupported.
- Playwright exercised a fresh Chromium profile and a temporary offline server with fictional text. A new chat reused the previous subject. Reload restored both turns, the citation opened its highlighted passage, and restarting the server preserved recall. A changed filter isolated history. The mobile drawer reopened the original chat. After clearing and reloading, an unresolved reference prompted for a subject.
- [Screenshot of the restored thread](memory.png). Run `python -m pytest -q tests/test_conversation_memory.py tests/test_query_understanding.py tests/test_parent_child.py` for the focused service checks. Browser testing is separate.

## Historical QA

## Automatic routing and query planning

**122 passed, 0 skipped, 0 failed in 74.26 seconds with weak planning and the real local models enabled.** Checked release source links, configuration and source ranges for 221 named Python definitions in 32 Python files. All test databases and synthetic images were isolated from the live library. No hosted provider or new installation was used.

- Windows automatically selects native extraction for text PDFs and UTF-8 files. A test replaced the OCR function with an exception and both formats still ingested successfully. Real Windows OCR read a clean PNG, an EXIF-rotated JPEG and a two-page scanned/mixed PDF. Verified physical page filters and deletion. Two disagreeing simulated numeric readings produced preview-only text and no vector or BM25 results. Two matching readings are a heuristic, not a confidence estimate.
- Real Edge, FastAPI over in-process ASGI and local MiniLM, MS MARCO and Qwen exercised native text and image uploads, OCR source indicators, cache hits, source preview and deletion. An early deletion check incorrectly expected an unknown while a separate freight policy was still eligible. The browser follow-up confirmed that the surviving source was the TXT policy with a different value. Repeated with the scan as the only relevant source and confirmed an unknown after deletion. Restrict searches by document ID when similar policies have different meanings.
- The [query comparison](evaluation.md) used 36 real service calls across three modes. The first strict JSON prompt failed on the small checkpoint. The final rerun used short local model suggestions with deterministic validation. Automated checks also cover invalid plans, incompatible modifiers, numeric changes, ambiguous acronym definitions, unsupported subquestions, scoped plan caching and exact cache bypass. The browser checked functional versus non-functional lists and a repeated acronym question.
- Current limitations include weak paraphrase diversity, ambiguity in rare entities and similar subjects, possible repeated OCR mistakes, 8% mixed-page image threshold, the scan page and file limits and no interpretation of chart structure. Redis was still simulated only. Existing preview-only scans remain excluded unless re-uploaded.

## Previous release, 22 December 2026

**106 passed, 0 failed, 0 skipped in 57.83 seconds in the release staging directory.** All tests ran with separate databases, the installed MiniLM tokenizer and model, MS MARCO reranker, pinned Qwen GGUF and Windows OCR. The Python test guard blocked outgoing network requests and access to private environment and credential files. The OCR subprocess exception was restricted to the Windows PowerShell executable running the fixed Windows OCR helper. The walkthrough's first Python example ran against FastAPI. Checked links and all 194 named Python definitions and source ranges across 30 files.

### Browser and performance

In a fresh temporary library, headless Microsoft Edge used the actual application JavaScript and FastAPI through an in-process ASGI transport. Browser requests were intercepted locally, with other origins blocked. The browser check covers rendering and integrated API behavior. It excludes TCP, reverse proxies and external providers.

- A corrupt file produced a 400 and a visible message. Uploaded and listed all three staff PDFs. The accommodation question used verified extraction. Both versions of the compound hotel and expense question returned correct pages and verified Qwen selection. The meal question was unknown. Opened matching source previews.
- Filtered to travel.pdf page 1 and got no answer. Allowing page 2 returned the correct rate. A repeat showed the original mode plus the cached label. Cleared filters, reloaded, checked three persisted entries, removed travel.pdf, verified two remaining entries and an unknown hotel answer at 390 px with no horizontal overflow or JavaScript errors. Service reopen tests separately cover process-level persistence.
- One cold service construction took 65 ms, excluding interpreter and imports. Initial upload took 14,897 ms including 14,881 ms for lazy encoder loading and embedding. Subsequent uploads took 62 and 65 ms including 44 and 48 ms of embedding. First question took 14,573 ms, with 14 ms query encoding, 2.3 ms vector search, 1.3 ms lexical retrieval, 150 ms chunk reranking and 14,325 ms local selection including cold model load. Warm compound answers took 1,209 and 1,318 ms. One scoped first request took 1,002.14 ms including 969 ms for selection. Exact repeat took 7.61 ms with no additional inference. These are service timings for small fictional PDFs on one workstation.
- Test repairs included waiting for the invalid-upload notice, timing class methods instead of binding a shared unfiltered index into scoped copies, waiting for a new answer and matching the rendered uppercase cache label. The corrected workflow completed end to end.

### Safety and integration checks

- Six concurrent copies of a question in one session required one retrieval. Tests check TTL, independent sessions, filter and configuration changes, answer-copy isolation, cache bypass, upload/delete invalidation, a second writer deleting data and stale source rejection. The browser used the actual memory cache.
- **Redis is unverified on a live server.** Offline tests simulated Redis command responses, wire framing, transport unavailability and tampering. No package or service was installed. Only an explicitly configured local Redis endpoint is supported. Single-process signatures, bounded memory mirroring and the lack of authenticated isolation limit this design to local testing.
- Windows OCR recognized a fictional PNG, an EXIF-rotated JPEG and two PDF pages including native text. A Pillow single-frame JPEG attribute issue was fixed and rerun. Checks cover invalid images, preview boxes, scan suppression and cascading deletion. OCR confidence, structured table reconstruction, arbitrary rotation, severe skew, multilingual accuracy and diagrams are unverified. PaddleOCR, Tesseract and EasyOCR comparisons require separate approved software.
- Hosted calls used controlled HTTP responses. The tests cover model and endpoint changes, invalid IDs, simulated rate limiting and cooldown, and a local fallback failure. Real NVIDIA availability, costs, retry behavior with a provider and credentials were not tested. No external traffic or key was needed. No semantic cache or Qwen query expansion was enabled.
- [Evaluation details](evaluation.md) separate development from new wording. [Design notes](architecture.md) describe scope, cache behavior, optional features, upgrade and rollback. Remaining risks include matching unseen proper nouns, unrecognized headings, conflicting policies with different wording, malicious PDF text and rare overlap cases. Validate on new documents before expanding beyond a local demo.

## Earlier release evidence

## Token and hybrid retrieval release

**86 passed, 0 failed, 0 skipped in 51.82 seconds.** Executed the full suite on Python 3.11 in the staged project with the local MiniLM snapshot, MS MARCO cross-encoder, Qwen weights, separate SQLite files and a guard blocking outbound connections and credential files. See the [reproduction command](../README.md) and [24-question comparison](evaluation.md).

- Tests exercise token limits, the special-token budget, configurable overlap, long and short inputs, currency, dates, source metadata, physical pages, malformed PDFs, custom resource limits, index compatibility, restart and deletion. The legacy overlap regression still runs against the original splitter in the evaluation package.
- Real FTS5 tests cover keyword recovery, rank fusion, migration and removal. The reranker test requires actual inference. Hosted provider failures and malformed source IDs use controlled responses. Hosted API availability and key authentication were not tested.
- All five requested paraphrases produced the expected price, borrowing period or filing deadline. One early benchmark gave a charge when asked for a discount. A missing-qualifier guard and regression against a different subject were added before repeating the entire four-way benchmark. This test set was used for development.
- Offline Microsoft Edge used the current HTML, JavaScript and CSS with intercepted requests routed through FastAPI in-process. The test rejected an invalid file, loaded three samples, displayed an extractive fallback for the accommodation paraphrase and a verified Qwen selection for the two-document question, opened each cited passage, showed an unsupported answer, reloaded the library, deleted travel.pdf and checked abstention and layout at mobile width. No browser requests went to external sites.
- The two new PDFs were generated locally with PyMuPDF and each of the four rendered pages was visually inspected. The finished PDFs require no PDF generation dependency.
- Legacy nonempty indexes are deliberately blocked for search and new uploads. Their original text can be previewed, but the missing chunk-profile provenance cannot be reconstructed reliably. Follow the [upgrade instructions](../README.md). Backup recovery, OCR, multi-user isolation, model availability on a fresh machine and performance at production scale remain unverified.

## Historical project checks

The following records and earlier screenshots predate this release. Their behavior, limits, counts and timings describe those specific versions.


**57 passed, 0 failed, 0 skipped in 181.55 seconds.** Ran the complete suite with the installed Python packages, cached MiniLM and supported local Qwen. The release includes 37 regression cases, ten grounding cases, four handoff cases, four delivery cases and two end-to-end workflows. The earlier baseline and its screenshots are preserved below.

**Live app.** On this Windows machine, the prior server took 2.75-3.14 seconds to return the same incorrect Python bullet for two different questions. In an isolated database MiniLM took 55.16 seconds to ingest the three-page assignment from cold and 4.37 seconds on a repeat. The CLI now begins loading in the background. Initial uploads can still wait for the weights. These measurements are specific to one run.

After restarting the CLI using the local project configuration, the loopback health, document list, HTML, CSS and JS routes returned HTTP 200. Three variants of the same functional-requirements question, including two misspellings, returned identical answers and page-one references for all eight items in 0.297, 0.020 and 0.022 seconds. The non-functional question returned a separate six-item list in 0.019 seconds. A subsequent run with greeting normalization returned help for "hii", "hello", "Heyyyy!" and "hiiii" in 5-9 ms. "Hii, what is the functional requirements?" returned the identical eight-item list in 37 ms. The first section request after that restart took 532 ms. These timings measure deterministic section lookup. Ordinary model inference can take considerably longer.

**Browser.** In an isolated offline Edge session, real FastAPI routes and the assignment text with fixed test vectors exercised the same four questions, greeting, three distinct source buttons, page highlights and mobile width. Unexpected vector inference would have failed the test. The regular workflows below exercise actual embeddings and local generation. Additional tests covered an unrelated emergency-procedures list, a reimbursement typo, duplicate headings across two files, ambiguous spelling and deletion.

**Regression caught.** An intermediate run passed 48 of 49 cases. Spelling correction changed "approves" to "approved", changing retrieval for the flights question. The matcher now preserves words whose normalized forms agree. Its regression test covers the original wording and a greeting followed by the question. The real MiniLM workflow then found the finance director on travel page 1.

**Configuration.** A temporary file and fake key exercised offline defaults, changed model names and base URLs, process overrides, built-in providers, unsafe endpoint rejection and redaction. The HTTP client was mocked for hosted API requests. No live hosted compatibility, credentials or paid calls were tested. The ZIP includes the example configuration only.

## Previous acceptance baseline

**36 passed, 0 failed, 0 skipped in 116.22 seconds.** Ran the full suite from a fresh ZIP extraction with Python 3.11, the cached MiniLM encoder, and the supported Qwen checkpoint. See the [full validation command](../README.md). No hosted model was contacted.

| Test file | Passed | Main assertions |
|---|---:|---|
| test_regression.py | 16 | PDF validation, rollback, concurrent deletion, chunk overlap, UI routes, model output rejection |
| test_handoff.py | 4 | Missing documents, mixed policies, correct pages, amounts crossing line and chunk boundaries |
| test_grounding.py | 10 | Counted objects, time units, locations and abstention |
| test_delivery.py | 4 | README examples with MiniLM, schema and links, 503 handling for missing weights and unavailable storage |
| test_workflow.py | 2 | Extractive and actual Qwen workflows, exact citations, deletion and restart |

The extractive workflow checked 22 questions before deletion. The Qwen workflow checked seven. Among five supported Qwen questions, the verifier accepted two real model selections and the extractive fallback supplied three answers. The unsupported questions returned no sources.

Six of ten additional grounding cases initially failed. The extractor treated an unrelated deadline or floor number as a count, confused a return from a trip with a filing location, and missed a deadline paraphrase. The revised checks require a quantity attached to the requested noun or time unit, exclude trip-return phrasing from location evidence, and recognize the deadline wording. All ten tests then passed, as did the targeted 15-case run including the offline API workflow and documentation tests.

The offline Edge check used the actual local Qwen model and the application from an extracted ZIP. Qwen selected both policies for the [combined answer](local-qwen.png). Both clickable references opened the matching page and chunk. The final browser rerun exercised nine chat requests. Qwen selected the combined answer, two hotel questions and the deadline paraphrase used the verified fallback, and five abstained before generation. These included the three corrected count and location negatives, the unknown cancellation fee and the deleted hotel's limit. Invalid PDF rejection, manual re-upload and keyboard navigation also passed. All browser requests were routed in-process with external networking disabled.

The delivery tests compare README examples with actual API responses, substituting the random document ID. They also check schema routes, relative links, missing local weights and an unavailable index. Reproduce them with `python -m pytest -q tests/test_delivery.py tests/test_grounding.py`. The original smoke and handoff results below are historical subsets.

## Local model and retrieval

The interrupted staged evaluation was restarted before integration. It used three two-page sample PDFs, cached MiniLM, the pinned local Qwen checkpoint, a fresh SQLite database and the real Python generation path. The checks compared answer text and document/page pairs, verified source chunks against SQLite and tested removal.

| Question | Verified response | Selection |
|---|---|---|
| Hotel limit | USD 180, travel p. 2 | Extractive fallback, Qwen returned 180 |
| Hotel limit plus filing deadline | USD 180 and 14 calendar days, travel p. 2 and expenses p. 1 | Qwen selected both |
| Laptop loan period | 21 days, equipment p. 1 | Qwen selected the relevant passage |
| Filing deadline | 14 calendar days, expenses p. 1 | Extractive fallback, extra selection rejected |
| Laptop and charger return | Service desk on level three, equipment p. 2 | Extractive fallback, free text rejected |
| Cancellation fee and dental allowance (separate queries) | Two abstentions, empty sources | No generation |
| Hotel and combined query after travel deletion | Two abstentions, empty sources | No generation |

Nine service checks passed. Two of five real model selections passed the verifier. Three answers relied on fallback. The first model load is slow on CPU. The model is optional. This small sample says little about other policies, PDF layouts or languages. These questions also informed retrieval tuning.

## API smoke check

Ran in-process FastAPI TestClient checks on a fresh database. The first test harness blocked Windows asyncio's internal socket pair before the application ran. Allowed only that internal pair and repeated with external connections blocked. All nine checks passed (schema, health, empty list, missing chunks, valid and unknown sample, invalid upload, empty-index chat, blank alias request).

## Frontend and integration

- Ran the installed Microsoft Edge in an isolated, offline context. Playwright intercepted page requests and passed the real HTTP payloads to the FastAPI app through HTTPX ASGITransport. No network service or canned responses were used. The default browser workflow used real MiniLM and extractive answers.
- Verified sample ingestion, the two-policy question, both reference buttons, highlighted page 2 text, unsupported question, reload, mobile question entry, document preview, deletion, cleared chat, post-deletion abstention, invalid upload and a successful manual re-upload under a new name. The new answer cited that name.
- The first sandboxed attempt could not open the browser driver pipe. The approved isolated run succeeded. Fixed the default icon request, an overly broad privacy statement, drawer focus and mobile hit targets. Verified Shift+Tab, Tab and Escape inside the drawer, including closing the preview before the drawer. Shortened a wrapping composer hint at 320 px and rechecked the layouts at 320, 390, 768, 1024 and 1340 px.
- Captures show the [desktop workspace](desktop.png), [mobile workspace](mobile.png), [two-source answer](answer.png) and [highlighted source](preview.png).
- Checked launcher argument handling for both modes, unknown model rejection and loopback binding using a test double for the server start. The server was not left running. Checked dependency pins, parsed README JSON and links, compared the seven sample questions with the workflow cases, and verified readable text on all six sample pages.
- The regular regression suite uses a fixed vector for storage-focused tests and simulated invalid generations for fallback cases. These checks are separate from the workflows with the actual encoder and local generator.
- Hosted NVIDIA and Groq had simulated response checks only. External connectivity, API keys, account access, provider availability, paid usage and clean-machine installation were not tested in this baseline. No multilingual, OCR or load test was performed.

## Reproduce

From the application root use the [README validation commands](../README.md). Run the regression module by itself for fast feedback. For full coverage supply the pinned file to the optional Qwen test. That workflow deliberately fails if every model selection falls back, even when the final text is correct. The test also checks each expected source against the chunk endpoint and confirms database deletion after a restart.

## Initial suite result

On this Windows workstation with Python 3.11 and the cached weights, pytest -q -s tests completed with **18 passed, 0 skipped, 0 failed in 109.28 seconds**. This includes 16 regression cases and two real HTTP application workflows. The extractive workflow included 18 policy questions before deletion. The Qwen workflow repeated the seven published questions, accepting two of five generated selections. The workflows also checked malformed uploads, physical pages, deletion, retained records and reopening the database. The MiniLM loader reported an unused position_ids buffer. Embeddings and retrieval still passed the checks.

## Handoff suite result

**22 passed, 0 skipped, 0 failed in 124.25 seconds** with the optional Qwen checkpoint supplied. The rerun exercised the delivered application with the 18 original cases plus the four handoff cases below. Qwen again passed verification on two out of five selections. The other three returned the expected extractive answer. The application code is unchanged since the previous browser run.

## Handoff verification

The earlier scripts printed answers. Only the three-document script asserted upload status. The new [handoff tests](../tests/test_handoff.py) check every question in both scripts against the actual service using fresh temporary databases. Run `python -m pytest -q tests/test_handoff.py` for these four cases. MiniLM must be present for the API test.

- The two-document library returned the 21-day loan period and USD 180 nightly limit. It correctly withheld the expense deadline until expenses.pdf was added.
- The expanded library answered the combined laptop and filing question with equipment.pdf p. 1 and expenses.pdf p. 1. The office pet policy remained unknown. Each expected fact had to occur in both the answer and the cited chunk on the expected page.
- GET /documents/{id}/chunks returned 200 and two passages for each sample. Missing and deleted IDs returned 404. A new service instance reopened the same database and verified both surviving and deleted IDs.
- Synthetic page tests checked that a price does not satisfy a date question. A USD 95 amount remained attached to its statement across a newline and at the 110-word boundary. Both cited the correct page.
- These are application-level tests through FastAPI TestClient. No live HTTP listener, external provider or model download was needed.

## Python walkthrough verification

The [walkthrough](python-walkthrough.md) was added after the integrated checks above. The current Python syntax-tree inventory matches 19 source files, 8 classes and 95 named functions and methods to the guide, including nested helpers. Each local file link and JavaScript function name was checked against the package.

Executed the printed example with the actual FastAPI application, cached MiniLM encoder and a temporary SQLite database. Its output matched the guide. Verified both source pages, the cited price, a 404 on preview after deletion, and abstention after losing one policy. With the same models, files and question, limiting search to one chunk caused abstention. Restoring four returned both sources. The expense-only question still returned 14 calendar days after deleting the travel document.

The initial walkthrough update changed documentation only. The release check compares all other files with the archive that passed the 36-test suite and the offline Edge integration run. No live hosted inference or external network calls were used.
