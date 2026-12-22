# Testing Documentation

Overview of the automated offline test strategy, requirement coverage, verified results, and manual UI checklist for **EduChat — Intelligent AI Chatbot Application**.

---

## 1. Test Strategy

- **Framework:** `pytest` (configured in `pyproject.toml` with `testpaths = ["tests"]`, `pythonpath = ["."]`, `addopts = "-v"`).
- **Offline guarantee:** Zero network access, zero live API calls, and deterministic regex tokenization via the shared `preprocessor` fixture (`use_nltk=False`).
- **Isolation:** Data-error tests use `pytest`'s built-in `tmp_path` fixture so `data/intents.json` is never mutated.
- **UI wiring:** Verified via Streamlit's headless `AppTest` using `BASE_DIR / "app.py"` for working-directory portability.

---

## 2. Running Tests & Quality Checks

```bash
pytest
ruff check .
ruff format --check .
```

Run a single module while iterating:
```bash
pytest tests/test_classifier.py
```

---

## 3. Requirement-to-Test Traceability Matrix

| Requirement | Test Module | Key Cases Covered |
|---|---|---|
| FR-03, FR-04 (Preprocessing & Tokenization) | `tests/test_preprocessor.py` (9 tests) | Case/punctuation/whitespace normalization, contraction expansion, `tf-idf`/`scikit-learn`/`c++` normalization, stopword toggle, short-intent preservation, empty/punctuation-only inputs, non-string `TypeError` |
| FR-05, FR-06, FR-11 (Classification, Threshold & Data Validation) | `tests/test_classifier.py` (12 tests) | Known intent accuracy, empty/OOV fallback, threshold boundary comparison, `predict()` before `fit()`, invalid threshold, empty trainable patterns, missing/corrupted JSON, duplicate tags, missing `metadata`, `fallback_tag` validation ordering, empty `patterns`/`responses` |
| FR-08, FR-09 (Response Generation & Fallback) | `tests/test_response_generator.py` (5 tests) | Valid intent reply, anti-repetition with seeded RNG, fallback/unknown tag handling, single-response intents, invalid initialization |
| FR-07, FR-10 (History & Context) | `tests/test_context_manager.py` (5 tests) | Message ordering & UTC timestamps, shallow copy isolation, `max_messages` bounding, `last_intent`/`last_topic`/`last_assistant_response`, `clear()`, invalid role/limit errors |
| FR-02, FR-11, End-to-End & UI Smoke | `tests/test_engine.py` (5 tests) | Full 31-intent dataset conversation, empty/oversized/unknown inputs, non-string input, missing/broken dataset startup error, headless Streamlit `AppTest` flow (welcome → prompt → blank warning → sidebar Clear Chat) |

---

## 4. Latest Verified Automated Results

- **Environment:** Windows, Python `3.14.0`, `pytest 9.2.0`, `ruff 0.17.8`
- **Command:** `pytest` → **`36 passed in 5.47s`**
- **Command:** `ruff check .` → **`All checks passed!`**
- **Command:** `ruff format --check .` → **`21 files already formatted`**

### Bugs Caught & Fixed Through Testing
1. **NLTK 3.9+ `punkt_tab` resource check** (`chatbot/preprocessor.py`): Updated `_has_nltk_tokenizer()` to verify `tokenizers/punkt_tab/english/` directly instead of falling for legacy `punkt`.
2. **TF-IDF OOV false positives** (`chatbot/classifier.py`): Added in-vocabulary coverage weighting (`raw_score * coverage`) and tuned `CONFIDENCE_THRESHOLD` to `0.35` so unrelated queries like `"Recipe for chocolate cake"` and `"How to bake bread?"` cleanly fall back.
3. **Validation warning cleared by `st.rerun()`** (`app.py`): Stored warnings in `st.session_state.validation_warning` so users see blank/oversized input feedback after rerun.
4. **Schema error ordering** (`chatbot/data_loader.py`): Validated `fallback_tag` existence in a first pass so missing `fallback_tag` reports the exact root cause instead of blaming the orphaned `"fallback"` intent's empty pattern list.
5. **Relative `AppTest` path** (`tests/test_engine.py`): Replaced `"app.py"` with `BASE_DIR / "app.py"` so tests work from any directory.

---

## 5. Manual UI Verification Checklist

Run `streamlit run app.py` and confirm:

- [ ] Welcome card and 6 clickable suggested prompt buttons appear on initial load.
- [ ] Sidebar shows `Online · Local NLP`, `31` intents, `220` patterns, threshold `0.35`, and tokenizer backend.
- [ ] Clicking a suggested prompt submits it and renders differentiated user/assistant chat bubbles.
- [ ] Toggling **Show intent & confidence** shows/hides the caption under assistant replies.
- [ ] Submitting an out-of-domain query (e.g., `"Recipe for chocolate cake"`) triggers a friendly fallback reply.
- [ ] Submitting whitespace-only input shows a friendly warning without adding blank messages.
- [ ] Clicking **New Conversation / Clear Chat** resets history and returns to the welcome screen.
- [ ] Layout looks clean and responsive on both desktop and narrow mobile widths.
