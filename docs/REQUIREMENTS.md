# Software Requirements Specification (SRS)

**Project:** Intelligent AI Chatbot Application (General-Purpose Educational AI Assistant)
**Version:** 1.0 (MVP)
**Status:** Drafted & Approved Scope (Phase 1)

---

## 1. Project Overview & Objectives

Build a professional, modular, NLP-based **General-Purpose Educational AI Assistant Chatbot** using Python and Streamlit.

The chatbot accepts natural language queries, preprocesses text, classifies user intent using lightweight local NLP techniques (TF-IDF + cosine similarity), applies a configurable confidence threshold, generates relevant educational responses, and maintains conversation history with graceful fallback handling.

### Educational Objectives
- Demonstrate clean Object-Oriented Programming (OOP) and separation of concerns.
- Apply foundational NLP concepts (normalization, tokenization, vectorization, similarity scoring).
- Practice professional software engineering: configuration management, `pathlib`-based portable paths, automated testing (`pytest`), linting (`ruff`), Git/GitHub workflow, documentation, and cloud deployment.

### Scope Decision
- **Chatbot type:** Hybrid local NLP chatbot (rule/pattern dataset + TF-IDF cosine similarity + fallback mechanism).
- **Domain:** General-Purpose Educational AI Assistant (greetings, goodbyes, introductions, help, small talk, Python FAQs, NLP FAQs, programming concepts, AI fundamentals, fallback handling).
- **No external LLM API:** Version 1.0 runs completely locally with zero API keys or paid services.

---

## 2. Target Users
- Python/CS students learning programming, NLP, and AI fundamentals.
- Instructors and reviewers evaluating software architecture, OOP design, and engineering practices.

---

## 3. Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| Language | Python 3.11+ *(note: local dev currently uses 3.14.0; see Section 8)* | Application logic |
| Presentation | Streamlit | Interactive chat web UI |
| NLP | NLTK | Text tokenization and optional stopword handling |
| Classification | scikit-learn (`TfidfVectorizer`, `cosine_similarity`) | Intent matching and confidence scoring |
| Numerical Ops | NumPy | Similarity score arrays and indexing |
| Dataset | JSON | Structured intent, pattern, and response storage |
| Testing | Pytest | Unit and integration testing (offline) |
| Code Quality | Ruff | Linting and formatting |
| Version Control | Git & GitHub | Change tracking and remote hosting |
| Deployment | Streamlit Community Cloud | Public hosting |

---

## 4. Functional Requirements

| ID | Requirement | Acceptance Criteria | Priority |
|---|---|---|---|
| FR-01 | Interactive chat interface | Uses Streamlit native chat components (`st.chat_message`, `st.chat_input`). | MVP |
| FR-02 | Natural language input | Accepts free-form text questions from users. | MVP |
| FR-03 | Text cleaning & normalization | Lowercases text, handles punctuation/noise safely, normalizes whitespace. | MVP |
| FR-04 | Tokenization | Splits cleaned text into meaningful tokens using NLTK (with offline-safe fallback). | MVP |
| FR-05 | Intent classification | Uses TF-IDF vectors and cosine similarity against `data/intents.json` patterns. | MVP |
| FR-06 | Confidence threshold | Computes a similarity score in `[0.0, 1.0]`; scores below `CONFIDENCE_THRESHOLD` route to `fallback`. | MVP |
| FR-07 | Context & conversation history | Stores ordered turns with role, content, timestamp, detected intent, confidence, and topic hint; tracks last intent/topic. | MVP |
| FR-08 | Response generation | Returns an appropriate response for the matched intent and avoids repeating the immediate previous reply when multiple responses exist. | MVP |
| FR-09 | Fallback handling | Returns helpful fallback responses for unknown, out-of-domain, or low-confidence queries. | MVP |
| FR-10 | Clear conversation / new chat | Resets both the UI message view and `ContextManager` state cleanly. | MVP |
| FR-11 | Input validation & error handling | Rejects/handles empty, whitespace-only, non-string, and overly long inputs; handles missing or invalid JSON data without crashing. | MVP |
| FR-12 | Suggested example prompts | Displays clickable starter prompts in the UI covering key educational categories. | MVP |
| FR-13 | Welcome screen & status | Shows welcome message, clear user/assistant differentiation, and chatbot/model readiness status. | MVP |

---

## 5. Non-Functional Requirements

- **Maintainability & PEP 8:** Follow PEP 8, pass `ruff check` and `ruff format --check`, use descriptive names, type hints, and docstrings on public classes/methods.
- **Modular Architecture:** Separate presentation, orchestration, NLP, response generation, context state, data, and tests. No core NLP code inside `app.py`.
- **OOP Discipline:** Implement 5 focused classes (`TextPreprocessor`, `IntentClassifier`, `ResponseGenerator`, `ContextManager`, `ChatbotEngine`) with dependency injection and minimal inheritance.
- **Path Portability:** Use `pathlib.Path` relative to project root (`BASE_DIR`). Zero hardcoded absolute paths.
- **Offline Reliability:** Application and automated tests must run with no internet access or external APIs.
- **Security:** No credentials, tokens, or API keys in source code. Clean `.gitignore`.
- **Performance:** Dataset fitting completes well under 1 second; single-turn inference returns in milliseconds.
- **Deployment Readiness:** Runs via `streamlit run app.py`; runtime dependencies declared in `requirements.txt`; required data files tracked in Git.

---

## 6. MVP vs. Future Enhancements

### Included in v1.0 (MVP)
- 5 core OOP classes and modular `chatbot/` package.
- Curated general-purpose educational `data/intents.json` covering 10 categories (31 intents: 30 trainable + `fallback`).
- Streamlit UI with sidebar controls, welcome screen, status badge, suggested prompts, and chat history.
- Unit + integration tests in `tests/` and `Ruff` checks.
- Documentation (`README.md`, `docs/REQUIREMENTS.md`, `docs/ARCHITECTURE.md`, `docs/DEVELOPMENT.md`, `docs/TESTING.md`).
- Git/GitHub setup and Streamlit Community Cloud configuration.

### Deferred (Future Enhancements)
- **Entity extraction** (e.g., user name or specific library names) — intentionally deferred to keep v1 aligned with the 5-class architecture.
- **External LLM / RAG integration** via a pluggable provider interface.
- **Additional domain packs** (e.g., Data Science, Web Dev, University Helpdesk) loaded from multiple JSON files.
- **Persistent conversation storage** (SQLite/database across browser refreshes).
- **Analytics & user feedback** (thumbs up/down on responses to identify low-confidence gaps).

---

## 7. Corrected Folder Structure & Path Decisions

Compared to the initial draft notes in `Project.txt`, the following corrections apply:

- **Root folder name:** `intelligent-ai-chatbot/` (matches the workspace and GitHub repository name instead of `ai-chatbot/`).
- **Documentation folder:** `docs/` contains `REQUIREMENTS.md`, `ARCHITECTURE.md`, `DEVELOPMENT.md`, and `TESTING.md`.
- **Testing folder:** `tests/` adds `conftest.py` (shared `tmp_path` fixtures) and `test_context_manager.py` (required for conversation history testing, omitted from the initial draft list).
- **Canonical paths:** `config/settings.py` defines `BASE_DIR = Path(__file__).resolve().parent.parent` and derives `DATA_DIR` and `INTENTS_FILE` from it so commands behave identically from any working directory and on Linux cloud deployment.

---

## 8. Key Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Local Python `3.14.0` vs. Cloud Python `3.11–3.13` | Package wheels may differ between dev and Streamlit Cloud | Pin `3.11` or `3.12` in `.python-version` for Cloud; verify dependency installs locally in Phase 3. |
| NLTK corpora missing offline | Runtime `LookupError` or slow downloads during startup/tests | Use NLTK tokenizer/stopwords when installed locally, with a clean built-in fallback so tests and app work offline. |
| Low cosine similarity on short paraphrases | Valid queries fall back unexpectedly | Keep intent patterns distinct and varied; tune configurable `CONFIDENCE_THRESHOLD` (set to `0.35` after Phase 4 tuning with coverage weighting). |
| Overlapping intent patterns across FAQs | Misclassification between similar intents (e.g., AI vs. ML) | Write crisp, discriminative patterns per intent and verify with confusion checks in Phase 7. |
| `Project.txt` left in repo root | Minor clutter when publishing | Decide before Phase 9 commit whether to keep as reference, move to `docs/`, or exclude via `.gitignore`. |

---

## 9. Requirement-to-Test Traceability (Planned)

| Requirement | Planned Test File(s) |
|---|---|
| FR-03, FR-04 | `tests/test_preprocessor.py` |
| FR-05, FR-06 | `tests/test_classifier.py` |
| FR-08, FR-09 | `tests/test_response_generator.py` |
| FR-07, FR-10 | `tests/test_context_manager.py` |
| FR-02, FR-11, End-to-end | `tests/test_engine.py` |
| FR-01, FR-12, FR-13 | Manual UI verification checklist documented in `docs/TESTING.md` |
