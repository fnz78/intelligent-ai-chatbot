# Development Guide

Practical guide for setting up, maintaining, extending, and contributing to **EduChat — Intelligent AI Chatbot Application**.

---

## 1. Prerequisites & Environment

- **Python 3.11+** recommended (`.python-version` pins `3.12` for Streamlit Community Cloud; local development has been verified on Python `3.14.0` with native wheels).
- **Git** installed locally.
- **No API keys or secrets required.**

### Virtual Environment Setup

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

*(Optional)* Enable NLTK's Punkt tokenizer locally:
```bash
python -c "import nltk; nltk.download('punkt_tab')"
```
If `tokenizers/punkt_tab/english/` is not installed, `TextPreprocessor` automatically uses its deterministic offline regex tokenizer without crashing or attempting network downloads.

---

## 2. Project Conventions & Standards

- **PEP 8 & formatting:** Managed via `ruff` (`pyproject.toml`: line length `88`, rules `E, F, I, B, UP, N`).
- **Type hints & docstrings:** Required on all public classes, methods, and helper functions.
- **Path portability:** Always build filesystem paths from `config.settings.BASE_DIR` (`Path(__file__).resolve().parent.parent`). Never hardcode absolute paths like `C:\...` or rely on bare relative strings when modules may be imported from different working directories.
- **Layer separation:**
  - `app.py` only handles Streamlit rendering and `st.session_state`.
  - Never import `nltk`, `scikit-learn`, or read `data/intents.json` directly in `app.py`.
- **Single source of truth for data validation:** All JSON loading and schema checks live in `chatbot/data_loader.py`.
- **Per-session state isolation:** Keep `ChatbotEngine` inside `st.session_state` so each browser session has an isolated `ContextManager` history.

---

## 3. Daily Developer Commands

```bash
# Run the web application
streamlit run app.py

# Run all automated offline tests
pytest

# Check lint rules
ruff check .

# Verify formatting (or drop --check to auto-format)
ruff format --check .
```

---

## 4. How to Add New Intents

1. Open `data/intents.json`.
2. Add a new object inside `"intents"` following the schema:
   ```json
   {
     "tag": "python_decorators",
     "category": "python_faq",
     "patterns": [
       "what is a decorator in python",
       "explain python decorators",
       "how does @decorator work"
     ],
     "responses": [
       "A decorator wraps a function to extend its behavior without modifying its source code."
     ],
     "context_hint": "python_decorators"
   }
   ```
3. Run `pytest` and `ruff check .` — `load_intent_dataset()` automatically checks uniqueness, non-empty patterns/responses, and `fallback_tag` integrity.
4. Test both positive paraphrases and unrelated out-of-domain queries to verify confidence separation around `CONFIDENCE_THRESHOLD` (`0.35`).

---

## 5. How to Extend the Architecture

- **Adding a new domain JSON file:** Extend `load_intent_dataset()` to accept `Path | Sequence[Path]`, merge validated `IntentRecord` tuples while checking for duplicate tags across files, and keep `ChatbotEngine` and `app.py` unchanged.
- **Adding an optional LLM fallback later:** Inject a small fallback responder object into `ChatbotEngine` via `__init__` and call it only when `result.is_fallback` is `True`. Local NLP handles known educational FAQs instantaneously and offline.
- **Adding entity extraction later:** Inject an optional `EntityExtractor` collaborator into `ChatbotEngine` without modifying `IntentClassifier`.

---

## 6. Git & Commit Guidelines

Never commit:
- `.venv/` or any virtual environment
- `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`
- `.env`, `.streamlit/secrets.toml`, or credentials
- Temporary files (`*.log`, `*.tmp`)

Suggested incremental commit style:
- `docs: add phase 1 requirements and phase 2 architecture`
- `chore: initialize project config, gitignore, and dependencies`
- `feat: implement core NLP classes and educational intent dataset`
- `feat: build Streamlit presentation layer and theme`
- `test: add offline pytest suite and fix validation ordering`
- `docs: add README, development, and testing guides`
