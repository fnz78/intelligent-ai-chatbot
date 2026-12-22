# EduChat — Intelligent AI Chatbot Application

A modular, NLP-based **General-Purpose Educational AI Assistant Chatbot** built with Python, NLTK, scikit-learn, NumPy, and Streamlit.

Designed as an Advanced Python project demonstrating clean Object-Oriented Programming (OOP), layered architecture, local intent classification with TF-IDF and cosine similarity, automated offline testing with `pytest`, code quality checks with `Ruff`, Git/GitHub workflow, and Streamlit Community Cloud readiness—**with zero external LLM APIs or paid credentials**.

---

## Features

- Interactive Streamlit chat UI using native `st.chat_message` and `st.chat_input`
- Welcome screen with clickable suggested starter prompts
- Text cleaning, normalization, contraction expansion, and technical-term handling (`tf-idf` → `tfidf`, `scikit-learn` → `scikitlearn`, `c++` → `cpp`)
- Local NLTK tokenization with an offline-safe regex fallback (no runtime internet downloads)
- Intent classification using TF-IDF bigrams `(1, 2)` + cosine similarity + in-vocabulary coverage weighting
- Configurable confidence threshold (`0.35` default) with graceful fallback responses
- 31 structured intents (30 trainable + `fallback`) covering:
  - Greetings, goodbyes, introductions, help, and small talk
  - Python FAQs (overview, data types, functions, OOP, error handling, virtual environments)
  - NLP FAQs (overview, tokenization, preprocessing, TF-IDF, cosine similarity, intent classification)
  - Programming concepts (variables/loops, algorithms & data structures, Git, testing, clean code)
  - AI fundamentals (AI overview, AI vs. ML vs. DL, supervised/unsupervised/RL, LLMs, ethics & limitations)
- Bounded conversation history and lightweight context tracking (`ContextManager`) with anti-repetition
- Sidebar chatbot status indicator (intents, patterns, threshold, tokenizer backend, message count, last intent)
- Toggleable intent & confidence metadata under assistant replies for educational inspection
- **New Conversation / Clear Chat** control resetting both UI and engine state
- Friendly input validation (empty/whitespace and oversized messages) and dataset error handling

---

## Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.11+ *(tested locally on 3.14.0; `.python-version` targets 3.12 for Cloud)* |
| Frontend / UI | Streamlit |
| NLP | NLTK *(with offline regex fallback)* |
| Classification | scikit-learn (`TfidfVectorizer`, `cosine_similarity`) |
| Numerical Ops | NumPy |
| Data Format | JSON |
| Testing | Pytest (`36` offline tests including Streamlit `AppTest`) |
| Linting & Formatting | Ruff |
| Version Control | Git & GitHub |
| Deployment | Streamlit Community Cloud |

---

## Project Structure

```text
intelligent-ai-chatbot/
├── app.py                          # Streamlit presentation layer only
├── requirements.txt                # Runtime dependencies (Streamlit Cloud)
├── requirements-dev.txt            # Runtime + pytest & ruff
├── pyproject.toml                  # Pytest & Ruff configuration
├── .gitignore                      # Excludes venv, caches, secrets, temp files
├── .python-version                 # Target Python version for Streamlit Cloud (3.12)
├── .streamlit/
│   └── config.toml                 # Monochrome + blue accent theme
│
├── config/
│   ├── __init__.py
│   └── settings.py                 # pathlib-based paths & defaults
│
├── chatbot/
│   ├── __init__.py                 # Public package exports
│   ├── exceptions.py               # ChatbotError, IntentDataError
│   ├── models.py                   # Frozen dataclasses
│   ├── data_loader.py              # Single validated JSON loader
│   ├── preprocessor.py             # TextPreprocessor
│   ├── classifier.py               # IntentClassifier
│   ├── response_generator.py       # ResponseGenerator
│   ├── context_manager.py          # ContextManager
│   └── engine.py                   # ChatbotEngine + build_default_engine
│
├── data/
│   └── intents.json                # 31 intents, 220 patterns, 93 responses
│
├── tests/
│   ├── __init__.py
│   ├── conftest.py                 # Shared tmp_path & offline fixtures
│   ├── test_preprocessor.py
│   ├── test_classifier.py
│   ├── test_response_generator.py
│   ├── test_context_manager.py
│   └── test_engine.py
│
├── docs/
│   ├── REQUIREMENTS.md             # SRS & scope
│   ├── ARCHITECTURE.md             # Layered architecture, OOP & dataset design
│   ├── DEVELOPMENT.md              # Setup, standards, Git & extension guide
│   └── TESTING.md                  # Test strategy, matrix & results
│
└── assets/
    └── screenshots/                # Place UI screenshots here
```

---

## Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/fnz78/intelligent-ai-chatbot.git
cd intelligent-ai-chatbot
```

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
For development (includes `pytest` and `ruff`):
```bash
pip install -r requirements-dev.txt
```

For runtime only (matches Streamlit Community Cloud):
```bash
pip install -r requirements.txt
```

*(Optional)* If you want NLTK's Punkt tokenizer instead of the built-in offline regex fallback:
```bash
python -c "import nltk; nltk.download('punkt_tab')"
```

---

## Running the Application

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`).

---

## Testing & Code Quality

All tests run **100% offline** with no external APIs:

```bash
pytest
ruff check .
ruff format --check .
```

Latest verified results:
- `pytest`: **36 passed**
- `ruff check .`: **All checks passed!**
- `ruff format --check .`: **All files formatted**

See [docs/TESTING.md](docs/TESTING.md) for the full test matrix and manual UI checklist.

---

## Screenshots

Save screenshots of your running Streamlit app inside `assets/screenshots/` (for example `welcome.png`, `chat_conversation.png`, and `sidebar_status.png`), then link them here using relative paths:

```markdown
![Welcome Screen](assets/screenshots/welcome.png)
![Chat Conversation](assets/screenshots/chat_conversation.png)
```

---

## Deployment (Streamlit Community Cloud)

1. Push the repository to GitHub (`main` branch).
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
3. Select repository `fnz78/intelligent-ai-chatbot`, branch `main`, and main file path `app.py`.
4. Confirm `requirements.txt`, `.python-version`, `.streamlit/config.toml`, and `data/intents.json` are committed to the repo.
5. Click **Deploy!** and verify the live app starts, renders the welcome screen, answers sample prompts, falls back cleanly on unknown queries, and clears chat history.

---

## Documentation

- [Requirements (SRS)](docs/REQUIREMENTS.md)
- [Architecture & Dataset Design](docs/ARCHITECTURE.md)
- [Development Guide](docs/DEVELOPMENT.md)
- [Testing Documentation](docs/TESTING.md)

---

## Future Enhancements

- Optional LLM fallback provider injected into `ChatbotEngine` for out-of-domain turns
- Multi-domain intent packs loaded through `chatbot/data_loader.py`
- Lightweight entity extraction (e.g., user names or library topics)
- Persistent conversation storage (SQLite) across browser refreshes
