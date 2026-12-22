# System Architecture & Dataset Design

**Project:** Intelligent AI Chatbot Application (General-Purpose Educational AI Assistant)
**Version:** 1.0 (MVP)
**Status:** Draft for Review (Phase 2 — No Implementation Code Yet)

---

## 1. Architectural Principles

1. **Layered separation of concerns:** The Streamlit UI never imports `scikit-learn`, `nltk`, or reads `intents.json` directly.
2. **Dependency injection (DI):** `ChatbotEngine` receives its collaborators (`TextPreprocessor`, `IntentClassifier`, `ResponseGenerator`, `ContextManager`) through `__init__`, making unit testing with mocks/fakes and future LLM swapping straightforward.
3. **Pragmatic OOP:** Five focused classes with single responsibilities. No unnecessary inheritance hierarchies or abstract base classes until a second provider is actually implemented (extension seams are documented cleanly in Section 9).
4. **Portable paths:** All filesystem paths derive from `BASE_DIR = Path(__file__).resolve().parent.parent` in `config/settings.py`.
5. **Fail-safe behavior:** Missing/malformed intent data raises explicit, informative domain errors during loading so the UI can show a friendly status error instead of a raw stack trace.

---

## 2. Layered System Architecture

```mermaid
flowchart TD
    UI["Presentation Layer\n(app.py — Streamlit)"]
    Engine["Application Layer\n(ChatbotEngine)"]
    Config["Configuration\n(config/settings.py)"]

    subgraph Core["NLP, Response & Context Layers (chatbot/)"]
        Prep["TextPreprocessor\n(cleaning & tokenization)"]
        Clf["IntentClassifier\n(TF-IDF + cosine similarity)"]
        Resp["ResponseGenerator\n(response selection & fallback)"]
        Ctx["ContextManager\n(history & last topic/intent)"]
    end

    Data["Data Layer\n(data/intents.json)"]
    Tests["Testing Layer\n(tests/ — pytest, offline)"]

    UI --> Engine
    UI --> Config
    Engine --> Prep
    Engine --> Clf
    Engine --> Resp
    Engine --> Ctx
    Clf --> Prep
    Clf --> Data
    Resp --> Data
    Tests -.-> Prep
    Tests -.-> Clf
    Tests -.-> Resp
    Tests -.-> Ctx
    Tests -.-> Engine
```

---

## 3. Target Project Structure (Corrected)

```text
intelligent-ai-chatbot/
├── app.py                          # Streamlit presentation layer only
├── requirements.txt                # Runtime dependencies (Streamlit Cloud)
├── requirements-dev.txt            # Dev/test dependencies (pytest, ruff)
├── pyproject.toml                  # Ruff & pytest configuration
├── README.md                       # Project overview, setup, run, test, deploy
├── .gitignore                      # Excludes venv, caches, secrets, temp files
├── .python-version                 # Target Python version for Streamlit Cloud
│
├── config/
│   ├── __init__.py
│   └── settings.py                 # pathlib paths, thresholds, UI defaults
│
├── chatbot/
│   ├── __init__.py                 # Public package exports
│   ├── exceptions.py               # Lightweight custom exceptions (IntentDataError, etc.)
│   ├── models.py                   # Typed dataclasses (ChatMessage, ClassificationResult, BotReply)
│   ├── data_loader.py              # Single validated JSON intent loader (shared, no duplication)
│   ├── preprocessor.py             # TextPreprocessor
│   ├── classifier.py               # IntentClassifier
│   ├── response_generator.py       # ResponseGenerator
│   ├── context_manager.py          # ContextManager
│   └── engine.py                   # ChatbotEngine + factory builder
│
├── data/
│   └── intents.json                # General-purpose educational intent dataset
│
├── tests/
│   ├── __init__.py
│   ├── conftest.py                 # Shared fixtures (tmp_path valid/invalid JSON)
│   ├── test_preprocessor.py        # Normalization, tokenization, edge cases
│   ├── test_classifier.py          # Known/unknown intents, threshold, bad data
│   ├── test_response_generator.py  # Selection, anti-repeat, fallback, empty lists
│   ├── test_context_manager.py     # History, clear/reset, max size, last intent
│   └── test_engine.py              # End-to-end orchestration & error paths
│
├── docs/
│   ├── REQUIREMENTS.md             # Phase 1 SRS
│   ├── ARCHITECTURE.md             # Phase 2 Architecture & Dataset Design
│   ├── DEVELOPMENT.md              # Setup, coding standards, Git workflow
│   └── TESTING.md                  # Test matrix, commands, manual UI checks
│
└── assets/
    └── screenshots/                # UI screenshots referenced via relative paths
```

---

## 4. Dataset Design (`data/intents.json`)

- **`data/intents.json`:** `31` intents (`30` trainable + `1` `fallback`), `220` patterns, `93` responses.

### 4.1 Schema Definition

Using a top-level object with `metadata` and `intents` keeps the dataset self-describing and ready for future multi-domain packs:

```json
{
  "metadata": {
    "schema_version": "1.0",
    "domain": "general_educational_assistant",
    "title": "General-Purpose Educational AI Assistant",
    "description": "Structured intent dataset covering conversation basics, Python, NLP, programming concepts, and AI fundamentals.",
    "fallback_tag": "fallback"
  },
  "intents": [
    {
      "tag": "greeting",
      "category": "greetings",
      "patterns": [
        "hello",
        "hi there",
        "good morning",
        "hey assistant"
      ],
      "responses": [
        "Hello! I'm your educational AI assistant. What would you like to learn today?",
        "Hi there! Ask me about Python, NLP, programming concepts, or AI fundamentals."
      ],
      "context_hint": "general_chat"
    }
  ]
}
```

### 4.2 Field Rules & Validation Contract

| Field | Type | Required | Rules |
|---|---|---|---|
| `metadata.schema_version` | `str` | Yes | Semver-like string (`"1.0"`). |
| `metadata.domain` | `str` | Yes | Snake-case domain identifier. |
| `metadata.fallback_tag` | `str` | Yes | Must match an existing intent `tag` in `intents`. |
| `intents` | `list[dict]` | Yes | Non-empty list of intent objects. |
| `intents[].tag` | `str` | Yes | Unique, non-empty, snake_case identifier. |
| `intents[].category` | `str` | Yes | One of the 10 supported category labels. |
| `intents[].patterns` | `list[str]` | Yes | At least 1 non-empty string for trainable intents; `[]` allowed for `fallback`. |
| `intents[].responses` | `list[str]` | Yes | At least 1 non-empty string for every intent (including `fallback`). |
| `intents[].context_hint` | `str` | No | Optional short topic key saved by `ContextManager` (defaults to `tag`). |

Validation runs in a single shared loader function (no duplicated JSON parsing across `IntentClassifier` and `ResponseGenerator`), raising a clear `IntentDataError` if:
- The file does not exist.
- The JSON syntax is invalid.
- Required keys are missing or have wrong types.
- Duplicate `tag` values exist.
- Zero trainable patterns exist across non-fallback intents.
- The `fallback_tag` intent is missing or has no responses.

### 4.3 Intent Taxonomy (All 10 Requested Categories)

Target size for v1.0: **31 intents** (30 trainable + 1 `fallback`), **7–8 varied patterns** per trainable intent (~215 patterns total), and **3 educational responses** per intent (~93 responses total).

| # | Category | Planned Intent Tags | Focus / Example Questions |
|---|---|---|---|
| 1 | `greetings` | `greeting` | "hi", "hello", "good afternoon", "hey" |
| 2 | `goodbyes` | `goodbye` | "bye", "see you later", "goodbye", "exit" |
| 3 | `introductions` | `bot_introduction`, `bot_capabilities` | "who are you?", "what is your name?", "what can you do?" |
| 4 | `help` | `help` | "help", "how do I use this?", "what topics can you answer?" |
| 5 | `small_talk` | `small_talk_how_are_you`, `small_talk_thanks`, `small_talk_compliment` | "how are you?", "thank you", "you are awesome" |
| 6 | `python_faq` | `python_overview`, `python_data_types`, `python_functions`, `python_oop`, `python_error_handling`, `python_virtual_env` | "what is Python?", "list vs tuple", "what is a class?", "try/except", "why use venv?" |
| 7 | `nlp_faq` | `nlp_overview`, `nlp_tokenization`, `nlp_preprocessing`, `nlp_tfidf`, `nlp_cosine_similarity`, `nlp_intent_classification` | "what is NLP?", "what is tokenization?", "explain TF-IDF", "how does cosine similarity work?" |
| 8 | `programming_concepts` | `prog_variables_loops`, `prog_algorithms_ds`, `prog_git_basics`, `prog_testing_basics`, `prog_clean_code` | "what is a loop?", "array vs dictionary", "what is Git?", "why write unit tests?", "what is PEP 8?" |
| 9 | `ai_fundamentals` | `ai_overview`, `ai_ml_vs_ai`, `ai_supervised_unsupervised`, `ai_llm_basics`, `ai_ethics_limitations` | "what is AI?", "AI vs ML", "supervised learning", "what is an LLM?", "AI limitations" |
| 10 | `fallback` | `fallback` | *(empty `patterns: []`; triggered on low confidence, empty tokens, or unknown queries)* |

### 4.4 Pattern Authoring Guidelines (For High Accuracy)
- Include both **question forms** ("what is TF-IDF?") and **keyword/phrase forms** ("explain tfidf", "tfidf meaning").
- Avoid putting generic words like "what is" alone as the primary distinguishing signal — pair them with domain terms.
- Keep `ai_overview`, `ai_ml_vs_ai`, and `ai_llm_basics` patterns clearly differentiated so cosine similarity doesn't blur them.
- Keep responses concise (2–4 clear sentences), educational, and accurate — no misleading claims about capabilities.

### 4.5 Suggested Starter Prompts (UI)
Defined in `config/settings.py` (configurable without touching `app.py`):
1. `"What can you help me learn?"`
2. `"Explain TF-IDF in simple terms"`
3. `"What is OOP in Python?"`
4. `"AI vs Machine Learning — what's the difference?"`
5. `"Why do we write unit tests with pytest?"`
6. `"How does cosine similarity work?"`

---

## 5. OOP Class Design

```mermaid
classDiagram
    class TextPreprocessor {
        -bool remove_stopwords
        -bool use_nltk
        +clean_text(text: str) str
        +tokenize(text: str) list~str~
        +preprocess(text: str) str
        +preprocess_tokens(text: str) list~str~
    }

    class IntentClassifier {
        -TextPreprocessor preprocessor
        -float confidence_threshold
        -TfidfVectorizer vectorizer
        -bool is_fitted
        +fit(intents: list~IntentRecord~) None
        +predict(text: str) ClassificationResult
    }

    class ResponseGenerator {
        -dict~str, IntentRecord~ intents_by_tag
        -str fallback_tag
        -Random rng
        +generate(result: ClassificationResult, last_response: str | None) str
        +get_fallback_response(last_response: str | None) str
    }

    class ContextManager {
        -int max_messages
        -list~ChatMessage~ history
        -str | None last_intent
        -str | None last_topic
        -str | None last_assistant_response
        +add_message(role: str, content: str, intent: str | None, confidence: float | None, topic: str | None) ChatMessage
        +get_history() list~ChatMessage~
        +get_last_intent() str | None
        +get_last_topic() str | None
        +get_last_assistant_response() str | None
        +clear() None
    }

    class ChatbotEngine {
        -TextPreprocessor preprocessor
        -IntentClassifier classifier
        -ResponseGenerator response_generator
        -ContextManager context_manager
        -int max_input_length
        +process_message(user_input: str) BotReply
        +get_history() list~ChatMessage~
        +clear_conversation() None
        +get_status() dict~str, object~
    }

    IntentClassifier --> TextPreprocessor : uses
    ChatbotEngine --> TextPreprocessor : uses
    ChatbotEngine --> IntentClassifier : uses
    ChatbotEngine --> ResponseGenerator : uses
    ChatbotEngine --> ContextManager : uses
```

### 5.1 Shared Data Models (`chatbot/models.py`)
Using lightweight `@dataclass(frozen=True)` objects keeps interfaces explicit and easy to test:
- `IntentRecord`: `tag`, `category`, `patterns`, `responses`, `context_hint`
- `ClassificationResult`: `intent`, `confidence`, `is_fallback`, `category`, `context_hint`
- `ChatMessage`: `role` (`"user"` | `"assistant"`), `content`, `timestamp`, `intent`, `confidence`, `topic`
- `BotReply`: `text`, `intent`, `confidence`, `is_fallback`, `category`, `topic`

### 5.2 Class Responsibilities

1. **`TextPreprocessor` (`chatbot/preprocessor.py`)**
   - Normalizes Unicode/case, strips punctuation/extra whitespace while keeping meaningful technical tokens (e.g., handling `C++`/`scikit-learn`/`tf-idf` gracefully so `tf-idf` normalizes consistently).
   - Tokenizes via NLTK (`nltk.word_tokenize`) when `punkt`/`punkt_tab` corpus is available locally; falls back cleanly to a regex tokenizer if NLTK data is absent (never downloads from the internet silently during runtime or tests).
   - Optional lightweight stopword filtering (curated stopword set that **keeps** question/intent keywords like `"how"`, `"what"`, `"who"`, `"help"` or carefully tested stopwords so short queries like `"who are you"` or `"how are you"` aren't stripped to empty strings!).
   - *Mentor note:* That's a classic NLP beginner bug — aggressive English stopword lists turn `"How are you?"` into `[]`! Keeping `remove_stopwords=False` by default (or using a minimal safe stopword list) preserves accuracy on short conversational intents.

2. **`IntentClassifier` (`chatbot/classifier.py`)**
   - Uses `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` fitted on preprocessed intent patterns.
   - *Mentor note:* Adding bigrams `(1, 2)` helps distinguish phrases like `"good morning"` vs `"good bye"` and `"machine learning"` vs `"deep learning"` without adding heavy dependencies.
   - Computes cosine similarity between the user query vector and all training pattern vectors.
   - Uses **per-query maximum similarity** (selecting the intent of the highest-scoring pattern) and compares against `confidence_threshold`.
   - If the cleaned query is empty, has zero vocabulary overlap (`best_score == 0.0`), or `best_score < confidence_threshold`, returns `ClassificationResult(intent=fallback_tag, confidence=best_score, is_fallback=True, ...)`.
   - Raises `RuntimeError` if `predict()` is called before `fit()`.

3. **`ResponseGenerator` (`chatbot/response_generator.py`)**
   - Holds validated `IntentRecord` lookup dictionary keyed by `tag` and `fallback_tag`.
   - Selects a response from the matched intent (or `fallback` if `result.is_fallback` or unknown tag).
   - Avoids repeating `last_response` when an intent has 2+ responses (deterministic in tests when seeded with `random.Random(seed)`!).

4. **`ContextManager` (`chatbot/context_manager.py`)**
   - Stores bounded `history: list[ChatMessage]` (default `max_messages=100` to keep session memory predictable).
   - Tracks `last_intent`, `last_topic`, and `last_assistant_response` for context-aware UI metadata and anti-repetition.
   - Exposes `get_history()` returning a shallow copy so callers cannot mutate internal state accidentally.
   - `clear()` resets history and all tracked context fields.

5. **`ChatbotEngine` (`chatbot/engine.py`)**
   - Coordinates input validation → `ContextManager` (record user message) → `IntentClassifier.predict()` → `ResponseGenerator.generate()` → `ContextManager` (record assistant message) → returns `BotReply`.
   - Validates input: non-string raises/handles cleanly, empty or whitespace-only returns a friendly prompt without recording bogus turns (or handled gracefully — clearly documented), inputs exceeding `max_input_length` return a polite validation reply.
   - Includes a clean factory helper `build_default_engine(intents_path: Path | None = None, ...)` so `app.py` stays tiny (~1 line to construct the engine).

---

## 6. Conversation Data Flow

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit UI (app.py)
    participant Engine as ChatbotEngine
    participant Ctx as ContextManager
    participant Clf as IntentClassifier
    participant Prep as TextPreprocessor
    participant Resp as ResponseGenerator

    User->>UI: Sends message
    UI->>Engine: process_message(user_input)

    alt Empty or oversized input
        Engine-->>UI: BotReply(friendly validation message, is_fallback=True)
    else Valid input
        Engine->>Clf: predict(user_input)
        Clf->>Prep: preprocess(user_input)
        Prep-->>Clf: normalized text
        Clf-->>Engine: ClassificationResult(intent, confidence, is_fallback)
        Engine->>Ctx: get_last_assistant_response()
        Ctx-->>Engine: last_response
        Engine->>Resp: generate(result, last_response)
        Resp-->>Engine: response_text
        Engine->>Ctx: add_message("user", ...)
        Engine->>Ctx: add_message("assistant", response_text, intent, confidence, topic)
        Engine-->>UI: BotReply(text, intent, confidence, is_fallback, category, topic)
    end

    UI-->>User: Renders assistant message + optional subtle metadata
```

---

## 7. Configuration & Path Strategy (`config/settings.py`)

```python
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
INTENTS_FILE = DATA_DIR / "intents.json"
ASSETS_DIR = BASE_DIR / "assets" / "screenshots"

CONFIDENCE_THRESHOLD = 0.35  # Tuned in Phase 4 with coverage-weighted cosine similarity
MAX_INPUT_LENGTH = 500
MAX_HISTORY_MESSAGES = 100
FALLBACK_TAG = "fallback"
```

*(Shown here as design reference; file will be created in Phase 3 after design approval.)*

---

## 8. Error Handling Strategy

| Scenario | Handling Layer | Expected Behavior |
|---|---|---|
| Missing `intents.json` | `chatbot/data_loader.py` | Raise `IntentDataError` with the exact missing path |
| Invalid JSON / missing keys / duplicate tags | `chatbot/data_loader.py` | Raise `IntentDataError` naming the specific validation failure |
| `predict()` called before `fit()` | `IntentClassifier` | Raise `RuntimeError("IntentClassifier must be fitted before prediction.")` |
| NLTK corpus unavailable offline | `TextPreprocessor` | Seamlessly fall back to regex tokenization; no crash or hang |
| Empty / whitespace-only user input | `ChatbotEngine` & `app.py` | Friendly guidance message; no crash, no fake intent match |
| Input exceeds `MAX_INPUT_LENGTH` | `ChatbotEngine` | Polite message asking user to shorten the question |
| Unexpected runtime error in UI | `app.py` | Log error details internally / show clean `st.error` without leaking tracebacks |

---

## 9. Future Extensibility (Domains & LLM Integration)

Because the MVP separates data, classification, response generation, and orchestration:

1. **Adding new domains (no code changes to `ChatbotEngine` or `app.py`):**
   - Place additional JSON files following the same schema (e.g., `data/domains/data_science.json`).
   - Update the data loader to accept `Path | list[Path]` and merge validated `IntentRecord` lists (checking for duplicate tags across files).
2. **Adding optional LLM integration later (no rewrite of `app.py`):**
   - Today: `ChatbotEngine` calls `ResponseGenerator` for all intents.
   - Future: Introduce a small protocol/interface (e.g., `FallbackResponder` with `reply(query: str, history: list[ChatMessage]) -> str`). When `result.is_fallback` is `True` and an optional LLM provider is enabled via environment variables, `ChatbotEngine` delegates only the fallback turn to the LLM — keeping the local NLP engine fast, cheap, and testable.
3. **Adding entity extraction later:**
   - Insert an optional `EntityExtractor` collaborator into `ChatbotEngine` via DI without altering `IntentClassifier`.

---

## 10. UI Design Plan (`app.py`)

- **Theme:** Clean monochrome layout with subtle blue accents (configured via `.streamlit/config.toml` or minimal clean styling).
- **Sidebar:** App title & short tagline, **New Conversation / Clear Chat** button, **Chatbot Status** (Ready / Error, loaded intents count, confidence threshold), brief "How it works" summary, and topic categories covered.
- **Main Area:**
  - Welcome card shown when conversation history is empty.
  - Suggested example prompt buttons (clicking sends the prompt directly through `ChatbotEngine`).
  - Native `st.chat_message` bubbles differentiating user and assistant messages.
  - Optional subtle caption beneath assistant replies showing matched intent & confidence (great for an educational NLP demo, toggleable in sidebar).
  - Native `st.chat_input` pinned at the bottom.
- **State management:** Store the `ChatbotEngine` instance in `st.session_state` so TF-IDF fitting happens once per session (and optionally cached across sessions with `@st.cache_resource` for the read-only fitted classifier!).

---

## 11. Testing Architecture (`tests/`)

All tests run offline via `pytest` with zero network or API calls:

- `tests/conftest.py`: Shared fixtures providing small valid JSON, missing paths, malformed JSON, duplicate-tag JSON, and pre-built engine instances via `tmp_path`.
- `tests/test_preprocessor.py`: Lowercasing, punctuation handling, technical tokens (`tf-idf`), whitespace collapse, tokenization, empty/whitespace/non-string inputs, offline fallback path.
- `tests/test_classifier.py`: Known intent matches, unknown/gibberish queries → fallback, confidence threshold boundary checks, calling `predict()` before `fit()`, empty/invalid intent records.
- `tests/test_response_generator.py`: Valid intent reply, fallback reply, anti-repeat selection when multiple responses exist, deterministic seed behavior, unknown tag fallback.
- `tests/test_context_manager.py`: Adding user/assistant messages, ordering, `max_messages` bounding, `last_intent`/`last_topic`/`last_assistant_response`, copy isolation on `get_history()`, `clear()`.
- `tests/test_engine.py`: End-to-end conversations across categories, empty/oversized input validation, fallback handling, conversation clearing, missing/invalid `intents.json` error handling, `get_status()`.
