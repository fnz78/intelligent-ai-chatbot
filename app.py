"""Streamlit presentation layer for the Intelligent AI Chatbot application.

This module intentionally contains zero core NLP logic. All preprocessing,
intent classification, response selection, and conversation state are delegated
to ``chatbot.ChatbotEngine``.
"""

from __future__ import annotations

import streamlit as st

from chatbot import ChatbotEngine, ChatbotError, ChatMessage, build_default_engine
from config.settings import (
    APP_SUBTITLE,
    APP_TITLE,
    CONFIDENCE_THRESHOLD,
    INTENTS_FILE,
    SUGGESTED_PROMPTS,
)

_TOPICS_COVERED: tuple[str, ...] = (
    "Greetings, Goodbyes & Small Talk",
    "Python FAQs (OOP, Types, Errors, venv)",
    "NLP FAQs (Tokenization, TF-IDF, Cosine)",
    "Programming Concepts (Git, pytest, PEP 8)",
    "AI Fundamentals (ML, DL, LLMs, Ethics)",
)

_CUSTOM_CSS = """
<style>
.welcome-card {
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    background: linear-gradient(180deg, #F8FAFC 0%, #FFFFFF 100%);
    padding: 1.5rem 1.75rem;
    margin-bottom: 1.25rem;
}
.welcome-badge {
    display: inline-block;
    background-color: #EFF6FF;
    color: #1D4ED8;
    border: 1px solid #BFDBFE;
    border-radius: 999px;
    padding: 0.2rem 0.7rem;
    font-size: 0.78rem;
    font-weight: 600;
    margin-bottom: 0.7rem;
}
.welcome-title {
    color: #0F172A;
    font-size: 1.65rem;
    font-weight: 700;
    margin: 0 0 0.4rem 0;
}
.welcome-subtitle {
    color: #475569;
    font-size: 0.98rem;
    margin: 0;
    line-height: 1.5;
}
.status-pill {
    display: inline-block;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
}
.status-ready {
    background-color: #ECFDF5;
    color: #047857;
    border: 1px solid #A7F3D0;
}
.status-error {
    background-color: #FEF2F2;
    color: #B91C1C;
    border: 1px solid #FECACA;
}
</style>
"""


def _init_session_state() -> None:
    """Initialize per-user session state and build the chatbot engine once."""
    if "show_metadata" not in st.session_state:
        st.session_state.show_metadata = True
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "validation_warning" not in st.session_state:
        st.session_state.validation_warning = None
    if "engine" not in st.session_state or "startup_error" not in st.session_state:
        try:
            st.session_state.engine = build_default_engine(
                intents_path=INTENTS_FILE,
                confidence_threshold=CONFIDENCE_THRESHOLD,
            )
            st.session_state.startup_error = None
        except ChatbotError as exc:
            st.session_state.engine = None
            st.session_state.startup_error = str(exc)
        except Exception:  # pragma: no cover - defensive UI guard
            st.session_state.engine = None
            st.session_state.startup_error = (
                "An unexpected error occurred while starting the chatbot engine."
            )


def _render_sidebar(engine: ChatbotEngine | None, startup_error: str | None) -> None:
    """Render sidebar controls, status indicator, and educational overview."""
    with st.sidebar:
        st.markdown(f"### {APP_TITLE}")
        st.caption(APP_SUBTITLE)

        if st.button(
            "New Conversation / Clear Chat",
            use_container_width=True,
            type="primary",
            disabled=engine is None,
        ):
            if engine is not None:
                engine.clear_conversation()
            st.session_state.pending_prompt = None
            st.session_state.validation_warning = None
            st.rerun()

        st.divider()
        st.subheader("Chatbot Status")

        if startup_error is not None or engine is None:
            st.markdown(
                '<span class="status-pill status-error">Unavailable</span>',
                unsafe_allow_html=True,
            )
            st.caption("Please check that the intent dataset is present and valid.")
        else:
            status = engine.get_status()
            if status["ready"]:
                st.markdown(
                    '<span class="status-pill status-ready">Online · Local NLP</span>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<span class="status-pill status-error">Not Ready</span>',
                    unsafe_allow_html=True,
                )

            col_a, col_b = st.columns(2)
            col_a.metric("Intents", str(status["intent_count"]))
            col_b.metric("Patterns", str(status["pattern_count"]))

            st.caption(
                f"**Threshold:** `{status['confidence_threshold']:.2f}`  \n"
                f"**Tokenizer:** `{status['tokenizer_backend']}`  \n"
                f"**Messages:** `{status['message_count']}`"
            )
            if status["last_intent"]:
                st.caption(f"**Last Intent:** `{status['last_intent']}`")

        st.divider()
        st.session_state.show_metadata = st.toggle(
            "Show intent & confidence",
            value=st.session_state.show_metadata,
            help="Displays the matched intent and similarity score under bot replies.",
        )

        st.divider()
        st.subheader("Topics Covered")
        for topic in _TOPICS_COVERED:
            st.markdown(f"- {topic}")

        st.divider()
        st.caption(
            "Runs 100% locally using NLTK preprocessing, scikit-learn TF-IDF, "
            "and cosine similarity — no external LLM API required."
        )


def _render_welcome() -> None:
    """Render the clean welcome card shown before the first message."""
    st.markdown(
        f"""
        <div class="welcome-card">
            <span class="welcome-badge">Local NLP · No External API</span>
            <h1 class="welcome-title">{APP_TITLE}</h1>
            <p class="welcome-subtitle">{APP_SUBTITLE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_suggested_prompts(disabled: bool) -> None:
    """Render clickable starter prompts in a responsive two-column grid."""
    st.markdown("##### Try a suggested question")
    columns = st.columns(2)
    for index, prompt in enumerate(SUGGESTED_PROMPTS):
        with columns[index % 2]:
            if st.button(
                prompt,
                key=f"suggested_prompt_{index}",
                use_container_width=True,
                disabled=disabled,
            ):
                st.session_state.pending_prompt = prompt
                st.rerun()


def _render_message(message: ChatMessage, show_metadata: bool) -> None:
    """Render a single chat message with optional NLP metadata caption."""
    with st.chat_message(message.role):
        st.markdown(message.content)
        if show_metadata and message.role == "assistant" and message.intent:
            confidence_text = (
                f"{message.confidence:.2f}" if message.confidence is not None else "n/a"
            )
            st.caption(f"Intent: `{message.intent}` · Confidence: `{confidence_text}`")


def _handle_user_prompt(engine: ChatbotEngine, prompt: str) -> None:
    """Send a user prompt through ChatbotEngine and render any validation feedback."""
    try:
        reply = engine.process_message(prompt)
    except ChatbotError as exc:
        st.error(f"Could not process your message: {exc}")
        return
    except Exception:  # pragma: no cover - defensive UI guard
        st.error("Something went wrong while generating a response. Please try again.")
        return

    if reply.intent in {"validation_empty", "validation_length"}:
        st.session_state.validation_warning = reply.text
    else:
        st.session_state.validation_warning = None


def main() -> None:
    """Configure and render the Streamlit chatbot interface."""
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="💬",
        layout="centered",
        initial_sidebar_state="expanded",
    )
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

    _init_session_state()
    engine: ChatbotEngine | None = st.session_state.engine
    startup_error: str | None = st.session_state.startup_error

    _render_sidebar(engine, startup_error)

    if startup_error is not None or engine is None:
        _render_welcome()
        st.error(
            f"Unable to initialize the chatbot engine: {startup_error} "
            "Verify that `data/intents.json` exists and contains valid JSON."
        )
        return

    pending_prompt: str | None = st.session_state.pending_prompt
    if pending_prompt is not None:
        st.session_state.pending_prompt = None
        _handle_user_prompt(engine, pending_prompt)
        st.rerun()

    user_input = st.chat_input("Ask me about Python, NLP, programming, or AI...")
    if user_input is not None:
        _handle_user_prompt(engine, user_input)
        st.rerun()

    if st.session_state.validation_warning:
        st.warning(st.session_state.validation_warning)
        st.session_state.validation_warning = None

    history = engine.get_history()
    if not history:
        _render_welcome()
        _render_suggested_prompts(disabled=False)
    else:
        st.markdown(f"### {APP_TITLE}")
        st.caption(APP_SUBTITLE)
        for message in history:
            _render_message(message, show_metadata=st.session_state.show_metadata)

        with st.expander("More suggested questions", expanded=False):
            _render_suggested_prompts(disabled=False)


if __name__ == "__main__":
    main()
