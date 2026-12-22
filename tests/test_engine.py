"""End-to-end integration tests for ChatbotEngine and Streamlit wiring."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from chatbot import IntentDataError, build_default_engine
from config.settings import BASE_DIR


def test_end_to_end_engine_with_real_dataset() -> None:
    engine = build_default_engine(seed=42)
    status = engine.get_status()

    assert status["ready"] is True
    assert status["intent_count"] == 31
    assert status["pattern_count"] == 220

    test_cases = [
        ("Hello!", "greeting"),
        ("What is OOP in Python?", "python_oop"),
        ("Explain TF-IDF in simple terms", "nlp_tfidf"),
        ("Git vs GitHub difference", "prog_git_basics"),
        ("AI vs Machine Learning", "ai_ml_vs_ai"),
        ("Goodbye!", "goodbye"),
    ]
    for query, expected_intent in test_cases:
        reply = engine.process_message(query)
        assert reply.intent == expected_intent
        assert reply.is_fallback is False
        assert reply.text.strip()

    assert len(engine.get_history()) == len(test_cases) * 2
    assert engine.get_status()["last_intent"] == "goodbye"

    engine.clear_conversation()
    assert engine.get_history() == []
    assert engine.get_status()["last_intent"] is None


def test_engine_handles_empty_oversized_and_unknown_inputs(
    sample_intents_file: Path,
) -> None:
    engine = build_default_engine(
        intents_path=sample_intents_file,
        max_input_length=30,
        seed=1,
    )

    empty_reply = engine.process_message("   ")
    assert empty_reply.intent == "validation_empty"
    assert empty_reply.is_fallback is True
    assert engine.get_history() == []

    long_reply = engine.process_message("x" * 35)
    assert long_reply.intent == "validation_length"
    assert long_reply.is_fallback is True
    assert engine.get_history() == []

    unknown_reply = engine.process_message("chocolate recipe")
    assert unknown_reply.intent == "fallback"
    assert unknown_reply.is_fallback is True
    assert len(engine.get_history()) == 2


def test_engine_rejects_non_string_input(sample_intents_file: Path) -> None:
    engine = build_default_engine(intents_path=sample_intents_file)
    with pytest.raises(TypeError):
        engine.process_message(42)  # type: ignore[arg-type]


def test_build_default_engine_raises_on_missing_or_invalid_data(
    missing_intents_file: Path,
    invalid_json_file: Path,
) -> None:
    with pytest.raises(IntentDataError):
        build_default_engine(intents_path=missing_intents_file)

    with pytest.raises(IntentDataError):
        build_default_engine(intents_path=invalid_json_file)


def test_streamlit_app_smoke_flow() -> None:
    app = AppTest.from_file(BASE_DIR / "app.py").run(timeout=20)
    assert not app.exception
    assert len(app.chat_message) == 0

    app.button[1].click().run(timeout=20)
    assert not app.exception
    assert len(app.chat_message) == 2

    app.chat_input[0].set_value("   ").run(timeout=20)
    assert not app.exception
    assert len(app.warning) == 1

    app.sidebar.button[0].click().run(timeout=20)
    assert not app.exception
    assert len(app.chat_message) == 0
