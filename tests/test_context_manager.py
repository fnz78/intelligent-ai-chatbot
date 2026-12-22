"""Unit tests for ContextManager."""

import pytest

from chatbot import ContextManager


def test_add_and_retrieve_messages_in_order() -> None:
    manager = ContextManager(max_messages=10)
    manager.add_message("user", "Hello")
    manager.add_message(
        "assistant",
        "Hi there!",
        intent="greeting",
        confidence=1.0,
        topic="general_chat",
    )

    history = manager.get_history()
    assert len(history) == 2
    assert history[0].role == "user"
    assert history[0].content == "Hello"
    assert history[1].role == "assistant"
    assert history[1].intent == "greeting"
    assert history[1].confidence == pytest.approx(1.0)
    assert manager.get_last_intent() == "greeting"
    assert manager.get_last_topic() == "general_chat"
    assert manager.get_last_assistant_response() == "Hi there!"


def test_get_history_returns_shallow_copy() -> None:
    manager = ContextManager()
    manager.add_message("user", "First message")
    snapshot = manager.get_history()
    snapshot.clear()

    assert len(manager.get_history()) == 1


def test_history_respects_max_messages_limit() -> None:
    manager = ContextManager(max_messages=3)
    for idx in range(5):
        manager.add_message("user", f"msg-{idx}")

    contents = [msg.content for msg in manager.get_history()]
    assert contents == ["msg-2", "msg-3", "msg-4"]


def test_clear_resets_history_and_context_pointers() -> None:
    manager = ContextManager()
    manager.add_message("user", "Explain TF-IDF")
    manager.add_message(
        "assistant",
        "TF-IDF weights words.",
        intent="nlp_tfidf",
        confidence=0.9,
        topic="nlp_tfidf",
    )

    manager.clear()
    assert manager.get_history() == []
    assert manager.get_last_intent() is None
    assert manager.get_last_topic() is None
    assert manager.get_last_assistant_response() is None


def test_invalid_max_messages_and_role_raise_value_error() -> None:
    with pytest.raises(ValueError, match=">= 1"):
        ContextManager(max_messages=0)

    manager = ContextManager()
    with pytest.raises(ValueError, match="Invalid role"):
        manager.add_message("system", "Not allowed")
