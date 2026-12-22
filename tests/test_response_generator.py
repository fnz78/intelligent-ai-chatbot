"""Unit tests for ResponseGenerator."""

import pytest

from chatbot import (
    ClassificationResult,
    IntentDataError,
    IntentRecord,
    ResponseGenerator,
)


def test_generate_returns_valid_intent_response(
    sample_records: tuple[IntentRecord, ...],
) -> None:
    generator = ResponseGenerator(sample_records, fallback_tag="fallback", seed=7)
    result = ClassificationResult(
        intent="greeting",
        confidence=0.95,
        is_fallback=False,
        category="greetings",
        context_hint="general_chat",
    )
    reply = generator.generate(result)
    assert reply in {"Hello!", "Hi there!"}


def test_generate_avoids_immediate_repetition(
    sample_records: tuple[IntentRecord, ...],
) -> None:
    generator = ResponseGenerator(sample_records, fallback_tag="fallback", seed=42)
    result = ClassificationResult(
        intent="greeting",
        confidence=0.95,
        is_fallback=False,
        category="greetings",
        context_hint="general_chat",
    )
    first = generator.generate(result)
    second = generator.generate(result, last_response=first)
    assert first != second


def test_generate_returns_fallback_for_low_confidence_or_unknown_tag(
    sample_records: tuple[IntentRecord, ...],
) -> None:
    generator = ResponseGenerator(sample_records, fallback_tag="fallback", seed=1)
    expected_fallbacks = {
        "Sorry, I did not understand that.",
        "Could you rephrase your question?",
    }

    fallback_result = ClassificationResult(
        intent="fallback",
        confidence=0.1,
        is_fallback=True,
        category="fallback",
        context_hint="fallback",
    )
    unknown_result = ClassificationResult(
        intent="nonexistent_tag",
        confidence=0.8,
        is_fallback=False,
        category="unknown",
        context_hint="unknown",
    )

    assert generator.generate(fallback_result) in expected_fallbacks
    assert generator.generate(unknown_result) in expected_fallbacks


def test_single_response_intent_repeats_safely(
    sample_records: tuple[IntentRecord, ...],
) -> None:
    generator = ResponseGenerator(sample_records, fallback_tag="fallback", seed=1)
    result = ClassificationResult(
        intent="python_oop",
        confidence=0.9,
        is_fallback=False,
        category="python_faq",
        context_hint="python_oop",
    )
    first = generator.generate(result)
    second = generator.generate(result, last_response=first)
    assert first == second == "OOP organizes code into classes and objects."


def test_init_rejects_missing_fallback_and_empty_responses() -> None:
    no_fallback = [
        IntentRecord(
            tag="greeting",
            category="greetings",
            patterns=("hi",),
            responses=("Hello!",),
            context_hint="general_chat",
        )
    ]
    with pytest.raises(IntentDataError, match="Fallback tag"):
        ResponseGenerator(no_fallback, fallback_tag="fallback")

    empty_response = [
        IntentRecord(
            tag="fallback",
            category="fallback",
            patterns=(),
            responses=(),
            context_hint="fallback",
        )
    ]
    with pytest.raises(IntentDataError, match="at least one response"):
        ResponseGenerator(empty_response, fallback_tag="fallback")
