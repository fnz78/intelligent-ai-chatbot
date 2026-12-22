"""Unit tests for IntentClassifier and dataset validation."""

import json
from pathlib import Path

import pytest

from chatbot import (
    IntentClassifier,
    IntentDataError,
    IntentRecord,
    TextPreprocessor,
    load_intent_dataset,
)


def test_predict_before_fit_raises_runtime_error(
    preprocessor: TextPreprocessor,
) -> None:
    classifier = IntentClassifier(preprocessor=preprocessor)
    with pytest.raises(RuntimeError, match="must be fitted"):
        classifier.predict("hello")


def test_invalid_confidence_threshold_raises_value_error(
    preprocessor: TextPreprocessor,
) -> None:
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        IntentClassifier(preprocessor=preprocessor, confidence_threshold=-0.1)
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        IntentClassifier(preprocessor=preprocessor, confidence_threshold=1.5)


def test_fit_with_no_trainable_patterns_raises_error(
    preprocessor: TextPreprocessor,
) -> None:
    classifier = IntentClassifier(preprocessor=preprocessor)
    only_fallback = [
        IntentRecord(
            tag="fallback",
            category="fallback",
            patterns=(),
            responses=("Fallback",),
            context_hint="fallback",
        )
    ]
    with pytest.raises(IntentDataError, match="no valid trainable patterns"):
        classifier.fit(only_fallback)


def test_known_intents_match_accurately(
    preprocessor: TextPreprocessor,
    sample_records: tuple[IntentRecord, ...],
) -> None:
    classifier = IntentClassifier(preprocessor=preprocessor, confidence_threshold=0.35)
    classifier.fit(sample_records)

    assert classifier.is_fitted is True
    assert classifier.pattern_count == 8

    greeting = classifier.predict("Hello!")
    assert greeting.intent == "greeting"
    assert greeting.is_fallback is False
    assert greeting.confidence == pytest.approx(1.0)

    tfidf = classifier.predict("Can you explain TF-IDF?")
    assert tfidf.intent == "nlp_tfidf"
    assert tfidf.is_fallback is False
    assert tfidf.category == "nlp_faq"
    assert tfidf.confidence >= 0.35


def test_unknown_and_empty_queries_return_fallback(
    preprocessor: TextPreprocessor,
    sample_records: tuple[IntentRecord, ...],
) -> None:
    classifier = IntentClassifier(preprocessor=preprocessor, confidence_threshold=0.35)
    classifier.fit(sample_records)

    empty_result = classifier.predict("   ")
    assert empty_result.intent == "fallback"
    assert empty_result.is_fallback is True
    assert empty_result.confidence == 0.0

    oov_result = classifier.predict("quantum banana telescope")
    assert oov_result.intent == "fallback"
    assert oov_result.is_fallback is True
    assert oov_result.confidence == 0.0


def test_confidence_threshold_controls_fallback_boundary(
    preprocessor: TextPreprocessor,
    sample_records: tuple[IntentRecord, ...],
) -> None:
    permissive = IntentClassifier(preprocessor=preprocessor, confidence_threshold=0.10)
    strict = IntentClassifier(preprocessor=preprocessor, confidence_threshold=0.95)
    permissive.fit(sample_records)
    strict.fit(sample_records)

    query = "explain what is oop please"
    permissive_result = permissive.predict(query)
    strict_result = strict.predict(query)

    assert permissive_result.intent == "python_oop"
    assert permissive_result.is_fallback is False
    assert 0.10 <= permissive_result.confidence < 0.95

    assert strict_result.intent == "fallback"
    assert strict_result.is_fallback is True
    assert strict_result.confidence == pytest.approx(permissive_result.confidence)


def test_loader_rejects_missing_and_corrupted_files(
    missing_intents_file: Path,
    invalid_json_file: Path,
) -> None:
    with pytest.raises(IntentDataError, match="not found"):
        load_intent_dataset(missing_intents_file)

    with pytest.raises(IntentDataError, match="Invalid JSON syntax"):
        load_intent_dataset(invalid_json_file)


@pytest.mark.parametrize(
    ("mutator", "expected_message"),
    [
        (lambda p: p.pop("metadata"), "metadata"),
        (lambda p: p["intents"].append(p["intents"][0]), "Duplicate intent tag"),
        (lambda p: p["metadata"].update({"fallback_tag": "missing"}), "fallback_tag"),
        (lambda p: p["intents"][0].update({"patterns": []}), "patterns"),
        (lambda p: p["intents"][0].update({"responses": []}), "responses"),
    ],
)
def test_loader_validates_schema_errors(
    tmp_path: Path,
    sample_intents_payload: dict[str, object],
    mutator: object,
    expected_message: str,
) -> None:
    mutator(sample_intents_payload)  # type: ignore[operator]
    bad_file = tmp_path / "bad_schema.json"
    bad_file.write_text(json.dumps(sample_intents_payload), encoding="utf-8")

    with pytest.raises(IntentDataError, match=expected_message):
        load_intent_dataset(bad_file)
