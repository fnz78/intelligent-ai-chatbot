"""Shared pytest fixtures for offline unit and integration tests."""

import json
from pathlib import Path
from typing import Any

import pytest

from chatbot import (
    IntentDataset,
    IntentRecord,
    TextPreprocessor,
    load_intent_dataset,
)


def _write_json(path: Path, payload: Any) -> Path:
    """Write a JSON payload to a temporary path and return it."""
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


@pytest.fixture
def sample_intents_payload() -> dict[str, Any]:
    """Return a minimal valid multi-category intent JSON payload."""
    return {
        "metadata": {
            "schema_version": "1.0",
            "domain": "test_assistant",
            "title": "Test Educational Assistant",
            "description": "Minimal fixture dataset for automated tests.",
            "fallback_tag": "fallback",
        },
        "intents": [
            {
                "tag": "greeting",
                "category": "greetings",
                "patterns": ["hello", "hi there", "good morning"],
                "responses": ["Hello!", "Hi there!"],
                "context_hint": "general_chat",
            },
            {
                "tag": "nlp_tfidf",
                "category": "nlp_faq",
                "patterns": [
                    "what is tf-idf",
                    "explain tfidf",
                    "term frequency inverse document frequency",
                ],
                "responses": [
                    "TF-IDF highlights distinctive words across documents.",
                    "It balances term frequency against inverse document frequency.",
                ],
                "context_hint": "nlp_tfidf",
            },
            {
                "tag": "python_oop",
                "category": "python_faq",
                "patterns": ["what is oop", "explain classes and objects"],
                "responses": ["OOP organizes code into classes and objects."],
                "context_hint": "python_oop",
            },
            {
                "tag": "fallback",
                "category": "fallback",
                "patterns": [],
                "responses": [
                    "Sorry, I did not understand that.",
                    "Could you rephrase your question?",
                ],
                "context_hint": "fallback",
            },
        ],
    }


@pytest.fixture
def sample_intents_file(
    tmp_path: Path,
    sample_intents_payload: dict[str, Any],
) -> Path:
    """Persist the sample intent payload into a temporary JSON file."""
    return _write_json(tmp_path / "intents.json", sample_intents_payload)


@pytest.fixture
def sample_dataset(sample_intents_file: Path) -> IntentDataset:
    """Load and validate the temporary sample dataset."""
    return load_intent_dataset(sample_intents_file)


@pytest.fixture
def sample_records(sample_dataset: IntentDataset) -> tuple[IntentRecord, ...]:
    """Return validated IntentRecord entries from the temporary sample dataset."""
    return sample_dataset.intents


@pytest.fixture
def preprocessor() -> TextPreprocessor:
    """Return an offline-safe TextPreprocessor using deterministic regex fallback."""
    return TextPreprocessor(remove_stopwords=False, use_nltk=False)


@pytest.fixture
def invalid_json_file(tmp_path: Path) -> Path:
    """Create a file containing malformed JSON syntax."""
    bad_file = tmp_path / "broken.json"
    bad_file.write_text("{ invalid json", encoding="utf-8")
    return bad_file


@pytest.fixture
def missing_intents_file(tmp_path: Path) -> Path:
    """Return a path to a JSON file that does not exist."""
    return tmp_path / "does_not_exist.json"
