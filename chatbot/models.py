"""Typed data models shared across chatbot layers."""

from dataclasses import dataclass


@dataclass(frozen=True)
class IntentRecord:
    """Validated representation of a single intent entry from JSON."""

    tag: str
    category: str
    patterns: tuple[str, ...]
    responses: tuple[str, ...]
    context_hint: str


@dataclass(frozen=True)
class IntentDataset:
    """Validated container holding dataset metadata and intent records."""

    schema_version: str
    domain: str
    title: str
    description: str
    fallback_tag: str
    intents: tuple[IntentRecord, ...]


@dataclass(frozen=True)
class ClassificationResult:
    """Output produced by IntentClassifier for a single user query."""

    intent: str
    confidence: float
    is_fallback: bool
    category: str
    context_hint: str


@dataclass(frozen=True)
class ChatMessage:
    """Single message stored in conversation history."""

    role: str
    content: str
    timestamp: str
    intent: str | None = None
    confidence: float | None = None
    topic: str | None = None


@dataclass(frozen=True)
class BotReply:
    """Structured response returned by ChatbotEngine to callers/UI."""

    text: str
    intent: str
    confidence: float
    is_fallback: bool
    category: str
    topic: str
