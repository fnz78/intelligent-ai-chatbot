"""Single validated loader for JSON intent datasets."""

import json
from pathlib import Path
from typing import Any

from chatbot.exceptions import IntentDataError
from chatbot.models import IntentDataset, IntentRecord


def _require_non_empty_str(mapping: dict[str, Any], key: str, context: str) -> str:
    """Extract a required non-empty string field from a JSON mapping."""
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise IntentDataError(f"Invalid {context}: '{key}' must be a non-empty string.")
    return value.strip()


def _parse_str_list(
    mapping: dict[str, Any],
    key: str,
    context: str,
    *,
    allow_empty: bool,
) -> tuple[str, ...]:
    """Validate and extract a list of non-empty strings."""
    value = mapping.get(key)
    if not isinstance(value, list):
        raise IntentDataError(f"Invalid {context}: '{key}' must be a list of strings.")

    cleaned: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise IntentDataError(
                f"Invalid {context}: '{key}[{index}]' must be a non-empty string."
            )
        cleaned.append(item.strip())

    if not allow_empty and not cleaned:
        raise IntentDataError(
            f"Invalid {context}: '{key}' must contain at least one entry."
        )
    return tuple(cleaned)


def load_intent_dataset(file_path: Path | str) -> IntentDataset:
    """Load and validate an intent dataset JSON file.

    Args:
        file_path: Path to the JSON intent dataset.

    Returns:
        A validated ``IntentDataset`` ready for classification and responses.

    Raises:
        IntentDataError: If the file is missing, invalid JSON, or violates the schema.
    """
    path = Path(file_path)
    if not path.is_file():
        raise IntentDataError(f"Intent dataset file not found: {path}")

    try:
        raw_text = path.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except (OSError, UnicodeDecodeError) as exc:
        raise IntentDataError(f"Failed to read intent dataset '{path}': {exc}") from exc
    except json.JSONDecodeError as exc:
        raise IntentDataError(
            f"Invalid JSON syntax in '{path}' at line {exc.lineno}, "
            f"column {exc.colno}: {exc.msg}"
        ) from exc

    if not isinstance(payload, dict):
        raise IntentDataError(
            f"Invalid intent dataset '{path}': top-level JSON must be an object."
        )

    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        raise IntentDataError(
            f"Invalid intent dataset '{path}': 'metadata' must be an object."
        )

    schema_version = _require_non_empty_str(metadata, "schema_version", "metadata")
    domain = _require_non_empty_str(metadata, "domain", "metadata")
    fallback_tag = _require_non_empty_str(metadata, "fallback_tag", "metadata")
    title = str(metadata.get("title", domain)).strip() or domain
    description = str(metadata.get("description", "")).strip()

    raw_intents = payload.get("intents")
    if not isinstance(raw_intents, list) or not raw_intents:
        raise IntentDataError(
            f"Invalid intent dataset '{path}': 'intents' must be a non-empty list."
        )

    records: list[IntentRecord] = []
    seen_tags: set[str] = set()
    trainable_pattern_count = 0

    for index, raw_intent in enumerate(raw_intents):
        context = f"intents[{index}]"
        if not isinstance(raw_intent, dict):
            raise IntentDataError(f"Invalid {context}: entry must be a JSON object.")

        tag = _require_non_empty_str(raw_intent, "tag", context)
        if tag in seen_tags:
            raise IntentDataError(f"Duplicate intent tag found: '{tag}'.")
        seen_tags.add(tag)

    if fallback_tag not in seen_tags:
        raise IntentDataError(
            f"Declared fallback_tag '{fallback_tag}' does not match any intent tag."
        )

    for raw_intent in raw_intents:
        tag = raw_intent["tag"].strip()
        is_fallback = tag == fallback_tag
        category = _require_non_empty_str(raw_intent, "category", f"intent '{tag}'")
        patterns = _parse_str_list(
            raw_intent,
            "patterns",
            f"intent '{tag}'",
            allow_empty=is_fallback,
        )
        responses = _parse_str_list(
            raw_intent,
            "responses",
            f"intent '{tag}'",
            allow_empty=False,
        )

        raw_hint = raw_intent.get("context_hint")
        if raw_hint is None:
            context_hint = tag
        elif isinstance(raw_hint, str) and raw_hint.strip():
            context_hint = raw_hint.strip()
        else:
            raise IntentDataError(
                f"Invalid intent '{tag}': 'context_hint' must be a non-empty string."
            )

        if not is_fallback:
            trainable_pattern_count += len(patterns)

        records.append(
            IntentRecord(
                tag=tag,
                category=category,
                patterns=patterns,
                responses=responses,
                context_hint=context_hint,
            )
        )

    if trainable_pattern_count == 0:
        raise IntentDataError(
            "Intent dataset must contain at least one trainable pattern."
        )

    return IntentDataset(
        schema_version=schema_version,
        domain=domain,
        title=title,
        description=description,
        fallback_tag=fallback_tag,
        intents=tuple(records),
    )
