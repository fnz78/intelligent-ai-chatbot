"""Response selection and fallback response generator."""

import random
from collections.abc import Sequence

from chatbot.exceptions import IntentDataError
from chatbot.models import ClassificationResult, IntentRecord
from config.settings import FALLBACK_TAG


class ResponseGenerator:
    """Select context-friendly responses for classified intents."""

    def __init__(
        self,
        intents: Sequence[IntentRecord],
        fallback_tag: str = FALLBACK_TAG,
        *,
        seed: int | None = None,
    ) -> None:
        """Initialize the response generator.

        Args:
            intents: Validated intent records containing response lists.
            fallback_tag: Tag used for unknown or low-confidence results.
            seed: Optional RNG seed for deterministic response selection in tests.

        Raises:
            IntentDataError: If fallback intent is missing or any intent has no
                responses.
        """
        intents_by_tag: dict[str, IntentRecord] = {}
        for intent in intents:
            if not intent.responses:
                raise IntentDataError(
                    f"Intent '{intent.tag}' must contain at least one response."
                )
            intents_by_tag[intent.tag] = intent

        if fallback_tag not in intents_by_tag:
            raise IntentDataError(
                f"Fallback tag '{fallback_tag}' not found in intents."
            )

        self._intents_by_tag = intents_by_tag
        self.fallback_tag = fallback_tag
        self._rng = random.Random(seed)

    def _choose_response(
        self,
        responses: tuple[str, ...],
        last_response: str | None = None,
    ) -> str:
        """Pick a response, avoiding immediate repetition when alternatives exist."""
        if len(responses) > 1 and last_response in responses:
            candidates = [resp for resp in responses if resp != last_response]
            return self._rng.choice(candidates)
        return self._rng.choice(responses)

    def get_fallback_response(self, last_response: str | None = None) -> str:
        """Return a fallback response for unrecognized or low-confidence queries."""
        fallback_responses = self._intents_by_tag[self.fallback_tag].responses
        return self._choose_response(fallback_responses, last_response=last_response)

    def generate(
        self,
        result: ClassificationResult,
        last_response: str | None = None,
    ) -> str:
        """Generate a reply corresponding to a ``ClassificationResult``.

        Args:
            result: Classifier output containing intent tag and fallback flag.
            last_response: Previous assistant reply used to avoid immediate repeats.

        Returns:
            Selected response text.
        """
        if result.is_fallback or result.intent not in self._intents_by_tag:
            return self.get_fallback_response(last_response=last_response)

        responses = self._intents_by_tag[result.intent].responses
        return self._choose_response(responses, last_response=last_response)
