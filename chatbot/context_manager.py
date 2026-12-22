"""Conversation history and lightweight context management."""

from datetime import UTC, datetime

from chatbot.models import ChatMessage
from config.settings import MAX_HISTORY_MESSAGES

_VALID_ROLES = frozenset({"user", "assistant"})


class ContextManager:
    """Maintain bounded conversation history and last-turn metadata."""

    def __init__(self, max_messages: int = MAX_HISTORY_MESSAGES) -> None:
        """Initialize the context manager.

        Args:
            max_messages: Maximum number of messages retained in memory.

        Raises:
            ValueError: If ``max_messages`` is less than 1.
        """
        if max_messages < 1:
            raise ValueError(f"max_messages must be >= 1, got {max_messages}.")

        self.max_messages = max_messages
        self._history: list[ChatMessage] = []
        self._last_intent: str | None = None
        self._last_topic: str | None = None
        self._last_assistant_response: str | None = None

    def add_message(
        self,
        role: str,
        content: str,
        *,
        intent: str | None = None,
        confidence: float | None = None,
        topic: str | None = None,
    ) -> ChatMessage:
        """Append a message to conversation history and update context pointers.

        Args:
            role: Speaker role (``"user"`` or ``"assistant"``).
            content: Message text.
            intent: Optional classified intent tag for assistant messages.
            confidence: Optional confidence score for assistant messages.
            topic: Optional context hint / topic associated with the turn.

        Returns:
            The recorded ``ChatMessage``.

        Raises:
            ValueError: If ``role`` is not ``"user"`` or ``"assistant"``.
        """
        if role not in _VALID_ROLES:
            raise ValueError(
                f"Invalid role '{role}'. Expected one of {sorted(_VALID_ROLES)}."
            )

        message = ChatMessage(
            role=role,
            content=content,
            timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
            intent=intent,
            confidence=confidence,
            topic=topic,
        )
        self._history.append(message)

        if len(self._history) > self.max_messages:
            excess = len(self._history) - self.max_messages
            del self._history[:excess]

        if role == "assistant":
            self._last_intent = intent
            self._last_topic = topic
            self._last_assistant_response = content

        return message

    def get_history(self) -> list[ChatMessage]:
        """Return a shallow copy of stored conversation messages."""
        return list(self._history)

    def get_last_intent(self) -> str | None:
        """Return the most recently recorded assistant intent tag."""
        return self._last_intent

    def get_last_topic(self) -> str | None:
        """Return the most recently discussed topic/context hint."""
        return self._last_topic

    def get_last_assistant_response(self) -> str | None:
        """Return the most recent assistant response text."""
        return self._last_assistant_response

    def clear(self) -> None:
        """Erase all stored messages and reset tracked context."""
        self._history.clear()
        self._last_intent = None
        self._last_topic = None
        self._last_assistant_response = None
