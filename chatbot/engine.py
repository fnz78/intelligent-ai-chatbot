"""Application-layer chatbot orchestrator using dependency injection."""

from pathlib import Path

from chatbot.classifier import IntentClassifier
from chatbot.context_manager import ContextManager
from chatbot.data_loader import load_intent_dataset
from chatbot.models import BotReply, ChatMessage, IntentDataset
from chatbot.preprocessor import TextPreprocessor
from chatbot.response_generator import ResponseGenerator
from config.settings import (
    CONFIDENCE_THRESHOLD,
    INTENTS_FILE,
    MAX_HISTORY_MESSAGES,
    MAX_INPUT_LENGTH,
)


class ChatbotEngine:
    """Coordinate validation, NLP classification, response selection, and history."""

    def __init__(
        self,
        preprocessor: TextPreprocessor,
        classifier: IntentClassifier,
        response_generator: ResponseGenerator,
        context_manager: ContextManager,
        *,
        max_input_length: int = MAX_INPUT_LENGTH,
        dataset_title: str = "Educational AI Assistant",
        intent_count: int = 0,
    ) -> None:
        """Initialize the chatbot engine with injected collaborators.

        Args:
            preprocessor: Text preprocessing service.
            classifier: Fitted TF-IDF intent classifier.
            response_generator: Intent response selector.
            context_manager: Conversation history tracker.
            max_input_length: Maximum accepted character count per user message.
            dataset_title: Human-readable dataset label for status displays.
            intent_count: Total number of loaded intents for status displays.

        Raises:
            ValueError: If ``max_input_length`` is less than 1.
        """
        if max_input_length < 1:
            raise ValueError(f"max_input_length must be >= 1, got {max_input_length}.")

        self.preprocessor = preprocessor
        self.classifier = classifier
        self.response_generator = response_generator
        self.context_manager = context_manager
        self.max_input_length = max_input_length
        self.dataset_title = dataset_title
        self.intent_count = intent_count

    def process_message(self, user_input: str) -> BotReply:
        """Validate a user message, classify intent, generate reply, and save context.

        Args:
            user_input: Raw text submitted by the user.

        Returns:
            ``BotReply`` containing assistant text, intent metadata, and score.

        Raises:
            TypeError: If ``user_input`` is not a string.
        """
        if not isinstance(user_input, str):
            raise TypeError(
                f"Expected user_input to be str, got {type(user_input).__name__}."
            )

        cleaned_input = user_input.strip()
        if not cleaned_input:
            return BotReply(
                text=(
                    "Please enter a message or pick one of the suggested questions "
                    "so I can help you."
                ),
                intent="validation_empty",
                confidence=0.0,
                is_fallback=True,
                category="validation",
                topic="validation",
            )

        if len(cleaned_input) > self.max_input_length:
            return BotReply(
                text=(
                    f"That message is too long ({len(cleaned_input)} characters). "
                    f"Please shorten it to {self.max_input_length} characters or fewer."
                ),
                intent="validation_length",
                confidence=0.0,
                is_fallback=True,
                category="validation",
                topic="validation",
            )

        result = self.classifier.predict(cleaned_input)
        last_response = self.context_manager.get_last_assistant_response()
        response_text = self.response_generator.generate(
            result,
            last_response=last_response,
        )

        self.context_manager.add_message("user", cleaned_input)
        self.context_manager.add_message(
            "assistant",
            response_text,
            intent=result.intent,
            confidence=result.confidence,
            topic=result.context_hint,
        )

        return BotReply(
            text=response_text,
            intent=result.intent,
            confidence=result.confidence,
            is_fallback=result.is_fallback,
            category=result.category,
            topic=result.context_hint,
        )

    def get_history(self) -> list[ChatMessage]:
        """Return conversation history from the context manager."""
        return self.context_manager.get_history()

    def clear_conversation(self) -> None:
        """Reset conversation history and tracked context."""
        self.context_manager.clear()

    def get_status(self) -> dict[str, object]:
        """Return a structured readiness snapshot for UI and diagnostics."""
        return {
            "ready": self.classifier.is_fitted,
            "dataset_title": self.dataset_title,
            "intent_count": self.intent_count,
            "pattern_count": self.classifier.pattern_count,
            "confidence_threshold": self.classifier.confidence_threshold,
            "tokenizer_backend": self.preprocessor.tokenizer_backend,
            "message_count": len(self.context_manager.get_history()),
            "last_intent": self.context_manager.get_last_intent(),
            "last_topic": self.context_manager.get_last_topic(),
        }


def build_default_engine(
    intents_path: Path | str | None = None,
    *,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    max_input_length: int = MAX_INPUT_LENGTH,
    max_history_messages: int = MAX_HISTORY_MESSAGES,
    seed: int | None = None,
) -> ChatbotEngine:
    """Construct and fit a fully configured ``ChatbotEngine`` from JSON data.

    Args:
        intents_path: Optional override path to the intents JSON file.
            Defaults to ``config.settings.INTENTS_FILE``.
        confidence_threshold: Minimum similarity score before fallback.
        max_input_length: Maximum allowed characters per user query.
        max_history_messages: Maximum messages retained in conversation history.
        seed: Optional seed for deterministic response selection.

    Returns:
        Ready-to-use ``ChatbotEngine`` instance.
    """
    dataset: IntentDataset = load_intent_dataset(intents_path or INTENTS_FILE)
    preprocessor = TextPreprocessor(remove_stopwords=False, use_nltk=True)
    classifier = IntentClassifier(
        preprocessor=preprocessor,
        confidence_threshold=confidence_threshold,
        fallback_tag=dataset.fallback_tag,
    )
    classifier.fit(dataset.intents)
    response_generator = ResponseGenerator(
        dataset.intents,
        fallback_tag=dataset.fallback_tag,
        seed=seed,
    )
    context_manager = ContextManager(max_messages=max_history_messages)

    return ChatbotEngine(
        preprocessor=preprocessor,
        classifier=classifier,
        response_generator=response_generator,
        context_manager=context_manager,
        max_input_length=max_input_length,
        dataset_title=dataset.title,
        intent_count=len(dataset.intents),
    )
