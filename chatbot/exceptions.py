"""Custom exception hierarchy for the chatbot package."""


class ChatbotError(Exception):
    """Base exception for chatbot domain errors."""


class IntentDataError(ChatbotError):
    """Raised when the intent JSON dataset is missing, unreadable, or invalid."""
