"""Centralized application settings and portable file paths."""

from pathlib import Path

# Project root resolved dynamically so paths work from any working directory
# and on Streamlit Community Cloud (Linux).
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
INTENTS_FILE: Path = DATA_DIR / "intents.json"
ASSETS_DIR: Path = BASE_DIR / "assets" / "screenshots"

# Intent classification and engine defaults
CONFIDENCE_THRESHOLD: float = 0.35
MAX_INPUT_LENGTH: int = 500
MAX_HISTORY_MESSAGES: int = 100
FALLBACK_TAG: str = "fallback"

# Presentation defaults (read by Streamlit UI)
APP_TITLE: str = "EduChat — Intelligent AI Assistant"
APP_SUBTITLE: str = (
    "A local NLP-powered educational assistant for Python, NLP, "
    "programming concepts, and AI fundamentals."
)
SUGGESTED_PROMPTS: tuple[str, ...] = (
    "What can you help me learn?",
    "Explain TF-IDF in simple terms",
    "What is OOP in Python?",
    "AI vs Machine Learning — what's the difference?",
    "Why do we write unit tests with pytest?",
    "How does cosine similarity work?",
)
