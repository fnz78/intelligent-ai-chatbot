"""Text cleaning, normalization, and tokenization module."""

import re
import unicodedata

import nltk

# Minimal safe contraction expansions to improve matching consistency
# without losing intent signal on short conversational queries.
_CONTRACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bwhat's\b"), "what is"),
    (re.compile(r"\bwho's\b"), "who is"),
    (re.compile(r"\bhow's\b"), "how is"),
    (re.compile(r"\bit's\b"), "it is"),
    (re.compile(r"\bi'm\b"), "i am"),
    (re.compile(r"\byou're\b"), "you are"),
    (re.compile(r"\bcan't\b"), "cannot"),
    (re.compile(r"\bdon't\b"), "do not"),
    (re.compile(r"\bdoesn't\b"), "does not"),
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bwhats\b"), "what is"),
)

# Domain-specific term normalization so variants map to the same token.
_TERM_NORMALIZATIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\btf[\s-]+idf\b"), "tfidf"),
    (re.compile(r"\bscikit[\s-]+learn\b"), "scikitlearn"),
    (re.compile(r"\bc\+\+"), "cpp"),
)

_NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_PATTERN = re.compile(r"\s+")
_REGEX_TOKEN_PATTERN = re.compile(r"\b[a-z0-9]+\b")

# Conservative default stopword set kept small so short queries such as
# "who are you" or "how are you" retain their distinguishing keywords.
_DEFAULT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "with",
        "and",
        "or",
        "please",
    }
)


def _has_nltk_tokenizer() -> bool:
    """Return True if NLTK's Punkt English tokenizer is available locally.

    NLTK 3.9+ requires ``tokenizers/punkt_tab/english/`` for ``word_tokenize``
    even when the legacy ``punkt`` archive is present.
    """
    try:
        nltk.data.find("tokenizers/punkt_tab/english/")
        return True
    except LookupError:
        return False


class TextPreprocessor:
    """Preprocess raw user text into normalized strings and token lists.

    Uses NLTK's ``word_tokenize`` when the Punkt corpus is already installed
    locally and falls back gracefully to regex word tokenization so the
    application and tests remain reliable offline without runtime downloads.
    """

    def __init__(
        self,
        *,
        remove_stopwords: bool = False,
        use_nltk: bool = True,
        stopwords: frozenset[str] | None = None,
    ) -> None:
        """Initialize the text preprocessor.

        Args:
            remove_stopwords: Whether to drop conservative filler words.
                Defaults to ``False`` to preserve accuracy on short intents.
            use_nltk: Whether to prefer NLTK tokenization when available locally.
            stopwords: Optional custom stopword set used when ``remove_stopwords``
                is ``True``.
        """
        self.remove_stopwords = remove_stopwords
        self._stopwords = stopwords if stopwords is not None else _DEFAULT_STOPWORDS
        self._use_nltk = bool(use_nltk and _has_nltk_tokenizer())

    @property
    def tokenizer_backend(self) -> str:
        """Report which tokenizer backend is currently active."""
        return "nltk" if self._use_nltk else "regex_fallback"

    def clean_text(self, text: str) -> str:
        """Normalize case, contractions, technical terms, and punctuation.

        Args:
            text: Raw input string.

        Returns:
            Cleaned lowercase string with single-space separation.

        Raises:
            TypeError: If ``text`` is not a string.
        """
        if not isinstance(text, str):
            raise TypeError(f"Expected text to be str, got {type(text).__name__}.")

        normalized = unicodedata.normalize("NFKC", text).lower()
        normalized = normalized.replace("\u2019", "'").replace("\u2018", "'")

        for pattern, replacement in _CONTRACTIONS:
            normalized = pattern.sub(replacement, normalized)

        for pattern, replacement in _TERM_NORMALIZATIONS:
            normalized = pattern.sub(replacement, normalized)

        normalized = _NON_ALNUM_PATTERN.sub(" ", normalized)
        return _WHITESPACE_PATTERN.sub(" ", normalized).strip()

    def tokenize(self, text: str) -> list[str]:
        """Split text into word tokens using NLTK or offline regex fallback.

        Args:
            text: Input text (ideally already cleaned via ``clean_text``).

        Returns:
            Ordered list of tokens.

        Raises:
            TypeError: If ``text`` is not a string.
        """
        if not isinstance(text, str):
            raise TypeError(f"Expected text to be str, got {type(text).__name__}.")

        if not text.strip():
            return []

        if self._use_nltk:
            raw_tokens = nltk.word_tokenize(text)
            tokens = [tok for tok in raw_tokens if _REGEX_TOKEN_PATTERN.fullmatch(tok)]
        else:
            tokens = _REGEX_TOKEN_PATTERN.findall(text)

        if self.remove_stopwords:
            return [tok for tok in tokens if tok not in self._stopwords]
        return tokens

    def preprocess_tokens(self, text: str) -> list[str]:
        """Clean and tokenize text in a single call."""
        return self.tokenize(self.clean_text(text))

    def preprocess(self, text: str) -> str:
        """Clean, tokenize, and rejoin normalized text for vectorization."""
        return " ".join(self.preprocess_tokens(text))
