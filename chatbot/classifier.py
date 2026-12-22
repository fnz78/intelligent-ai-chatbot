"""TF-IDF and cosine-similarity intent classifier."""

from collections.abc import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from chatbot.exceptions import IntentDataError
from chatbot.models import ClassificationResult, IntentRecord
from chatbot.preprocessor import TextPreprocessor
from config.settings import CONFIDENCE_THRESHOLD, FALLBACK_TAG


class IntentClassifier:
    """Classify user queries against labeled intent patterns using TF-IDF."""

    def __init__(
        self,
        preprocessor: TextPreprocessor,
        confidence_threshold: float = CONFIDENCE_THRESHOLD,
        fallback_tag: str = FALLBACK_TAG,
    ) -> None:
        """Initialize the intent classifier.

        Args:
            preprocessor: TextPreprocessor applied to both training and query text.
            confidence_threshold: Minimum cosine similarity in ``[0.0, 1.0]``
                required to accept an intent match.
            fallback_tag: Tag returned when confidence is below threshold or
                the query cannot be matched.

        Raises:
            ValueError: If ``confidence_threshold`` is outside ``[0.0, 1.0]``.
        """
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError(
                "confidence_threshold must be between 0.0 and 1.0, "
                f"got {confidence_threshold}."
            )

        self.preprocessor = preprocessor
        self.confidence_threshold = confidence_threshold
        self.fallback_tag = fallback_tag

        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b",
        )
        self._pattern_matrix = None
        self._pattern_intents: list[IntentRecord] = []
        self._fallback_record: IntentRecord | None = None
        self._is_fitted = False

    @property
    def is_fitted(self) -> bool:
        """Return True after ``fit`` has completed successfully."""
        return self._is_fitted

    @property
    def pattern_count(self) -> int:
        """Return number of indexed training patterns."""
        return len(self._pattern_intents)

    def fit(self, intents: Sequence[IntentRecord]) -> None:
        """Fit the TF-IDF vectorizer on all trainable intent patterns.

        Args:
            intents: Validated intent records (may include the fallback intent).

        Raises:
            IntentDataError: If no non-empty trainable patterns are found.
        """
        training_texts: list[str] = []
        pattern_intents: list[IntentRecord] = []
        fallback_record: IntentRecord | None = None

        for intent in intents:
            if intent.tag == self.fallback_tag:
                fallback_record = intent
                continue

            for pattern in intent.patterns:
                processed = self.preprocessor.preprocess(pattern)
                if processed:
                    training_texts.append(processed)
                    pattern_intents.append(intent)

        if not training_texts:
            raise IntentDataError(
                "Cannot fit IntentClassifier: no valid trainable patterns found."
            )

        self._pattern_matrix = self._vectorizer.fit_transform(training_texts)
        self._pattern_intents = pattern_intents
        self._fallback_record = fallback_record
        self._is_fitted = True

    def _build_fallback_result(self, confidence: float) -> ClassificationResult:
        """Construct a standardized fallback ClassificationResult."""
        category = (
            self._fallback_record.category
            if self._fallback_record is not None
            else self.fallback_tag
        )
        context_hint = (
            self._fallback_record.context_hint
            if self._fallback_record is not None
            else self.fallback_tag
        )
        return ClassificationResult(
            intent=self.fallback_tag,
            confidence=confidence,
            is_fallback=True,
            category=category,
            context_hint=context_hint,
        )

    def predict(self, text: str) -> ClassificationResult:
        """Predict the best matching intent for a user query.

        Args:
            text: Raw user message string.

        Returns:
            ``ClassificationResult`` containing matched intent (or fallback),
            cosine similarity confidence score, and metadata.

        Raises:
            RuntimeError: If called before ``fit``.
            TypeError: If ``text`` is not a string.
        """
        if not self._is_fitted or self._pattern_matrix is None:
            raise RuntimeError("IntentClassifier must be fitted before prediction.")

        query_tokens = self.preprocessor.preprocess_tokens(text)
        if not query_tokens:
            return self._build_fallback_result(confidence=0.0)

        # Penalize out-of-vocabulary queries so sentences like
        # "Recipe for chocolate cake" don't score artificially high just by
        # sharing a filler word like "for" with a training pattern.
        vocabulary = self._vectorizer.vocabulary_
        in_vocab_count = sum(1 for tok in query_tokens if tok in vocabulary)
        if in_vocab_count == 0:
            return self._build_fallback_result(confidence=0.0)

        coverage = in_vocab_count / len(query_tokens)
        processed = " ".join(query_tokens)
        query_vector = self._vectorizer.transform([processed])
        similarities = cosine_similarity(query_vector, self._pattern_matrix)[0]
        best_index = int(np.argmax(similarities))
        raw_score = float(np.clip(similarities[best_index], 0.0, 1.0))
        best_score = raw_score * coverage

        if best_score <= 0.0 or best_score < self.confidence_threshold:
            return self._build_fallback_result(confidence=best_score)

        matched = self._pattern_intents[best_index]
        return ClassificationResult(
            intent=matched.tag,
            confidence=best_score,
            is_fallback=False,
            category=matched.category,
            context_hint=matched.context_hint,
        )
