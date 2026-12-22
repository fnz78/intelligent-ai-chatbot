"""Unit tests for TextPreprocessor."""

import pytest

from chatbot.preprocessor import TextPreprocessor


def test_clean_text_normalizes_case_punctuation_and_whitespace(
    preprocessor: TextPreprocessor,
) -> None:
    raw = "   Hello,   WORLD!!!  How's   it going?  "
    assert preprocessor.clean_text(raw) == "hello world how is it going"


def test_clean_text_normalizes_technical_terms(
    preprocessor: TextPreprocessor,
) -> None:
    assert preprocessor.clean_text("Explain TF-IDF and scikit-learn") == (
        "explain tfidf and scikitlearn"
    )
    assert preprocessor.clean_text("What is tf idf?") == "what is tfidf"
    assert preprocessor.clean_text("Python vs C++") == "python vs cpp"


def test_clean_text_expands_contractions(preprocessor: TextPreprocessor) -> None:
    assert preprocessor.clean_text("What's OOP? I'm learning!") == (
        "what is oop i am learning"
    )


def test_tokenize_normal_and_empty_inputs(preprocessor: TextPreprocessor) -> None:
    assert preprocessor.tokenize("hello world") == ["hello", "world"]
    assert preprocessor.tokenize("") == []
    assert preprocessor.tokenize("     ") == []


def test_preprocess_tokens_and_string(preprocessor: TextPreprocessor) -> None:
    text = "  What's   TF-IDF?? "
    assert preprocessor.preprocess_tokens(text) == ["what", "is", "tfidf"]
    assert preprocessor.preprocess(text) == "what is tfidf"


def test_stopword_removal_when_enabled() -> None:
    prep = TextPreprocessor(remove_stopwords=True, use_nltk=False)
    assert prep.preprocess_tokens("Explain the concept of Python in detail") == [
        "explain",
        "concept",
        "python",
        "detail",
    ]


def test_stopwords_kept_by_default_preserves_short_intents(
    preprocessor: TextPreprocessor,
) -> None:
    assert preprocessor.preprocess_tokens("Who are you?") == ["who", "are", "you"]
    assert preprocessor.tokenizer_backend == "regex_fallback"


def test_punctuation_only_input_yields_no_tokens(
    preprocessor: TextPreprocessor,
) -> None:
    assert preprocessor.preprocess_tokens("!!! ??? ...") == []


def test_non_string_input_raises_type_error(preprocessor: TextPreprocessor) -> None:
    with pytest.raises(TypeError):
        preprocessor.clean_text(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        preprocessor.tokenize(None)  # type: ignore[arg-type]
