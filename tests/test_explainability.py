"""Unit tests for Explainability components (Token Alignment, Faithfulness, Paired LIME)."""

import numpy as np

from fraudspotter.explainability.faithfulness import ExplanationFaithfulnessEvaluator
from fraudspotter.explainability.lr_coefficients import extract_top_lr_coefficients
from fraudspotter.explainability.token_alignment import (
    align_subwords_to_words,
    generate_attribution_html,
    split_headline_and_body_tokens,
)


def test_align_subwords_to_words():
    tokens = ["[CLS]", "break", "##ing", "news", "re", "##port", "[SEP]"]
    attributions = [0.0, 0.4, 0.2, -0.1, 0.5, 0.3, 0.0]

    words = align_subwords_to_words(tokens, attributions)

    assert len(words) == 3
    assert words[0]["word"] == "breaking"
    assert round(words[0]["attribution"], 4) == 0.6
    assert words[1]["word"] == "news"
    assert round(words[1]["attribution"], 4) == -0.1
    assert words[2]["word"] == "report"
    assert round(words[2]["attribution"], 4) == 0.8


def test_split_headline_and_body():
    tokens = ["[CLS]", "head", "##line", "[SEP]", "body", "content", "[SEP]"]
    attributions = [0.0, 0.5, 0.5, 0.0, 0.2, 0.3, 0.0]

    headline_words, body_words = split_headline_and_body_tokens(tokens, attributions)

    assert len(headline_words) == 1
    assert headline_words[0]["word"] == "headline"
    assert len(body_words) == 2
    assert body_words[0]["word"] == "body"
    assert body_words[1]["word"] == "content"


def test_generate_attribution_html():
    words = [
        {"word": "fake", "attribution": 0.8},
        {"word": "news", "attribution": -0.5},
    ]
    html = generate_attribution_html(words, title="Test Visualization")
    assert "<span" in html
    assert "fake" in html
    assert "news" in html
    assert "Test Visualization" in html


def test_faithfulness_evaluator_comprehensiveness_and_sufficiency():
    # Mock predict_proba_fn
    def mock_predict(headlines, bodies):
        probs = []
        for b in bodies:
            # If "urgent" is present, high fake prob, else low
            p_fake = 0.9 if "urgent" in b else 0.2
            probs.append([1.0 - p_fake, p_fake])
        return np.array(probs)

    evaluator = ExplanationFaithfulnessEvaluator(
        predict_proba_fn=mock_predict,
        fractions=[0.25, 0.50],
        n_random_repeats=2,
        random_seed=42,
    )

    title = "Breaking Alert"
    body = "urgent breaking alert details reported today"
    ranked_tokens = ["urgent", "breaking"]

    comp = evaluator.evaluate_comprehensiveness(title, body, ranked_tokens, target_class=1)
    assert "attribution_prob_drops" in comp
    assert len(comp["attribution_prob_drops"]) == 2
    assert comp["mean_comprehensiveness"] >= 0.0

    suff = evaluator.evaluate_sufficiency(title, body, ranked_tokens, target_class=1)
    assert "preserved_probabilities" in suff
    assert len(suff["preserved_probabilities"]) == 2


def test_extract_top_lr_coefficients_polarity():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline

    texts = [
        "official senate infrastructure report",
        "bipartisan congress committee bill",
        "shocking secret conspiracy hoax",
        "unbelievable fake scandal exposed",
    ]
    labels = [0, 0, 1, 1]  # Canonical: 0=REAL, 1=FAKE
    pipe = Pipeline([("features", TfidfVectorizer()), ("clf", LogisticRegression())])
    pipe.fit(texts, labels)

    coeffs = extract_top_lr_coefficients(pipe, top_k=3)
    assert coeffs["top_predictive_fake"][0]["weight"] > 0
    assert coeffs["top_predictive_real"][0]["weight"] < 0
    top_fake_words = [x["feature"] for x in coeffs["top_predictive_fake"]]
    top_real_words = [x["feature"] for x in coeffs["top_predictive_real"]]
    assert any(w in top_fake_words for w in ["shocking", "secret", "conspiracy", "hoax", "fake"])
    assert any(w in top_real_words for w in ["official", "senate", "bipartisan", "congress"])
