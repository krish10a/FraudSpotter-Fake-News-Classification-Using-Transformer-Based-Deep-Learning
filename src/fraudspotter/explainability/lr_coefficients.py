"""
Global and local interpretability utilities for classical TF-IDF models
(Logistic Regression, Linear SVM, and Multinomial Naive Bayes).

Canonical label convention:
  Class 0 = REAL (negative log-odds / coefficient direction)
  Class 1 = FAKE (positive log-odds / coefficient direction)
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.pipeline import Pipeline


def _resolve_pipeline_parts(pipeline: Pipeline) -> Tuple[Any, Any]:
    """Resolve vectorizer/FeatureUnion and classifier steps from a fitted pipeline."""
    steps = getattr(pipeline, "named_steps", {})
    vectorizer = steps.get("features") or steps.get("tfidf") or steps.get("vectorizer")
    clf = steps.get("clf") or steps.get("classifier")
    if vectorizer is None or clf is None:
        if len(pipeline.steps) >= 2:
            vectorizer = vectorizer or pipeline.steps[0][1]
            clf = clf or pipeline.steps[-1][1]
    if vectorizer is None or clf is None:
        raise ValueError("Pipeline must contain vectorizer and classifier steps.")
    return vectorizer, clf


def _get_class_weights_vector(clf: Any, invert_polarity: bool = False) -> np.ndarray:
    """Return 1D per-feature weight vector where positive => FAKE (1), negative => REAL (0)."""
    if hasattr(clf, "coef_"):
        w = np.asarray(clf.coef_[0], dtype=np.float64)
    elif hasattr(clf, "feature_log_prob_"):
        # MultinomialNB log-likelihood ratio: log P(w | class 1) - log P(w | class 0)
        log_prob = np.asarray(clf.feature_log_prob_, dtype=np.float64)
        w = log_prob[1] - log_prob[0]
    else:
        raise ValueError(f"Classifier {type(clf).__name__} does not expose linear feature weights.")
    return -w if invert_polarity else w


def extract_top_lr_coefficients(
    pipeline: Pipeline,
    top_k: int = 25,
    invert_polarity: bool = False,
) -> Dict[str, List[Dict[str, Any]]]:
    """Extract top positive (FAKE) and negative (REAL) n-gram coefficients from a classical pipeline."""
    vectorizer, clf = _resolve_pipeline_parts(pipeline)
    feature_names = np.array(vectorizer.get_feature_names_out())
    coef = _get_class_weights_vector(clf, invert_polarity=invert_polarity)

    k = max(1, min(int(top_k), len(coef)))

    # Positive weights -> Class 1 (FAKE)
    top_fake_idx = np.argsort(coef)[-k:][::-1]
    top_fake = [
        {"feature": str(feature_names[i]), "weight": round(float(coef[i]), 4)}
        for i in top_fake_idx
    ]

    # Negative weights -> Class 0 (REAL)
    top_real_idx = np.argsort(coef)[:k]
    top_real = [
        {"feature": str(feature_names[i]), "weight": round(float(coef[i]), 4)}
        for i in top_real_idx
    ]

    return {
        "top_predictive_real": top_real,
        "top_predictive_fake": top_fake,
    }


def compute_classical_token_attributions(
    pipeline: Pipeline,
    title: str,
    body: str,
    max_body_words: Optional[int] = 220,
    invert_polarity: bool = False,
) -> Dict[str, Any]:
    """Compute exact per-token linear/NB attribution weights for paired title and body text."""
    vectorizer, clf = _resolve_pipeline_parts(pipeline)
    weights = _get_class_weights_vector(clf, invert_polarity=invert_polarity)

    def _score_words(text: str) -> List[Dict[str, Any]]:
        words = [w for w in str(text or "").strip().split() if w]
        if max_body_words is not None and len(words) > max_body_words:
            words = words[:max_body_words]
        if not words:
            return []
        X_words = vectorizer.transform(words)
        scores = np.asarray(X_words @ weights).ravel()
        return [
            {"token": str(w), "attribution": round(float(s), 4)}
            for w, s in zip(words, scores)
        ]

    headline_attrs = _score_words(title)
    body_attrs = _score_words(body)
    all_attrs = headline_attrs + body_attrs

    top_fake = sorted([x for x in all_attrs if x["attribution"] > 0], key=lambda x: x["attribution"], reverse=True)
    top_real = sorted([x for x in all_attrs if x["attribution"] < 0], key=lambda x: x["attribution"])

    return {
        "headline_explanations": headline_attrs,
        "body_explanations": body_attrs,
        "top_fake_tokens": top_fake,
        "top_real_tokens": top_real,
    }
