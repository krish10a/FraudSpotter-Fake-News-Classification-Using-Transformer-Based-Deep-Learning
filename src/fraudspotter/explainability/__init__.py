"""Explainability modules for FraudSpotter."""

from fraudspotter.explainability.faithfulness import ExplanationFaithfulnessEvaluator
from fraudspotter.explainability.integrated_gradients import (
    compute_integrated_gradients_explanation,
)
from fraudspotter.explainability.lime_explainer import PairedLIMEExplainer
from fraudspotter.explainability.lr_coefficients import (
    compute_classical_token_attributions,
    extract_top_lr_coefficients,
)
from fraudspotter.explainability.token_alignment import (
    align_subwords_to_words,
    generate_attribution_html,
    split_headline_and_body_tokens,
)

__all__ = [
    "compute_integrated_gradients_explanation",
    "PairedLIMEExplainer",
    "ExplanationFaithfulnessEvaluator",
    "compute_classical_token_attributions",
    "extract_top_lr_coefficients",
    "align_subwords_to_words",
    "split_headline_and_body_tokens",
    "generate_attribution_html",
]
