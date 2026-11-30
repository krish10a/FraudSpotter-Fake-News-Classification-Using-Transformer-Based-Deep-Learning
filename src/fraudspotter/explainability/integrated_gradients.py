"""
Captum Integrated Gradients Explainer for FraudSpotter DistilBERT.

Calculates token-level attributions against the FAKE-versus-REAL logit margin:
  target_score = fake_logit - real_logit

Positive attributions indicate evidence pushing toward FAKE (Class 1).
Negative attributions indicate evidence pushing toward REAL (Class 0).
Uses embedding-level attribution with structural special-token-preserving PAD baselines.
"""

from typing import Any, Dict

import torch

try:
    from captum.attr import LayerIntegratedGradients
except ImportError:
    LayerIntegratedGradients = None  # type: ignore[assignment]

from fraudspotter.explainability.token_alignment import (
    align_subwords_to_words,
    generate_attribution_html,
    split_headline_and_body_tokens,
)


def compute_integrated_gradients_explanation(
    title: str,
    body: str,
    model: Any,
    tokenizer: Any,
    n_steps: int = 32,
    max_length: int = 256,
    temperature: float = 1.0,
    decision_threshold: float = 0.50,
    review_margin: float = 0.05,
) -> Dict[str, Any]:
    """Generate signed token attributions for paired title/body using Captum."""
    device = next(model.parameters()).device
    model.eval()

    inputs = tokenizer(
        title,
        body,
        truncation="longest_first",
        max_length=max_length,
        padding=False,
        return_tensors="pt",
    )
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)

    # Embedding layer for DistilBERT
    embeddings_layer = model.distilbert.embeddings

    # Forward function evaluating FAKE - REAL margin
    def forward_margin(ids, attn_mask):
        logits = model(input_ids=ids, attention_mask=attn_mask).logits
        # margin = fake_logit - real_logit
        return logits[:, 1] - logits[:, 0]

    # Defensible Baseline: preserve [CLS] and [SEP], replace content tokens with [PAD]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    ref_input_ids = torch.full_like(input_ids, pad_id)

    # Preserve special tokens in baseline
    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 101
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else 102
    ref_input_ids[input_ids == cls_id] = cls_id
    ref_input_ids[input_ids == sep_id] = sep_id

    if LayerIntegratedGradients is not None:
        lig = LayerIntegratedGradients(forward_margin, embeddings_layer)
        attributions, delta = lig.attribute(
            inputs=input_ids,
            baselines=ref_input_ids,
            additional_forward_args=(attention_mask,),
            n_steps=n_steps,
            return_convergence_delta=True,
        )
    else:
        # Pure PyTorch Riemann path-integral fallback when captum is unavailable
        with torch.no_grad():
            input_embeds = embeddings_layer(input_ids)
            base_embeds = embeddings_layer(ref_input_ids)
            base_margin = forward_margin(ref_input_ids, attention_mask).item()
            target_margin = forward_margin(input_ids, attention_mask).item()

        total_grads = torch.zeros_like(input_embeds)
        alphas = torch.linspace(0.0, 1.0, steps=max(1, n_steps), device=device)
        for alpha in alphas:
            interp = (base_embeds + alpha * (input_embeds - base_embeds)).detach().requires_grad_(True)
            logits = model(inputs_embeds=interp, attention_mask=attention_mask).logits
            margin = (logits[:, 1] - logits[:, 0]).sum()
            grad = torch.autograd.grad(margin, interp)[0]
            total_grads += grad
        avg_grads = total_grads / float(max(1, n_steps))
        attributions = (input_embeds - base_embeds) * avg_grads
        delta = torch.tensor([(target_margin - base_margin) - attributions.sum().item()], device=device)

    # Sum across embedding dimensions: shape (seq_len,)
    attributions_sum = attributions.sum(dim=-1).squeeze(0)
    raw_attrs = attributions_sum.detach().cpu().numpy().tolist()

    tokens = tokenizer.convert_ids_to_tokens(input_ids[0])

    # Align subwords and separate headline vs body
    headline_words, body_words = split_headline_and_body_tokens(tokens, raw_attrs)
    all_words = align_subwords_to_words(tokens, raw_attrs)

    # Extract top positive (pushing FAKE) and top negative (pushing REAL) words
    top_fake_tokens = sorted(all_words, key=lambda x: x["attribution"], reverse=True)[:10]
    top_real_tokens = sorted(all_words, key=lambda x: x["attribution"])[:10]

    # Evaluate calibrated model logits and probabilities for context
    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        if temperature > 0.0 and temperature != 1.0:
            logits = logits / float(temperature)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    real_prob = float(probs[0])
    fake_prob = float(probs[1])
    predicted_label = 1 if fake_prob >= decision_threshold else 0
    predicted_class = "FAKE" if predicted_label == 1 else "REAL"
    if fake_prob >= (decision_threshold + review_margin):
        decision = "LIKELY_FAKE"
    elif fake_prob <= (decision_threshold - review_margin):
        decision = "LIKELY_REAL"
    else:
        decision = "NEEDS_REVIEW"

    # HTML visualization
    max_scale = max(abs(w["attribution"]) for w in all_words) if all_words else 1.0
    html_vis = generate_attribution_html(
        all_words,
        title=f"Integrated Gradients Attribution ({predicted_class}: Fake Prob={fake_prob:.2%})",
        max_abs_scale=max_scale,
    )

    delta_val = float(delta.item()) if torch.is_tensor(delta) else float(delta)

    return {
        "method": "Captum_Integrated_Gradients",
        "predicted_label": predicted_label,
        "predicted_class": predicted_class,
        "decision": decision,
        "fake_probability": round(fake_prob, 4),
        "real_probability": round(real_prob, 4),
        "target_formula": "fake_logit - real_logit",
        "n_steps": n_steps,
        "convergence_delta": delta_val,
        "top_fake_tokens": [
            {"token": str(w["word"]), "attribution": round(float(w["attribution"]), 4)}
            for w in top_fake_tokens
        ],
        "top_real_tokens": [
            {"token": str(w["word"]), "attribution": round(float(w["attribution"]), 4)}
            for w in top_real_tokens
        ],
        "headline_explanations": [
            {"token": str(w["word"]), "attribution": round(float(w["attribution"]), 4)}
            for w in headline_words
        ],
        "body_explanations": [
            {"token": str(w["word"]), "attribution": round(float(w["attribution"]), 4)}
            for w in body_words
        ],
        "visualization_html": html_vis,
    }
