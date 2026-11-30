"""
Token alignment and visualization module for FraudSpotter explainability.

Handles:
  - Subword alignment (merging WordPiece subwords like '##token' into whole words)
  - Segregating headline and body token attributions
  - Filtering padding and special tokens
  - Generating color-coded HTML visualizations with symmetric attribution scales
"""

import html
from typing import Any, Dict, List, Tuple


def align_subwords_to_words(tokens: List[str], attributions: List[float]) -> List[Dict[str, Any]]:
    """Merge WordPiece subword tokens (e.g., 'play', '##ing') into coherent words.

    Aggregates attribution by summing subword attributions.
    """
    merged: List[Dict[str, Any]] = []

    for token, attr in zip(tokens, attributions):
        if token in ["[CLS]", "[SEP]", "[PAD]"]:
            continue

        if token.startswith("##") and merged:
            # Append subword characters to preceding word
            merged[-1]["word"] += token[2:]
            merged[-1]["attribution"] += attr
            merged[-1]["subwords"].append(token)
        else:
            merged.append(
                {
                    "word": token,
                    "attribution": attr,
                    "subwords": [token],
                }
            )

    return merged


def split_headline_and_body_tokens(
    tokens: List[str], attributions: List[float]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split full sequence tokens into headline and body portions based on [SEP] markers."""
    sep_indices = [i for i, t in enumerate(tokens) if t == "[SEP]"]

    if len(sep_indices) >= 2:
        # Format: [CLS] headline [SEP] body [SEP]
        headline_slice = slice(1, sep_indices[0])
        body_slice = slice(sep_indices[0] + 1, sep_indices[1])

        headline_words = align_subwords_to_words(
            tokens[headline_slice], attributions[headline_slice]
        )
        body_words = align_subwords_to_words(tokens[body_slice], attributions[body_slice])
    else:
        # Fallback if no second [SEP] found
        all_words = align_subwords_to_words(tokens, attributions)
        headline_words = all_words[: len(all_words) // 4]
        body_words = all_words[len(all_words) // 4 :]

    return headline_words, body_words


def generate_attribution_html(
    word_attributions: List[Dict[str, Any]],
    title: str = "Token Attributions",
    max_abs_scale: float = 0.5,
) -> str:
    """Generate interactive token-highlighted HTML with symmetric color scale.

    Color convention:
      - Positive attribution (Red) -> Pushes prediction toward FAKE
      - Negative attribution (Blue) -> Pushes prediction toward REAL
      - Near-zero attribution (White/Grey) -> Neutral / weak influence
    """
    html_parts = [
        '<div style="font-family: Arial, sans-serif; line-height: 1.8; padding: 15px; border: 1px solid #ddd; border-radius: 6px; background-color: #fdfdfd;">',
        f'<h4 style="margin-top: 0; color: #333;">{html.escape(str(title))}</h4>',
        '<div style="margin-bottom: 12px; font-size: 12px; color: #666;">',
        'Legend: <span style="background-color: rgba(214, 39, 40, 0.4); padding: 2px 6px; border-radius: 3px; font-weight: bold;">Toward FAKE (+)</span> ',
        '<span style="background-color: rgba(31, 119, 180, 0.4); padding: 2px 6px; border-radius: 3px; font-weight: bold;">Toward REAL (-)</span>',
        "</div>",
        '<div style="font-size: 15px;">',
    ]

    for item in word_attributions:
        word = str(item["word"])
        attr = item["attribution"]

        # Normalize score into [-1.0, 1.0]
        norm_score = max(-1.0, min(1.0, attr / max_abs_scale)) if max_abs_scale > 0 else 0.0

        if norm_score > 0:
            # Positive -> Red (FAKE)
            color_str = f"rgba(214, 39, 40, {abs(norm_score) * 0.75:.2f})"
        else:
            # Negative -> Blue (REAL)
            color_str = f"rgba(31, 119, 180, {abs(norm_score) * 0.75:.2f})"

        safe_word = html.escape(word)
        tooltip = html.escape(f"{word}: {attr:+.4f}", quote=True)
        span = (
            f'<span title="{tooltip}" style="background-color: {color_str}; '
            f'padding: 2px 4px; margin: 1px; border-radius: 3px; display: inline-block;">{safe_word}</span> '
        )
        html_parts.append(span)

    html_parts.append("</div></div>")
    return "".join(html_parts)
