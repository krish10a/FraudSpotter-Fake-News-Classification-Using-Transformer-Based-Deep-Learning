"""
Quantitative Explanation Faithfulness Evaluation for FraudSpotter.

Implements:
  1. Comprehensiveness (Deletion): Drop top k% attributed tokens and measure target score degradation.
  2. Sufficiency: Retain only top k% attributed tokens and measure target score preservation.
  3. Random Baseline: Compare attribution-driven deletion against random token deletion.
"""

from typing import Any, Callable, Dict, List, Optional

import numpy as np


class ExplanationFaithfulnessEvaluator:
    """Evaluates explanation faithfulness via perturbation and retention curves."""

    def __init__(
        self,
        predict_proba_fn: Callable[[List[str], List[str]], np.ndarray],
        fractions: Optional[List[float]] = None,
        n_random_repeats: int = 5,
        random_seed: int = 42,
    ):
        self.predict_proba_fn = predict_proba_fn
        self.fractions = fractions or [0.10, 0.20, 0.30, 0.40, 0.50]
        self.n_random_repeats = n_random_repeats
        self.random_seed = random_seed

    def evaluate_comprehensiveness(
        self,
        title: str,
        body: str,
        ranked_tokens: List[str],
        target_class: int = 1,
    ) -> Dict[str, Any]:
        """Measure prediction drop when top-k% attributed tokens are deleted from the text."""
        # Baseline probability for target class
        base_probs = self.predict_proba_fn([title], [body])[0]
        base_target_prob = float(base_probs[target_class])

        words = body.split()
        total_words = len(words)
        if total_words == 0:
            return {"fractions": self.fractions, "prob_drops": [0.0] * len(self.fractions)}

        # Find word positions matching ranked tokens
        prob_drops = []
        random_prob_drops = []
        rng = np.random.default_rng(self.random_seed)

        # Lowercase matching dictionary for ranking
        token_rank_order = {t.lower(): i for i, t in enumerate(ranked_tokens)}

        # Sort indices in words by token rank
        ranked_indices = sorted(
            range(total_words),
            key=lambda idx: token_rank_order.get(words[idx].lower().strip(".,!?:;\"'()"), 99999),
        )

        for frac in self.fractions:
            k = max(1, int(np.ceil(frac * total_words)))
            del_indices = set(ranked_indices[:k])

            # Deleted text
            perturbed_words = [w for i, w in enumerate(words) if i not in del_indices]
            perturbed_body = " ".join(perturbed_words)

            pert_prob = float(self.predict_proba_fn([title], [perturbed_body])[0][target_class])
            drop = base_target_prob - pert_prob
            prob_drops.append(round(drop, 4))

            # Random baseline: drop k random tokens repeated n times
            rand_drops = []
            for _ in range(self.n_random_repeats):
                rand_indices = set(rng.choice(total_words, size=min(k, total_words), replace=False))
                rand_words = [w for i, w in enumerate(words) if i not in rand_indices]
                rand_body = " ".join(rand_words)
                rand_prob = float(self.predict_proba_fn([title], [rand_body])[0][target_class])
                rand_drops.append(base_target_prob - rand_prob)

            random_prob_drops.append(round(float(np.mean(rand_drops)), 4))

        return {
            "fractions": self.fractions,
            "base_target_prob": round(base_target_prob, 4),
            "attribution_prob_drops": prob_drops,
            "random_baseline_drops": random_prob_drops,
            "mean_comprehensiveness": round(float(np.mean(prob_drops)), 4),
            "mean_random_drop": round(float(np.mean(random_prob_drops)), 4),
            "faithfulness_gap": round(float(np.mean(prob_drops) - np.mean(random_prob_drops)), 4),
        }

    def evaluate_sufficiency(
        self,
        title: str,
        body: str,
        ranked_tokens: List[str],
        target_class: int = 1,
    ) -> Dict[str, Any]:
        """Measure target score preservation when ONLY top-k% attributed tokens are retained."""
        base_probs = self.predict_proba_fn([title], [body])[0]
        base_target_prob = float(base_probs[target_class])

        words = body.split()
        total_words = len(words)
        if total_words == 0:
            return {"fractions": self.fractions, "preserved_probs": [0.0] * len(self.fractions)}

        token_rank_order = {t.lower(): i for i, t in enumerate(ranked_tokens)}
        ranked_indices = sorted(
            range(total_words),
            key=lambda idx: token_rank_order.get(words[idx].lower().strip(".,!?:;\"'()"), 99999),
        )

        preserved_probs = []
        for frac in self.fractions:
            k = max(1, int(np.ceil(frac * total_words)))
            keep_indices = set(ranked_indices[:k])

            retained_words = [words[i] for i in sorted(keep_indices)]
            retained_body = " ".join(retained_words)

            ret_prob = float(self.predict_proba_fn([title], [retained_body])[0][target_class])
            preserved_probs.append(round(ret_prob, 4))

        return {
            "fractions": self.fractions,
            "base_target_prob": round(base_target_prob, 4),
            "preserved_probabilities": preserved_probs,
            "mean_sufficiency": round(float(np.mean(preserved_probs)), 4),
        }
