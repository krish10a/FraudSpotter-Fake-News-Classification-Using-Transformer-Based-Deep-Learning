"""
Explanation and Faithfulness Evaluation Suite for FraudSpotter.

Executes Phases 3, 4, and 5:
  1. Selects representative validation cohort:
     - 10 Correct REAL articles
     - 10 Correct FAKE articles
     - False Positives (true REAL, predicted FAKE) & False Negatives (true FAKE, predicted REAL)
  2. Evaluates Captum Layer Integrated Gradients:
     - Signed attribution targeting fake_logit - real_logit margin
     - Baseline preserving structural tokens ([CLS], [SEP]) and using [PAD] for content
  3. Evaluates Paired LIME:
     - Perturbs headline while holding body fixed
     - Perturbs body while holding headline fixed
  4. Quantitative Faithfulness Evaluation:
     - Comprehensiveness (deletion curves at 10%, 20%, 30%, 40%, 50%)
     - Sufficiency (retention curves at 10%, 20%, 30%, 40%, 50%)
     - Random token deletion baseline across all fractions
  5. Outputs comparison plots and formal JSON report.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from fraudspotter.common.logger import setup_logger
from fraudspotter.common.seed import set_seed
from fraudspotter.explainability.faithfulness import ExplanationFaithfulnessEvaluator
from fraudspotter.explainability.integrated_gradients import (
    compute_integrated_gradients_explanation,
)
from fraudspotter.explainability.lime_explainer import PairedLIMEExplainer

logger = setup_logger("fraudspotter.evaluate_faithfulness")


def plot_faithfulness_figures(
    report_data: Dict[str, Any],
    figures_dir: Path,
) -> None:
    """Generate high-quality evaluation figures for report."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.1)
    fractions = [f * 100 for f in report_data["fractions"]]

    # 1. Faithfulness Deletion Curves (Comprehensiveness)
    plt.figure(figsize=(8, 5))
    plt.plot(
        fractions,
        report_data["ig_comprehensiveness"],
        "o-",
        label="Captum Integrated Gradients",
        color="#2b5c8f",
        lw=2.5,
    )
    plt.plot(
        fractions,
        report_data["lime_comprehensiveness"],
        "s-",
        label="Paired LIME",
        color="#d95f02",
        lw=2.5,
    )
    plt.plot(
        fractions,
        report_data["random_comprehensiveness"],
        "^--",
        label="Random Deletion Baseline",
        color="#7570b3",
        lw=2,
    )
    plt.xlabel("Fraction of Tokens Deleted (%)")
    plt.ylabel("Drop in Predicted FAKE Probability")
    plt.title("Explanation Faithfulness: Comprehensiveness Curves", fontsize=13, fontweight="bold")
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(figures_dir / "faithfulness_deletion_curves.png", dpi=300)
    plt.close()

    # 2. Faithfulness Sufficiency Curves
    plt.figure(figsize=(8, 5))
    plt.plot(
        fractions,
        report_data["ig_sufficiency"],
        "o-",
        label="Captum Integrated Gradients",
        color="#2b5c8f",
        lw=2.5,
    )
    plt.plot(
        fractions,
        report_data["lime_sufficiency"],
        "s-",
        label="Paired LIME",
        color="#d95f02",
        lw=2.5,
    )
    plt.xlabel("Fraction of Top Tokens Retained (%)")
    plt.ylabel("Preserved FAKE Probability")
    plt.title("Explanation Faithfulness: Sufficiency Curves", fontsize=13, fontweight="bold")
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(figures_dir / "faithfulness_sufficiency_comparison.png", dpi=300)
    plt.close()

    # 3. Faithfulness Gap over Random Baseline
    plt.figure(figsize=(8, 5))
    ig_gap = np.array(report_data["ig_comprehensiveness"]) - np.array(
        report_data["random_comprehensiveness"]
    )
    lime_gap = np.array(report_data["lime_comprehensiveness"]) - np.array(
        report_data["random_comprehensiveness"]
    )
    bar_w = 3.0
    plt.bar(
        np.array(fractions) - bar_w / 2,
        ig_gap,
        width=bar_w,
        label="IG Faithfulness Gap",
        color="#2b5c8f",
    )
    plt.bar(
        np.array(fractions) + bar_w / 2,
        lime_gap,
        width=bar_w,
        label="LIME Faithfulness Gap",
        color="#d95f02",
    )
    plt.axhline(0, color="black", linestyle="--", alpha=0.6)
    plt.xlabel("Fraction of Tokens Deleted (%)")
    plt.ylabel("Delta Drop over Random Baseline")
    plt.title("Faithfulness Advantage over Random Perturbations", fontsize=13, fontweight="bold")
    plt.xticks(fractions)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(figures_dir / "faithfulness_random_baseline.png", dpi=300)
    plt.close()

    # 4. Sample LIME Headline Explanation
    if "sample_explanations" in report_data and report_data["sample_explanations"]:
        sample = report_data["sample_explanations"][0]
        lime_head = sample.get("lime_headline", [])[:8]
        if lime_head:
            plt.figure(figsize=(8, 4.5))
            tokens = [x["token"] for x in lime_head][::-1]
            weights = [x["weight"] for x in lime_head][::-1]
            colors = ["#d95f02" if w > 0 else "#2b5c8f" for w in weights]
            plt.barh(tokens, weights, color=colors)
            plt.axvline(0, color="black", linestyle="--", alpha=0.5)
            plt.xlabel("LIME Attribution Weight (FAKE = positive, REAL = negative)")
            plt.title(
                f"Sample LIME Headline Explanations: '{sample['title'][:40]}...'",
                fontsize=12,
                fontweight="bold",
            )
            plt.tight_layout()
            plt.savefig(figures_dir / "lime_headline_explanation_examples.png", dpi=300)
            plt.close()

        # 5. Sample LIME Body Explanation
        lime_body = sample.get("lime_body", [])[:8]
        if lime_body:
            plt.figure(figsize=(8, 4.5))
            tokens = [x["token"] for x in lime_body][::-1]
            weights = [x["weight"] for x in lime_body][::-1]
            colors = ["#d95f02" if w > 0 else "#2b5c8f" for w in weights]
            plt.barh(tokens, weights, color=colors)
            plt.axvline(0, color="black", linestyle="--", alpha=0.5)
            plt.xlabel("LIME Attribution Weight (FAKE = positive, REAL = negative)")
            plt.title("Sample LIME Body Feature Explanations", fontsize=12, fontweight="bold")
            plt.tight_layout()
            plt.savefig(figures_dir / "lime_body_explanation_examples.png", dpi=300)
            plt.close()

        # 6. IG vs LIME Attribution Comparison for Sample
        ig_tokens = sample.get("ig_top_fake", [])[:6]
        if ig_tokens:
            plt.figure(figsize=(8, 4.5))
            t_names = [x["token"] for x in ig_tokens][::-1]
            t_attrs = [x["attribution"] for x in ig_tokens][::-1]
            plt.barh(t_names, t_attrs, color="#2b5c8f")
            plt.xlabel("Captum Integrated Gradients Attribution Score")
            plt.title("Captum IG: Top Tokens Pushing Toward FAKE", fontsize=12, fontweight="bold")
            plt.tight_layout()
            plt.savefig(figures_dir / "ig_vs_lime_comparison.png", dpi=300)
            plt.close()

    logger.info(f"Generated and saved all 6 explainability figures to: {figures_dir}")


def main():
    set_seed(42)
    parser = argparse.ArgumentParser(
        description="Evaluate explanation faithfulness for FraudSpotter."
    )
    parser.add_argument(
        "--model_dir",
        default="artifacts/models/distilbert/best_model",
        help="Path to DistilBERT model directory.",
    )
    parser.add_argument(
        "--val_file",
        default="data/processed/welfake_v1/validation.parquet",
        help="Path to frozen validation partition.",
    )
    parser.add_argument(
        "--logits_file",
        default="reports/evaluations/calibration/distilbert256_validation_logits.parquet",
        help="Precomputed validation logits file.",
    )
    parser.add_argument(
        "--output_dir",
        default="reports/evaluations",
        help="Directory to store evaluation reports.",
    )
    parser.add_argument(
        "--figures_dir",
        default="artifacts/figures",
        help="Directory to store explainability figures.",
    )
    parser.add_argument(
        "--n_samples_per_class",
        type=int,
        default=10,
        help="Number of correct samples to evaluate per class.",
    )
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    val_path = Path(args.val_file)
    logits_path = Path(args.logits_file)
    out_dir = Path(args.output_dir)
    fig_dir = Path(args.figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    assert val_path.exists(), f"Validation partition missing at {val_path}"
    df_val = pd.read_parquet(val_path)

    # Load Model & Tokenizer
    logger.info(f"Loading DistilBERT from {model_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.eval()

    device = torch.device("cpu")
    model.to(device)

    # Predict wrapper for LIME & Faithfulness
    def predict_proba_batch(headlines: List[str], bodies: List[str]) -> np.ndarray:
        enc = tokenizer(
            headlines,
            bodies,
            padding=True,
            truncation="longest_first",
            max_length=256,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = model(
                input_ids=enc["input_ids"].to(device),
                attention_mask=enc["attention_mask"].to(device),
            ).logits
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        return probs

    # Identify sample cohort
    if logits_path.exists():
        logger.info(f"Loading precomputed validation predictions from {logits_path}...")
        df_logits = pd.read_parquet(logits_path)
        df_preds = df_val.merge(
            df_logits[["record_id", "real_logit", "fake_logit", "fake_prob_uncalibrated"]],
            on="record_id",
        )
        df_preds["prob_fake"] = df_preds["fake_prob_uncalibrated"]
        df_preds["predicted_label"] = (df_preds["prob_fake"] >= 0.50).astype(int)
    else:
        logger.info("Computing predictions for validation partition...")
        probs = predict_proba_batch(df_val["title"].tolist(), df_val["body"].tolist())
        df_preds = df_val.copy()
        df_preds["prob_fake"] = probs[:, 1]
        df_preds["predicted_label"] = (probs[:, 1] >= 0.50).astype(int)

    correct_real = df_preds[(df_preds["label"] == 0) & (df_preds["predicted_label"] == 0)]
    correct_fake = df_preds[(df_preds["label"] == 1) & (df_preds["predicted_label"] == 1)]
    false_positives = df_preds[(df_preds["label"] == 0) & (df_preds["predicted_label"] == 1)]
    false_negatives = df_preds[(df_preds["label"] == 1) & (df_preds["predicted_label"] == 0)]

    logger.info(
        f"Validation cohort breakdown: {len(correct_real)} True Real, {len(correct_fake)} True Fake, "
        f"{len(false_positives)} False Positives, {len(false_negatives)} False Negatives"
    )

    sample_real = correct_real.sample(
        n=min(args.n_samples_per_class, len(correct_real)), random_state=42
    )
    sample_fake = correct_fake.sample(
        n=min(args.n_samples_per_class, len(correct_fake)), random_state=42
    )
    sample_fp = false_positives.head(min(5, len(false_positives)))
    sample_fn = false_negatives.head(min(5, len(false_negatives)))

    cohort = pd.concat([sample_real, sample_fake, sample_fp, sample_fn]).copy()
    logger.info(f"Selected total evaluation cohort size: {len(cohort)}")

    # Initialize Explainer modules
    paired_lime = PairedLIMEExplainer(
        predict_proba_fn=predict_proba_batch, num_samples=250, random_state=42
    )
    faithfulness_eval = ExplanationFaithfulnessEvaluator(
        predict_proba_fn=predict_proba_batch,
        fractions=[0.10, 0.20, 0.30, 0.40, 0.50],
        n_random_repeats=3,
        random_seed=42,
    )

    ig_comp_all = []
    ig_suff_all = []
    lime_comp_all = []
    lime_suff_all = []
    rand_comp_all = []

    ig_times = []
    lime_times = []
    sample_explanations = []

    logger.info("Starting paired explanation and faithfulness benchmarks across cohort...")

    for idx, (_, row) in enumerate(cohort.iterrows()):
        title = str(row.get("title", "") or "")
        body = str(row.get("body", "") or "")
        true_lbl = int(row["label"])
        pred_lbl = int(row["predicted_label"])

        # 1. Integrated Gradients
        t0 = time.perf_counter()
        ig_res = compute_integrated_gradients_explanation(
            title=title,
            body=body,
            model=model,
            tokenizer=tokenizer,
            n_steps=20,
            max_length=256,
        )
        ig_time = time.perf_counter() - t0
        ig_times.append(ig_time)

        # 2. Paired LIME (run on headline & body)
        t1 = time.perf_counter()
        lime_head_res = paired_lime.explain_headline(
            headline=title, fixed_body=body, num_features=8
        )
        lime_body_res = paired_lime.explain_body(body=body, fixed_headline=title, num_features=8)
        lime_time = time.perf_counter() - t1
        lime_times.append(lime_time)

        # Ranked tokens for faithfulness with respect to predicted class
        if pred_lbl == 1:
            target_class = 1
            ig_ranked_tokens = [x["token"] for x in ig_res["top_fake_tokens"]]
            lime_ranked_tokens = [
                x["token"] for x in lime_body_res["attributions"] if x["weight"] > 0
            ]
        else:
            target_class = 0
            ig_ranked_tokens = [x["token"] for x in ig_res["top_real_tokens"]]
            lime_ranked_tokens = [
                x["token"] for x in lime_body_res["attributions"] if x["weight"] < 0
            ]

        if not lime_ranked_tokens:
            lime_ranked_tokens = [x["token"] for x in lime_body_res["attributions"]]

        # 3. Faithfulness Evaluation
        # IG Faithfulness
        ig_comp = faithfulness_eval.evaluate_comprehensiveness(
            title, body, ig_ranked_tokens, target_class=target_class
        )
        ig_suff = faithfulness_eval.evaluate_sufficiency(
            title, body, ig_ranked_tokens, target_class=target_class
        )

        # LIME Faithfulness
        lime_comp = faithfulness_eval.evaluate_comprehensiveness(
            title, body, lime_ranked_tokens, target_class=target_class
        )
        lime_suff = faithfulness_eval.evaluate_sufficiency(
            title, body, lime_ranked_tokens, target_class=target_class
        )

        ig_comp_all.append(ig_comp["attribution_prob_drops"])
        ig_suff_all.append(ig_suff["preserved_probabilities"])
        lime_comp_all.append(lime_comp["attribution_prob_drops"])
        lime_suff_all.append(lime_suff["preserved_probabilities"])
        rand_comp_all.append(ig_comp["random_baseline_drops"])

        # Save first 3 detailed sample explanations
        if idx < 3:
            sample_explanations.append(
                {
                    "sample_idx": idx,
                    "title": title[:100],
                    "true_label": "FAKE" if true_lbl == 1 else "REAL",
                    "predicted_label": "FAKE" if pred_lbl == 1 else "REAL",
                    "ig_top_fake": ig_res["top_fake_tokens"][:5],
                    "ig_top_real": ig_res["top_real_tokens"][:5],
                    "lime_headline": lime_head_res["attributions"][:5],
                    "lime_body": lime_body_res["attributions"][:5],
                }
            )

    mean_ig_comp = np.mean(ig_comp_all, axis=0).round(4).tolist()
    mean_ig_suff = np.mean(ig_suff_all, axis=0).round(4).tolist()
    mean_lime_comp = np.mean(lime_comp_all, axis=0).round(4).tolist()
    mean_lime_suff = np.mean(lime_suff_all, axis=0).round(4).tolist()
    mean_rand_comp = np.mean(rand_comp_all, axis=0).round(4).tolist()

    report_data = {
        "evaluation_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cohort_size": len(cohort),
        "fractions": [0.10, 0.20, 0.30, 0.40, 0.50],
        "ig_comprehensiveness": mean_ig_comp,
        "lime_comprehensiveness": mean_lime_comp,
        "random_comprehensiveness": mean_rand_comp,
        "ig_sufficiency": mean_ig_suff,
        "lime_sufficiency": mean_lime_suff,
        "avg_ig_latency_sec": round(float(np.mean(ig_times)), 2),
        "avg_lime_latency_sec": round(float(np.mean(lime_times)), 2),
        "sample_explanations": sample_explanations,
        "faithfulness_summary": {
            "mean_ig_faithfulness_gap": round(
                float(np.mean(mean_ig_comp) - np.mean(mean_rand_comp)), 4
            ),
            "mean_lime_faithfulness_gap": round(
                float(np.mean(mean_lime_comp) - np.mean(mean_rand_comp)), 4
            ),
            "ig_more_faithful_than_random": bool(np.mean(mean_ig_comp) > np.mean(mean_rand_comp)),
            "lime_more_faithful_than_random": bool(
                np.mean(mean_lime_comp) > np.mean(mean_rand_comp)
            ),
        },
    }

    report_path = out_dir / "explanation_faithfulness_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=2)
    logger.info(f"Saved explanation faithfulness report to: {report_path}")

    # Generate Figures
    plot_faithfulness_figures(report_data, fig_dir)
    logger.info("[SUCCESS] Phase 3, 4, 5 Explainability & Faithfulness Evaluation Complete.")


if __name__ == "__main__":
    main()
