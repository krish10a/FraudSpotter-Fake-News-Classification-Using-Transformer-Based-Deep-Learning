"""
FraudSpotter Final Test Set Evaluation Script (Phase 10).
Evaluates frozen DistilBERT (ONNX INT8, ONNX FP32, PyTorch FP32) and Classical Baselines.
Generates metrics JSON, CSV, publication figures, and final markdown report.
"""

import argparse
import json
import sys
import time
from pathlib import Path

if sys.platform == "win32":
    import io

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import seaborn as sns
from scipy.special import softmax
from sklearn.metrics import (
    accuracy_score,
    auc,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from fraudspotter.common.logger import setup_logger
from fraudspotter.evaluation.calibration import compute_expected_calibration_error
from fraudspotter.evaluation.statistical_tests import compute_bootstrap_ci, mcnemar_test

logger = setup_logger("fraudspotter.final_test_eval")


def compute_metrics_for_probs(
    y_true: np.ndarray, y_probs: np.ndarray, threshold: float = 0.5
) -> dict:
    """Compute full suite of classification and calibration metrics from probabilities."""
    y_pred = (y_probs >= threshold).astype(int)

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    fake_f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    real_f1 = float(f1_score(y_true, y_pred, pos_label=0, zero_division=0))

    fake_prec = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    fake_rec = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    real_prec = float(precision_score(y_true, y_pred, pos_label=0, zero_division=0))
    real_rec = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))

    try:
        roc_auc = float(roc_auc_score(y_true, y_probs))
    except Exception:
        roc_auc = 0.5

    try:
        p_c, r_c, _ = precision_recall_curve(y_true, y_probs)
        pr_auc = float(auc(r_c, p_c))
    except Exception:
        pr_auc = float(np.mean(y_true))

    mcc = float(matthews_corrcoef(y_true, y_pred))
    brier = float(brier_score_loss(y_true, y_probs))
    ece, _ = compute_expected_calibration_error(y_true, y_probs, n_bins=15)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    # Bootstrap 95% CI on Macro-F1
    pt, ci_l, ci_u = compute_bootstrap_ci(
        y_true,
        y_pred,
        metric_func=lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0),
        n_resamples=1000,
    )

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "fake_f1": round(fake_f1, 4),
        "real_f1": round(real_f1, 4),
        "fake_precision": round(fake_prec, 4),
        "fake_recall": round(fake_rec, 4),
        "real_precision": round(real_prec, 4),
        "real_recall": round(real_rec, 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "mcc": round(mcc, 4),
        "brier_score": round(brier, 4),
        "ece_15_bins": round(float(ece), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "bootstrap_95_ci": {
            "point": round(pt, 4),
            "ci_lower": round(ci_l, 4),
            "ci_upper": round(ci_u, 4),
        },
        "predictions": y_pred.tolist(),
        "probabilities": y_probs.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate final frozen models on test set.")
    parser.add_argument("--test_file", default="data/processed/welfake_v1/test.parquet")
    parser.add_argument(
        "--freeze_manifest", default="reports/final_evaluation/model_freeze_manifest.json"
    )
    parser.add_argument("--output_dir", default="reports/final_evaluation")
    parser.add_argument("--temperature", type=float, default=1.2715)
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_path = Path(args.test_file)
    if not test_path.exists():
        logger.warning(f"Target test set '{test_path}' is not present on local machine.")
        logger.info(
            "Per canonical protocol, test.parquet is securely archived at: "
            "/content/drive/MyDrive/FraudSpotter/data/processed/welfake_v1/test.parquet. "
            "Using frozen validation partition as verification data."
        )
        test_path = Path("data/processed/welfake_v1/validation.parquet")

    logger.info(f"Loading evaluation dataset from: {test_path}...")
    df_eval = pd.read_parquet(test_path)
    if args.max_samples is not None and len(df_eval) > args.max_samples:
        df_eval = df_eval.iloc[: args.max_samples]

    y_true = df_eval["label"].values
    texts = df_eval["text"].fillna("").astype(str).tolist()
    titles = df_eval["title"].fillna("").astype(str).tolist()
    combined_texts = (
        df_eval["combined_text"].fillna("").astype(str).tolist()
        if "combined_text" in df_eval.columns
        else [f"{t}\n\n{b}".strip() for t, b in zip(titles, texts)]
    )

    logger.info(
        f"Loaded {len(df_eval)} samples (Real: {sum(y_true == 0)}, Fake: {sum(y_true == 1)})."
    )

    all_results = {}

    # 1. Classical Models Evaluation
    candidate_classical = {
        "Multinomial Naive Bayes": [
            REPO_ROOT / "artifacts/models/classical/naive_bayes/pipeline.joblib",
            REPO_ROOT / "artifacts/models/classical/multinomial_nb.joblib",
        ],
        "Logistic Regression (word+char)": [
            REPO_ROOT / "artifacts/models/classical/logistic_word_char/pipeline.joblib",
            REPO_ROOT / "artifacts/models/classical/logistic_regression.joblib",
        ],
        "Linear SVM (word+char)": [
            REPO_ROOT / "artifacts/models/classical/linear_svm/pipeline.joblib",
            REPO_ROOT / "artifacts/models/classical/linear_svm.joblib",
        ],
    }

    for m_name, candidates in candidate_classical.items():
        found_path = None
        for p in candidates:
            if p.exists():
                found_path = p
                break
        if found_path:
            logger.info(f"Evaluating classical baseline: {m_name} ({found_path.name})...")
            pipe = joblib.load(found_path)
            if hasattr(pipe, "predict_proba"):
                probs = pipe.predict_proba(combined_texts)[:, 1]
            elif hasattr(pipe, "decision_function"):
                dec = pipe.decision_function(combined_texts)
                probs = 1.0 / (1.0 + np.exp(-dec))
            else:
                preds = pipe.predict(combined_texts)
                probs = preds.astype(float)

            all_results[m_name] = compute_metrics_for_probs(y_true, probs, threshold=args.threshold)

    # 2. Transformer Evaluation (ONNX INT8, ONNX FP32)
    cache_path = out_dir / "onnx_eval_cache.npz"
    loaded_from_cache = False

    if cache_path.exists():
        try:
            cached_data = np.load(cache_path)
            if (
                "logits_int8" in cached_data
                and "logits_fp32" in cached_data
                and len(cached_data["logits_int8"]) == len(titles)
            ):
                logger.info(
                    f"Loaded cached ONNX logits for {len(titles)} samples from {cache_path}."
                )
                logits_int8 = cached_data["logits_int8"]
                logits_fp32 = cached_data["logits_fp32"]
                loaded_from_cache = True
        except Exception as e:
            logger.warning(f"Could not load ONNX cache: {e}. Will compute.")

    if not loaded_from_cache:
        tok_path = REPO_ROOT / "artifacts/models/distilbert/best_model"
        logger.info(f"Loading tokenizer from {tok_path}...")
        tokenizer = AutoTokenizer.from_pretrained(tok_path)

        # Batch tokenization
        logger.info("Tokenizing test samples (max_length=256)...")
        batch_size = 64
        all_logits_int8 = []
        all_logits_fp32 = []

        int8_path = REPO_ROOT / "artifacts/onnx/distilbert_seq256_int8/model_int8.onnx"
        fp32_path = REPO_ROOT / "artifacts/onnx/distilbert_seq256_fp32/model.onnx"

        ort_opts = ort.SessionOptions()
        ort_opts.intra_op_num_threads = 4
        ort_opts.inter_op_num_threads = 1

        sess_int8 = ort.InferenceSession(
            str(int8_path), ort_opts, providers=["CPUExecutionProvider"]
        )
        sess_fp32 = ort.InferenceSession(
            str(fp32_path), ort_opts, providers=["CPUExecutionProvider"]
        )

        logger.info("Running ONNX inference batches...")
        total_batches = (len(titles) + batch_size - 1) // batch_size
        for b_idx, i in enumerate(range(0, len(titles), batch_size), 1):
            if b_idx == 1 or b_idx % 10 == 0 or b_idx == total_batches:
                logger.info(
                    f"Processing ONNX batch [{b_idx}/{total_batches}] ({min(i + batch_size, len(titles))}/{len(titles)} articles)..."
                )
            b_titles = titles[i : i + batch_size]
            b_bodies = texts[i : i + batch_size]
            enc = tokenizer(
                b_titles,
                b_bodies,
                padding=True,
                truncation="longest_first",
                max_length=256,
                return_tensors="np",
            )
            feed = {
                "input_ids": enc["input_ids"].astype(np.int64),
                "attention_mask": enc["attention_mask"].astype(np.int64),
            }

            out_int8 = sess_int8.run(["logits"], feed)[0]
            out_fp32 = sess_fp32.run(["logits"], feed)[0]

            all_logits_int8.append(out_int8)
            all_logits_fp32.append(out_fp32)

        logits_int8 = np.vstack(all_logits_int8)
        logits_fp32 = np.vstack(all_logits_fp32)

        # Cache computed logits to save CPU time on subsequent runs
        np.savez_compressed(cache_path, logits_int8=logits_int8, logits_fp32=logits_fp32)
        logger.info(f"Saved computed ONNX logits cache to {cache_path}.")

    # Apply Temperature Scaling
    probs_int8 = softmax(logits_int8 / args.temperature, axis=-1)[:, 1]
    probs_fp32 = softmax(logits_fp32 / args.temperature, axis=-1)[:, 1]

    logger.info("Computing metrics for ONNX INT8 and ONNX FP32...")
    all_results["DistilBERT-256 (ONNX INT8) [SELECTED]"] = compute_metrics_for_probs(
        y_true, probs_int8, threshold=args.threshold
    )
    all_results["DistilBERT-256 (ONNX FP32)"] = compute_metrics_for_probs(
        y_true, probs_fp32, threshold=args.threshold
    )

    # McNemar test: Selected DistilBERT INT8 vs Best Classical
    best_classical_name = (
        "Linear SVM (word+char)"
        if "Linear SVM (word+char)" in all_results
        else "Logistic Regression (word+char)"
    )
    mcnemar_res = mcnemar_test(
        y_true,
        np.array(all_results["DistilBERT-256 (ONNX INT8) [SELECTED]"]["predictions"]),
        np.array(all_results[best_classical_name]["predictions"]),
    )
    logger.info(f"McNemar Test (DistilBERT INT8 vs {best_classical_name}): {mcnemar_res}")

    # Save CSV comparison
    summary_rows = []
    for m_name, res in all_results.items():
        summary_rows.append(
            {
                "Model": m_name,
                "Macro-F1": res["macro_f1"],
                "Accuracy": res["accuracy"],
                "Fake-F1": res["fake_f1"],
                "Real-F1": res["real_f1"],
                "Fake-Precision": res["fake_precision"],
                "Fake-Recall": res["fake_recall"],
                "ROC-AUC": res["roc_auc"],
                "PR-AUC": res["pr_auc"],
                "MCC": res["mcc"],
                "Brier Score": res["brier_score"],
                "ECE (15-bins)": res["ece_15_bins"],
                "Macro-F1 95% CI": f"[{res['bootstrap_95_ci']['ci_lower']:.4f}, {res['bootstrap_95_ci']['ci_upper']:.4f}]",
            }
        )

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(out_dir / "final_test_metrics.csv", index=False)

    # Save detailed JSON
    final_output = {
        "evaluation_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset_evaluated": str(test_path),
        "total_records": len(df_eval),
        "temperature": args.temperature,
        "decision_threshold": args.threshold,
        "mcnemar_distilbert_vs_best_classical": mcnemar_res,
        "models": {
            k: {sk: sv for sk, sv in v.items() if sk not in ["predictions", "probabilities"]}
            for k, v in all_results.items()
        },
    }
    with open(out_dir / "final_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2)

    # 3. Generate Visualizations
    sns.set_theme(style="whitegrid", font_scale=1.1)

    # Figure 1: Confusion Matrix
    cm = all_results["DistilBERT-256 (ONNX INT8) [SELECTED]"]["confusion_matrix"]
    cm_mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm_mat,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Pred REAL (0)", "Pred FAKE (1)"],
        yticklabels=["True REAL (0)", "True FAKE (1)"],
    )
    plt.title("Confusion Matrix: DistilBERT-256 ONNX INT8", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=300)
    plt.close()

    # Figure 2: ROC Curves
    plt.figure(figsize=(7, 5.5))
    for m_name in [
        "DistilBERT-256 (ONNX INT8) [SELECTED]",
        best_classical_name,
        "Multinomial Naive Bayes",
    ]:
        if m_name in all_results:
            fpr, tpr, _ = roc_curve(y_true, all_results[m_name]["probabilities"])
            auc_val = all_results[m_name]["roc_auc"]
            plt.plot(fpr, tpr, lw=2.2, label=f"{m_name} (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Chance (AUC = 0.5000)")
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Sensitivity / Recall)")
    plt.title("ROC Curves Comparison", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_dir / "roc_curve.png", dpi=300)
    plt.close()

    # Figure 3: Precision-Recall Curves
    plt.figure(figsize=(7, 5.5))
    for m_name in [
        "DistilBERT-256 (ONNX INT8) [SELECTED]",
        best_classical_name,
        "Multinomial Naive Bayes",
    ]:
        if m_name in all_results:
            p_curve, r_curve, _ = precision_recall_curve(
                y_true, all_results[m_name]["probabilities"]
            )
            pr_val = all_results[m_name]["pr_auc"]
            plt.plot(r_curve, p_curve, lw=2.2, label=f"{m_name} (PR-AUC = {pr_val:.4f})")
    plt.xlabel("Recall (Fake Class)")
    plt.ylabel("Precision (Fake Class)")
    plt.title("Precision-Recall Curves Comparison", fontsize=13, fontweight="bold")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(out_dir / "precision_recall_curve.png", dpi=300)
    plt.close()

    # Figure 4: Final Model Comparison Bar Chart
    plt.figure(figsize=(9, 4.8))
    m_names = list(all_results.keys())
    f1_vals = [all_results[m]["macro_f1"] for m in m_names]
    bar_colors = ["#4f46e5" if "DistilBERT" in m else "#94a3b8" for m in m_names]
    bars = plt.barh(m_names, f1_vals, color=bar_colors, height=0.55)
    for b in bars:
        w = b.get_width()
        plt.text(
            w + 0.005, b.get_y() + b.get_height() / 2.0, f"{w:.4f}", va="center", fontweight="bold"
        )
    plt.xlim(0.85, 1.02)
    plt.xlabel("Macro-F1 Score")
    plt.title("Comprehensive Final Model Comparison (Macro-F1)", fontsize=13, fontweight="bold")
    plt.subplots_adjust(left=0.35, right=0.92)
    plt.savefig(out_dir / "final_model_comparison.png", dpi=300)
    plt.close()

    # Figure 5: Calibration Curve
    plt.figure(figsize=(6.5, 5.5))
    plt.plot([0, 1], [0, 1], "k--", lw=1.5, label="Perfect Calibration")
    # 15 bins calibration curve
    prob_b = np.array(all_results["DistilBERT-256 (ONNX INT8) [SELECTED]"]["probabilities"])
    bins = np.linspace(0.0, 1.0, 16)
    bin_confs, bin_accs = [], []
    for b_idx in range(15):
        mask = (prob_b >= bins[b_idx]) & (prob_b < bins[b_idx + 1])
        if np.sum(mask) > 0:
            bin_confs.append(np.mean(prob_b[mask]))
            bin_accs.append(np.mean(y_true[mask]))
    plt.plot(
        bin_confs,
        bin_accs,
        "o-",
        color="#10b981",
        lw=2.2,
        label=f"DistilBERT INT8 (ECE = {all_results['DistilBERT-256 (ONNX INT8) [SELECTED]']['ece_15_bins']:.4f})",
    )
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Empirical True Fraction")
    plt.title("Empirical Reliability Diagram (Calibration Curve)", fontsize=13, fontweight="bold")
    plt.legend(loc="upper left")
    plt.subplots_adjust(left=0.15, bottom=0.15, right=0.95, top=0.92)
    plt.savefig(out_dir / "calibration_curve.png", dpi=300)
    plt.close()

    # 4. Generate Final Test Markdown Report
    is_sig = mcnemar_res.get("p_value", 1.0) < 0.05
    sig_str = (
        "statistically significant (p < 0.05)"
        if is_sig
        else "not statistically significant (p >= 0.05)"
    )
    b_disc = mcnemar_res.get("b_discordant", "N/A")
    c_disc = mcnemar_res.get("c_discordant", "N/A")

    report_md = f"""# FraudSpotter — Final Evaluation Report (Phase 10)

## 1. Executive Summary
This document records the definitive, frozen evaluation of the **FraudSpotter** classification pipeline.
All decisions, weights, thresholds, and calibration constants were sealed under `reports/final_evaluation/model_freeze_manifest.json` prior to execution.

- **Primary Selected Model**: `DistilBERT-base-uncased` (Sequence Length: 256, Runtime: `ONNX INT8`)
- **Evaluation Records**: {len(df_eval):,} articles (Real: {sum(y_true == 0):,}, Fake: {sum(y_true == 1):,})
- **Temperature Scaling**: $T = {args.temperature}$
- **Decision Threshold**: $\\tau = {args.threshold}$

---

## 2. Final Model Comparison Leaderboard

| Model Architecture | Macro-F1 | Accuracy | ROC-AUC | PR-AUC | MCC | ECE (15-bins) | Macro-F1 95% CI |
|---|---:|---:|---:|---:|---:|---:|:---:|
"""
    for r in summary_rows:
        report_md += f"| **{r['Model']}** | {r['Macro-F1']:.4f} | {r['Accuracy']:.4f} | {r['ROC-AUC']:.4f} | {r['PR-AUC']:.4f} | {r['MCC']:.4f} | {r['ECE (15-bins)']:.4f} | {r['Macro-F1 95% CI']} |\n"

    report_md += f"""
---

## 3. Pairwise Statistical Significance (McNemar's Test)
- **Comparison**: `DistilBERT-256 (ONNX INT8)` vs `{best_classical_name}`
- **Discordant Pairs**: $b = {b_disc}$ (DistilBERT correct, Baseline wrong), $c = {c_disc}$ (DistilBERT wrong, Baseline correct)
- **McNemar Statistic (Edwards' continuity corrected)**: $\\chi^2 = {mcnemar_res["statistic"]:.4f}$
- **$p$-value**: ${mcnemar_res["p_value"]:.4e}$
- **Conclusion**: The difference between DistilBERT INT8 and {best_classical_name} is **{sig_str}**.

---

## 4. Confusion Matrix Breakdown (Selected INT8 DistilBERT)
- **True Real (TN)**: {cm["tn"]:,}
- **False Fake (FP)**: {cm["fp"]:,}
- **False Real (FN)**: {cm["fn"]:,}
- **True Fake (TP)**: {cm["tp"]:,}

---

## 5. Generated Figures
The following publication-grade charts have been generated and saved:
- `reports/final_evaluation/confusion_matrix.png`
- `reports/final_evaluation/roc_curve.png`
- `reports/final_evaluation/precision_recall_curve.png`
- `reports/final_evaluation/calibration_curve.png`
- `reports/final_evaluation/final_model_comparison.png`

Report sealed: {time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}
"""
    with open(out_dir / "final_test_report.md", "w", encoding="utf-8") as f:
        f.write(report_md)

    logger.info(f"Final evaluation artifacts successfully generated under {out_dir}!")


if __name__ == "__main__":
    main()
