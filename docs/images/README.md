# FraudSpotter — Curated Final Report Image Catalog

This directory contains **only the high-relevance scientific figures and demonstration artifacts** (>70% relevance) directly referenced in the FraudSpotter Final Academic Report (`FINAL_PROJECT_REPORT.md`), project defense slides, and oral examination (Viva).

Excessive, redundant, low-resolution, and uninformative exploratory plots (<70% relevance) have been strictly excluded to maintain forensic clarity and academic rigor.

---

## 1. Catalog of Report-Relevant Figures

| # | Filename | Source Path | Report Section | Relevance Score | Description / Significance |
|---|---|---|---|---|---|
| **1** | `final_model_comparison.png` | `artifacts/figures/` | §9, §13, §25 | **100%** | Comprehensive Macro-F1 benchmark comparison across all 8 classical baselines and transformer variants. |
| **2** | `distilbert_256_vs_384_comparison.png` | `artifacts/figures/` | §13 | **95%** | Sequence length ablation proving Pareto optimality of 256 tokens (Macro-F1 0.9924 vs 0.9932; 38% latency penalty for 384). |
| **3** | `distilbert_training_robustness_comparison.png` | `artifacts/figures/` | §14 | **90%** | $2 \times 2$ cross-condition robustness evaluation matrix testing training and validation on original vs metadata-masked data. |
| **4** | `distilbert_artifact_slice_performance.png` | `artifacts/figures/` | §14 | **85%** | Sub-population slice performance breakdown (Slice A with artifacts 0.9914 vs clean 0.9934; Slice C/D metadata). |
| **5** | `calibration_comparison.png` | `artifacts/figures/` | §15 | **95%** | Empirical reliability diagram comparing uncalibrated Softmax ($T=1.0$, ECE=0.0060) vs temperature-scaled ($T=1.2715$, ECE=0.0048, -20% error). |
| **6** | `calibration_confidence_distribution.png` | `artifacts/figures/` | §15 | **75%** | Predicted probability distribution histogram before vs after temperature scaling on log scale. |
| **7** | `calibration_curve.png` | `reports/final_evaluation/` | §15, §25 | **90%** | Standalone 15-bin empirical reliability diagram of the selected DistilBERT-256 ONNX INT8 model. |
| **8** | `faithfulness_deletion_curves.png` | `artifacts/figures/` | §16, §17 | **85%** | Explanation faithfulness comprehensiveness curves comparing Captum Integrated Gradients, Paired LIME, and random baseline. |
| **9** | `leakage_top_coefficients.png` | `artifacts/figures/` | §18 | **90%** | Global Logistic Regression feature inspection showing top 20 n-gram coefficients driving FAKE vs REAL classifications. |
| **10** | `model_size_comparison.png` | `artifacts/figures/` | §20 | **95%** | Storage footprint comparison: PyTorch FP32 (255.6 MB), ONNX FP32 (255.4 MB), ONNX INT8 (64.1 MB) — 74.9% compression ratio. |
| **11** | `int8_accuracy_tradeoff.png` | `artifacts/figures/` | §21 | **85%** | Parity evaluation bar chart on 1,000 validation records (PyTorch FP32 vs ONNX FP32 vs ONNX INT8). |
| **12** | `final_cpu_latency_comparison.png` | `artifacts/figures/` | §22 | **95%** | Controlled single-sample CPU latency scaling across thread counts (1, 2, 4, 8 threads) on AMD Ryzen 7 5800HS. |
| **13** | `final_cpu_throughput_comparison.png` | `artifacts/figures/` | §22 | **85%** | Controlled inference throughput scaling (articles / sec) across batch sizes (1, 8, 16, 32) at 4 CPU threads. |
| **14** | `ui_system_architecture.png` | `artifacts/ui_screenshots/` | §23, §24 | **85%** | End-to-end multi-tier system architecture diagram from the live research console. |
| **15** | `ui_classifier_result.png` | `artifacts/ui_screenshots/` | §24 | **95%** | Single-article classification UI showing tri-tier decision routing badge (`LIKELY_REAL`), calibrated confidence gauge, and latency breakdown. |
| **16** | `ui_explainability_result.png` | `artifacts/ui_screenshots/` | §16, §24 | **95%** | Interactive Explainability Studio screenshot rendering the Captum Integrated Gradients token attribution heatmap. |
| **17** | `ui_model_insights.png` | `artifacts/ui_screenshots/` | §24 | **80%** | Model Insights analytics page displaying empirical calibration curves and reliability metrics. |
| **18** | `confusion_matrix.png` | `reports/final_evaluation/` | §25 | **100%** | 48-error validation confusion matrix ($n=6,373$: 2807 TR, 23 FF, 25 FR, 3518 TF) for DistilBERT-256 ONNX INT8. |
| **19** | `roc_curve.png` | `reports/final_evaluation/` | §25 | **100%** | Receiver Operating Characteristic (ROC) curves comparing DistilBERT-256 (AUC 0.9995), Linear SVM, and Naive Bayes vs random baseline. |
| **20** | `precision_recall_curve.png` | `reports/final_evaluation/` | §25 | **100%** | Precision-Recall curves illustrating trade-off on the Fake class across models (DistilBERT-256 PR-AUC 0.9996 vs baselines). |

---

## 2. Forensic Exclusion Log (<70% Relevance)

The following 23 images found in the workspace were **strictly excluded** from `docs/images/` to prevent cluttering the submission with low-value artifacts:

| Excluded Asset | Reason for Exclusion | Relevance Score |
|---|---|---|
| `classifier_empty.png` | Blank web form with empty text inputs; zero analytical value. | <20% |
| `explainability_input.png` | Unexecuted input screen prior to attribution calculation. | <20% |
| `batch_classifier.png` | Generic file uploader widget with partial mock table. | <40% |
| `overview.png` | Landing page cards and marketing copy; superseded by technical architecture. | <45% |
| `experiments_comparison.png` | UI screenshot of a dataframe; redundant with high-res `final_model_comparison.png`. | <50% |
| `experiments_robustness.png` | UI screenshot of slice tables; redundant with `distilbert_artifact_slice_performance.png`. | <50% |
| `model_insights_cpu.png` | UI screenshot of latency plots; redundant with high-res `final_cpu_latency_comparison.png`. | <50% |
| `model_insights_int8.png` | UI screenshot of parity text metrics; redundant with `int8_accuracy_tradeoff.png`. | <50% |
| `calibration_reliability_original.png` | Partial uncalibrated subplot; superseded by unified `calibration_comparison.png`. | <35% |
| `calibration_reliability_temperature_scaled.png` | Partial calibrated subplot; superseded by unified `calibration_comparison.png`. | <35% |
| `distilbert_original_vs_masked.png` | Simple 2-bar slice; superseded by full $2 \times 2$ `distilbert_training_robustness_comparison.png`. | <55% |
| `distilbert_prediction_flip_analysis.png` | Single metric on 1.08% label flips, adequately communicated in report text. | <55% |
| `representation_ablation.png` | Minor 2-bar comparison; superseded by Section 8/9 pipeline documentation. | <45% |
| `faithfulness_random_baseline.png` | Intermediate delta bar chart; superseded by full `faithfulness_deletion_curves.png`. | <55% |
| `faithfulness_sufficiency_comparison.png` | Sufficiency curve secondary to standard deletion comprehensiveness curves. | <60% |
| `ig_vs_lime_comparison.png` | Narrow 6-token snippet for one sample; superseded by interactive `ui_explainability_result.png`. | <60% |
| `lime_body_explanation_examples.png` | Narrow single-sample LIME snippet; redundant with UI explainability heatmap. | <45% |
| `lime_headline_explanation_examples.png` | Narrow single-sample headline crop; redundant with UI explainability heatmap. | <45% |
| `final_cpu_runtime_comparison.png` | Single batch-1 bar chart; superseded by multi-thread `final_cpu_latency_comparison.png`. | <55% |
| `cpu_batch_size_scaling.png` | Redundant with `final_cpu_throughput_comparison.png` and latency plots. | <60% |
| `cpu_latency_comparison.png` | Earlier iteration of CPU benchmark; superseded by controlled `final_cpu_latency_comparison.png`. | <65% |
| `cpu_throughput_comparison.png` | Earlier iteration of throughput benchmark; superseded by `final_cpu_throughput_comparison.png`. | <65% |
| `reports/final_evaluation/final_model_comparison.png` | Limited 4-model bar chart; superseded by comprehensive 8-model `artifacts/figures/final_model_comparison.png`. | <55% |
