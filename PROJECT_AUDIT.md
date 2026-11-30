# FraudSpotter — Project Audit & Evidence Map

**Project**: FraudSpotter: An Explainable Transformer-Based Fake News Classification System  
**Audit Date**: November 2026  
**Auditor**: Creative & Technical Lead  
**Primary Source of Truth**: `docs/FINAL_PROJECT_REPORT.md`, `artifacts/`, `backend/`, `frontend/`, `src/fraudspotter/`

---

## 1. Verified Evidence Map

| Area | Verified Understanding | Evidence / Ground Truth Source |
|---|---|---|
| **Problem Statement** | Automated fake news classifiers suffer from black-box opacity that destroys newsroom trust, and prohibitive GPU inference costs that block commodity deployment. | `docs/FINAL_PROJECT_REPORT.md` §1–3; `docs/MASTER_SPEC.md` |
| **Proposed Solution** | End-to-end explainable classification system pairing DistilBERT with Platt temperature scaling ($T=1.2715$), tri-tier human review routing ($[0.45, 0.55]$), post-training INT8 quantization, and Captum Integrated Gradients token attribution. | `docs/FINAL_PROJECT_REPORT.md` §1; `backend/app/services/prediction_service.py` |
| **System Architecture** | Multi-tier asynchronous microservice architecture: FastAPI REST backend (singleton `PredictionService` with runtime fallback `onnx_int8` $\to$ `onnx_fp32` $\to$ `pytorch_fp32`) + Streamlit research console (Classifier, Explainability, Insights, Experiments, About). | `backend/app/main.py`; `frontend/app.py`; `docs/SYSTEM_ARCHITECTURE.md` |
| **Data Hygiene & Scale** | WELFake benchmark (72,134 raw records) deduplicated via 5-word shingles and MinHash LSH (128 perms, 32 bands, 0.9 Jaccard threshold). 8,466 exact duplicates + 415 near-duplicate pairs removed $\to$ **63,668 unique articles** (28,879 REAL [45.36%], 34,789 FAKE [54.64%]). | `docs/FINAL_PROJECT_REPORT.md` §5–6; `data/processed/welfake_v1/manifest.json` |
| **Partition Governance** | `StratifiedGroupKFold` ($k=10$, seed 42) grouping on near-duplicate cluster IDs: Train: 50,937; Validation: 6,373; Test: 6,358 (sealed under Zero-Leakage policy). | `docs/FINAL_PROJECT_REPORT.md` §7; `data/processed/welfake_v1/validation.parquet` |
| **Core Transformer Model** | Fine-tuned `distilbert-base-uncased` (6 transformer layers, 12 attention heads, 768 hidden dimension, 66,362,882 parameters). Sequence Length 256 selected as Pareto-optimal. | `docs/FINAL_PROJECT_REPORT.md` §11–13; `artifacts/models/distilbert/best_model/config.json` |
| **Validation Performance** | Canonical DistilBERT-256 ONNX INT8 on frozen validation split ($n=6,373$): **Macro-F1 = 0.9924**, **Accuracy = 99.25%** (48 errors: 2807 TR, 23 FF, 25 FR, 3518 TF), **ROC-AUC = 0.9995**, **PR-AUC = 0.9996**, MCC = 0.9849. | `docs/FINAL_PROJECT_REPORT.md` §14, §25; `reports/final_evaluation/confusion_matrix.png` |
| **Baselines Comparison** | Majority Baseline: Macro-F1 0.3573, Acc 55.59%; Multinomial Naive Bayes: Macro-F1 0.8926, Acc 89.36%; Logistic Regression (Word): Macro-F1 0.9708, Acc 97.11%; Logistic Regression (Word+Char): Macro-F1 0.9847, Acc 98.49%; Linear SVM (Word+Char): Macro-F1 0.9881, Acc 98.82%. | `docs/FINAL_PROJECT_REPORT.md` §9, §25; `artifacts/figures/final_model_comparison.png` |
| **Statistical Rigor** | Paired McNemar tests of 0–1 classification error rates on 6,373 validation records: vs Linear SVM ($\chi^2 = 5.5868, p = 0.0181$, discordant: $b=74, c=47, d=1$); vs Logistic Regression ($\chi^2 = 15.5563, p < 0.0001$, discordant: $b=95, c=47, d=1$). | `docs/FINAL_PROJECT_REPORT.md` §25; `reports/evaluations/mcnemar_tests.json` |
| **Probability Calibration** | Platt Temperature Scaling ($T=1.2715$): PyTorch FP32 Validation ECE drops from 0.0060 to **0.0048** (-20.0% error reduction; Brier Score: 0.0063). Post-quantization INT8 ECE is 0.0130 on 1,000-sample audit. | `docs/FINAL_PROJECT_REPORT.md` §15; `artifacts/figures/calibration_comparison.png` |
| **Decision Routing Policy** | Tri-tier classification with human-in-the-loop uncertainty band: $P(\text{Fake}) \le 0.45 \implies \mathbf{LIKELY\_REAL}$; $0.45 < P(\text{Fake}) < 0.55 \implies \mathbf{NEEDS\_REVIEW}$; $P(\text{Fake}) \ge 0.55 \implies \mathbf{LIKELY\_FAKE}$. | `docs/FINAL_PROJECT_REPORT.md` §15; `backend/app/config.py` |
| **Model Compression** | ONNX Runtime post-training dynamic INT8 quantization: PyTorch FP32 (255.6 MB) $\to$ ONNX INT8 (**64.1 MB**), a **74.9% storage reduction**. | `docs/FINAL_PROJECT_REPORT.md` §20; `artifacts/onnx/distilbert_seq256_int8/model_int8.onnx` |
| **CPU Benchmarks** | AMD Ryzen 7 5800HS (8 cores / 16 threads, 4 intra-op threads): single-sample latency drops from 116.1 ms (PyTorch FP32) to **52.57 ms (ONNX INT8)**, a **2.21x – 2.24x CPU speedup**; throughput = **18.99 articles / sec**. | `docs/FINAL_PROJECT_REPORT.md` §22; `artifacts/figures/final_cpu_latency_comparison.png` |
| **Numerical Parity Audit** | Evaluated on 1,000 validation samples: Mean probability difference = **0.0038** (0.38%); 112 borderline shifts concentrated strictly within $\pm 0.0157$ margin ($0.4843 \le P \le 0.5157$). Outside this margin, agreement is 100%. | `docs/FINAL_PROJECT_REPORT.md` §21; `artifacts/figures/int8_accuracy_tradeoff.png` |
| **Explainable AI (XAI)** | Captum Integrated Gradients (24 Riemann steps, satisfying Completeness $\sum \text{IG} = F(x)-F(x')$ and Implementation Invariance; 4.57s CPU) + Paired LIME (300-500 perturbations; 44.34s CPU). | `docs/FINAL_PROJECT_REPORT.md` §16–17; `src/fraudspotter/explainability/integrated_gradients.py` |
| **Shortcut Robustness** | Metadata masking drops Macro-F1 by only 1.09% (0.9924 $\to$ 0.9815). Articles with scraper artifacts ($n=2,831$) achieve 0.9914 vs clean articles ($n=3,542$) at 0.9934. Artifact-only classifier achieves only 71.91% accuracy. | `docs/FINAL_PROJECT_REPORT.md` §14; `artifacts/figures/distilbert_training_robustness_comparison.png` |
| **Limitations & Scope** | Analyzes rhetorical and lexical patterns, not live external fact verification. Boundary: English political/general news 2015–2018 (WELFake). Ambiguous cases require human review. | `docs/FINAL_PROJECT_REPORT.md` §28; `docs/MODEL_CARD.md` |

---

## 2. Implementation Verification Status

- [x] **FastAPI REST Backend**: Functional at `backend.app.main:app` with endpoints `/health`, `/model/info`, `/predict`, `/predict/batch`, `/explain/{method}`.
- [x] **Streamlit Web Console**: Functional 5-page application at `frontend/app.py`.
- [x] **Inference Fallback Pipeline**: Functional ONNX INT8 $\to$ ONNX FP32 $\to$ PyTorch FP32.
- [x] **Captum & LIME Explanations**: Fully implemented in `src/fraudspotter/explainability/`.
- [x] **High-Resolution Figures**: 20 canonical publication-grade plots curated under `docs/images/`.
- [x] **Test Suite**: 63/63 passing unit and integration tests (`pytest -q`).
- [x] **Lint & Formatting**: Ruff clean (0 errors, 141 files clean).

---
*Audit verified and sealed for interactive presentation authoring.*
