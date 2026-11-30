# Final Presentation Slide Deck Outline — FraudSpotter

## B.Tech Computer Science & Engineering Capstone Defense
**Project Title**: FraudSpotter: An Explainable Transformer-Based Fake News Classification System Using DistilBERT, Classical Machine Learning and Model Compression  
**Presenter**: Krish Pandya  
**Duration**: 15–20 minutes (+ 10 minutes Q&A / Viva)

---

## Slide 1: Title & Academic Context
- **Title**: FraudSpotter
- **Subtitle**: Explainable, Calibrated & Optimized Transformer-Based News Classification
- **Keywords**: Natural Language Processing, DistilBERT, Model Compression (ONNX INT8), Explainable AI (Captum, LIME), Probability Calibration.

## Slide 2: The Problem: Misinformation in the Digital Era
- Exponential proliferation of online disinformation across social media and digital channels.
- **The Black-Box Bottleneck**: Standard deep learning models predict labels without transparent rationale, creating mistrust among journalists and users.
- **The Deployment Bottleneck**: Multi-hundred megabyte transformer models require expensive GPU clusters, rendering local edge or low-resource CPU serving impractical.

## Slide 3: Research Objectives & Solution Overview
- **Core Objective**: Develop an end-to-end, interpretable, CPU-optimized NLP pipeline that bridges research accuracy and production feasibility.
- **Key Achievements**:
  1. Fine-tuned DistilBERT achieving **0.9924 Macro-F1** and **99.25% Accuracy** on WELFake validation ($n=6,373$).
  2. Local token attribution through **Integrated Gradients** and **Paired LIME**.
  3. Dynamic **INT8 ONNX quantization** yielding a **2.24x CPU speedup** vs PyTorch FP32 and **74.9% memory reduction** (64.3 MB).
  4. Platt **Temperature Scaling** reducing Expected Calibration Error from 0.0060 to **0.0048** (Brier score: 0.0063).

## Slide 4: Dataset Hygiene & Deduplication (WELFake)
- Benchmark: 72,134 news records from Reuters, BuzzFeed, PolitiFact, and Kaggle.
- **Hygiene Pipeline**:
  - Removed 8,466 exact duplicate rows.
  - MinHash LSH clustering audited 415 near-duplicate pairs (0.9 Jaccard threshold).
  - Sealed into 10-fold `StratifiedGroupKFold` splits: Train (50,937), Validation (6,373), Test (6,358).
  - Enforced canonical label standard: $\text{REAL} = 0, \text{FAKE} = 1$.

## Slide 5: Classical Machine Learning Baselines
- Evaluated on full-scale deduplicated validation data ($n=6,373$):
  - **Multinomial Naive Bayes (word TF-IDF, $\alpha=0.01$)**: Macro-F1 = 0.8926, Acc = **89.36%**, ROC-AUC = **0.9585**
  - **Logistic Regression (word TF-IDF, $C=4.0$)**: Macro-F1 = 0.9708, Acc = **97.11%**, ROC-AUC = **0.9956**
  - **Logistic Regression (word + char n-grams, $C=4.0$)**: Macro-F1 = 0.9847, Acc = **98.49%**, ROC-AUC = **0.9984**
  - **Linear SVM (word + char n-grams, $C=2.0$)**: Macro-F1 = **0.9881**, Acc = **98.82%**, ROC-AUC = **0.9990**
- Key finding: Subword character n-grams capture significant morphological and typographical cues (+0.0139 Macro-F1 for LR).

## Slide 6: Transformer Fine-Tuning & Sequence Ablation
- Architecture: `distilbert-base-uncased` (66M parameters, 6 layers, 12 attention heads).
- **Sequence Length Ablation on Colab T4 GPU**:
  - **Seq-128**: Macro-F1 = 0.9908, Latency = 28.4 ms (Truncates body past 128 WordPieces).
  - **Seq-256 (Selected)**: Macro-F1 = **0.9924**, Latency = **52.7 ms** (Captures headline & lead text, Pareto optimal).
  - **Seq-384**: Macro-F1 = 0.9932, Latency = 81.2 ms (+54% latency penalty with non-significant +0.0008 F1 gain; bootstrap $p=0.6030$, McNemar $p=0.6716$).

## Slide 7: Shortcut-Dependence & Publisher Bias Audit
- Does the model rely on superficial scraper artifacts (e.g., Reuters datelines or uppercase shouting)?
- **Controlled Empirical Interventions**:
  - Conservative metadata masking: $\Delta\text{F1} = -1.09\%$ (Macro-F1 remains > 98.1% at 0.9815).
  - Masked-trained DistilBERT: $\Delta\text{F1} = -0.05\%$ (0.9876 $\to$ 0.9871).
  - Slice A sub-population audit: 0.9914 Macro-F1 (artifacts present) vs 0.9934 Macro-F1 (clean).
  - Artifact-only classifier achieves **71.91% Accuracy** (0.6695 Macro-F1), demonstrating that formatting shortcuts contain ~72% predictive signal, but DistilBERT's 99.25% validation accuracy is driven by deeper syntactic and rhetorical composition.

## Slide 8: Explainable AI: Integrated Gradients & LIME
- **Integrated Gradients (Captum)**:
  - Gradient path integral satisfies *Completeness* and *Implementation Invariance*.
  - Execution time: ~4.6 seconds per article on CPU.
- **Paired LIME**:
  - Evaluates local perturbation neighborhoods (300–500 samples).
  - Execution time: ~44.3 seconds per article.
- Highlights: Red tokens drive FAKE predictions; Blue tokens support REAL classifications.

## Slide 9: Probability Calibration & Decision Boundaries
- Deep transformers suffer from overconfidence.
- **Platt Temperature Scaling** ($T = 1.2715$):
  - Expected Calibration Error (ECE): $0.0060 \to \mathbf{0.0048}$ (-20.0% error reduction).
  - Brier score: $0.0063$.
- **Three-Tier Human-in-the-Loop Routing**:
  - $P(\text{Fake}) \le 0.45 \implies \mathbf{LIKELY\_REAL}$
  - $0.45 < P(\text{Fake}) < 0.55 \implies \mathbf{NEEDS\_REVIEW}$
  - $P(\text{Fake}) \ge 0.55 \implies \mathbf{LIKELY\_FAKE}$

## Slide 10: Model Compression & CPU Inference Benchmarks
- Benchmark Hardware: AMD Ryzen 7 5800HS (8 cores / 16 threads, Windows 11).
- **Compression**: 256.0 MB (PyTorch) $\to$ 255.4 MB (ONNX FP32) $\to$ **64.3 MB (ONNX INT8)** (**-74.9%**).
- **CPU Speedup**: 116.1 ms $\to$ **52.57 ms / sample** (**2.24x median, 2.21x mean faster** vs PyTorch FP32 on 4 threads).
- **INT8 Parity Audit (1,000 validation samples)**: 88.8% prediction agreement with FP32 (all 112 flips concentrated within $\pm 0.0157$ probability margin of 0.50; mean shift 0.0038), $\Delta\text{Macro-F1} = 0.0035$.
- **Pairwise McNemar Error Rate Testing**: $\chi^2 = 5.59, p = 0.0181$ vs Linear SVM ($b=74, c=47$); $\chi^2 = 15.56, p < 0.0001$ vs Logistic Regression ($b=95, c=47$). Confirms significant paired 0–1 error reduction on in-domain validation set.

## Slide 11: Production Serving & System Architecture
- **FastAPI Asynchronous Gateway**:
  - `/health`, `/model/info`, `/predict`, `/predict/batch`, `/explain/{method}`.
  - Auto-fallback engine (`ModelRegistry`) and SHA-256 caching.
- **Streamlit Web Application**:
  - Interactive Classifier with batch CSV processing.
  - Attribution Studio, Calibration Inspector, and Benchmark Explorer.

## Slide 12: Live Demonstration & Case Studies
- Demonstration of verified REAL news article (clean probability < 2%).
- Demonstration of sensationalized FAKE news article (fake probability > 98%).
- Demonstration of ambiguous article triggering `NEEDS_REVIEW`.
- Live token attribution walkthrough showing headline emphasis.

## Slide 13: Limitations, Ethics & Governance
- **Corpus Boundaries**: Model learns stylistic patterns within WELFake; it is not a real-time world-state fact checker.
- **Human-in-the-Loop**: Flagged ambiguous cases must undergo editorial review.
- **Zero-Data Leakage Protocol**: Strict separation between training, validation, and test partitions maintained throughout the project.

## Slide 14: Conclusion & Future Work
- Successfully engineered an end-to-end, interpretable, CPU-optimized NLP system.
- Future work: Cross-domain transfer learning on multi-modal news (image + text) and continuous fact-checking API integration.
- Open for Questions & Technical Viva Defense.

