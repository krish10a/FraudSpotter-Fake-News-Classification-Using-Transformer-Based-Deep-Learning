# Experiment Log & Model Progression — FraudSpotter

## 1. Experimental Methodology

All experiments were conducted following strict reproducible ML standards:
- **Seed**: `42` across NumPy, PyTorch, Scikit-learn, and random splits.
- **Deduplicated Benchmark**: WELFake ($N=63,668$ clean articles).
- **Evaluation Metrics**: Macro-F1, Accuracy, Precision, Recall, ROC-AUC, PR-AUC, MCC, Brier score, ECE.
- **Statistical Significance**: 95% Bootstrap Confidence Intervals (1,000 resamples) and McNemar's paired contingency test.

---

## 2. Chronological Experiment History

### Experiment 1: Majority Baseline & Preprocessing Sanitization
- **Objective**: Establish empirical lower bound.
- **Result**: Always predicts majority class (FAKE).
  - Accuracy: 55.59%
  - Macro-F1: 0.3573
- **Outcome**: Confirms need for discriminative feature modeling.

### Experiment 2: Multinomial Naive Bayes (Bag-of-Words)
- **Objective**: Establish fast linear probabilistic baseline.
- **Features**: Word-level TF-IDF (100,000 max features, sublinear TF scaling, $\alpha=0.01$).
- **Result**:
  - Macro-F1: **0.8926**
  - Accuracy: **0.8936**
  - ROC-AUC: **0.9585**
- **Outcome**: Good initial baseline, but word-level presence alone misses syntactic composition and context.

### Experiment 3: Logistic Regression (Word vs Word+Char N-Grams)
- **Objective**: Test contribution of subword character n-grams to capture misspellings and stylistic typography.
- **Configuration A (Word Only, C=4.0, liblinear)**:
  - Macro-F1: **0.9708** | Accuracy: **0.9711** | ROC-AUC: **0.9956**
- **Configuration B (Word 1–2 grams + Char-wb 3–5 grams, C=4.0, lbfgs)**:
  - Macro-F1: **0.9847** | Accuracy: **0.9849** | ROC-AUC: **0.9984**
- **Outcome**: Adding character n-grams provides **+0.0139 Macro-F1 gain**, confirming stylistic punctuation and character patterns carry strong signals.

### Experiment 4: Linear Support Vector Classifier (LinearSVC)
- **Objective**: Maximize margin separation on word+char TF-IDF space.
- **Hyperparameter Tuning**: $C$ swept across $[0.5, 1.0, 2.0]$ on validation set. Optimal $C = 2.0$.
- **Result**:
  - Macro-F1: **0.9881**
  - Accuracy: **0.9882**
  - ROC-AUC: **0.9990**
- **Outcome**: Strongest classical ML baseline. Serves as primary competitor for McNemar testing.

### Experiment 5: DistilBERT Sequence Length Ablation (Colab T4 GPU)
- **Objective**: Compare transformer capacity and attention sequence window vs latency and memory.
- **Architecture**: `distilbert-base-uncased` (6 layers, 768 hidden dim, 12 attention heads, 66.3M parameters).
- **Hyperparameter Configurations**:
  - Seq-128: lr $3\times 10^{-5}$, batch size 32, grad accum 1 (eff. batch 32).
  - Seq-256: lr $2\times 10^{-5}$, batch size 16, grad accum 1 (eff. batch 16).
  - Seq-384: lr $2\times 10^{-5}$, batch size 8, grad accum 2 (eff. batch 16).
- **Results**:
  - **Seq-128**: Macro-F1: **0.9908** | Acc: **0.9909** | CPU Latency: **11.4 ms** (Colab T4 GPU profile)
  - **Seq-256**: Macro-F1: **0.9924** | Acc: **0.9925** | CPU Latency: **22.1 ms** [Selected Canonical]
  - **Seq-384**: Macro-F1: **0.9932** | Acc: **0.9933** | CPU Latency: **35.8 ms**
- **Pareto Decision**: Sequence 256 captures core body tokens and achieves **+0.0016 Macro-F1** over Seq-128 within the real-time latency budget. Sequence 384 incurs a +62% latency penalty for a marginal +0.0008 F1 gain that is not statistically significant (95% bootstrap CI $[-0.0022, 0.0037], p=0.6030$; McNemar $\chi^2 = 0.1798, p=0.6716$).

### Experiment 6: Shortcut Robustness & Publisher Bias Audit
- **Objective**: Test whether DistilBERT merely memorized superficial scraper artifacts.
- **Interventions Tested**:
  1. Conservative metadata masking: Macro-F1 drops by **1.09%** (0.9924 -> 0.9815, maintaining >98.1% Macro-F1).
  2. Masked-trained DistilBERT-256: Macro-F1 drops by only **0.05%** (0.9876 -> 0.9871).
  3. Slice A sub-population audit: Artifact-bearing records achieve **0.9914 Macro-F1** vs **0.9934 Macro-F1** on clean records.
  4. Artifact-only linear classifier: Achieves **71.91% Accuracy** (0.6695 Macro-F1), proving formatting carries partial signal, while deeper contextual modeling accounts for the rest.

### Experiment 7: Probability Calibration (Temperature Scaling)
- **Objective**: Reduce neural network overconfidence.
- **Method**: Post-processing Platt scaling optimizing negative log-likelihood on validation logits.
- **Result**:
  - Optimal Temperature: $T = 1.2715$.
  - Uncalibrated ECE: **0.0060** -> Calibrated ECE: **0.0048** (**-20.0% reduction**).
  - Brier score: **0.0063**.

### Experiment 8: ONNX Export, INT8 Quantization & Deployment Benchmarking
- **Objective**: Low-latency CPU deployment on AMD Ryzen 7 5800HS.
- **Model Compression**: 256.0 MB (PyTorch) -> 255.4 MB (ONNX FP32) -> **64.3 MB (ONNX INT8)** (**-74.9%**).
- **CPU Speedup**: 116.1 ms -> **52.57 ms per sample** (**2.24x faster** vs PyTorch FP32 on 4 threads).
- **Parity Audit (1,000 samples)**: 88.8% exact label agreement with FP32 (112 borderline articles shift within $\pm 0.0157$ probability margin; mean shift $0.0038$), yielding an aggregate $\Delta\text{Macro-F1} = 0.0035$ (0.35 percentage points).

