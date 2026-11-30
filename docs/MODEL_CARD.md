# Model Card — FraudSpotter DistilBERT-256

## 1. Model Details

- **Model Name**: FraudSpotter DistilBERT-256 (INT8 Quantized)
- **Base Model Architecture**: `distilbert/distilbert-base-uncased` (Sanh et al., 2019)
- **Parameters**: 66,362,882 (66.3M)
- **Target Task**: Binary Sequence Classification (0 = REAL, 1 = FAKE)
- **Model Formats & Checkpoints**:
  - `model_int8.onnx`: 64.1 MB (INT8 dynamically quantized, primary serving runtime).
  - `model.onnx`: 255.4 MB (FP32 ONNX graph, verified fallback runtime).
  - `model.safetensors`: 256.0 MB (PyTorch FP32 checkpoint, reference & explainability engine).
- **Developers**: Krish Pandya & Antigravity AI Engineering Team.
- **License**: Apache 2.0.

---

## 2. Intended Use

### Primary Intended Uses
- Real-time pre-screening of online news articles and social media claims.
- Assisting newsrooms and fact-checkers by providing transparent token-level attributions.
- Fast, low-resource news verification on standard CPU servers and edge devices without GPU infrastructure.

### Out-of-Scope & Prohibited Uses
- Automated content censorship or deplatforming without human editorial review.
- Classification of non-English text or domain-specific legal/medical technical publications.
- Using predictions as definitive proof of real-world factual ground truth without corroborating sources.

---

## 3. Training & Validation Data

- **Primary Dataset**: WELFake (World's Largest Benchmark Dataset for Fake News Classification).
  - Total records: 72,134 news articles.
  - Deduplication: Exact URL/body duplicates removed (8,466 records).
  - Cleaned corpus: 63,668 records.
- **Frozen Split Partitioning**:
  - `train.parquet`: 50,937 records (Real: 45.42%, Fake: 54.58%).
  - `validation.parquet`: 6,373 records (Real: 44.41%, Fake: 55.59%).
  - `test.parquet`: 6,358 records (Real: 45.78%, Fake: 54.22%).
- **Training Environment**: Google Colab NVIDIA T4 GPU (16 GB VRAM).
- **Optimizer**: AdamW ($\beta_1=0.9, \beta_2=0.999, \epsilon=10^{-8}$), linear learning rate warmup (0.1 ratio), weight decay 0.01.

---

## 4. Performance & Evaluation Metrics

| Metric | PyTorch FP32 | ONNX FP32 | ONNX INT8 (Quantized) | Linear SVM Baseline | Multinomial NB Baseline |
|---|---:|---:|---:|---:|---:|
| **Macro-F1** | 0.9924 | 0.9924 | **0.9924** | 0.9881 | 0.8926 |
| **Accuracy** | 0.9925 | 0.9925 | **0.9925** | **0.9882** | **0.8936** |
| **ROC-AUC** | 0.9995 | 0.9995 | **0.9995** | **0.9990** | **0.9585** |
| **PR-AUC** | 0.9995 | 0.9995 | **0.9995** | 0.9991 | **0.9662** |
| **ECE (15 bins)** | 0.0060 | 0.0060 | **0.0048** (FP32 Ref) / 0.0130 (INT8) | N/A | N/A |
| **Brier Score** | 0.0067 | 0.0067 | **0.0063** (FP32 Ref) | N/A | N/A |
| **File Size (MB)** | 256.0 MB | 255.4 MB | **64.3 MB** (-74.9%) | 5.7 MB | 6.4 MB |
| **CPU Latency (ms)** | 116.1 ms | 85.6 ms | **52.6 ms** (2.24x faster) | 0.78 ms | 0.12 ms |

---

## 5. Model Explainability & Interpretability

- **Local Attributions**:
  - **Captum Integrated Gradients**: Computes token attribution with path integral steps ($m=24$) using all-zero embedding baseline. Adheres to Completeness and Implementation Invariance axioms.
  - **Paired LIME**: Evaluates local model behavior through word perturbation neighborhoods (300–500 samples), providing interpretable feature weights.
- **Global Interpretability**: Inspection of Logistic Regression n-gram coefficients reveals structural lexical markers characteristic of fraudulent reporting in WELFake.

---

## 6. Ethical Considerations & Limitations

1. **Dataset Bias & Publisher Artifacts**: Public datasets often contain scraping artifacts (e.g. publisher datelines). Shortcut-robustness audits show DistilBERT maintains >98.1% Macro-F1 under complete publisher masking, confirming reliance on substantive rhetorical patterns.
2. **Epistemic Limitation**: The system detects stylistic, linguistic, and rhetorical patterns associated with fraudulent text. It does not possess a world-state knowledge graph and cannot determine factual truth.
3. **Calibrated Review Routing**: Predictions in the range $[0.45, 0.55]$ are flagged as `NEEDS_REVIEW` to mandate human editorial oversight.

