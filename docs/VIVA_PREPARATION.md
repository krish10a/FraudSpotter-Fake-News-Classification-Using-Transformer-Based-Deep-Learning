# FraudSpotter — Comprehensive Technical Viva & Oral Defense Preparation Guide

This document contains 32 in-depth, rigorous technical questions and answers designed for defending the FraudSpotter capstone project before university examination boards, industry examiners, and technical evaluators.

---

## Category 1: Dataset Architecture, Hygiene & Splitting

### Q1: Why was the WELFake dataset selected over alternatives like ISOT or LIAR as the primary benchmark?
**Answer**: WELFake aggregates 72,134 news records from four major sources (Kaggle, BuzzFeed, PolitiFact, and Reuters), making it one of the largest publicly available English fake news datasets. Datasets like ISOT exhibit extreme publisher homogeneity (almost all real news is Reuters, almost all fake news is from specific partisan blogs), making models susceptible to learning trivial dateline shortcuts rather than linguistic veracity markers. LIAR is significantly smaller (12.8k short political statement snippets) and focuses on brief claims rather than full-length narrative news articles.

### Q2: What deduplication procedure was implemented, and why was it necessary?
**Answer**: Public news datasets suffer from duplicate web scraping. In WELFake, 8,466 exact duplicate rows were detected and purged. Furthermore, near-duplicate articles were clustered using **MinHash Locality-Sensitive Hashing (LSH)** with 5-word shingles and a Jaccard similarity threshold of 0.9, merging 415 near-duplicate pairs across 317 clusters. This prevented identical or near-identical articles from leaking across train, validation, and test partitions.

### Q3: Why was StratifiedGroupKFold used instead of simple random train/test splitting?
**Answer**: Simple random splitting risks data leakage when near-duplicate articles or syndicate republications share identical texts with minor variations. In `StratifiedGroupKFold`, the identified duplicate clusters serve as grouping identifiers. This guarantees that all articles within a near-duplicate group reside exclusively within a single partition (train, validation, or test), while maintaining balanced class label distributions across splits.

### Q4: Why did FraudSpotter remap WELFake's original labels from (0=Fake, 1=Real) to (0=Real, 1=Fake)?
**Answer**: In binary classification for risk management, fraud detection, and medical diagnostics, the anomaly or positive condition being screened for is canonically assigned class index `1` (positive class). Mapping $\text{REAL} = 0$ and $\text{FAKE} = 1$ ensures that precision, recall, and PR-AUC directly measure the identification of misinformation.

---

## Category 2: Machine Learning Baselines & Feature Engineering

### Q5: Why did Logistic Regression with character n-grams outperform word-level Logistic Regression by 1.39% Macro-F1?
**Answer**: Fake news frequently exploits sensationalized orthography, excessive punctuation (`???`, `!!!`), non-standard capitalization, and deliberate misspellings to evade keyword filters. Word-level tokenization treats out-of-vocabulary words as unknown tokens (`<UNK>`). In contrast, character n-grams (3–5 characters with word boundaries) capture subword morphological roots, stylistic prefixes, and typographical noise, providing a dense representation of sensationalist style.

### Q6: Why did Linear SVM perform so well (0.9881 Macro-F1) compared to Naive Bayes (0.8926)?
**Answer**: Multinomial Naive Bayes operates under the strong (and violated) assumption of conditional feature independence given the class label ($P(x_1, \dots, x_n | y) = \prod P(x_i | y)$). In news text, word sequences exhibit strong dependencies and collocations. Linear Support Vector Machines construct a maximum-margin separating hyperplane in high-dimensional sparse TF-IDF space ($>150,000$ dimensions), effectively penalizing margin violations through hinge loss without assuming feature independence.

---

## Category 3: Transformer Architecture & Fine-Tuning

### Q7: Why did you choose DistilBERT over standard BERT-base or RoBERTa?
**Answer**: DistilBERT uses knowledge distillation during pre-training to compress BERT-base by 40% (66M parameters vs 110M), reducing inference latency by ~60% while retaining ~97% of BERT's language understanding capabilities (Sanh et al., 2019). Because FraudSpotter targets low-latency CPU serving (<60 ms per sample), DistilBERT strikes the Pareto-optimal balance between representational depth and computational efficiency. RoBERTa-large (355M params) would require dedicated GPU clusters for real-time serving.

### Q8: Explain why sequence length 256 was selected instead of 128 or 384.
**Answer**: Self-attention in transformers exhibits quadratic computational and memory complexity ($\mathcal{O}(L^2)$) relative to sequence length $L$.
- Sequence 128 truncates body text past 128 WordPieces, resulting in lower Macro-F1 (0.9908).
- Sequence 256 captures the full headline and lead paragraphs (which hold the core journalistic claim in news articles) and achieves **0.9924 Macro-F1** and **99.25% validation accuracy** (+0.0016 F1 over Seq-128).
- Sequence 384 increased latency by **54.1%** (81.2 ms vs 52.7 ms CPU profile) and memory by 35%, yet produced only a non-significant +0.0008 F1 delta (0.9932 vs 0.9924; 95% bootstrap CI $[-0.0022, 0.0037]$, $p=0.6030$; McNemar $\chi^2 = 0.1798, p=0.6716$). Sequence 256 is the verified Pareto-optimal operating point.

### Q9: How was the transformer fine-tuned to avoid catastrophic forgetting?
**Answer**: Fine-tuning was executed on a Google Colab NVIDIA T4 GPU using AdamW optimizer with a conservative learning rate of $2 \times 10^{-5}$, linear learning rate warmup over the first 10% of total training steps, weight decay of $0.01$, and mixed-precision (FP16). Training for 3 epochs with early stopping on validation loss prevented over-fitting and weight degeneration.

---

## Category 4: Shortcut Robustness & Generalization Audits

### Q10: What is shortcut learning, and how did you verify that DistilBERT isn't relying on superficial cues?
**Answer**: Shortcut learning occurs when a neural network exploits spurious statistical correlations in training data (e.g., Reuters datelines `WASHINGTON (Reuters) -` or ALL-CAPS headlines) that do not generalize to real-world scenarios. We conducted controlled empirical interventions:
1. Conservative metadata masking (stripping publisher watermarks, photo credits, CMS markers, and datelines) caused only a **1.09% drop** in Macro-F1 (0.9924 $\to$ 0.9815, maintaining >98.1% Macro-F1).
2. A model explicitly trained on masked text maintained **0.9871 Macro-F1** (a drop of only 0.05% vs its original 0.9876 score).
3. Slice A sub-population analysis shows **0.9914 Macro-F1** on artifact-bearing articles ($n=2,831$) vs **0.9934 Macro-F1** on clean articles ($n=3,542$).
4. An artifact-only linear classifier trained solely on 13 metadata and formatting cues reached **71.91% accuracy** (0.6695 Macro-F1), proving that while formatting carries partial signal, deep contextual and syntactic representations govern the remaining 27.3 percentage points.

---

## Category 5: Probability Calibration & Uncertainty

### Q11: Why is raw Softmax output from deep transformers uncalibrated?
**Answer**: As demonstrated by Guo et al. (2017), modern deep neural networks trained with cross-entropy loss and weight decay are poorly calibrated and systematically overconfident. The cross-entropy objective continues driving predicted probabilities toward 1.0 or 0.0 even after classification accuracy plateaus, making raw Softmax probabilities unreflective of empirical likelihood.

### Q12: How does Platt Temperature Scaling work mathematically?
**Answer**: Temperature scaling applies a single learned scalar parameter $T > 0$ to scale pre-softmax logit vectors $z_i$:
$$\hat{p}_i = \frac{e^{z_i / T}}{\sum_{j} e^{z_j / T}}$$
Because $T$ scales all logits equally, the argmax remains unchanged, preserving classification accuracy and rank-order ROC-AUC. When $T > 1$, the softmax distribution softens, increasing entropy and counteracting overconfidence. Optimal $T$ is found by minimizing negative log-likelihood (NLL) on validation logits. In FraudSpotter, $T = 1.2715$, reducing reference PyTorch FP32 validation ECE from 0.0060 to **0.0048** (-20.0%; Brier Score: 0.0063) on the full 6,373 validation split. (On the post-quantization INT8 1,000-sample audit, calibrated INT8 achieves an ECE of 0.0130).

### Q13: What is Expected Calibration Error (ECE) and Brier Score?
**Answer**:
- **ECE**: Samples are partitioned into $M$ equal-width probability bins $B_m$. ECE computes the weighted average difference between bin accuracy and bin confidence:
$$\text{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} |\text{acc}(B_m) - \text{conf}(B_m)|$$
- **Brier Score**: The mean squared error between predicted probabilities and binary ground-truth labels:
$$\text{Brier} = \frac{1}{N} \sum_{i=1}^N (p_i - y_i)^2$$
Lower Brier scores indicate superior calibration and lower probabilistic error.

---

## Category 6: Explainable AI (XAI)

### Q14: Explain the mathematical formulation of Integrated Gradients (Sundararajan et al., 2017).
**Answer**: Integrated Gradients computes the path integral of gradients along a straight-line interpolation between a baseline input $x'$ and the input $x$:
$$\text{IG}_i(x) = (x_i - x'_i) \times \int_{0}^{1} \frac{\partial F(x' + \alpha (x - x'))}{\partial x_i} d\alpha$$
In practice, the integral is approximated using Riemann summation over $m$ steps (we use $m=24$). For NLP, an all-zero embedding vector is used as the uninformative baseline $x'$.

### Q15: What axioms does Integrated Gradients satisfy that standard Saliency Maps violate?
**Answer**:
1. **Completeness**: The sum of all token attributions equals the exact difference between the model output $F(x)$ and the baseline output $F(x')$: $\sum_i \text{IG}_i(x) = F(x) - F(x')$. Standard gradient saliency violates this due to non-linear saturation.
2. **Implementation Invariance**: Two functionally identical networks assign identical attributions regardless of how layers are implemented.

### Q16: How does Paired LIME differ from Integrated Gradients?
**Answer**: LIME (Ribeiro et al., 2016) is model-agnostic and non-axiomatic. It generates 300–500 random word-drop perturbations of the input text, queries the model to record probability drops, weights perturbations by exponential cosine distance to the original text, and fits an interpretable ridge regression surrogate model. Integrated Gradients uses exact backpropagation gradients through the model graph. On CPU, Integrated Gradients runs in **4.5s**, while LIME requires **44.3s** ($9.7\times$ slower) due to repeated forward passes.

---

## Category 7: Model Optimization & Quantization

### Q17: What is Post-Training INT8 Dynamic Quantization in ONNX Runtime?
**Answer**: In dynamic quantization, floating-point 32-bit weights in fully connected and attention projection layers are quantized to signed 8-bit integers (`int8`) offline using symmetric uniform quantization:
$$q = \text{round}\left(\frac{w}{S}\right), \quad S = \frac{\max(|w|)}{127}$$
During inference, activations are dynamically quantized to 8-bit on the fly, integer GEMM (General Matrix Multiply) operations execute on CPU vector extensions (AVX2/AVX-512), and outputs are dequantized back to FP32. This cuts memory bandwidth requirements by 75% and doubles matrix multiplication throughput.

### Q18: What is the numerical parity tradeoff of INT8 quantization in FraudSpotter?
**Answer**: On our 1,000-sample validation parity audit (`reports/performance/int8_parity_report.json`):
- ONNX FP32 has **100.0% parity** with PyTorch FP32 (0.000000 logit difference, 0.000000 probability difference).
- ONNX FP32 vs ONNX INT8:
  - **Exact prediction agreement**: **88.8%** (888 out of 1,000 articles agree on predicted class).
  - **Mean absolute probability difference**: **0.0038** (0.38 percentage points).
  - **Maximum absolute probability difference**: **0.0157** (1.57 percentage points).
  - **Mean logit difference**: **0.0141**; **Maximum logit difference**: **0.0560**.
  - **Aggregate Macro-F1 delta**: **0.0035** (0.35 percentage points).
- Error distribution analysis reveals all 112 flips occur exclusively on borderline samples within $\pm 0.0157$ of the 0.50 boundary ($0.4843 \le P \le 0.5157$). For articles outside this narrow $\pm 1.57\%$ margin, label agreement is 100.0%. This confirms that while borderline samples fluctuate slightly under quantization noise, overall discrimination is preserved, justifying why tri-tier routing (`NEEDS_REVIEW` between $[0.45, 0.55]$) is mandatory for production safety.

---

## Category 8: Serving Architecture & Production Engineering

### Q19: Explain the throughput vs latency distinction between batch 1 and batch 8.
**Answer**:
- **Batch 1**: Single-article latency is **52.65 ms**, giving a request throughput of $1 / 0.05265 = 18.99\text{ req/s}$ and $18.99\text{ articles/s}$.
- **Batch 8**: Total batch latency is **489.63 ms**, giving $1 / 0.48963 = 2.04\text{ req/s}$. Multiplying by 8 articles yields **16.34 articles/s** and an amortized per-sample latency of **61.2 ms**.
- The slight decrease in per-sample throughput under batch 8 is caused by dynamic tensor padding overhead across 8 heterogeneous article lengths.

### Q20: Why is FastAPI superior to Flask for serving ML models?
**Answer**: FastAPI natively supports asynchronous execution (`asyncio`), uses ASGI servers (`uvicorn`), and leverages Pydantic v2 written in Rust for fast data validation. Flask is synchronous (WSGI) and blocks execution worker threads during I/O operations. In high-concurrency environments, FastAPI handles hundreds of concurrent connections without thread starvation.

---

## Category 9: Statistical Testing & Verification

### Q21: What is McNemar's test, and why is it preferred over paired t-tests for classifier comparison?
**Answer**: A paired t-test assumes normal distribution of errors and requires repeated cross-validation folds, which violates independence assumptions (Dietterich, 1998). McNemar's test is a non-parametric test based on a $2 \times 2$ contingency matrix comparing discordant predictions between two classifiers on the exact same test instances:
$$\chi^2 = \frac{(|n_{01} - n_{10}| - 1)^2}{n_{01} + n_{10}}$$
where $n_{01}$ represents cases where Model A is correct and Model B is incorrect, and $n_{10}$ represents the reverse.

### Q22: What does your McNemar test between DistilBERT and Linear SVM prove?
**Answer**: On the 6,373 validation articles, comparing paired predictions between DistilBERT-256 and Linear SVM ($C=2.0$) yields the following complete $2 \times 2$ correctness contingency matrix:
$$\begin{pmatrix} n_{11} & n_{10} \\ n_{01} & n_{00} \end{pmatrix} = \begin{pmatrix} 6,251 & 74 \\ 47 & 1 \end{pmatrix}$$
- Both correct ($n_{11}$): 6,251 | Both incorrect ($n_{00} = d$): 1
- $b = n_{10}$ (DistilBERT correct, Linear SVM wrong): **74**
- $c = n_{01}$ (DistilBERT wrong, Linear SVM correct): **47**
- Implied model errors: DistilBERT $c + d = 47 + 1 = 48$ errors ($99.25\%$ accuracy); Linear SVM $b + d = 74 + 1 = 75$ errors ($98.82\%$ accuracy). Total discordant pairs: $b + c = 121$.
- Applying Edwards' continuity correction:
  $$\chi^2 = \frac{(|74 - 47| - 1)^2}{74 + 47} = \frac{26^2}{121} = \frac{676}{121} \approx \mathbf{5.5868} \quad (p = \mathbf{0.01810})$$
  (Similarly, vs Logistic Regression word+char: $\chi^2 = 15.5563, p = 0.000080$ with $b=95, c=47, d=1$).
- **Critical Scope Limitation**: McNemar's test specifically evaluates paired 0–1 classification error rates on the fixed in-domain validation split ($n=6,373$). Rejecting the null hypothesis ($p < 0.05$) confirms a statistically significant difference in 0–1 error rates on this dataset; it does NOT directly prove Macro-F1 superiority or guarantee generalization to out-of-domain news sources.

---

## Category 10: Ethical Governance & Failure Modes

### Q23: How does FraudSpotter prevent misuse as an automated censorship tool?
**Answer**: FraudSpotter enforces a three-tier decision routing protocol with an explicit uncertainty zone ($[0.45, 0.55]$). Borderline articles are routed to `NEEDS_REVIEW` to mandate human editorial oversight. Furthermore, all API responses and UI cards display an explicit disclaimer that the model classifies rhetorical/linguistic patterns and cannot verify real-world factual claims.

### Q24: What happens if an input article exceeds the 256 sequence token limit?
**Answer**: The tokenizer applies `truncation='longest_first'`. The headline is prioritized and preserved in full, and the body text is truncated at the token boundary cleanly.

### Q25: How does the system defend against denial-of-service (DoS) attacks via huge payloads?
**Answer**: Pydantic validators reject article bodies exceeding 20,000 characters with an HTTP 422 error, preventing CPU memory exhaustion. Batch requests are capped at 100 items per call.

---

## Category 11: Rapid-Fire Technical Definitions

| Term | Technical Definition in FraudSpotter |
|---|---|
| **WordPiece Tokenization** | Subword segmentation algorithm building vocabulary based on likelihood maximization (DistilBERT vocab: 30,522). |
| **Attention Head** | Linear projection computing scaled dot-product attention $\text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$. |
| **Brier Score** | Mean squared difference between predicted probabilities and actual binary outcomes. |
| **Temperature Scaling** | Post-processing calibration dividing logits by scalar $T$ ($T=1.2715$) to soften overconfident probability distributions. |
| **ONNX Runtime** | High-performance inference engine applying graph fusion, constant folding, and AVX vectorization. |
| **Dynamic Quantization** | Quantizing weights offline to INT8 while dynamically quantizing activations at runtime. |
| **Integrated Gradients** | Path-integral gradient attribution satisfying Completeness and Implementation Invariance axioms. |
| **MinHash LSH** | Sub-linear time clustering of near-duplicate documents via Jaccard similarity hashing. |
| **McNemar's Test** | Non-parametric statistical hypothesis test evaluating discordant pairs between two classifiers. |
| **Macro-F1** | Unweighted arithmetic mean of class-specific F1 scores, preventing majority-class dominance. |
| **Matthews Corr. Coeff. (MCC)**| Balanced correlation coefficient between -1 and +1 incorporating all four confusion matrix quadrants. |

