# Data Card — WELFake Benchmark Dataset

## 1. Dataset Description

- **Dataset Name**: WELFake (Word Embedding-enabled Linear Fake News Classification Dataset)
- **Creators / Citation**: Verma, P. K., Agrawal, P., Amorim, I., & Runge, R. (2021). "WELFake: Word Embedding Over Fake News Dataset." *IEEE Transactions on Computational Social Systems*.
- **Primary Domain**: English political and general news reporting (2015–2018).
- **Aggregated Sources**:
  - Kaggle Fake News Competition Dataset
  - BuzzFeed News Collection
  - PolitiFact Fact-Checking Archive
  - Reuters International News Wire (Primary ground-truth source for REAL)
- **Original Dataset Size**: 72,134 news articles.

---

## 2. Dataset Hygiene & Deduplication Pipeline

Public datasets frequently suffer from exact duplicates, scraping anomalies, and conflicting labels. FraudSpotter applied a rigorous multi-stage deduplication pipeline:

```
Raw WELFake Records: 72,134
  ├── Exact duplicates removed: 8,466 (11.7%)
  ├── Conflicting label rows removed: 0
  ├── Near-duplicates audited via MinHash LSH (0.9 threshold): 415 pairs
  └── Final Deduplicated Cleaned Corpus: 63,668 records
```

> [!NOTE]
> **Approximate vs Exhaustive Deduplication**: MinHash LSH (128 permutation hashes, 32 bands) is an approximate, sub-linear locality-sensitive hashing technique designed to detect candidate near-duplicate document clusters at or above a 0.90 Jaccard similarity threshold. It is not an exhaustive $\mathcal{O}(N^2)$ pairwise comparison of all 72,134 articles, which would be computationally intractable and unnecessary.

### Label Mapping & Canonical Convention
WELFake originally assigned `0 = FAKE` and `1 = REAL`. To align with standard binary risk and anomaly detection conventions (where the detected anomaly is class 1), FraudSpotter enforces:
$$\text{REAL} = 0, \quad \text{FAKE} = 1$$

---

## 3. Split Stratification & Partition Integrity

Splits were generated using `StratifiedGroupKFold` ($k=10$, random seed $42$) to guarantee that near-duplicate clusters never cross partition boundaries:

| Partition | Total Samples | REAL (Class 0) | FAKE (Class 1) | REAL % | FAKE % | Partition Storage |
|---|---:|---:|---:|---:|---:|---|
| **Train** | 50,937 | 23,138 | 27,799 | 45.42% | 54.58% | `train.parquet` (297.9 MB) |
| **Validation** | 6,373 | 2,830 | 3,543 | 44.41% | 55.59% | `validation.parquet` (37.5 MB) |
| **Test** | 6,358 | 2,911 | 3,447 | 45.78% | 54.22% | `test.parquet` (37.3 MB) |
| **Total** | **63,668** | **28,879** | **34,789** | **45.36%** | **54.64%** | Locked & Frozen |

---

## 4. Text Length Distribution & Truncation

- **Mean Token Length**: ~3,051 characters (~420 words).
- **Median Token Length**: ~2,519 characters.
- **95th Percentile**: ~8,000 characters.
- **Maximum Length Truncation**:
  - DistilBERT operates at **256 WordPiece tokens**, retaining 100% of headlines and prioritizing opening paragraphs containing core narrative theses and datelines (with longest-first truncation applied to excess body text).
  - Classical models use a character ceiling of **8,000 characters** with feature limits (100k word n-grams, 50k char n-grams).

---

## 5. Known Biases & Shortcut Artifacts

1. **Publisher Datelines**: Because REAL articles originated predominantly from Reuters, opening datelines (`WASHINGTON (Reuters) — ...`) serve as potential superficial shortcuts.
2. **Caps-Lock Shouting**: FAKE articles frequently incorporate uppercase words in headlines (`SHOCKING: ...`, `BOMBSHELL: ...`).
3. **Artifact-Only Classifier Audit**: A linear model trained solely on 13 superficial metadata cues achieves **71.91% Accuracy** (0.6695 Macro-F1), demonstrating that ~72% accuracy can be derived from formatting artifacts alone.
4. **Semantic Robustness Verification**: DistilBERT maintains **>98.1% Macro-F1** (0.9815 Macro-F1 under conservative metadata masking, 0.9871 for masked-trained DistilBERT) when datelines, publisher watermarks, and CMS artifacts are aggressively stripped out, proving that deep stylistic and semantic representations govern the model's actual predictions.

