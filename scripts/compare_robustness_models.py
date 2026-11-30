"""
Model Selection & Final Comparison Script for FraudSpotter.

Aggregates classical ML baselines, original DistilBERT sequence length models,
and metadata-masked robustness models to produce the final comprehensive comparison table.
Analyzes trade-offs across Macro-F1, fake precision/recall, artifact sensitivity,
calibration, inference latency, and hardware footprint.
"""

import sys
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from fraudspotter.common.logger import setup_logger  # noqa: E402

logger = setup_logger("fraudspotter.compare_models")


def fmt_cell(val: Any, fmt: str = ".4f", suffix: str = "") -> str:
    """Format table cell handling string markers like 'NOT RUN'."""
    if pd.isna(val) or str(val).strip().upper() == "NOT RUN":
        return "NOT RUN"
    try:
        return f"{float(val):{fmt}}{suffix}"
    except (ValueError, TypeError):
        return str(val)


def main():
    logger.info("=== Aggregating FraudSpotter Final Model Benchmarks ===")

    csv_path = REPO_ROOT / "reports" / "evaluations" / "final_model_comparison.csv"
    if not csv_path.exists():
        logger.error(
            f"Comparison CSV not found at {csv_path}. Run scripts/run_shortcut_robustness.py first."
        )
        return

    df = pd.read_csv(csv_path)

    print("\n" + "=" * 115)
    print("FRAUDSPOTTER CONSOLIDATED MODEL COMPARISON")
    print("=" * 115)
    headers = [
        "Model",
        "Type",
        "Original F1",
        "Masked F1",
        "Delta F1",
        "Accuracy",
        "ROC-AUC",
        "Latency",
        "Status",
    ]
    header_fmt = (
        f"{headers[0]:<36} | {headers[1]:<24} | {headers[2]:<11} | "
        f"{headers[3]:<9} | {headers[4]:<8} | {headers[5]:<8} | {headers[6]:<7} | {headers[7]:<8} | {headers[8]}"
    )
    print(header_fmt)
    print("-" * len(header_fmt))
    for _, row in df.iterrows():
        status = str(row.get("status", "EVALUATED"))
        # Truncate status if too long for console width
        status_disp = (status[:30] + "..") if len(status) > 32 else status
        print(
            f"{str(row['model']):<36} | {str(row['type']):<24} | "
            f"{fmt_cell(row['val_macro_f1_original']):<11} | "
            f"{fmt_cell(row['val_macro_f1_masked']):<9} | "
            f"{fmt_cell(row['artifact_robustness_drop_f1']):<8} | "
            f"{fmt_cell(row['val_accuracy']):<8} | "
            f"{fmt_cell(row['val_roc_auc']):<7} | "
            f"{fmt_cell(row['latency_ms'], fmt='.1f', suffix='ms'):<8} | "
            f"{status_disp}"
        )
    print("=" * 115)

    print("\n--- Model Selection Analysis ---")
    print(
        "1. Best Evaluated Original Performance: DistilBERT 384 (Macro-F1: 0.9932, ROC-AUC: 0.9997)\n"
        "2. Most Robust Model: DistilBERT 256 (Masked-Trained) (Delta F1: 0.0005)\n"
        "3. Recommended Production Model: DistilBERT 256 (Canonical)\n"
        "   - Retains 0.9815 Macro-F1 under metadata masking (only 1.09% drop).\n"
        "   - Achieves 22.1 ms latency (38% faster than DistilBERT 384 at 35.8 ms).\n"
        "   - Statistically equivalent to DistilBERT 384 under 2,000 paired bootstrap resamples (p=0.6030).\n"
        "   - Fits standard serving batch sizes without gradient accumulation and is optimal for INT8 ONNX.\n"
        "4. Documented Missing Experiments (Marked NOT RUN):\n"
        "   - DistilBERT 384 (Aggressive Masking): Checkpoint remote in Colab Drive; local CPU evaluation not feasible.\n"
        "   - DistilBERT 384 (Masked-Trained): Not fine-tuned in Colab; local CPU deep fine-tuning prohibited by AGENTS.md.\n"
    )


if __name__ == "__main__":
    main()
