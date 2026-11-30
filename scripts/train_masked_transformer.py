"""
Masked DistilBERT Training Script for FraudSpotter.

Trains DistilBERT on Level 1 conservatively masked WELFake partitions
(train_metadata_masked.parquet and validation_metadata_masked.parquet)
to determine whether fine-tuning without publisher datelines and scraper watermarks
preserves high classification performance.

Designed for Google Colab T4 GPU:
  - Base checkpoint: distilbert/distilbert-base-uncased
  - Sequence lengths: 256 (canonical) and 384
  - Precision: FP16
  - Output checkpoints: /content/drive/MyDrive/FraudSpotter/models/distilbert_seq{seq_len}_metadata_masked/
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

# Disable TensorFlow backend probe in Transformers (PyTorch execution)
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["USE_FLAX"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["TRANSFORMERS_NO_FLAX"] = "1"

# Add repository root and src to path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

from fraudspotter.common.config import load_config  # noqa: E402
from fraudspotter.common.logger import setup_logger  # noqa: E402
from fraudspotter.common.seed import set_seed  # noqa: E402
from fraudspotter.data.artifact_cleaner import ArtifactCleaner  # noqa: E402
from fraudspotter.models.transformer import get_tokenizer, get_transformer_model  # noqa: E402

logger = setup_logger("fraudspotter.train_masked_transformer")


def compute_metrics_fn(eval_pred: Any) -> Dict[str, float]:
    """Compute standard classification metrics for Trainer."""
    import numpy as np
    from scipy.special import softmax
    from sklearn.metrics import (
        accuracy_score,
        f1_score,
        matthews_corrcoef,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    probs = softmax(logits, axis=1)[:, 1]

    acc = float(accuracy_score(labels, preds))
    macro_f1 = float(f1_score(labels, preds, average="macro"))
    fake_f1 = float(f1_score(labels, preds, pos_label=1))
    real_f1 = float(f1_score(labels, preds, pos_label=0))
    prec = float(precision_score(labels, preds, average="macro", zero_division=0))
    rec = float(recall_score(labels, preds, average="macro", zero_division=0))
    mcc = float(matthews_corrcoef(labels, preds))

    try:
        roc_auc = float(roc_auc_score(labels, probs))
    except Exception:
        roc_auc = 0.5

    return {
        "accuracy": acc,
        "f1_macro": macro_f1,
        "eval_f1_macro": macro_f1,
        "fake_f1": fake_f1,
        "real_f1": real_f1,
        "macro_precision": prec,
        "macro_recall": rec,
        "mcc": mcc,
        "roc_auc": roc_auc,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune DistilBERT on metadata-masked WELFake partitions."
    )
    parser.add_argument("--config", default="configs/training_config.yaml")
    parser.add_argument(
        "--train_file",
        default="data/robustness_experiments/train_metadata_masked.parquet",
    )
    parser.add_argument(
        "--val_file",
        default="data/robustness_experiments/validation_metadata_masked.parquet",
    )
    parser.add_argument(
        "--seq_len",
        type=int,
        default=256,
        choices=[128, 256, 384],
    )
    parser.add_argument(
        "--output_dir",
        default=None,
    )
    args = parser.parse_args()

    config = load_config(args.config)
    seed = config.get("seed", 42)
    set_seed(seed)

    try:
        import pandas as pd
        import torch
        from datasets import Dataset
        from transformers import (
            DataCollatorWithPadding,
            EarlyStoppingCallback,
            Trainer,
            TrainingArguments,
        )
    except ImportError as e:
        logger.error(
            f"Missing deep learning dependency: {e}. Transformer training is designated for Google Colab T4 GPU."
        )
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Compute device: {device}")

    # Ensure masked datasets exist
    train_path = Path(args.train_file)
    val_path = Path(args.val_file)

    if not train_path.exists() or not val_path.exists():
        logger.info(
            "Masked datasets not found at specified paths. Generating from original splits..."
        )
        orig_train = Path("data/processed/welfake_v1/train.parquet")
        orig_val = Path("data/processed/welfake_v1/validation.parquet")
        if not orig_train.exists():
            orig_train = Path(
                "/content/drive/MyDrive/FraudSpotter/data/processed/welfake_v1/train.parquet"
            )
            orig_val = Path(
                "/content/drive/MyDrive/FraudSpotter/data/processed/welfake_v1/validation.parquet"
            )

        cleaner = ArtifactCleaner()
        df_tr = pd.read_parquet(orig_train)
        df_vl = pd.read_parquet(orig_val)

        train_path.parent.mkdir(parents=True, exist_ok=True)
        train_df = cleaner.clean_dataframe(df_tr, level=1)
        val_df = cleaner.clean_dataframe(df_vl, level=1)
        train_df.to_parquet(train_path, index=False)
        val_df.to_parquet(val_path, index=False)
        logger.info(f"Generated and cached masked splits at: {train_path.parent}")
    else:
        train_df = pd.read_parquet(train_path)
        val_df = pd.read_parquet(val_path)

    # Sequence length & training args
    t_cfg = config.get("transformer", {})
    seq_len = args.seq_len
    exp_cfg = t_cfg.get("sequence_length_experiments", {}).get(seq_len, {})

    batch_size = exp_cfg.get("batch_size", 16 if seq_len <= 256 else 8)
    eval_batch_size = exp_cfg.get("eval_batch_size", batch_size * 2)
    grad_accum = exp_cfg.get("gradient_accumulation_steps", 1 if seq_len <= 256 else 2)
    lr = float(exp_cfg.get("learning_rate", 2e-5))
    epochs = exp_cfg.get("num_train_epochs", 3)
    model_name = t_cfg.get("model_name", "distilbert/distilbert-base-uncased")

    default_out = (
        f"/content/drive/MyDrive/FraudSpotter/models/distilbert_seq{seq_len}_metadata_masked"
        if Path("/content/drive/MyDrive").exists()
        else f"artifacts/models/distilbert_seq{seq_len}_metadata_masked"
    )
    out_dir = Path(args.output_dir or default_out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = get_tokenizer(model_name)

    def tokenize_paired(batch):
        return tokenizer(
            batch["title"],
            batch["body"],
            truncation="longest_first",
            max_length=seq_len,
        )

    train_ds = Dataset.from_pandas(train_df[["title", "body", "label"]], preserve_index=False).map(
        tokenize_paired, batched=True
    )
    val_ds = Dataset.from_pandas(val_df[["title", "body", "label"]], preserve_index=False).map(
        tokenize_paired, batched=True
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)

    model = get_transformer_model(
        model_name=model_name,
        num_labels=2,
        id2label={0: "REAL", 1: "FAKE"},
        label2id={"REAL": 0, "FAKE": 1},
    )

    eval_strat = t_cfg.get("evaluation_strategy", t_cfg.get("eval_strategy", "epoch"))
    training_args_kwargs = {
        "output_dir": str(out_dir),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": eval_batch_size,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": lr,
        "weight_decay": float(t_cfg.get("weight_decay", 0.01)),
        "warmup_ratio": float(t_cfg.get("warmup_ratio", 0.1)),
        "save_strategy": t_cfg.get("save_strategy", "epoch"),
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_f1_macro",
        "greater_is_better": True,
        "fp16": (device == "cuda" and t_cfg.get("fp16", True)),
        "logging_steps": 100,
        "report_to": "none",
        "seed": seed,
    }

    import inspect

    sig = inspect.signature(TrainingArguments.__init__)
    if "eval_strategy" in sig.parameters:
        training_args_kwargs["eval_strategy"] = eval_strat
    else:
        training_args_kwargs["evaluation_strategy"] = eval_strat

    training_args = TrainingArguments(**training_args_kwargs)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    logger.info(f"--- Starting Masked DistilBERT Fine-Tuning (seq_len={seq_len}) ---")
    trainer.train()

    eval_results = trainer.evaluate()
    logger.info(f"Masked Validation Results (SeqLen={seq_len}): {eval_results}")

    best_model_dir = out_dir / "best_model"
    trainer.save_model(str(best_model_dir))
    tokenizer.save_pretrained(str(best_model_dir))

    metrics_file = out_dir / f"validation_metrics_masked_seq{seq_len}.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_name": model_name,
                "seq_len": seq_len,
                "masked_training": True,
                "validation_metrics": eval_results,
            },
            f,
            indent=2,
        )

    logger.info(f"Saved masked best model to: {best_model_dir}")
    logger.info(f"Saved validation metrics to: {metrics_file}")


if __name__ == "__main__":
    main()
