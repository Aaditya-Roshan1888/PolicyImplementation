"""Shared helpers for the text / image / meme (text+image) classifiers.

Dataset: Facebook Hateful Memes, unpacked at data/raw/data
(train.jsonl, dev.jsonl, test.jsonl, img/*.png).

Labels exist only for train.jsonl and dev.jsonl (test.jsonl is the "seen"
test set without labels). So we:
  * train on 90% of train.jsonl
  * tune / pick models on the other 10% (our "val" split)
  * report final numbers on dev.jsonl, which is the standard way papers
    report Hateful Memes results (dev_seen).
"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "raw" / "data"
MEMES_DIR = PROJECT_DIR / "data" / "memes"
FEATURE_DIR = MEMES_DIR / "features"
CHECKPOINT_DIR = MEMES_DIR / "classifiers"

# CLIP backbone used for both images and text. ViT-L/14 is clearly better on
# Hateful Memes than ViT-B/32, but is ~10x slower on a CPU.
DEFAULT_CLIP = "openai/clip-vit-large-patch14"


def clip_tag(model_name):
    """'openai/clip-vit-large-patch14' -> 'clip-vit-large-patch14'"""
    return model_name.split("/")[-1]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_split(name):
    """Return a list of dicts with id, img (absolute path), text, label."""
    rows = read_jsonl(RAW_DIR / f"{name}.jsonl")
    for r in rows:
        r["img_path"] = str(RAW_DIR / r["img"])
    return rows


def metrics(y_true, prob, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= threshold).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    _, _, macro_f1, _ = precision_recall_fscore_support(y_true, pred, average="macro", zero_division=0)
    return {
        "n": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "auroc": float(roc_auc_score(y_true, prob)),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "macro_f1": float(macro_f1),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }


def best_threshold(y_true, prob):
    """Threshold (picked on validation data) that maximises accuracy."""
    y_true = np.asarray(y_true).astype(int)
    best_t, best_acc = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 91):
        acc = accuracy_score(y_true, (prob >= t).astype(int))
        if acc > best_acc:
            best_t, best_acc = float(t), acc
    return best_t


def trained_clip():
    """CLIP model the app should use: $POLICYGUARD_CLIP if set, otherwise the
    best one that has trained classifiers (ViT-L/14 first, then ViT-B/32)."""
    import os
    if os.environ.get("POLICYGUARD_CLIP"):
        return os.environ["POLICYGUARD_CLIP"]
    for name in (DEFAULT_CLIP, "openai/clip-vit-base-patch32"):
        if (CHECKPOINT_DIR / clip_tag(name) / "meme_fusion.pt").exists():
            return name
    return DEFAULT_CLIP
