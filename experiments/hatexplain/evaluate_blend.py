"""Scores the API's text model (text_hate/text_inference.py) on the HateXplain test split.

    python experiments/hatexplain/evaluate_blend.py
Writes data/hatexplain/blend_results.json
"""

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT_DIR / "experiments" / "hatexplain"), str(PROJECT_DIR / "memes"),
                str(PROJECT_DIR / "text_hate")]
from memes_common import metrics  # noqa: E402
from text_inference import RESULTS_FILE, TextHateScorer  # noqa: E402
from train_hatexplain import TASKS, load  # noqa: E402


def main():
    test = load()["test"]
    texts = [t for t, _ in test]
    y = np.array([l in TASKS["hate_vs_rest"] for _, l in test], dtype=int)
    scorer = TextHateScorer()
    rows = []
    for i in range(0, len(texts), 32):
        rows += scorer.probs(texts[i:i + 32])
    res = {"api_text_model_blend": metrics(y, [r["hate_probability"] for r in rows]),
           "hatexplain_tfidf_only": metrics(y, [r["hatexplain"] for r in rows])}
    RESULTS_FILE.write_text(json.dumps(res, indent=2))
    for k, m in res.items():
        print(f"{k:<26} acc {m['accuracy']:.3f}  AUROC {m['auroc']:.3f}  F1 {m['f1']:.3f}")


if __name__ == "__main__":
    main()
