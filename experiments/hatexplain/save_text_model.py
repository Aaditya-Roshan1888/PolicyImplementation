"""Train the HateXplain TF-IDF text models on train+val and save them for the API.

    python experiments/hatexplain/save_text_model.py

Saves data/hatexplain/text_model.joblib holding two pipelines:
  hate  : hatespeech vs (offensive + normal)
  toxic : (hatespeech + offensive) vs normal
"""

import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_hatexplain import DATA, TASKS, load  # noqa: E402


def build(c):
    feats = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                                 sublinear_tf=True, max_features=200000)),
    ])
    return make_pipeline(feats, LogisticRegression(C=c, max_iter=4000, class_weight="balanced"))


def main():
    data = load()
    rows = data["train"] + data["val"]
    texts = [t for t, _ in rows]
    models = {}
    for key, task in (("hate", "hate_vs_rest"), ("toxic", "toxic_vs_normal")):
        y = np.array([l in TASKS[task] for _, l in rows], dtype=int)
        models[key] = build(c=3).fit(texts, y)
        print("trained", key)
    joblib.dump(models, DATA / "text_model.joblib")
    print("saved", DATA / "text_model.joblib")


if __name__ == "__main__":
    main()
