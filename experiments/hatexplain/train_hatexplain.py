"""Separate experiment: English text hate detection on HateXplain.

Not used by the main pipeline / API. Only for testing how a dedicated English
text dataset scores.

Data: data/hatexplain/dataset.json and post_id_divisions.json from
https://github.com/hate-alert/HateXplain (Mathew et al., AAAI 2021).
Each post has 3 annotators choosing hatespeech / offensive / normal; we take
the majority label and drop posts with no majority (as the paper does), and
use the official train / val / test split.

Two binary tasks are reported:
  hate_vs_rest : hatespeech  vs  offensive + normal   (strict "is it hate?")
  toxic_vs_normal: hatespeech + offensive  vs  normal  (the paper's 2-class setting)

Two models:
  tfidf     : word + character TF-IDF, logistic regression (seconds)
  toxicbert : frozen unitary/toxic-bert sentence vector + its 6 toxicity
              scores, logistic regression (one pass of BERT, then seconds)

    python experiments/hatexplain/train_hatexplain.py
Results: data/hatexplain/results.json
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR / "memes"))
from memes_common import metrics  # noqa: E402

DATA = PROJECT_DIR / "data" / "hatexplain"
TASKS = {"hate_vs_rest": {"hatespeech"}, "toxic_vs_normal": {"hatespeech", "offensive"}}


def load():
    posts = json.loads((DATA / "dataset.json").read_text(encoding="utf-8"))
    splits = json.loads((DATA / "post_id_divisions.json").read_text(encoding="utf-8"))
    out = {}
    for split, ids in splits.items():
        rows = []
        for pid in ids:
            p = posts[pid]
            label, votes = Counter(a["label"] for a in p["annotators"]).most_common(1)[0]
            if votes < 2:
                continue  # no majority
            rows.append((" ".join(p["post_tokens"]), label))
        out[split] = rows
    return out


@torch.no_grad()
def toxicbert_features(texts, cache, bs=32):
    if cache.exists():
        return np.load(cache)
    tok = AutoTokenizer.from_pretrained("unitary/toxic-bert")
    model = AutoModelForSequenceClassification.from_pretrained("unitary/toxic-bert").eval()
    feats = []
    for i in tqdm(range(0, len(texts), bs), desc=cache.stem):
        enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=128, return_tensors="pt")
        out = model(**enc, output_hidden_states=True)
        cls = out.hidden_states[-1][:, 0]
        feats.append(torch.cat([cls, torch.sigmoid(out.logits)], dim=1).numpy())
    feats = np.concatenate(feats)
    np.save(cache, feats)
    return feats


def fit_best(x_tr, y_tr, x_va, y_va):
    best = None
    for c in [0.1, 0.3, 1, 3, 10]:
        clf = LogisticRegression(C=c, max_iter=4000, class_weight="balanced").fit(x_tr, y_tr)
        auc = roc_auc_score(y_va, clf.predict_proba(x_va)[:, 1])
        if best is None or auc > best[0]:
            best = (auc, clf)
    return best[1]


def main():
    torch.set_num_threads(2)  # leave CPU for other jobs
    data = load()
    texts = {s: [t for t, _ in rows] for s, rows in data.items()}
    labels = {s: [l for _, l in rows] for s, rows in data.items()}
    print({s: (len(r), dict(Counter(labels[s]))) for s, r in data.items()})

    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=200000)
    tf = {"train": hstack([word.fit_transform(texts["train"]), char.fit_transform(texts["train"])]).tocsr()}
    for s in ("val", "test"):
        tf[s] = hstack([word.transform(texts[s]), char.transform(texts[s])]).tocsr()

    (DATA / "features").mkdir(exist_ok=True)
    tb = {s: toxicbert_features(texts[s], DATA / "features" / f"toxicbert_{s}.npy") for s in texts}
    mu, sd = tb["train"].mean(0), tb["train"].std(0) + 1e-6
    tb = {s: (v - mu) / sd for s, v in tb.items()}

    results = {}
    for task, positive in TASKS.items():
        y = {s: np.array([l in positive for l in labels[s]], dtype=int) for s in labels}
        for name, X in [("tfidf", tf), ("toxicbert", tb)]:
            clf = fit_best(X["train"], y["train"], X["val"], y["val"])
            prob = clf.predict_proba(X["test"])[:, 1]
            results[f"{task}/{name}"] = metrics(y["test"], prob, 0.5)
    (DATA / "results.json").write_text(json.dumps(results, indent=2))

    print(f"\nHateXplain official test split, threshold 0.5")
    print(f"{'task/model':<28}{'acc':>7}{'AUROC':>7}{'F1':>7}{'macroF1':>9}")
    for k, m in results.items():
        print(f"{k:<28}{m['accuracy']:>7.3f}{m['auroc']:>7.3f}{m['f1']:>7.3f}{m['macro_f1']:>9.3f}")


if __name__ == "__main__":
    main()
