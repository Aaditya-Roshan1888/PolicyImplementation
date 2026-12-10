"""English text hate scorer used by the API for plain text, captions and speech.

    score = 0.7 * HateXplain model + 0.3 * max(Toxic-BERT identity_hate, Toxic-BERT threat)

* HateXplain model: TF-IDF + logistic regression trained on HateXplain
  (hate speech vs not), see experiments/hatexplain/.
* Toxic-BERT (unitary/toxic-bert, trained on the Jigsaw comments) adds
  threats and group attacks phrased in ways HateXplain's tweets don't cover.

On the HateXplain test split (1,924 posts) the blend scores 84.0% accuracy,
AUROC 0.892, F1 0.734 (HateXplain model alone: 83.1%, 0.899, 0.739).

    python text_hate/text_inference.py "some sentence"
"""

import json
import sys
from pathlib import Path

import joblib
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_FILE = PROJECT_DIR / "data" / "hatexplain" / "text_model.joblib"
RESULTS_FILE = PROJECT_DIR / "data" / "hatexplain" / "blend_results.json"
HATEXPLAIN_WEIGHT = 0.7


class TextHateScorer:
    def __init__(self):
        if not MODEL_FILE.exists():
            raise FileNotFoundError(f"{MODEL_FILE} missing. Run experiments/hatexplain/save_text_model.py")
        self.hatexplain = joblib.load(MODEL_FILE)["hate"]
        self.tok = AutoTokenizer.from_pretrained("unitary/toxic-bert")
        self.bert = AutoModelForSequenceClassification.from_pretrained("unitary/toxic-bert").eval()
        self.labels = self.bert.config.id2label

    @torch.no_grad()
    def toxicbert(self, texts):
        enc = self.tok(list(texts), padding=True, truncation=True, max_length=256, return_tensors="pt")
        probs = torch.sigmoid(self.bert(**enc).logits).numpy()
        return [{self.labels[i]: float(p[i]) for i in range(len(p))} for p in probs]

    def probs(self, texts):
        texts = [t.lower() for t in texts]
        hx = self.hatexplain.predict_proba(texts)[:, 1]
        tb = self.toxicbert(texts)
        out = []
        for h, t in zip(hx, tb):
            p = HATEXPLAIN_WEIGHT * h + (1 - HATEXPLAIN_WEIGHT) * max(t["identity_hate"], t["threat"])
            out.append({"hate_probability": float(p), "hatexplain": float(h),
                        "toxicbert_identity_hate": t["identity_hate"], "toxicbert_threat": t["threat"]})
        return out

    def score(self, text):
        r = self.probs([text])[0]
        r["threshold"] = 0.5
        r["label"] = "Hate" if r["hate_probability"] >= 0.5 else "Non Hate"
        return r


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('usage: python text_hate/text_inference.py "some sentence"')
    print(json.dumps(TextHateScorer().score(" ".join(sys.argv[1:])), indent=2))
