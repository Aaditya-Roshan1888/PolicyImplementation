"""Step 2 of the meme pipeline: train the text, image and meme (fusion) classifiers.

Uses the CLIP vectors cached by extract_features.py, so it runs in a few
minutes on a CPU.

    python memes/train_memes.py                                   # ViT-L/14 features
    python memes/train_memes.py --model openai/clip-vit-base-patch32

Trains three classifiers and reports each on dev.jsonl:
  text   : logistic regression on the CLIP text vector of the caption
  image  : logistic regression on the CLIP image vector
  meme   : a small neural net that fuses both vectors, including their
           element-wise product (cross-modal interaction), ensembled over seeds
plus a "late fusion" baseline that just averages the text and image scores.

Saves everything to data/memes/classifiers/<model>/ with eval_dev.json.
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from memes_common import (  # noqa: E402
    CHECKPOINT_DIR, DEFAULT_CLIP, FEATURE_DIR, best_threshold, clip_tag, metrics,
)


def l2norm(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)


def load(tag, split):
    d = FEATURE_DIR / tag
    return (l2norm(np.load(d / f"{split}_img.npy")),
            l2norm(np.load(d / f"{split}_txt.npy")),
            np.load(d / f"{split}_labels.npy").astype(int))


# ---------------------------------------------------------------- linear heads
def fit_logreg(x_tr, y_tr, x_va, y_va):
    """Pick the regularisation strength C on the validation split."""
    best = None
    for c in [0.03, 0.1, 0.3, 1, 3, 10]:
        clf = LogisticRegression(C=c, max_iter=3000, class_weight="balanced")
        clf.fit(x_tr, y_tr)
        auc = roc_auc_score(y_va, clf.predict_proba(x_va)[:, 1])
        if best is None or auc > best[0]:
            best = (auc, c, clf)
    print(f"    best C={best[1]}  val AUROC={best[0]:.3f}")
    return best[2]


# ---------------------------------------------------------------- fusion net
class FusionNet(nn.Module):
    """Project image and text vectors to a shared space, then classify
    [img, txt, img*txt]. The product term lets the net learn interactions
    such as 'harmless picture + harmless caption = hateful meme'."""

    def __init__(self, dim_in, dim=512, dropout=0.4):
        super().__init__()
        self.img = nn.Sequential(nn.Dropout(0.1), nn.Linear(dim_in, dim), nn.GELU())
        self.txt = nn.Sequential(nn.Dropout(0.1), nn.Linear(dim_in, dim), nn.GELU())
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(3 * dim, dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(dim, 1),
        )

    def forward(self, img, txt):
        i, t = self.img(img), self.txt(txt)
        return self.head(torch.cat([i, t, i * t], dim=-1)).squeeze(-1)


def train_fusion(seed, tr, va, epochs=40, lr=3e-4, wd=1e-2, bs=64):
    torch.manual_seed(seed)
    np.random.seed(seed)
    (i_tr, t_tr, y_tr), (i_va, t_va, y_va) = tr, va
    i_tr, t_tr, y_trt = map(torch.tensor, (i_tr, t_tr, y_tr.astype(np.float32)))
    i_va, t_va = torch.tensor(i_va), torch.tensor(t_va)
    net = FusionNet(i_tr.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    pos_weight = torch.tensor((y_tr == 0).sum() / max((y_tr == 1).sum(), 1), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    best_auc, best_state = -1, None
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(y_trt))
        for s in range(0, len(perm), bs):
            idx = perm[s:s + bs]
            opt.zero_grad()
            loss_fn(net(i_tr[idx], t_tr[idx]), y_trt[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            auc = roc_auc_score(y_va, torch.sigmoid(net(i_va, t_va)).numpy())
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    return net, best_auc


@torch.no_grad()
def fusion_predict(nets, img, txt):
    img, txt = torch.tensor(img), torch.tensor(txt)
    return np.mean([torch.sigmoid(n.eval()(img, txt)).numpy() for n in nets], axis=0)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_CLIP)
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    tag = clip_tag(args.model)
    out = CHECKPOINT_DIR / tag
    out.mkdir(parents=True, exist_ok=True)

    img, txt, y = load(tag, "train")
    d_img, d_txt, d_y = load(tag, "dev")
    idx_tr, idx_va = train_test_split(np.arange(len(y)), test_size=0.1, stratify=y, random_state=42)
    print(f"train {len(idx_tr)}  val {len(idx_va)}  dev(test) {len(d_y)}  "
          f"hateful share train={y.mean():.2f} dev={d_y.mean():.2f}")

    results, val_probs, dev_probs = {}, {}, {}

    for name, X, dX in [("text", txt, d_txt), ("image", img, d_img)]:
        print(f"[{name}] logistic regression")
        clf = fit_logreg(X[idx_tr], y[idx_tr], X[idx_va], y[idx_va])
        joblib.dump(clf, out / f"{name}_logreg.joblib")
        val_probs[name] = clf.predict_proba(X[idx_va])[:, 1]
        dev_probs[name] = clf.predict_proba(dX)[:, 1]

    print("[meme] fusion net ensemble")
    nets = []
    for seed in range(args.seeds):
        net, auc = train_fusion(seed, (img[idx_tr], txt[idx_tr], y[idx_tr]),
                                (img[idx_va], txt[idx_va], y[idx_va]))
        print(f"    seed {seed}: val AUROC={auc:.3f}")
        nets.append(net)
    torch.save({"dim_in": img.shape[1], "states": [n.state_dict() for n in nets]},
               out / "meme_fusion.pt")
    val_probs["meme"] = fusion_predict(nets, img[idx_va], txt[idx_va])
    dev_probs["meme"] = fusion_predict(nets, d_img, d_txt)

    val_probs["late_fusion"] = (val_probs["text"] + val_probs["image"]) / 2
    dev_probs["late_fusion"] = (dev_probs["text"] + dev_probs["image"]) / 2

    # The classifiers are trained with class balancing, so 0.5 is the
    # neutral decision point. (Tuning the threshold on val misleads here:
    # val is 36% hateful like train, while dev is 50% hateful.)
    thresholds = {}
    for name in ["text", "image", "late_fusion", "meme"]:
        thresholds[name] = 0.5
        t_val = best_threshold(y[idx_va], val_probs[name])
        results[name] = {"val": metrics(y[idx_va], val_probs[name], 0.5),
                         "dev": metrics(d_y, dev_probs[name], 0.5),
                         "dev_at_val_tuned_threshold": metrics(d_y, dev_probs[name], t_val)}

    (out / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    (out / "eval_dev.json").write_text(json.dumps({"clip_model": args.model, **results}, indent=2))
    np.save(out / "dev_probs.npy", dev_probs, allow_pickle=True)

    print(f"\nResults on dev.jsonl ({len(d_y)} memes), threshold 0.5:")
    print(f"{'model':<12}{'acc':>7}{'AUROC':>7}{'F1':>7}{'macroF1':>9}")
    for name, r in results.items():
        m = r["dev"]
        print(f"{name:<12}{m['accuracy']:>7.3f}{m['auroc']:>7.3f}{m['f1']:>7.3f}{m['macro_f1']:>9.3f}")
    print("Saved to", out)


if __name__ == "__main__":
    main()
