"""Fine-tune RoBERTa-base on HateXplain: hate speech vs not hate.

    python experiments/hatexplain/train_roberta.py [--epochs 2]

Official HateXplain train / val / test split, majority label of 3 annotators
(posts with no majority dropped). Positive class = hatespeech; negative =
offensive + normal. The epoch with the best validation AUROC is kept.

Saves the model to data/hatexplain/roberta_hate/ and the test scores to
data/hatexplain/roberta_results.json.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2] / "memes")]
from memes_common import metrics  # noqa: E402
from train_hatexplain import DATA, TASKS, load  # noqa: E402

OUT_DIR = DATA / "roberta_hate"
BASE_MODEL = "FacebookAI/roberta-base"


def make_loader(tok, rows, bs, shuffle, max_len):
    texts = [t for t, _ in rows]
    labels = [int(l in TASKS["hate_vs_rest"]) for _, l in rows]
    idx = list(range(len(texts)))

    def collate(batch):
        enc = tok([texts[i] for i in batch], padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        enc["labels"] = torch.tensor([labels[i] for i in batch])
        return enc

    return DataLoader(idx, batch_size=bs, shuffle=shuffle, collate_fn=collate), np.array(labels)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    out = []
    for batch in loader:
        batch.pop("labels")
        out.append(torch.softmax(model(**batch).logits, -1)[:, 1].numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-len", type=int, default=96)
    args = ap.parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    data = load()
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=2, id2label={0: "Non Hate", 1: "Hate"}, label2id={"Non Hate": 0, "Hate": 1})
    train_dl, y_tr = make_loader(tok, data["train"], args.batch_size, True, args.max_len)
    val_dl, y_va = make_loader(tok, data["val"], 64, False, args.max_len)
    test_dl, y_te = make_loader(tok, data["test"], 64, False, args.max_len)

    # class weights: hatespeech is ~31% of train
    w = torch.tensor([1.0, (y_tr == 0).sum() / (y_tr == 1).sum()], dtype=torch.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(train_dl) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)

    best_auc = -1
    for epoch in range(args.epochs):
        model.train()
        t0, running = time.time(), 0.0
        for step, batch in enumerate(train_dl, 1):
            labels = batch.pop("labels")
            loss = loss_fn(model(**batch).logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            running += loss.item()
            if step % 50 == 0:
                el = time.time() - t0
                print(f"epoch {epoch + 1} step {step}/{len(train_dl)} loss {running / 50:.3f} "
                      f"({el / step:.2f} s/step, ~{el / step * (len(train_dl) - step) / 60:.0f} min left)", flush=True)
                running = 0.0
        val_auc = metrics(y_va, predict(model, val_dl))["auroc"]
        print(f"epoch {epoch + 1}: val AUROC {val_auc:.4f}", flush=True)
        if val_auc > best_auc:
            best_auc = val_auc
            model.save_pretrained(OUT_DIR)
            tok.save_pretrained(OUT_DIR)

    model = AutoModelForSequenceClassification.from_pretrained(OUT_DIR)
    res = {"model": BASE_MODEL, "task": "hatespeech vs (offensive + normal)", "best_val_auroc": best_auc,
           "test": metrics(y_te, predict(model, test_dl))}
    (DATA / "roberta_results.json").write_text(json.dumps(res, indent=2))
    m = res["test"]
    print(f"TEST acc {m['accuracy']:.4f} AUROC {m['auroc']:.4f} F1 {m['f1']:.4f} macroF1 {m['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
