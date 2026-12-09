"""Fine-tune a speech encoder to classify Hate vs Non Hate audio.

Examples (run from the PolicyImplementation folder):
    python audio/train_audio.py
    python audio/train_audio.py --model facebook/wav2vec2-xls-r-300m --epochs 10
    python audio/train_audio.py --audio-root "D:\\data\\AudioHate-DB"

The best model on the validation set is saved to data/audio/audio_classifier
(or --output) and then scored once on the held-out test set.
"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
    get_linear_schedule_with_warmup,
)

from audio_common import (
    CHECKPOINT_DIR,
    DATA_DIR,
    DEFAULT_AUDIO_ROOT,
    ID2LABEL,
    LABEL2ID,
    AudioDataset,
    make_collate,
    pick_device,
    print_metrics,
    run_eval,
    seed_everything,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="facebook/wav2vec2-base",
                   help="Hugging Face model id. Multilingual options: "
                        "facebook/wav2vec2-xls-r-300m, facebook/mms-300m")
    p.add_argument("--audio-root", default=DEFAULT_AUDIO_ROOT)
    p.add_argument("--output", default=str(CHECKPOINT_DIR))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--head-lr", type=float, default=1e-3,
                   help="Learning rate for the new classification head")
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--max-seconds", type=float, default=8.0)
    p.add_argument("--patience", type=int, default=3,
                   help="Stop after this many epochs without a better validation score")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = pick_device()
    use_amp = device.type == "cuda"
    print("Training device:", device)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    processor = AutoFeatureExtractor.from_pretrained(args.model)
    collate = make_collate(processor)

    train_ds = AudioDataset(DATA_DIR / "train.csv", args.audio_root, args.max_seconds, train=True)
    val_ds = AudioDataset(DATA_DIR / "val.csv", args.audio_root, args.max_seconds)
    test_ds = AudioDataset(DATA_DIR / "test.csv", args.audio_root, args.max_seconds)
    print(f"Recordings: train {len(train_ds)}, val {len(val_ds)}, test {len(test_ds)}")

    loader_kw = dict(batch_size=args.batch_size, collate_fn=collate, num_workers=args.num_workers)
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kw)
    # Score validation and test one clip at a time, like evaluate_audio.py and
    # the pipeline: padding in a batch shifts wav2vec2-base's scores.
    eval_kw = dict(batch_size=1, collate_fn=collate, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, shuffle=False, **eval_kw)
    test_loader = DataLoader(test_ds, shuffle=False, **eval_kw)

    model = AutoModelForAudioClassification.from_pretrained(
        args.model,
        num_labels=2,
        label2id=LABEL2ID,
        id2label=ID2LABEL,
        ignore_mismatched_sizes=True,
    )
    model.freeze_feature_encoder()
    model.to(device)

    head = [p for n, p in model.named_parameters()
            if p.requires_grad and (n.startswith("classifier") or n.startswith("projector"))]
    head_ids = {id(p) for p in head}
    body = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [{"params": body, "lr": args.lr}, {"params": head, "lr": args.head_lr}],
        weight_decay=0.01,
    )

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(args.warmup * total_steps), total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score, bad_epochs = -1.0, 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        total_loss = 0.0
        print(f"\nEpoch {epoch}/{args.epochs}")

        for step, batch in enumerate(train_loader, start=1):
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}

            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = model(**batch, labels=labels).loss
            total_loss += loss.item()
            scaler.scale(loss / args.grad_accum).backward()

            if step % args.grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

            if step % 50 == 0:
                print(f"  step {step}/{len(train_loader)} loss {loss.item():.4f}")

        val = run_eval(model, val_loader, device)
        avg_loss = total_loss / len(train_loader)
        print(f"Training loss: {avg_loss:.4f}")
        print_metrics(f"VALIDATION epoch {epoch}", val)
        history.append({"epoch": epoch, "train_loss": avg_loss, **val})

        score = val["macro_f1"]
        if score > best_score:
            best_score, bad_epochs = score, 0
            model.save_pretrained(output)
            processor.save_pretrained(output)
            print("Best model saved to", output)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print("No improvement for", args.patience, "epochs: stopping early.")
                break

    # ---- Final test on the best checkpoint ----
    model = AutoModelForAudioClassification.from_pretrained(output).to(device)
    test = run_eval(model, test_loader, device)
    print_metrics("TEST (best checkpoint)", test)

    with open(output / "training_results.json", "w") as f:
        json.dump({"args": vars(args), "best_val_macro_f1": best_score,
                   "history": history, "test": test}, f, indent=2)
    print("\nResults written to", output / "training_results.json")


if __name__ == "__main__":
    main()
