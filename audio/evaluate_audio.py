"""Score a saved audio classifier on the test (or any) split.

    python audio/evaluate_audio.py
    python audio/evaluate_audio.py --split val --checkpoint data/audio/audio_classifier
"""

import argparse
import json
from pathlib import Path

from torch.utils.data import DataLoader
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

from audio_common import (
    CHECKPOINT_DIR,
    DATA_DIR,
    DEFAULT_AUDIO_ROOT,
    AudioDataset,
    make_collate,
    pick_device,
    print_metrics,
    run_eval,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=str(CHECKPOINT_DIR))
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--audio-root", default=DEFAULT_AUDIO_ROOT)
    p.add_argument("--max-seconds", type=float, default=8.0)
    # Batch size 1 by default: wav2vec2-base has no attention mask, so
    # padding short clips to the longest in a batch changes their scores.
    # One clip at a time matches how audio_inference.py scores in the pipeline.
    p.add_argument("--batch-size", type=int, default=1)
    args = p.parse_args()

    device = pick_device()
    print("Device:", device)
    processor = AutoFeatureExtractor.from_pretrained(args.checkpoint)
    model = AutoModelForAudioClassification.from_pretrained(args.checkpoint).to(device)

    ds = AudioDataset(DATA_DIR / f"{args.split}.csv", args.audio_root, args.max_seconds)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=make_collate(processor))
    print(f"{args.split} recordings: {len(ds)}")

    m = run_eval(model, loader, device)
    print_metrics(f"{args.split.upper()} ({args.checkpoint})", m)

    out = Path(args.checkpoint) / f"eval_{args.split}.json"
    with open(out, "w") as f:
        json.dump(m, f, indent=2)
    print("Saved to", out)


if __name__ == "__main__":
    main()
