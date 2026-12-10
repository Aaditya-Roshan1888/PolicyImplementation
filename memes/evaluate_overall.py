"""Step 3: one summary table of every modality plus the combined (fused) score.

    python memes/evaluate_overall.py [--model openai/clip-vit-base-patch32]

Reads the saved test results of the audio model and the text / image / meme
models, scores the combined rule from api/scoring.py on dev.jsonl (where text,
image and meme scores all exist), and writes data/memes/overall_results.json.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "memes"))
sys.path.insert(0, str(PROJECT_DIR))
sys.path.insert(0, str(PROJECT_DIR / "text_hate"))
from api.scoring import AUDIO_EVAL, combine, fusion_settings, reliability_weights  # noqa: E402
from memes_common import CHECKPOINT_DIR, MEMES_DIR, clip_tag, metrics, trained_clip  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    args = ap.parse_args()
    args.model = args.model or trained_clip()
    ckpt = CHECKPOINT_DIR / clip_tag(args.model)
    ev = json.loads((ckpt / "eval_dev.json").read_text())
    probs = np.load(ckpt / "dev_probs.npy", allow_pickle=True).item()
    y = np.load(PROJECT_DIR / "data" / "memes" / "features" / clip_tag(args.model) / "dev_labels.npy")

    # The API scores captions with the English text model (text_hate/), so
    # the combined score is evaluated the same way.
    from memes_common import load_split
    from text_inference import RESULTS_FILE, TextHateScorer
    captions = [r["text"] for r in load_split("dev")]
    scorer = TextHateScorer()
    api_text = np.array([r["hate_probability"] for i in range(0, len(captions), 32)
                         for r in scorer.probs(captions[i:i + 32])])
    probs["api_text"] = api_text

    settings = fusion_settings()
    weights = reliability_weights(args.model)
    combined = np.array([
        combine({"text": probs["api_text"][i], "image": probs["image"][i], "meme": probs["meme"][i]}, weights,
                settings["max_blend"], settings["threshold"])["hate_probability"]
        for i in range(len(y))])

    table = {
        "text, API model (HateXplain test, 1924)": json.loads(RESULTS_FILE.read_text())["api_text_model_blend"],
        "text, API model on meme captions (dev, 500)": metrics(y, api_text, 0.5),
        "text, CLIP head on meme captions (dev, 500)": ev["text"]["dev"],
        "image (Hateful Memes dev, 500)": ev["image"]["dev"],
        "meme fusion text+image (dev, 500)": ev["meme"]["dev"],
        "combined score text+image+meme (dev, 500)": metrics(y, combined, settings["threshold"]),
    }
    if AUDIO_EVAL.exists():
        a = json.loads(AUDIO_EVAL.read_text())
        table["audio (AudioHate-DB test, 453)"] = {**a, "n": int(np.sum(a["confusion_matrix"]))}

    print(f"{'modality':<44}{'acc':>7}{'AUROC':>7}{'F1':>7}{'macroF1':>9}")
    for k, m in table.items():
        print(f"{k:<44}{m['accuracy']:>7.3f}{m['auroc']:>7.3f}{m['f1']:>7.3f}{m['macro_f1']:>9.3f}")
    out = MEMES_DIR / "overall_results.json"
    out.write_text(json.dumps({"clip_model": args.model, "weights": weights,
                               "fusion_settings": settings, "results": table}, indent=2))
    print("Saved", out)


if __name__ == "__main__":
    main()
