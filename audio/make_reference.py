"""Builds the neutral reference speech used as the SHAP baseline for audio.

The audio model gives silence and noise a high hate probability (they never
appear in training), so "remove a segment" cannot mean "replace it with
silence". Instead a removed segment is replaced by ordinary, clearly
non-hateful speech: training Non Hate clips that the model scores lowest,
joined together.

    python audio/make_reference.py
Output: data/audio/neutral_reference.npy
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audio_common import DATA_DIR, DEFAULT_AUDIO_ROOT, SAMPLE_RATE, load_audio, resolve_audio_path  # noqa: E402
from audio_inference import AudioScorer  # noqa: E402


def main(n_candidates=60, keep=8):
    scorer = AudioScorer()
    df = pd.read_csv(DATA_DIR / "train.csv")
    df = df[df.label == 0].sample(n_candidates, random_state=0)
    scored = []
    for _, row in df.iterrows():
        a = load_audio(resolve_audio_path(row, DEFAULT_AUDIO_ROOT))
        scored.append((scorer.hate_probability(a), a))
    scored.sort(key=lambda x: x[0])
    ref = np.concatenate([a for _, a in scored[:keep]]).astype(np.float32)
    np.save(DATA_DIR / "neutral_reference.npy", ref)
    print(f"reference: {len(ref) / SAMPLE_RATE:.1f} s from clips scored "
          f"{[round(p, 3) for p, _ in scored[:keep]]}; whole reference scores {scorer.hate_probability(ref[:SAMPLE_RATE * 8]):.3f}")


if __name__ == "__main__":
    main()
