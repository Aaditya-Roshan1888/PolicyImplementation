"""Audio module for the moderation pipeline.

Loads the trained hate / non-hate audio classifier once and scores a clip.
Also returns the librosa acoustic features named in the project report
(pitch, energy, spectral centroid, tempo), which become audio node
features in the Content Composition Graph.

    from audio.audio_inference import AudioScorer
    scorer = AudioScorer()
    result = scorer.score("clip.wav")
    result["hate_probability"]   # 0..1, used as the audio modality score

Command line:
    python audio/audio_inference.py path/to/clip.wav
"""

import json
import sys
from pathlib import Path

import numpy as np
import librosa
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audio_common import CHECKPOINT_DIR, SAMPLE_RATE, load_audio, pick_device  # noqa: E402


def acoustic_features(audio, sr=SAMPLE_RATE):
    """Pitch, energy, spectral centroid and tempo summary for one clip."""
    f0, voiced, _ = librosa.pyin(audio, fmin=65, fmax=600, sr=sr)
    f0 = f0[voiced] if voiced is not None and np.any(voiced) else np.array([0.0])
    rms = librosa.feature.rms(y=audio)[0]
    centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    try:
        from librosa.feature.rhythm import tempo as _tempo  # librosa >= 0.10
    except ImportError:
        from librosa.beat import tempo as _tempo  # older librosa
    tempo = _tempo(y=audio, sr=sr)[0]
    return {
        "pitch_mean_hz": float(np.nanmean(f0)),
        "pitch_std_hz": float(np.nanstd(f0)),
        "energy_mean": float(rms.mean()),
        "energy_max": float(rms.max()),
        "spectral_centroid_mean_hz": float(centroid.mean()),
        "tempo_bpm": float(tempo),
        "duration_s": float(len(audio) / sr),
    }


class AudioScorer:
    def __init__(self, checkpoint=CHECKPOINT_DIR, max_seconds=8.0, window_hop_seconds=4.0):
        self.device = pick_device()
        self.processor = AutoFeatureExtractor.from_pretrained(checkpoint)
        self.model = AutoModelForAudioClassification.from_pretrained(checkpoint).to(self.device).eval()
        self.hate_id = self.model.config.label2id.get("Hate", 1)
        self.win = int(max_seconds * SAMPLE_RATE)
        self.hop = int(window_hop_seconds * SAMPLE_RATE)

    @torch.no_grad()
    def hate_probability(self, audio):
        """Probability of Hate. Clips longer than the training window are
        scored in overlapping 8 s windows and the window scores are averaged."""
        if len(audio) <= self.win:
            windows = [audio]
        else:
            starts = range(0, len(audio) - self.win + 1, self.hop)
            windows = [audio[s:s + self.win] for s in starts]
            if (len(audio) - self.win) % self.hop:
                windows.append(audio[-self.win:])
        inputs = self.processor(windows, sampling_rate=SAMPLE_RATE, padding=True, return_tensors="pt")
        inputs.pop("attention_mask", None)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        probs = torch.softmax(self.model(**inputs).logits.float(), dim=-1)[:, self.hate_id]
        return float(probs.mean())

    @torch.no_grad()
    def hate_probability_batch(self, clips, batch_size=8):
        """Same as hate_probability for many clips at once (faster).
        Clips longer than the window fall back to one-by-one scoring."""
        out = [None] * len(clips)
        short = [i for i, c in enumerate(clips) if len(c) <= self.win]
        for i in range(len(clips)):
            if i not in short:
                out[i] = self.hate_probability(clips[i])
        for k in range(0, len(short), batch_size):
            idx = short[k:k + batch_size]
            inputs = self.processor([clips[i] for i in idx], sampling_rate=SAMPLE_RATE,
                                    padding=True, return_tensors="pt")
            inputs.pop("attention_mask", None)
            inputs = {kk: v.to(self.device) for kk, v in inputs.items()}
            probs = torch.softmax(self.model(**inputs).logits.float(), dim=-1)[:, self.hate_id]
            for i, p in zip(idx, probs.tolist()):
                out[i] = p
        return out

    def score(self, path):
        audio = load_audio(str(path))
        p = self.hate_probability(audio)
        return {
            "modality": "audio",
            "hate_probability": p,
            "label": "Hate" if p >= 0.5 else "Non Hate",
            "acoustic_features": acoustic_features(audio),
        }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python audio/audio_inference.py <file.wav> [...]")
    scorer = AudioScorer()
    for f in sys.argv[1:]:
        print(json.dumps({"file": f, **scorer.score(f)}, indent=2))
