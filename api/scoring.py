"""Loads every model once and turns any input into per-modality and combined scores.

Combined score (one number for the whole input)
------------------------------------------------
Each modality m gives a hate probability p_m. Each model also gets a
reliability weight w_m = AUROC_m - 0.5 from its own test results, so a model
that is barely better than chance counts for little and the audio model
(AUROC 0.96) counts for a lot.

    weighted_mean = sum(w_m * p_m) / sum(w_m)
    combined      = (1 - a) * weighted_mean + a * max_m(p_m)      a = "max_blend"

The max term makes sure one clearly hateful channel (for example hateful
speech over harmless video frames) is not averaged away. The input is
flagged when combined >= the decision threshold. Weights, a and the
threshold live in policy/policy_config.json under "fusion".
"""

import json
import sys
import tempfile
import threading
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
for sub in ("audio", "memes", "video", "text_hate"):
    sys.path.insert(0, str(PROJECT_DIR / sub))

from memes_common import CHECKPOINT_DIR, clip_tag, trained_clip  # noqa: E402

POLICY_FILE = PROJECT_DIR / "policy" / "policy_config.json"
AUDIO_EVAL = PROJECT_DIR / "data" / "audio" / "audio_classifier" / "eval_test.json"

DEFAULT_FUSION = {"max_blend": 0.5, "threshold": 0.5,
                  "fallback_auroc": {"text": 0.6, "image": 0.65, "meme": 0.75, "audio": 0.95}}


def fusion_settings():
    cfg = {}
    if POLICY_FILE.exists():
        cfg = json.loads(POLICY_FILE.read_text()).get("fusion", {})
    return {**DEFAULT_FUSION, **cfg}


def reliability_weights(model_name):
    """w_m = test AUROC - 0.5, read from the saved evaluation files."""
    auroc = dict(fusion_settings()["fallback_auroc"])
    meme_eval = CHECKPOINT_DIR / clip_tag(model_name) / "eval_dev.json"
    if meme_eval.exists():
        ev = json.loads(meme_eval.read_text())
        for m in ("text", "image", "meme"):
            if m in ev:
                auroc[m] = ev[m]["dev"]["auroc"]
    text_eval = PROJECT_DIR / "data" / "hatexplain" / "blend_results.json"
    if text_eval.exists():  # API text model = HateXplain + Toxic-BERT blend
        auroc["text"] = json.loads(text_eval.read_text())["api_text_model_blend"]["auroc"]
    if AUDIO_EVAL.exists():
        auroc["audio"] = json.loads(AUDIO_EVAL.read_text())["auroc"]
    return {m: max(a - 0.5, 0.02) for m, a in auroc.items()}


def combine(scores, weights, max_blend=0.5, threshold=0.5, tiers=None):
    """scores: {modality: probability}. Returns the combined verdict."""
    scores = {m: p for m, p in scores.items() if p is not None}
    if not scores:
        return None
    w = {m: weights.get({"speech_text": "text"}.get(m, m.removeprefix("video_")), 0.1) for m in scores}
    mean = sum(w[m] * p for m, p in scores.items()) / sum(w.values())
    top_m = max(scores, key=scores.get)
    value = (1 - max_blend) * mean + max_blend * scores[top_m]
    tiers = tiers or {"review": 0.35, "harmful": threshold}
    verdict = "Harmful" if value >= tiers["harmful"] else "Review" if value >= tiers["review"] else "Safe"
    return {"hate_probability": float(value),
            "label": "Hate" if value >= threshold else "Non Hate",
            "verdict": verdict,
            "contributions": {m: float((1 - max_blend) * w[m] * p / sum(w.values())
                                       + (max_blend * p if m == top_m else 0.0))
                              for m, p in scores.items()},
            "threshold": threshold,
            "weighted_mean": float(mean),
            "strongest_modality": top_m,
            "weights": {m: round(v, 3) for m, v in w.items()}}


class Analyzer:
    """Lazy-loads each model the first time it is needed (keeps start-up fast)."""

    def __init__(self, model_name=None):
        self.model_name = model_name or trained_clip()
        self._memes = self._audio = self._video = self._text = self._audio_mod = None
        from audio_explain import load_policy
        self.tiers = load_policy()["tiers"]
        self._lock = threading.Lock()
        self.weights = reliability_weights(self.model_name)
        self.settings = fusion_settings()

    # ---- lazy models
    @property
    def memes(self):
        if self._memes is None:
            from meme_inference import MemeScorer
            self._memes = MemeScorer(self.model_name)
        return self._memes

    @property
    def text(self):
        if self._text is None:
            from text_inference import TextHateScorer
            self._text = TextHateScorer()
        return self._text

    @property
    def audio_moderator(self):
        if self._audio_mod is None:
            from audio_explain import AudioModerator
            transcriber = self._video.transcriber if self._video is not None else None
            self._audio_mod = AudioModerator(audio_scorer=self.audio, transcriber=transcriber,
                                             text_scorer=self.text)
        return self._audio_mod

    @property
    def audio(self):
        if self._audio is None:
            from audio_inference import AudioScorer
            self._audio = AudioScorer()
        return self._audio

    @property
    def video(self):
        if self._video is None:
            from video_inference import VideoScorer
            self._video = VideoScorer(meme_scorer=self.memes, audio_scorer=self.audio,
                                      text_scorer=self.text)
        return self._video

    def _combined(self, modalities):
        probs = {m: v["hate_probability"] for m, v in modalities.items()
                 if isinstance(v, dict) and "hate_probability" in v}
        return combine(probs, self.weights, self.settings["max_blend"], self.settings["threshold"], self.tiers)

    # ---- entry points
    def analyze(self, text=None, image_path=None, audio_path=None, video_path=None, explain=True):
        """Any mix of inputs. Returns per-modality results and one combined verdict."""
        with self._lock:  # models are not thread-safe; one request at a time
            out, extra = {}, {}
            text = (text or "").strip() or None
            if image_path:
                r = self.memes.score_image(image_path, text=text)
                extra["extracted_text"] = r.pop("extracted_text")
                extra["text_from_ocr"] = r.pop("text_from_ocr")
                out.update(r)
                if extra["extracted_text"]:
                    out["text"] = self.text.score(extra["extracted_text"])
            elif text:
                out["text"] = self.text.score(text)
            if audio_path:
                from audio_inference import acoustic_features
                from video_inference import decode_audio
                audio = decode_audio(audio_path)
                if audio is None:
                    extra.setdefault("notes", []).append("audio file has no sound track")
                else:
                    rep = self.audio_moderator.analyze(audio, explain=explain)
                    p = rep["content"]["hate_probability"]
                    entry = {"hate_probability": p, "threshold": 0.5,
                             "label": "Hate" if p >= 0.5 else "Non Hate",
                             "verdict": rep["decision"]["verdict"],
                             "acoustic_features": rep["acoustic_features"]}
                    if not rep["speech_check"]["speech_detected"]:
                        # no speech: the model's score is not trusted, cap it inside the Review band
                        entry["raw_hate_probability"] = p
                        entry["hate_probability"] = min(p, self.tiers["harmful"] - 0.01)
                        entry["label"] = "Uncertain (no speech)"
                    out["audio"] = entry
                    extra["audio_report"] = rep
                    ts = rep.get("transcript", {}).get("text_score")
                    if ts:  # report: the Whisper transcript is processed as text
                        out["speech_text"] = ts
            if video_path:
                v = self.video.score(video_path)
                for k in ("transcript", "speech", "on_screen_text", "frames", "notes"):
                    if k in v:
                        extra[f"video_{k}"] = v[k]
                for m in ("audio", "image", "text", "meme"):
                    if m in v:
                        out[("video_" + m) if m in out else m] = v[m]
            return {"modalities": out, "combined": self._combined(out), **extra}


def save_upload(upload_bytes, suffix):
    f = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    f.write(upload_bytes)
    f.close()
    return f.name
