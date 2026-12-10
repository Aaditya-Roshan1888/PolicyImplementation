"""Explainable, policy-aware audio moderation (report Ch. 5, applied to audio).

For one clip it returns:
  speech_check   Whisper's no-speech probability. The audio model was only
                 trained on speech and scores silence / noise / music as hate,
                 so without speech the score is not trusted.
  content        wav2vec2 hate probability (what is said / how, end to end)
  decision       Safe / Review / Harmful from the thresholds in
                 policy/policy_config.json, plus the matching policy clause
  segments       Kernel SHAP over time segments: which parts of the clip
                 pushed the score up (node attributions in the graph)
  timeline       hate probability over time for clips longer than 8 s, and
                 whether it rises toward the end (temporal reasoning)
  manner         acoustic model on pitch, energy, centroid and tempo with
                 SHAP per feature, compared with typical hate / non-hate clips
  transcript     Whisper speech-to-text (English), scored by the text model
  graph          Content Composition Graph for the clip: segment nodes with
                 temporal edges, plus transcript and acoustic nodes
  summary        plain-English explanation

    python audio/audio_explain.py demo_samples/audio_hate_h3_s5.wav
"""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
for sub in ("audio", "video", "explain", "text_hate"):
    sys.path.insert(0, str(PROJECT_DIR / sub))

from audio_common import DATA_DIR, SAMPLE_RATE  # noqa: E402

POLICY_FILE = PROJECT_DIR / "policy" / "policy_config.json"
DEFAULT_TIERS = {"review": 0.35, "harmful": 0.50}
NO_SPEECH_LIMIT = 0.5
WINDOW_S = 8.0


def load_policy():
    cfg = json.loads(POLICY_FILE.read_text()) if POLICY_FILE.exists() else {}
    return {"tiers": {**DEFAULT_TIERS, **cfg.get("decision_tiers", {})},
            "clauses": cfg.get("policy_clauses", {})}


def decide(p, tiers):
    if p >= tiers["harmful"]:
        return "Harmful"
    if p >= tiers["review"]:
        return "Review"
    return "Safe"


class AudioModerator:
    def __init__(self, audio_scorer=None, transcriber=None, text_scorer=None):
        if audio_scorer is None:
            from audio_inference import AudioScorer
            audio_scorer = AudioScorer()
        self.scorer = audio_scorer
        self._transcriber = transcriber
        self.text_scorer = text_scorer
        self.reference = np.load(DATA_DIR / "neutral_reference.npy")
        acoustic_file = DATA_DIR / "acoustic_model.joblib"
        self.acoustic = joblib.load(acoustic_file) if acoustic_file.exists() else None
        self._manner_explainer = None
        self.policy = load_policy()

    # ---------------------------------------------------------- helpers
    @property
    def transcriber(self):
        if self._transcriber is None:
            from video_inference import Transcriber
            self._transcriber = Transcriber()
        return self._transcriber

    def no_speech_probability(self, audio):
        import torch
        t = self.transcriber
        nospeech_id = t.asr.tokenizer.convert_tokens_to_ids("<|nocaptions|>")
        feats = t.asr.feature_extractor(audio[:SAMPLE_RATE * 30], sampling_rate=SAMPLE_RATE,
                                        return_tensors="pt").input_features
        with torch.no_grad():
            logits = t.asr.model(input_features=feats, decoder_input_ids=torch.tensor([[t.sot]])).logits[0, -1]
        return float(torch.softmax(logits, -1)[nospeech_id])

    def timeline(self, audio, hop_s=2.0):
        """Hate probability of each 8 s window (only meaningful for long clips)."""
        win, hop = int(WINDOW_S * SAMPLE_RATE), int(hop_s * SAMPLE_RATE)
        starts = list(range(0, max(1, len(audio) - win + 1), hop))
        if starts[-1] + win < len(audio):
            starts.append(len(audio) - win)
        probs = self.scorer.hate_probability_batch([audio[s:s + win] for s in starts])
        points = [{"start_s": round(s / SAMPLE_RATE, 2), "end_s": round((s + win) / SAMPLE_RATE, 2),
                   "hate_probability": float(p)} for s, p in zip(starts, probs)]
        slope = float(np.polyfit(np.arange(len(probs)), probs, 1)[0]) if len(probs) > 2 else 0.0
        return {"windows": points,
                "trend": "rising" if slope > 0.03 else "falling" if slope < -0.03 else "steady",
                "peak_window": max(points, key=lambda x: x["hate_probability"])}

    def manner(self, feats):
        if self.acoustic is None:
            return None
        import shap
        names = self.acoustic["features"]
        x = np.array([[feats[k] for k in names]], dtype=float)
        model = self.acoustic["model"]
        predict = lambda X: model.predict_proba(np.asarray(X, dtype=float))[:, 1]  # noqa: E731
        if self._manner_explainer is None:
            self._manner_explainer = shap.Explainer(predict, self.acoustic["background"],
                                                    feature_names=names, algorithm="permutation")
        sv = self._manner_explainer(x, max_evals=2 * len(names) + 1 + 40, silent=True)
        from acoustic_model import NICE
        stats = self.acoustic["stats"]
        feats_out = []
        for i, k in enumerate(names):
            st = stats[k]
            closer = "hate" if abs(feats[k] - st["hate_mean"]) < abs(feats[k] - st["non_hate_mean"]) else "non-hate"
            feats_out.append({"feature": k, "name": NICE[k], "value": float(feats[k]),
                              "shap": float(sv.values[0][i]),
                              "typical_hate": st["hate_mean"], "typical_non_hate": st["non_hate_mean"],
                              "closer_to": closer})
        feats_out.sort(key=lambda f: -abs(f["shap"]))
        return {"method": "SHAP (permutation) on the acoustic model: " + self.acoustic["kind"],
                "hate_probability": float(predict(x)[0]),
                "base_value": float(sv.base_values[0]),
                "features": feats_out}

    # ---------------------------------------------------------- main
    def analyze(self, audio, explain=True, transcribe=True):
        from audio_inference import acoustic_features
        from explainers import _envelope, explain_audio

        t0 = time.time()
        out = {"modality": "audio", "notes": []}
        p = float(self.scorer.hate_probability(audio))
        feats = acoustic_features(audio)
        out["content"] = {"hate_probability": p, "model": "wav2vec2-base fine-tuned on AudioHate-DB"}
        out["acoustic_features"] = feats

        no_speech = self.no_speech_probability(audio)
        has_speech = no_speech < NO_SPEECH_LIMIT
        out["speech_check"] = {"no_speech_probability": no_speech, "speech_detected": has_speech}

        # transcript (content)
        if transcribe and has_speech:
            asr = self.transcriber(audio)
            out["transcript"] = asr
            if self.text_scorer is not None and asr["text"]:
                out["transcript"]["text_score"] = self.text_scorer.score(asr["text"])

        # decision
        tiers = self.policy["tiers"]
        if has_speech:
            decision = decide(p, tiers)
        else:
            decision = "Review"
            out["notes"].append("No clear speech found (music, noise or silence). The audio model was "
                                "trained on speech only, so its score is not trusted; sent to Review.")
        clause_id = None
        if decision != "Safe" and has_speech:
            clause_id = "HATE_001"
            ts = out.get("transcript", {}).get("text_score")
            if ts and ts.get("toxicbert_threat", 0) >= 0.5:
                clause_id = "THREAT_001"
        out["decision"] = {"verdict": decision, "score": p, "thresholds": tiers,
                           "policy_clause": ({"id": clause_id, **self.policy["clauses"].get(clause_id, {})}
                                             if clause_id else None)}

        if explain and has_speech:
            # temporal: window timeline for long clips; SHAP inside the peak window
            focus, offset = audio, 0.0
            if len(audio) > 2 * WINDOW_S * SAMPLE_RATE:
                tl = self.timeline(audio)
                out["timeline"] = tl
                s = int(tl["peak_window"]["start_s"] * SAMPLE_RATE)
                focus, offset = audio[s:s + int(WINDOW_S * SAMPLE_RATE)], s / SAMPLE_RATE
                out["notes"].append(f"Long clip: segment SHAP is computed inside the highest-scoring "
                                    f"8 s window ({tl['peak_window']['start_s']}-{tl['peak_window']['end_s']} s).")
            seg = explain_audio(self.scorer.hate_probability_batch, focus, self.reference)
            for sgm in seg["segments"]:
                sgm["start_s"] = round(sgm["start_s"] + offset, 2)
                sgm["end_s"] = round(sgm["end_s"] + offset, 2)
            if seg["most_hateful_segment"]:
                top = max(seg["segments"], key=lambda x: x["shap"])
                seg["most_hateful_segment"] = f'{top["start_s"]}-{top["end_s"]} s'
            seg["envelope"] = _envelope(audio)
            out["segments"] = seg
            out["manner"] = self.manner(feats)
            out["graph"] = self.graph(out)
        out["summary"] = self.summary(out)
        out["seconds"] = round(time.time() - t0, 1)
        return out

    # ---------------------------------------------------------- graph and text
    @staticmethod
    def graph(r):
        nodes, edges = [], []
        segs = r["segments"]["segments"]
        for i, s in enumerate(segs):
            nodes.append({"id": f"seg{i}", "type": "audio_segment", "label": f'{s["start_s"]}-{s["end_s"]} s',
                          "attribution": s["shap"], "harmful_signal": s["shap"] > 0.05})
            if i:
                edges.append({"source": f"seg{i - 1}", "target": f"seg{i}", "relation": "temporal"})
        if r.get("manner"):
            nodes.append({"id": "acoustic", "type": "acoustic_features", "label": "pitch / energy / tempo",
                          "score": r["manner"]["hate_probability"],
                          "harmful_signal": r["manner"]["hate_probability"] >= 0.5})
            edges += [{"source": n["id"], "target": "acoustic", "relation": "co-occurrence"}
                      for n in nodes if n["type"] == "audio_segment"]
        tr = r.get("transcript")
        if tr and tr.get("text"):
            ts = tr.get("text_score")
            nodes.append({"id": "transcript", "type": "transcript", "label": tr["text"][:60],
                          "score": ts["hate_probability"] if ts else None,
                          "harmful_signal": bool(ts and ts["label"] == "Hate")})
            edges += [{"source": n["id"], "target": "transcript", "relation": "co-occurrence"}
                      for n in nodes if n["type"] == "audio_segment"]
        return {"nodes": nodes, "edges": edges}

    @staticmethod
    def summary(r):
        d = r["decision"]
        lines = [f'Verdict: {d["verdict"]} (audio hate score {d["score"]:.0%}; Review from '
                 f'{d["thresholds"]["review"]:.0%}, Harmful from {d["thresholds"]["harmful"]:.0%}).']
        if not r["speech_check"]["speech_detected"]:
            lines.append("No speech was detected, so the score is not reliable.")
            return " ".join(lines)
        if d["policy_clause"]:
            lines.append(f'Policy clause: {d["policy_clause"]["id"]} {d["policy_clause"].get("name", "")}.')
        seg = r.get("segments")
        if seg and seg["most_hateful_segment"] and max(x["shap"] for x in seg["segments"]) > 0.02:
            lines.append(f'The part of the clip that pushed the score up most is {seg["most_hateful_segment"]}.')
        tl = r.get("timeline")
        if tl:
            lines.append(f'Over time the hate score is {tl["trend"]}; it peaks at '
                         f'{tl["peak_window"]["start_s"]}-{tl["peak_window"]["end_s"]} s.')
        m = r.get("manner")
        if m:
            up = [f["name"].split(" (")[0] for f in m["features"] if f["shap"] > 0.01][:2]
            if up:
                lines.append("In how it sounds, " + " and ".join(up) + " point toward hateful speech.")
        tr = r.get("transcript")
        if tr and tr.get("text_score"):
            lines.append(f'The transcript of the speech scores {tr["text_score"]["hate_probability"]:.0%} on the text model.')
        return " ".join(lines)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python audio/audio_explain.py <audio file>")
    from video_inference import decode_audio
    res = AudioModerator().analyze(decode_audio(sys.argv[1]))
    res.get("segments", {}).pop("envelope", None)
    print(json.dumps(res, indent=2))
