"""Video module: split a video into its parts and reuse the other modules.

    video file
      |-- audio track ---------> AudioScorer (wav2vec2)       -> audio score
      |        '--------------> Whisper speech-to-text ------> transcript
      |-- sampled frames ------> MemeScorer.image (CLIP)      -> visual score
      |        '--------------> OCR (on-screen words) -------> on-screen text
      '-- transcript + on-screen text -> MemeScorer.text      -> text score
          frames + that text -> MemeScorer.meme (fusion)      -> meme score

Decoding uses PyAV, which ships its own FFmpeg, so nothing extra to install.

    python video/video_inference.py path/to/clip.mp4
"""

import json
import sys
from pathlib import Path

import av
import librosa
import numpy as np
import torch

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "audio"))
sys.path.insert(0, str(PROJECT_DIR / "memes"))

SAMPLE_RATE = 16000


# ------------------------------------------------------------------ decoding
def decode_audio(path, sr=SAMPLE_RATE):
    """Any audio or video file -> mono float32 at 16 kHz (None if no audio)."""
    with av.open(str(path)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            return None
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sr)
        chunks = []
        for frame in container.decode(stream):
            for f in resampler.resample(frame):
                chunks.append(f.to_ndarray().reshape(-1))
        for f in resampler.resample(None):
            chunks.append(f.to_ndarray().reshape(-1))
    if not chunks:
        return None
    audio = np.concatenate(chunks).astype(np.float32)
    trimmed, _ = librosa.effects.trim(audio, top_db=30)  # same as training
    return trimmed if len(trimmed) > sr // 4 else audio


def sample_frames(path, every_seconds=2.0, max_frames=12):
    """Evenly spaced frames as (time_s, PIL image)."""
    with av.open(str(path)) as container:
        stream = next((s for s in container.streams if s.type == "video"), None)
        if stream is None:
            return []
        duration = (float(container.duration) / av.time_base) if container.duration else None
        if duration:
            n = int(min(max_frames, max(1, duration // every_seconds)))
            targets = list(np.linspace(0, max(duration - 0.1, 0), n + 2)[1:-1]) if n > 1 else [duration / 2]
        else:
            targets = [i * every_seconds for i in range(max_frames)]
        frames, k = [], 0
        for frame in container.decode(stream):
            if frame.time is None or k >= len(targets):
                if k >= len(targets):
                    break
                continue
            if frame.time >= targets[k]:
                frames.append((round(float(frame.time), 2), frame.to_image()))
                k += 1
        if not frames:  # very short clip: take the first frame
            container.seek(0)
            for frame in container.decode(stream):
                frames.append((0.0, frame.to_image()))
                break
    return frames


# ------------------------------------------------------------------ speech to text
class Transcriber:
    """Whisper speech-to-text (downloaded on first use, ~290 MB).

    Transcribes in English: the project's text models are English, and
    AudioHate-DB is English speech with Bangladeshi accents, which makes
    Whisper's automatic language guess unreliable (it wavers between English
    and Hindi), so the language is fixed to English instead of guessed."""

    def __init__(self, model_name="openai/whisper-base"):
        from transformers import pipeline
        from transformers.models.whisper.tokenization_whisper import LANGUAGES
        self.asr = pipeline("automatic-speech-recognition", model=model_name, device="cpu")
        tok = self.asr.tokenizer
        self.lang_codes = list(LANGUAGES)
        self.lang_ids = torch.tensor([tok.convert_tokens_to_ids(f"<|{c}|>") for c in self.lang_codes])
        self.sot = tok.convert_tokens_to_ids("<|startoftranscript|>")

    @torch.no_grad()
    def language(self, audio):
        feats = self.asr.feature_extractor(audio[:SAMPLE_RATE * 30], sampling_rate=SAMPLE_RATE,
                                           return_tensors="pt").input_features
        logits = self.asr.model(input_features=feats, decoder_input_ids=torch.tensor([[self.sot]])).logits[0, -1]
        probs = torch.softmax(logits[self.lang_ids], -1)
        best = int(probs.argmax())
        return self.lang_codes[best], float(probs[best]), float(probs[self.lang_codes.index("en")])

    def __call__(self, audio):
        out = self.asr({"raw": audio, "sampling_rate": SAMPLE_RATE},
                       chunk_length_s=30, return_timestamps=False,
                       generate_kwargs={"task": "transcribe", "language": "en"})
        return {"text": out["text"].strip()}


def top_k_mean(values, k=3):
    v = np.sort(np.asarray(values, dtype=float))[::-1]
    return float(v[:k].mean()) if len(v) else None


def _dedupe(texts):
    seen, out = set(), []
    for t in texts:
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out


# ------------------------------------------------------------------ main class
class VideoScorer:
    def __init__(self, meme_scorer=None, audio_scorer=None, transcriber=None,
                 use_asr=True, use_ocr=True, text_scorer=None):
        from meme_inference import MemeScorer
        self.memes = meme_scorer or MemeScorer()
        self.audio = audio_scorer
        if self.audio is None:
            from audio_inference import AudioScorer
            self.audio = AudioScorer()
        self.transcriber = transcriber
        self.text_scorer = text_scorer  # English text model; falls back to CLIP text head
        self.use_asr, self.use_ocr = use_asr, use_ocr

    def _get_transcriber(self):
        if self.transcriber is None:
            self.transcriber = Transcriber()
        return self.transcriber

    def score(self, path, every_seconds=2.0, max_frames=12, max_ocr_frames=6):
        from audio_inference import acoustic_features
        from meme_inference import OCR

        result = {"modality": "video", "notes": []}

        # ---- audio track
        audio = decode_audio(path)
        transcript = ""
        if audio is not None and len(audio) > SAMPLE_RATE // 2:
            p = self.audio.hate_probability(audio)
            result["audio"] = {"hate_probability": p, "threshold": 0.5,
                               "label": "Hate" if p >= 0.5 else "Non Hate",
                               "acoustic_features": acoustic_features(audio)}
            if self.use_asr:
                try:
                    asr = self._get_transcriber()(audio)
                    result["speech"] = asr
                    transcript = asr["text"]
                except Exception as e:  # noqa: BLE001 - keep going without ASR
                    result["notes"].append(f"speech-to-text skipped: {e}")
        else:
            result["notes"].append("no audio track")
        result["transcript"] = result.get("speech", {}).get("text", "")

        # ---- frames
        frames = sample_frames(path, every_seconds, max_frames)
        if not frames:
            result["notes"].append("no video frames")
            return result
        images = [img.convert("RGB") for _, img in frames]
        i_vec = self.memes.image_vec(images)
        frame_img_p = self.memes.image_probs(i_vec)

        ocr_texts = [""] * len(frames)
        if self.use_ocr:
            step = max(1, len(frames) // max_ocr_frames)
            for j in range(0, len(frames), step):
                ocr_texts[j] = OCR.read(images[j])
        on_screen = " ".join(_dedupe(ocr_texts))
        result["on_screen_text"] = on_screen

        full_text = " ".join(t for t in [on_screen, transcript] if t).strip()
        frame_meme_p = [None] * len(frames)
        if full_text:
            if self.text_scorer is not None:
                result["text"] = self.text_scorer.score(full_text)
            else:
                p = float(self.memes.text_probs(self.memes.text_vec([full_text]))[0])
                result["text"] = self.memes._entry("text", p)
            # each frame paired with its own on-screen words, else the whole text
            per_frame_text = [t or full_text for t in ocr_texts]
            frame_meme_p = self.memes.meme_probs(i_vec, self.memes.text_vec(per_frame_text)).tolist()
            result["meme"] = self.memes._entry("meme", top_k_mean(frame_meme_p))

        result["image"] = self.memes._entry("image", top_k_mean(frame_img_p))
        result["frames"] = [
            {"time_s": t, "image_hate_probability": float(pi),
             "meme_hate_probability": (float(pm) if pm is not None else None),
             "ocr_text": o}
            for (t, _), pi, pm, o in zip(frames, frame_img_p, frame_meme_p, ocr_texts)
        ]
        return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python video/video_inference.py <video file>")
    print(json.dumps(VideoScorer().score(sys.argv[1]), indent=2))
