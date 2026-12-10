"""Text, image and meme (text + image) hate scoring.

Loads CLIP and the three trained heads once, then scores:

    from memes.meme_inference import MemeScorer
    s = MemeScorer()
    s.score_text("some caption")                 # text only
    s.score_image("meme.png")                    # image; caption is read with OCR
    s.score_image("meme.png", text="caption")    # image + known caption

Command line:
    python memes/meme_inference.py path/to/meme.png ["optional caption"]
    python memes/meme_inference.py --text "some sentence"
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_features import ClipEmbedder  # noqa: E402
from memes_common import CHECKPOINT_DIR, clip_tag, trained_clip  # noqa: E402
from train_memes import FusionNet  # noqa: E402


def _l2(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)


class OCR:
    """Reads the words printed on an image (lazy-loaded, RapidOCR)."""

    _engine = None

    @classmethod
    def read(cls, image):
        if cls._engine is None:
            from rapidocr import RapidOCR
            cls._engine = RapidOCR()
        arr = np.asarray(image.convert("RGB"))
        result = cls._engine(arr)
        return " ".join(result.txts or ()).strip().lower()


class MemeScorer:
    def __init__(self, model_name=None):
        model_name = model_name or trained_clip()
        ckpt = CHECKPOINT_DIR / clip_tag(model_name)
        if not (ckpt / "meme_fusion.pt").exists():
            raise FileNotFoundError(f"No trained classifiers in {ckpt}. Run memes/train_memes.py first.")
        self.clip = ClipEmbedder(model_name)
        self.text_clf = joblib.load(ckpt / "text_logreg.joblib")
        self.image_clf = joblib.load(ckpt / "image_logreg.joblib")
        saved = torch.load(ckpt / "meme_fusion.pt", map_location="cpu")
        self.fusion = []
        for state in saved["states"]:
            net = FusionNet(saved["dim_in"])
            net.load_state_dict(state)
            self.fusion.append(net.eval())
        self.thresholds = json.loads((ckpt / "thresholds.json").read_text())

    # -- vectors
    def text_vec(self, texts):
        return _l2(self.clip.texts(texts))

    def image_vec(self, images):
        return _l2(self.clip.images(images))

    # -- probabilities (batched, used by the video module too)
    def text_probs(self, t_vec):
        return self.text_clf.predict_proba(t_vec)[:, 1]

    def image_probs(self, i_vec):
        return self.image_clf.predict_proba(i_vec)[:, 1]

    @torch.no_grad()
    def meme_probs(self, i_vec, t_vec):
        i, t = torch.tensor(i_vec, dtype=torch.float32), torch.tensor(t_vec, dtype=torch.float32)
        return np.mean([torch.sigmoid(n(i, t)).numpy() for n in self.fusion], axis=0)

    def _entry(self, modality, p):
        t = self.thresholds.get(modality, 0.5)
        return {"hate_probability": float(p), "threshold": t,
                "label": "Hate" if p >= t else "Non Hate"}

    # -- public API
    def score_text(self, text):
        p = self.text_probs(self.text_vec([text]))[0]
        return {"text": self._entry("text", p)}

    def score_image(self, image, text=None):
        """image: path or PIL image. text: caption; read with OCR when None."""
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        image = image.convert("RGB")
        ocr_used = text is None
        if ocr_used:
            text = OCR.read(image)
        i_vec = self.image_vec([image])
        out = {"image": self._entry("image", self.image_probs(i_vec)[0]),
               "extracted_text": text, "text_from_ocr": ocr_used}
        if text:
            t_vec = self.text_vec([text])
            out["text"] = self._entry("text", self.text_probs(t_vec)[0])
            out["meme"] = self._entry("meme", self.meme_probs(i_vec, t_vec)[0])
        return out


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    scorer = MemeScorer()
    if args[0] == "--text":
        print(json.dumps(scorer.score_text(" ".join(args[1:])), indent=2))
    else:
        print(json.dumps(scorer.score_image(args[0], args[1] if len(args) > 1 else None), indent=2))
