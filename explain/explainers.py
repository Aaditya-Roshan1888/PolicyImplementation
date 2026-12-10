"""Explanations for every modality: why did a model give this hate score?

  text   SHAP (partition explainer) over the words: how much each word pushed
         the hate probability up (+) or down (-). The values add up to
         (score - score of empty text).
  image  Grad-CAM on the CLIP vision transformer: which image patches the
         image classifier (or the meme fusion net) relied on for "hate".
  meme   Grad-CAM for the picture + SHAP over the caption words, both
         computed through the meme fusion network.
  audio  Kernel SHAP over time segments of the clip (a missing segment is
         replaced by silence): how much each part of the clip pushed the
         hate probability up or down.
  combined  Exact split of the combined score into per-modality parts.
"""

import base64
import io

import numpy as np
import torch
from PIL import Image

# ------------------------------------------------------------------ text (SHAP)


class TextShap:
    """SHAP word attributions for any function list[str] -> hate probabilities."""

    def __init__(self, predict, max_evals=300):
        import shap
        self.predict = predict
        self.max_evals = max_evals
        masker = shap.maskers.Text(r"\W+", mask_token=" ", collapse_mask_token=True)
        self.explainer = shap.Explainer(self._f, masker, algorithm="partition")

    def _f(self, texts):
        return np.asarray(self.predict([str(t) for t in texts]), dtype=float)

    def explain(self, text):
        if not text or not text.strip():
            return None
        sv = self.explainer([text], max_evals=self.max_evals, silent=True)
        words = [{"token": tok, "value": float(v)} for tok, v in zip(sv.data[0], sv.values[0])]
        top = sorted((w for w in words if w["token"].strip()), key=lambda w: -w["value"])[:5]
        return {
            "method": "SHAP (partition explainer over words)",
            "base_value": float(sv.base_values[0]),
            "words": words,
            "top_hate_words": [w["token"].strip() for w in top if w["value"] > 0],
        }


# ------------------------------------------------------------------ image (Grad-CAM on CLIP)


def clip_gradcam(memes, image, target="image", text=None, layer=-2):
    """Grad-CAM over CLIP ViT patch tokens.

    target "image": the image logistic-regression head.
    target "meme" : the meme fusion net, with the caption held fixed.
    Returns (heat[gh, gw] in 0..1, crop box in original image pixels).
    """
    clip = memes.clip
    model = clip.model
    inputs = clip.processor(images=[image], return_tensors="pt").to(clip.device)
    with torch.enable_grad():
        out = model.vision_model(pixel_values=inputs["pixel_values"], output_hidden_states=True)
        acts = out.hidden_states[layer]          # (1, 1 + patches, d)
        acts.retain_grad()
        emb = model.visual_projection(out.pooler_output)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        if target == "image":
            w = torch.tensor(memes.image_clf.coef_[0], dtype=emb.dtype)
            logit = (emb[0] * w).sum() + float(memes.image_clf.intercept_[0])
        else:
            t_vec = torch.tensor(memes.text_vec([text]), dtype=emb.dtype)
            logit = torch.stack([n(emb, t_vec)[0] for n in memes.fusion]).mean()
        model.zero_grad()
        logit.backward()
    grads, a = acts.grad[0, 1:], acts.detach()[0, 1:]
    cam = torch.relu((grads * a).sum(-1)).numpy()
    side = int(round(len(cam) ** 0.5))
    cam = cam.reshape(side, side)
    cam = cam / cam.max() if cam.max() > 0 else cam
    # CLIP resizes the short side to 224 and takes the centre square: map back.
    w_img, h_img = image.size
    s = min(w_img, h_img)
    box = ((w_img - s) // 2, (h_img - s) // 2, (w_img - s) // 2 + s, (h_img - s) // 2 + s)
    return cam, box


def heatmap_png(image, cam, box, max_side=480):
    """Overlay the heat map on the image; returns a data: URL for the web page."""
    import matplotlib
    matplotlib.use("Agg")

    img = image.convert("RGB")
    scale = max_side / max(img.size)
    if scale < 1:
        img = img.resize((int(img.width * scale), int(img.height * scale)))
        box = tuple(int(v * scale) for v in box)
    size = (box[2] - box[0], box[3] - box[1])
    heat = Image.fromarray(np.uint8(cam * 255)).resize(size, Image.BICUBIC)
    colored = (matplotlib.colormaps["jet"](np.asarray(heat) / 255.0)[..., :3] * 255).astype(np.uint8)
    alpha = (np.asarray(heat, dtype=np.float32) / 255.0)[..., None] * 0.55
    region = np.asarray(img.crop(box), dtype=np.float32)
    blended = (region * (1 - alpha) + colored * alpha).astype(np.uint8)
    out = img.copy()
    out.paste(Image.fromarray(blended), box[:2])
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def explain_image(memes, image, target="image", text=None):
    cam, box = clip_gradcam(memes, image, target=target, text=text)
    gh, gw = np.unravel_index(cam.argmax(), cam.shape)
    vert = ["top", "middle", "bottom"][min(2, gh * 3 // cam.shape[0])]
    horiz = ["left", "centre", "right"][min(2, gw * 3 // cam.shape[1])]
    return {
        "method": "Grad-CAM on CLIP ViT patch tokens" + (" through the meme fusion net" if target == "meme" else ""),
        "heatmap": heatmap_png(image, cam, box),
        "hottest_region": f"{vert} {horiz}",
    }


# ------------------------------------------------------------------ audio (SHAP over time segments)


def _envelope(audio, points=240):
    """Loudness curve (RMS) for drawing the waveform on the page."""
    chunks = np.array_split(np.abs(audio), points)
    env = np.array([float(np.sqrt(np.mean(c ** 2))) if len(c) else 0.0 for c in chunks])
    return (env / env.max()).round(3).tolist() if env.max() > 0 else env.tolist()


def explain_audio(hate_probability_batch, audio, reference, sr=16000, nsamples=64, seed=0):
    """Kernel SHAP where the "features" are time segments of the clip.

    A segment that is "absent" is replaced by the same stretch of a neutral
    reference recording (ordinary non-hateful speech, see
    audio/make_reference.py). Silence cannot be used: the model never saw
    silence in training and scores it as ~90% hate. Each segment's SHAP value
    is its share of (score of this clip - score of neutral speech):
    positive = that part of the clip pushed the hate probability up.
    """
    import shap

    dur = len(audio) / sr
    n = int(np.clip(round(dur / 1.0), 3, 10))         # ~1 s per segment, 3 to 10 segments
    edges = np.linspace(0, len(audio), n + 1).astype(int)
    ref = np.resize(reference, len(audio)).astype(np.float32)   # tile / crop to the clip length
    # match loudness so a swapped-in segment is not louder or quieter
    ref *= (np.sqrt(np.mean(audio ** 2)) + 1e-8) / (np.sqrt(np.mean(ref ** 2)) + 1e-8)
    cache = {}

    def f(masks):
        keys = [tuple(int(v) for v in z) for z in np.atleast_2d(masks)]
        todo = [k for k in dict.fromkeys(keys) if k not in cache]
        clips = []
        for key in todo:
            a = audio.copy()
            for i, keep in enumerate(key):
                if not keep:
                    a[edges[i]:edges[i + 1]] = ref[edges[i]:edges[i + 1]]
            clips.append(a)
        for key, p in zip(todo, hate_probability_batch(clips) if clips else []):
            cache[key] = p
        return np.array([cache[k] for k in keys])

    np.random.seed(seed)
    explainer = shap.KernelExplainer(f, np.zeros((1, n)))
    values = explainer.shap_values(np.ones((1, n)), nsamples=min(nsamples, 2 ** n), silent=True)
    values = np.asarray(values).reshape(-1)[:n]
    segs = [{"start_s": round(edges[i] / sr, 2), "end_s": round(edges[i + 1] / sr, 2),
             "shap": float(values[i])} for i in range(n)]
    top = max(segs, key=lambda s_: s_["shap"])
    return {
        "method": "Kernel SHAP over time segments (missing segment = neutral reference speech)",
        "full_clip_probability": float(f(np.ones((1, n)))[0]),
        "reference_probability": float(explainer.expected_value),
        "segments": segs,
        "most_hateful_segment": f'{top["start_s"]}-{top["end_s"]} s' if top["shap"] > 0 else None,
        "model_calls": len(cache),
        "envelope": _envelope(audio),
    }


# ------------------------------------------------------------------ combined score


def explain_combined(scores, weights, max_blend):
    """Splits combined = (1-a)*weighted_mean + a*max into one part per modality."""
    scores = {m: p for m, p in scores.items() if p is not None}
    if not scores:
        return None
    w = {m: weights.get(m.removeprefix("video_"), 0.1) for m in scores}
    total = sum(w.values())
    top = max(scores, key=scores.get)
    parts = {m: (1 - max_blend) * w[m] * p / total + (max_blend * p if m == top else 0.0)
             for m, p in scores.items()}
    return {"method": "exact split of the combined score",
            "contributions": {m: float(v) for m, v in sorted(parts.items(), key=lambda kv: -kv[1])}}
