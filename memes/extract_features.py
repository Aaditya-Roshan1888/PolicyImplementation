"""Step 1 of the meme pipeline: turn every image and caption into a CLIP vector.

Running CLIP once and caching the vectors means the classifiers in
train_memes.py train in seconds instead of hours on a CPU.

    python memes/extract_features.py                      # ViT-L/14 (best, slow on CPU)
    python memes/extract_features.py --model openai/clip-vit-base-patch32   # quick

Output: data/memes/features/<model>/<split>_{img,txt,ids,labels}.npy
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from memes_common import DEFAULT_CLIP, FEATURE_DIR, clip_tag, load_split  # noqa: E402


def _as_tensor(out):
    # transformers may return a tensor or a ModelOutput depending on version
    if isinstance(out, torch.Tensor):
        return out
    for key in ("image_embeds", "text_embeds", "pooler_output"):
        if getattr(out, key, None) is not None:
            return getattr(out, key)
    return out[0]


class ClipEmbedder:
    def __init__(self, model_name=DEFAULT_CLIP, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()

    @torch.no_grad()
    def images(self, pil_images):
        inputs = self.processor(images=pil_images, return_tensors="pt").to(self.device)
        return _as_tensor(self.model.get_image_features(**inputs)).float().cpu().numpy()

    @torch.no_grad()
    def texts(self, texts):
        inputs = self.processor(text=list(texts), return_tensors="pt", padding=True,
                                truncation=True, max_length=77).to(self.device)
        return _as_tensor(self.model.get_text_features(**inputs)).float().cpu().numpy()


def extract_split(embedder, split, out_dir, batch_size):
    rows = load_split(split)
    img_feats, txt_feats = [], []
    for i in tqdm(range(0, len(rows), batch_size), desc=split):
        batch = rows[i:i + batch_size]
        pics = [Image.open(r["img_path"]).convert("RGB") for r in batch]
        img_feats.append(embedder.images(pics))
        txt_feats.append(embedder.texts([r["text"] for r in batch]))
    np.save(out_dir / f"{split}_img.npy", np.concatenate(img_feats))
    np.save(out_dir / f"{split}_txt.npy", np.concatenate(txt_feats))
    np.save(out_dir / f"{split}_ids.npy", np.array([r["id"] for r in rows]))
    np.save(out_dir / f"{split}_labels.npy", np.array([r.get("label", -1) for r in rows]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_CLIP)
    ap.add_argument("--splits", nargs="+", default=["dev", "train"])
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    out_dir = FEATURE_DIR / clip_tag(args.model)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading {args.model} ...")
    embedder = ClipEmbedder(args.model)
    for split in args.splits:
        if (out_dir / f"{split}_img.npy").exists():
            print(f"{split}: already done, skipping")
            continue
        t = time.time()
        extract_split(embedder, split, out_dir, args.batch_size)
        print(f"{split}: done in {(time.time() - t) / 60:.1f} min")
    print("Features saved to", out_dir)


if __name__ == "__main__":
    main()
