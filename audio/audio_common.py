"""Shared helpers for the hate / non-hate audio classifier.

Used by train_audio.py and evaluate_audio.py.
"""

import os
import random
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import torch
from torch.utils.data import Dataset
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
)

SAMPLE_RATE = 16000

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data" / "audio"
CHECKPOINT_DIR = DATA_DIR / "audio_classifier"

LABEL2ID = {"Non Hate": 0, "Hate": 1}
ID2LABEL = {0: "Non Hate", 1: "Hate"}

# Root of the AudioHate-DB download (the folder holding Metadata.csv).
# Override with the AUDIOHATE_ROOT environment variable or --audio-root.
DEFAULT_AUDIO_ROOT = os.environ.get(
    "AUDIOHATE_ROOT",
    r"C:\Users\Dell\OneDrive\Documents\AudioHate-DB",
)


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_audio_path(row, audio_root):
    """Find the wav for a CSV row on this machine.

    The CSVs may hold absolute paths from another computer, so if the stored
    path does not exist we rebuild it from the dataset root, the class folder
    and the recording id.
    """
    stored = str(row.get("path", ""))
    if stored and os.path.isfile(stored):
        return stored

    folder = "Hate" if int(row["label"]) == 1 else "Non_Hate"
    rebuilt = Path(audio_root) / "AudioHate-DB" / "Raw Data" / folder / f"{row['recording_id']}.wav"
    if rebuilt.is_file():
        return str(rebuilt)

    # Last try: keep the part after "Raw Data" from the stored path.
    parts = PureWindowsPath(stored).parts
    if "Raw Data" in parts:
        tail = parts[parts.index("Raw Data") + 1:]
        candidate = Path(audio_root) / "AudioHate-DB" / "Raw Data" / Path(*tail)
        if candidate.is_file():
            return str(candidate)

    raise FileNotFoundError(
        f"Audio not found for {row.get('recording_id')}: tried {stored} and {rebuilt}. "
        f"Set AUDIOHATE_ROOT or --audio-root to the AudioHate-DB folder."
    )


def load_audio(path):
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    # Trim leading/trailing silence so crops land on speech.
    trimmed, _ = librosa.effects.trim(audio, top_db=30)
    if len(trimmed) > SAMPLE_RATE // 4:
        audio = trimmed
    return audio.astype(np.float32)


class AudioDataset(Dataset):
    """Reads train/val/test CSVs written by prepare_audio_dataset.py."""

    def __init__(self, csv_path, audio_root, max_seconds=8.0, train=False):
        data = pd.read_csv(csv_path)
        required = {"recording_id", "label"}
        if not required.issubset(data.columns):
            raise ValueError(f"{csv_path} must contain {required}; found {list(data.columns)}")
        data = data.dropna(subset=["label"]).reset_index(drop=True)
        data["resolved_path"] = [resolve_audio_path(r, audio_root) for _, r in data.iterrows()]
        self.data = data
        self.max_len = int(max_seconds * SAMPLE_RATE) if max_seconds else None
        self.train = train

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        row = self.data.iloc[index]
        audio = load_audio(row["resolved_path"])

        if self.max_len and len(audio) > self.max_len:
            if self.train:
                start = random.randint(0, len(audio) - self.max_len)
            else:
                start = (len(audio) - self.max_len) // 2
            audio = audio[start:start + self.max_len]

        if self.train:
            # Light augmentation: random gain and a little noise.
            audio = audio * random.uniform(0.7, 1.3)
            if random.random() < 0.3:
                audio = audio + np.random.randn(len(audio)).astype(np.float32) * 0.003

        return {"audio": audio, "label": int(row["label"])}


def make_collate(processor):
    def collate(batch):
        padded = processor(
            [item["audio"] for item in batch],
            sampling_rate=SAMPLE_RATE,
            padding=True,
            return_tensors="pt",
            return_attention_mask=True,
        )
        # wav2vec2-base was trained without attention masks: passing one
        # hurts it, so only keep the mask when the extractor asks for it.
        if not getattr(processor, "return_attention_mask", False):
            padded.pop("attention_mask", None)
        padded["labels"] = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        return padded

    return collate


@torch.no_grad()
def run_eval(model, loader, device):
    model.eval()
    preds, labels, probs = [], [], []
    for batch in loader:
        y = batch.pop("labels")
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(**batch).logits.float()
        preds.extend(logits.argmax(dim=-1).cpu().tolist())
        probs.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
        labels.extend(y.tolist())
    return metrics(labels, preds, probs)


def metrics(labels, preds, probs=None):
    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    macro_f1 = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)[2]
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    return {
        "accuracy": acc,
        "precision": p,
        "recall": r,
        "f1": f1,
        "macro_f1": macro_f1,
        "confusion_matrix": cm.tolist(),
        "auroc": roc_auc_score(labels, probs) if probs is not None else None,
    }


def print_metrics(name, m):
    print(f"\n===== {name} =====")
    print(f"Accuracy : {m['accuracy']:.4f}")
    print(f"Precision: {m['precision']:.4f}  (Hate)")
    print(f"Recall   : {m['recall']:.4f}  (Hate)")
    print(f"F1       : {m['f1']:.4f}  (Hate)")
    print(f"Macro F1 : {m['macro_f1']:.4f}")
    if m.get("auroc") is not None:
        print(f"AUROC    : {m['auroc']:.4f}")
    cm = m["confusion_matrix"]
    print("Confusion matrix (rows = true, cols = predicted) [Non Hate, Hate]:")
    print(f"  Non Hate {cm[0]}")
    print(f"  Hate     {cm[1]}")
