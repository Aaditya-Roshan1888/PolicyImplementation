"""Acoustic "manner" model: how the speech sounds, not what is said.

The report (Ch. 5) uses librosa pitch, energy, spectral centroid and tempo as
the audio node's features ("the transcript gives content, the acoustic
features give manner"). This script:

  1. extracts those features for every AudioHate-DB train / val / test clip,
  2. trains a small, explainable classifier on them (logistic regression and
     gradient boosting; the one with the better validation AUROC is kept),
  3. stores per-class averages so a single clip can be compared with typical
     hate and non-hate speech,
  4. reports test accuracy / AUROC / F1.

At inference SHAP says which acoustic features pushed this clip toward hate.

    python audio/acoustic_model.py
Output: data/audio/acoustic_model.joblib and data/audio/acoustic_eval.json
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audio_common import DATA_DIR  # noqa: E402

FEATURES = ["pitch_mean_hz", "pitch_std_hz", "energy_mean", "energy_max",
            "spectral_centroid_mean_hz", "tempo_bpm"]
NICE = {"pitch_mean_hz": "average pitch (Hz)", "pitch_std_hz": "pitch variation (Hz)",
        "energy_mean": "average loudness", "energy_max": "peak loudness",
        "spectral_centroid_mean_hz": "brightness / sharpness (Hz)", "tempo_bpm": "speech rhythm (bpm)"}
MODEL_FILE = DATA_DIR / "acoustic_model.joblib"
FEATURE_CACHE = DATA_DIR / "acoustic_features.csv"


def _features(path):
    from audio_common import load_audio
    from audio_inference import acoustic_features
    try:
        f = acoustic_features(load_audio(path))
        return [f[k] for k in FEATURES]
    except Exception:  # noqa: BLE001 - unreadable clip
        return [np.nan] * len(FEATURES)


def build_table():
    if FEATURE_CACHE.exists():
        return pd.read_csv(FEATURE_CACHE)
    frames = []
    for split in ("train", "val", "test"):
        df = pd.read_csv(DATA_DIR / f"{split}.csv")
        df["split"] = split
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    from audio_common import resolve_audio_path, DEFAULT_AUDIO_ROOT
    paths = [str(resolve_audio_path(r, DEFAULT_AUDIO_ROOT)) for _, r in df.iterrows()]
    with Pool(4) as pool:
        feats = pool.map(_features, paths, chunksize=8)
    df[FEATURES] = np.array(feats)
    df.to_csv(FEATURE_CACHE, index=False)
    return df


def main():
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "memes"))
    from memes_common import metrics

    df = build_table().dropna(subset=FEATURES)
    part = {s: df[df.split == s] for s in ("train", "val", "test")}
    X = {s: d[FEATURES].to_numpy(float) for s, d in part.items()}
    y = {s: d["label"].to_numpy(int) for s, d in part.items()}

    candidates = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "gradient_boosting": GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                                        subsample=0.8, random_state=42),
    }
    val_auc = {}
    for name, clf in candidates.items():
        clf.fit(X["train"], y["train"])
        val_auc[name] = roc_auc_score(y["val"], clf.predict_proba(X["val"])[:, 1])
        print(f"{name}: val AUROC {val_auc[name]:.3f}")
    best = max(val_auc, key=val_auc.get)
    clf = candidates[best]
    test = metrics(y["test"], clf.predict_proba(X["test"])[:, 1])
    print(f"kept {best}: test acc {test['accuracy']:.3f} AUROC {test['auroc']:.3f} F1 {test['f1']:.3f}")

    train = part["train"]
    stats = {k: {"hate_mean": float(train[train.label == 1][k].mean()),
                 "non_hate_mean": float(train[train.label == 0][k].mean()),
                 "std": float(train[k].std())} for k in FEATURES}
    joblib.dump({"model": clf, "kind": best, "features": FEATURES,
                 "background": X["train"][np.random.default_rng(0).choice(len(X["train"]), 100, replace=False)],
                 "stats": stats}, MODEL_FILE)
    (DATA_DIR / "acoustic_eval.json").write_text(json.dumps(
        {"kept": best, "val_auroc": val_auc, "test": test, "class_means": stats}, indent=2))
    print("saved", MODEL_FILE)


if __name__ == "__main__":
    main()
