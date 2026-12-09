
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# ==========================================
# PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

import os
DATASET_ROOT = Path(os.environ.get("AUDIOHATE_ROOT", r"C:\Users\Dell\OneDrive\Documents\AudioHate-DB"))

METADATA = DATASET_ROOT / "Metadata.csv"

RAW = DATASET_ROOT / "AudioHate-DB" / "Raw Data"

OUTPUT = ROOT / "data" / "audio"

OUTPUT.mkdir(parents=True, exist_ok=True)

# ==========================================
# READ METADATA
# ==========================================

df = pd.read_csv(METADATA)

# Remove accidental repeated header rows and invalid rows
df = df[df["Sentence ID"].astype(str).str.match(r"^s\d+$", na=False)]
df = df[df["Class"].isin(["Hate", "Non Hate"])]

print("Valid sentences:", len(df))
print(df["Class"].value_counts())

# ==========================================
# EXPAND THREE RECORDING CYCLES
# ==========================================

# Match each recording column with its division column by position.
# pandas renames repeated headers (e.g. a second "Recording ID_Cycle2"
# becomes "Recording ID_Cycle2.1"), so building the division name from the
# recording name misses the third cycle. Pairing by order avoids that.
cycle_columns = [c for c in df.columns if c.startswith("Recording ID")]
division_columns = [c for c in df.columns if c.startswith("Division")]
print("Recording columns:", cycle_columns)
print("Division columns:", division_columns)
if len(division_columns) != len(cycle_columns):
    print("WARNING: recording and division columns do not pair up; "
          "division will be blank where no match exists.")
division_for = dict(zip(cycle_columns, division_columns))

records = []

for _, row in df.iterrows():
    sentence_id = row["Sentence ID"]
    label = 1 if row["Class"] == "Hate" else 0
    category = "Hate" if label == 1 else "Non_Hate"
    folder = RAW / category
    for cycle in cycle_columns:
        recording_id = row[cycle]
        if pd.isna(recording_id):
            continue
        recording_id = str(recording_id).strip()
        audio_path = folder / f"{recording_id}.wav"
        if not audio_path.exists():
            print("MISSING:", audio_path)
            continue
        division_col = division_for.get(cycle)
        records.append({
            "sentence_id": sentence_id,
            "recording_id": recording_id,
            # Path relative to RAW so the CSVs work on any computer;
            # audio_common.resolve_audio_path joins it with the dataset root.
            "path": str(audio_path.relative_to(RAW)),
            "label": label,
            "class": row["Class"],
            "division": row[division_col] if division_col else None,
        })

# ==========================================
# CREATE DATAFRAME
# ==========================================

dataset = pd.DataFrame(records)

if dataset.empty:
    raise RuntimeError("No recordings matched metadata.")

dataset = dataset.drop_duplicates(
    subset=["recording_id"]
).reset_index(drop=True)

print("\nTOTAL MATCHED AUDIO:", len(dataset))
print("\nCLASS DISTRIBUTION:")
print(dataset["class"].value_counts())

print("\nRECORDING CHECK:")
print(dataset.head())

# ==========================================
# GROUPED TRAIN / VALIDATION / TEST SPLIT
# ==========================================
# Keep all recordings of a sentence ID in one split.
# Hate and Non Hate sentences share IDs (s1 exists in both classes),
# so each group holds one Hate and one Non Hate sentence. That is
# stricter than needed but never leaks a sentence across splits.

splitter1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.15,
    random_state=42
)

train_val_idx, test_idx = next(
    splitter1.split(
        dataset,
        groups=dataset["sentence_id"]
    )
)

train_val = dataset.iloc[train_val_idx].reset_index(drop=True)
test = dataset.iloc[test_idx].reset_index(drop=True)

splitter2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.17647,
    random_state=42
)

train_idx, val_idx = next(
    splitter2.split(
        train_val,
        groups=train_val["sentence_id"]
    )
)

train = train_val.iloc[train_idx].reset_index(drop=True)
val = train_val.iloc[val_idx].reset_index(drop=True)

# ==========================================
# VERIFY NO SENTENCE LEAKAGE
# ==========================================

train_groups = set(train["sentence_id"])
val_groups = set(val["sentence_id"])
test_groups = set(test["sentence_id"])

assert train_groups.isdisjoint(val_groups)
assert train_groups.isdisjoint(test_groups)
assert val_groups.isdisjoint(test_groups)

# ==========================================
# SAVE CSV FILES
# ==========================================

train.to_csv(OUTPUT / "train.csv", index=False)
val.to_csv(OUTPUT / "val.csv", index=False)
test.to_csv(OUTPUT / "test.csv", index=False)

dataset.to_csv(OUTPUT / "all_audio.csv", index=False)

# ==========================================
# FINAL REPORT
# ==========================================

print("\n========== DATASET SPLIT ==========")

for name, part in [
    ("TRAIN", train),
    ("VALIDATION", val),
    ("TEST", test)
]:
    print(f"\n{name}: {len(part)}")
    print(part["class"].value_counts())

print("\nSentence groups:")
print("Train:", len(train_groups))
print("Validation:", len(val_groups))
print("Test:", len(test_groups))

print("\nAll files saved to:", OUTPUT)
print("DATASET PREPARATION COMPLETE")
