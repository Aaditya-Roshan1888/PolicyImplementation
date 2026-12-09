
from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\Users\Dell\OneDrive\Documents\AudioHate-DB")

csv_path = ROOT / "Metadata.csv"

df = pd.read_csv(csv_path)

print("\n========== DATASET METADATA ==========")

print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nFIRST 10 ROWS:")
print(df.head(10).to_string())

print("\nDATA TYPES:")
print(df.dtypes)

print("\nUNIQUE VALUES IN EACH COLUMN:")

for column in df.columns:
    print(f"\n{column}")
    print(df[column].value_counts(dropna=False).head(20))

print("\n========== AUDIO FOLDERS ==========")

raw = ROOT / "AudioHate-DB" / "Raw Data"

if raw.exists():
    for folder in raw.iterdir():
        if folder.is_dir():
            files = list(folder.glob("*.wav"))
            print(folder.name, ":", len(files), "audio files")
else:
    print("Raw Data folder not found:", raw)

print("\n========== COMPLETE ==========")
