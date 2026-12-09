
from pathlib import Path

DATASET = Path(r"C:\Users\Dell\OneDrive\Documents\AudioHate-DB")

print("Dataset exists:", DATASET.exists())

if not DATASET.exists():
    raise FileNotFoundError("Dataset folder not found!")

print("\nFOLDER CONTENTS:")

for item in DATASET.iterdir():
    print("[DIR]" if item.is_dir() else "[FILE]", item.name)

extensions = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}

audio_files = [
    p for p in DATASET.rglob("*")
    if p.is_file() and p.suffix.lower() in extensions
]

print("\nTOTAL AUDIO FILES:", len(audio_files))

print("\nFIRST 30 AUDIO FILES:")
for file in audio_files[:30]:
    print(file.relative_to(DATASET))

print("\nMETADATA FILES:")

for file in DATASET.rglob("*"):
    if file.is_file() and file.suffix.lower() in {
        ".csv", ".json", ".jsonl", ".xlsx", ".tsv"
    }:
        print(file.relative_to(DATASET))
