

from datasets import load_dataset, Audio

print("Loading dataset...")

ds = load_dataset("kcrl/Hate-Speech")

# Disable automatic audio decoding
ds = ds.cast_column("audio", Audio(decode=False))

print("\nDataset:", ds)
print("\nColumns:", ds["train"].column_names)
print("\nNumber of samples:", len(ds["train"]))

print("\nFirst 10 audio metadata entries:")

for i in range(min(10, len(ds["train"]))):
    sample = ds["train"][i]["audio"]
    print(i, sample.get("path"), 
          "Bytes:", len(sample["bytes"]) if sample.get("bytes") else None)
