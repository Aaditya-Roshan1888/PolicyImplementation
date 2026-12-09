import json
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/raw/train.jsonl")

records = []

with open(DATA_PATH, "r", encoding="utf-8") as file:
    for line in file:
        records.append(json.loads(line))

df = pd.DataFrame(records)

print("Total samples:", len(df))
print(df.head())

train, temporary = train_test_split(
    df,
    test_size=0.30,
    stratify=df["label"],
    random_state=42
)

validation, test = train_test_split(
    temporary,
    test_size=0.50,
    stratify=temporary["label"],
    random_state=42
)

Path("data/splits").mkdir(
    parents=True,
    exist_ok=True
)

train.to_json(
    "data/splits/train.jsonl",
    orient="records",
    lines=True
)

validation.to_json(
    "data/splits/validation.jsonl",
    orient="records",
    lines=True
)

test.to_json(
    "data/splits/test.jsonl",
    orient="records",
    lines=True
)

print("Dataset preparation complete!")
print("Training:", len(train))
print("Validation:", len(validation))
print("Testing:", len(test))