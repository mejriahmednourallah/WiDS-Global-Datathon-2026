import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(r"c:\Users\DELL\OneDrive - Ministere de l'Enseignement Superieur et de la Recherche Scientifique\Desktop\Kaggle comp\data")

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
meta = pd.read_csv(DATA_DIR / "metaData.csv")

print("=== TRAIN ===")
print(f"Shape: {train.shape}")
print(f"Event distribution:\n{train['event'].value_counts()}")
print(f"\nHit times (event=1):\n{train.loc[train.event==1, 'time_to_hit_hours'].describe().round(2)}")
print(f"\nCensored times (event=0):\n{train.loc[train.event==0, 'time_to_hit_hours'].describe().round(2)}")
print(f"\nMissing values: {train.isnull().sum().sum()}")

print("\n=== TEST ===")
print(f"Shape: {test.shape}")
print(f"Missing values: {test.isnull().sum().sum()}")

print("\n=== SAMPLE SUBMISSION ===")
print(f"Shape: {sample.shape}")
print(f"Columns: {list(sample.columns)}")
print(sample.head(3))

print("\n=== META DATA ===")
print(f"Rows: {len(meta)}")
print(meta[['column', 'category']].to_string())

# Check feature alignment between train and test
train_cols = set(train.columns)
test_cols = set(test.columns)
print("\n=== ALIGNMENT ===")
print(f"In train but not test: {train_cols - test_cols}")
print(f"In test but not train: {test_cols - train_cols}")
