import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(r"c:\Users\DELL\OneDrive - Ministere de l'Enseignement Superieur et de la Recherche Scientifique\Desktop\Kaggle comp")

files = ['submission_v4_auc.csv', 'submission_v4_avg.csv', 'submission_v2_stack.csv',
         'submission_ensemble_calibrated.csv', 'submission_ensemble_uncalibrated.csv']

for fname in files:
    fp = BASE / "submissions" / fname
    try:
        df = pd.read_csv(fp)
        print(f'=== {fname} ===')
        print(f'  Shape: {df.shape}')
        print(f'  Columns: {list(df.columns)}')
        viol = sum(1 for i in range(len(df)) for j in range(3)
                   if df.iloc[i, j+1] < df.iloc[i, j] - 1e-6)
        print(f'  Monotonicity violations: {viol}')
        c = df.columns
        print(f'  prob_12h: min={df[c[1]].min():.4f} max={df[c[1]].max():.4f}')
        print(f'  prob_72h: min={df[c[4]].min():.4f} max={df[c[4]].max():.4f}')
        print(df.head(3).to_string())
        print()
    except Exception as e:
        print(f'  ERROR {fname}: {e}')
