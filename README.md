# WiDS Global Datathon 2026 — Wildfire Evacuation Zone Prediction

> 🔗 **Competition**: [Kaggle — WiDS Global Datathon 2026](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26)  
> 📊 **Submissions**: [My Kaggle Submissions](https://www.kaggle.com/competitions/WiDSWorldWide_GlobalDathon26/submissions)  
> 📓 **GitHub Repo**: [github.com/mejriahmednourallah/WiDS-Global-Datathon-2026](https://github.com/mejriahmednourallah/WiDS-Global-Datathon-2026)

> **Current Best Score**: AUC **0.96144** (Public) / **0.95091** (Private)  
> Target Top 50: AUC ≥ 0.9666 (+0.0052 gap)

---

## Problem Overview

Predict the probability a wildfire reaches within 5 km of an evacuation zone centroid at 12h, 24h, 48h, and 72h horizons — using only features from the **first 5 hours** after detection.

| Key Fact | Value |
|---|---|
| Train samples | 221 (69 hits / 152 censored) |
| Test samples | 95 |
| Features | 34 base → ~70 engineered |
| Metric | AUC (ROC) |
| Challenge | Right-censored survival data, tiny N |

---

## Solution Evolution

### V1 — Baseline Ensemble
- Cox PH + RSF + XGBoost + LightGBM
- Basic feature engineering, monotonicity enforcement
- **Score**: Not submitted (baseline only)

### V2 — Stacking with Meta-Learner ✅ (Submitted)
- Proper OOF predictions for stacking
- Meta-learner: LogisticRegression on model OOFs
- Platt scaling calibration
- **Score**: AUC **0.95990** Public / **0.95091** Private

### V3 — Calibration + Pseudo-Labels (Partial)
- Feature selection per horizon (MI-based)
- 7 models: RSF, GBS, XGB, LGB, Cox, ExtraTrees, GradientBoosting
- Pseudo-label augmentation for censored data
- Per-horizon Nelder-Mead weight optimization
- **Issue**: Optimization stalls on h=72h (differential_evolution too slow)
- **Best OOF**: RSF log-loss 0.0820, LGB log-loss 0.0857

### V4 — AUC-Focused Ensemble (Buggy)
- Targeted AUC 0.9666+, per-horizon AUC optimization
- 6 models: RSF, GBS, XGB, LGB, Cox, LogisticRegression
- **Bugs Found**:
  1. `eval_auc(y_event, y_time, ...)` — args swapped, showing fake 0.5 AUC
  2. RSF survival extraction broken — all predictions 0.5
- **Score**: Not submitted

### V5 — Bug-Fixed Enhanced ✅ (Submitted)
- Fixes V4's swapped args + RSF extraction
- 7 models: RSF, GBS, XGBoost, LightGBM, Cox PH, GradientBoosting, Pseudo-labels
- Fast greedy ensemble weights (replaced slow Nelder-Mead)
  - h=12h: GBS 70%, RSF 15%, Cox 15% → AUC 0.9785
  - h=24h: GB 100% → AUC 0.9910
  - h=48h: GB 60%, RSF 30%, GBS 10% → AUC 0.9988
  - h=72h: RSF 100% → AUC 1.0000
- Platt calibration per horizon → OOF LL 0.0711
- **Score**: AUC **0.96144** Public / **0.94515** Private 🥇

---

## Key Insights

| Insight | Source |
|---|---|
| RSF dominates early horizons (82% weight at h=12h) | V3 |
| GB dominates late horizons (83% weight at h=48h) | V3 |
| Distance-based features most important: `d_5km`, `log_dist`, `ttr` | V3 feature selection |
| Pseudo-labeling censored data improves calibration | V3 |
| Per-horizon AUC optimization beats single survival model | V4 |
| Platt scaling beats isotonic regression for small N | V2 |

---

## Project Structure

```
├── plan.md                  # Full competition strategy
├── README.md                # This file
├── requirements.txt         # Python dependencies
├── data/                    # Competition data (gitignored)
│   ├── train.csv
│   ├── test.csv
│   ├── metaData.csv
│   └── sample_submission.csv
├── src/
│   ├── solution.py          # V1 — Baseline ensemble
│   ├── solution_v2.py       # V2 — Stacking ✅ (0.95990 AUC)
│   ├── solution_v3.py       # V3 — Calibration + pseudo-labels
│   ├── solution_v4.py       # V4 — AUC-focused (buggy)
│   └── solution_v5.py       # V5 — Bug-fixed enhanced
├── submissions/             # Submission CSVs (gitignored)
└── notebooks/               # EDA notebooks (planned)
```

---

## Setup

```bash
pip install -r requirements.txt
```

### Key Dependencies
- `scikit-survival`, `lifelines`, `pycox` — survival analysis
- `xgboost`, `lightgbm` — gradient boosting
- `scikit-learn`, `pandas`, `numpy` — core
- `matplotlib`, `seaborn` — visualization

---

## OOF Model Performance (V5)

| Model | AUC | Log-Loss | Notes |
|---|---|---|---|
| RSF | 0.9910 | 0.0789 | Best single model overall |
| GBS | 0.9913 | 0.1257 | Best single model overall |
| Cox PH | 0.9879 | 0.1968 | Survival-native |
| GB (sklearn) | 0.9859 | 0.1345 | Dominates h=24h (100% weight) |
| Pseudo-labels | 0.9846 | 0.1237 | RSF soft-labels for censored |
| XGBoost | 0.9788 | 0.1521 | Per-horizon AUC optimized |
| LightGBM | 0.9739 | 0.4511 | Per-horizon AUC optimized |
| **V5 Ensemble** | **0.9921** | **0.0711** | Greedy weighted + Platt calibrated |

---

## Submission History

| # | File | Score (Public) | Score (Private) | Description |
|---|---|---|---|---|
| 1 | `submission_v2_stack.csv` | 0.95990 | **0.95091** | V2 stacking ensemble |
| 2 | `submission_v4_auc.csv` | 0.94943 | 0.94433 | V4 AUC-weighted (buggy eval) |
| 3 | `submission_v5_fixed.csv` | **0.96144** 🥇 | 0.94515 | V5 greedy ensemble + Platt calibration |
