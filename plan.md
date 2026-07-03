# Wildfire Evacuation Zone Prediction — Competition Plan

## Competition Summary

| Aspect | Detail |
|---|---|
| **Problem Type** | Survival analysis with right-censoring |
| **Output** | 4 probabilities: `prob_12h`, `prob_24h`, `prob_48h`, `prob_72h` |
| **Train Size** | 221 rows (69 hits / 152 censored) |
| **Test Size** | 95 rows |
| **Features** | 34 features from first 5 hours after initial perimeter detection |
| **Metric (likely)** | Log-loss or Brier score (probability predictions) |
| **Key Challenge** | Small N, censored data, monotonic probability outputs |

---

## Phase 1: Setup & EDA

### 1.1 Load & Inspect Data
- Load `train.csv`, `test.csv`, `metaData.csv`, `sample_submission.csv`
- Verify shapes, dtypes, column alignment between train and test
- Check for missing values

### 1.2 Target Analysis
- Distribution of `event` (hit vs censored)
- Distribution of `time_to_hit_hours` (overall + stratified by event)
- Censoring rate: 152/221 ≈ 69% censored — significant!
- Check if censoring times cluster at 72h (administrative censoring)

### 1.3 Feature Distributions
- Histograms/KDEs for all 34 features
- Boxplots by `event` to spot discriminative features
- Correlation matrix (Spearman + Pearson)
- Identify highly correlated feature pairs (potential redundancy)

### 1.4 Survival Curves (Kaplan-Meier)
- Overall KM curve
- KM curves stratified by:
  - `event_start_month` (seasonal effects)
  - `low_temporal_resolution_0_5h` (data quality)
  - Binned `dist_min_ci_0_5h`, `closing_speed_m_per_h`, `area_first_ha`

### 1.5 Feature-Target Relationships
- For each numeric feature: correlation with `event` and `time_to_hit_hours`
- Rank features by univariate predictive power
- Identify non-linear relationships

---

## Phase 2: Feature Engineering

### 2.1 Temporal Feature Encoding
- `event_start_hour` → cyclic encoding: `sin(2π·h/24)`, `cos(2π·h/24)`
- `event_start_month` → cyclic encoding: `sin(2π·m/12)`, `cos(2π·m/12)`
- `event_start_dayofweek` → cyclic encoding optional (period 7)

### 2.2 Interaction Features
- `closing_speed × alignment_abs` — "effective closing speed"
- `area_growth_rate × dist_min` — growth vs proximity interaction
- `radial_growth_rate × alignment_abs` — directional growth
- `dist_min × dist_change` — proximity + trend interaction

### 2.3 Low-Resolution Handling
- `low_temporal_resolution_0_5h` flag:
  - Option A: Use as stratification variable
  - Option B: Impute noisy features when flag=1 using median/MICE
  - Option C: Add interaction terms with this flag

### 2.4 Normalization / Transformation
- Log-transform: `area_first_ha`, `area_growth_abs_0_5h`, `centroid_displacement_m`
- Already have `log1p_*` versions — consider using these directly
- StandardScaler for distance-based features
- RobustScaler alternative given potential outliers

### 2.5 Feature Selection
- Given N=221, target 10–15 features to avoid overfitting
- Methods:
  - L1-regularized Cox (Lasso)
  - RFE with Random Survival Forest
  - Mutual information with event indicator
- Keep `low_temporal_resolution_0_5h` as stratification/flag

---

## Phase 3: Modeling Strategy

### 3.1 Model Candidates

| # | Model | Strengths | Weaknesses |
|---|---|---|---|
| 1 | **Cox PH (ElasticNet)** | Interpretable, native censoring, small N friendly | Linear, proportional hazards assumption |
| 2 | **Random Survival Forest** | Non-linear, interactions, robust | Can overfit with small N |
| 3 | **Gradient Boosting (Cox)** | Strong predictive power, handles non-linearity | Needs careful tuning, more params |
| 4 | **DeepSurv / Cox-NNET** | Flexible, learns complex patterns | Small N risk, needs regularization |
| 5 | **DeepHit (discrete-time)** | Direct probability output, no PH assumption | Most complex, hardest to tune |
| 6 | **Multi-task MLP** | Jointly learns 4 horizons | Needs custom survival loss |

### 3.2 Recommended Progression
1. **Start with Cox PH + Ridge penalty** (simplest, most robust for N=221)
2. **Add Random Survival Forest** (scikit-survival or pycox)
3. **Add Gradient Boosting** (XGBoost `objective="survival:cox"` or LightGBM)
4. **Try DeepSurv** only if above models show promise and time permits

### 3.3 Probability Extraction

From survival function $S(t)$ to probabilities:
$$P(\text{hit by } h) = 1 - S(h)$$

- **Cox PH**: $S(t) = S_0(t)^{\exp(\beta X)}$, estimate $S_0(t)$ via Breslow estimator
- **RSF**: Direct cumulative hazard → survival function
- **GBM**: Same as Cox, baseline from training data
- **DeepHit**: Direct discrete probability mass function output

### 3.4 Discrete-Time Formulation
For models that don't natively handle continuous time:
- Discretize into intervals: [0,12], (12,24], (24,48], (48,72]
- Use conditional probabilities: $P(\text{hit in }(a,b] \mid \text{not hit by }a)$

---

## Phase 4: Validation Strategy

### 4.1 Cross-Validation
- **Stratified K-Fold** (k=5), stratifying on `event`
- Given N=221, 5 folds → ~44 per fold, ~14 events per fold
- Consider **Repeated Stratified K-Fold** (5×2) for more stable estimates

### 4.2 Metrics
| Metric | Description |
|---|---|
| **C-index (Harrell's)** | Rank correlation, handles censoring |
| **Time-dependent Brier Score** | Calibration + discrimination at each horizon |
| **Time-dependent AUC** | Discrimination at each horizon |
| **Integrated Brier Score (IBS)** | Overall calibration across time |
| **Log-loss** (per horizon) | Direct probability quality (submission metric likely) |

### 4.3 Calibration Check
- Reliability diagrams per horizon
- If miscalibrated → Platt scaling or isotonic regression

---

## Phase 5: Ensembling & Post-processing

### 5.1 Ensembling
- Simple average of probabilities across models
- Weighted average by CV performance
- Stacking with a meta-learner (logistic regression)

### 5.2 Monotonicity Enforcement
Probabilities MUST satisfy:
$$prob\_12h \leq prob\_24h \leq prob\_48h \leq prob\_72h$$

If violated, apply **isotonic regression** or simple clip-and-sort:
```python
for i in range(3):
    prob[:, i+1] = np.maximum(prob[:, i+1], prob[:, i])
```

### 5.3 Final Submission
- Format: `event_id`, `prob_12h`, `prob_24h`, `prob_48h`, `prob_72h`
- Clip to [0, 1]
- Verify monotonicity
- Match `sample_submission.csv` schema exactly

---

## Phase 6: Iteration & Refinement

### 6.1 What to Try If Performance Is Poor
- Feature engineering: add ratios, polynomial features
- Different censoring weight schemes
- Pseudo-observations approach (Aalen-Johansen)
- Competing risks framework if applicable

### 6.2 What to Try If Overfitting
- Stronger regularization
- Fewer features (top 8–10)
- Simpler models
- Data augmentation (not obvious here)

---

## Critical Pitfalls ⚠️

1. **DO NOT** treat `time_to_hit_hours` as regression target for censored cases
2. **DO NOT** ignore the 69% censoring rate — standard regression will be badly biased
3. **MUST** enforce monotonicity: $P(12h) \leq P(24h) \leq P(48h) \leq P(72h)$
4. **MUST** use proper survival metrics (c-index, Brier), not just accuracy/AUC
5. **BEWARE** of overfitting with only 221 samples and 34 features
6. **CHECK** that test set features are computed identically to train
7. **VERIFY** no temporal leakage (features are pre-computed from first 5h, so should be safe)

---

## Data Download Instructions

### Option A: Kaggle API (Recommended)
```bash
# Install Kaggle CLI
pip install kaggle

# Place kaggle.json in ~/.kaggle/ (download from Kaggle → Settings → API → Create New Token)

# Download competition data
kaggle competitions download -c <competition-slug> -p ./data

# Unzip
unzip ./data/*.zip -d ./data/
```

### Option B: Manual Download
Download `train.csv`, `test.csv`, `metaData.csv`, `sample_submission.csv` from the competition's Data tab and place in `./data/`.

---

## File Structure

```
Kaggle comp/
├── plan.md              # This file
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── metaData.csv
│   └── sample_submission.csv
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_modeling_cox.ipynb
│   ├── 04_modeling_rsf.ipynb
│   ├── 05_modeling_gbm.ipynb
│   ├── 06_ensembling.ipynb
│   └── 07_submission.ipynb
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── features.py
│   ├── models.py
│   ├── survival_utils.py
│   ├── evaluation.py
│   └── submission.py
├── submissions/
│   └── submission_*.csv
└── requirements.txt
```
