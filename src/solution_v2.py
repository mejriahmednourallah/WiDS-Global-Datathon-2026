"""
WiDS Global Datathon 2026 — V2 Advanced Solution
Strategy:
- Use PROPER OOF predictions for meta-learning (avoids overfitting)
- Avoid extreme predictions that hurt log-loss
- Stacking with held-out OOF as meta-features
- Mild Platt scaling calibration (not isotonic which overfits)
- Better weight optimization using OOF (not train) log-loss
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

from lifelines import CoxPHFitter
from lifelines.utils import concordance_index

from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import log_loss, brier_score_loss

try:
    from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sksurv.util import Surv
    HAS_SKSURV = True
except ImportError:
    HAS_SKSURV = False

import xgboost as xgb
import lightgbm as lgb
from scipy.optimize import minimize
from scipy.special import expit, logit

warnings.filterwarnings('ignore')
np.random.seed(42)

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
SUBMISSIONS_DIR = BASE_DIR / "submissions"
SUBMISSIONS_DIR.mkdir(exist_ok=True)

HORIZONS = [12, 24, 48, 72]
HORIZON_COLS = ['prob_12h', 'prob_24h', 'prob_48h', 'prob_72h']

# ─── LOAD ─────────────────────────────────────────────────────────────────────
print("="*70)
print("Loading data...")
train = pd.read_csv(DATA_DIR / "train.csv")
test  = pd.read_csv(DATA_DIR / "test.csv")
sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")
print(f"Train: {train.shape}, Test: {test.shape}")
print(f"Events: {train['event'].sum()} hits / {(train['event']==0).sum()} censored")

# ─── FEATURE ENGINEERING ──────────────────────────────────────────────────────
def engineer_features(df):
    df = df.copy()
    eps = 1e-9
    
    # Cyclic time
    df['hour_sin'] = np.sin(2*np.pi*df['event_start_hour']/24)
    df['hour_cos'] = np.cos(2*np.pi*df['event_start_hour']/24)
    df['month_sin'] = np.sin(2*np.pi*df['event_start_month']/12)
    df['month_cos'] = np.cos(2*np.pi*df['event_start_month']/12)
    df['dow_sin'] = np.sin(2*np.pi*df['event_start_dayofweek']/7)
    df['dow_cos'] = np.cos(2*np.pi*df['event_start_dayofweek']/7)
    
    # Distance features
    df['dist_min_km'] = df['dist_min_ci_0_5h'] / 1000.0
    df['log_dist_min'] = np.log1p(df['dist_min_ci_0_5h'])
    df['log_dist_min_sq'] = df['log_dist_min']**2
    
    # Time-to-reach: most important derived feature
    closing = df['closing_speed_m_per_h'].clip(0)
    df['time_to_reach_h'] = np.where(
        closing > 10,
        df['dist_min_ci_0_5h'] / (closing + eps),
        9999.0
    ).clip(0, 9999)
    df['log_time_to_reach'] = np.log1p(df['time_to_reach_h'].clip(0, 9999))
    
    # Interactions
    df['threat_score'] = df['alignment_abs'] * closing
    df['threat_normed'] = df['threat_score'] / (df['dist_min_ci_0_5h'] + eps)
    df['growth_proximity'] = df['area_growth_rate_ha_per_h'] / (df['dist_min_km'] + eps)
    df['radial_prox'] = df['radial_growth_rate_m_per_h'] / (df['dist_min_ci_0_5h'] + eps)
    df['directional_threat'] = df['radial_growth_m'] * df['alignment_abs']
    df['along_track_threat'] = df['along_track_speed'].clip(0) * df['alignment_abs']
    
    # Area features
    df['log_area'] = np.log1p(df['area_first_ha'])
    df['log_area_sq'] = df['log_area']**2
    df['area_dist_ratio'] = np.log1p(df['area_first_ha'] / (df['dist_min_ci_0_5h'] + eps))
    
    # Distance change
    df['proj_adv_normed'] = df['projected_advance_m'] / (df['dist_min_ci_0_5h'] + eps)
    df['dist_change_normed'] = df['dist_change_ci_0_5h'] / (df['dist_min_ci_0_5h'] + eps)
    df['dist_frac_closed'] = (-df['dist_change_ci_0_5h']) / (df['dist_min_ci_0_5h'] + eps)
    
    # Observation quality
    df['perimeter_density'] = df['num_perimeters_0_5h'] / (df['dt_first_last_0_5h'] + eps)
    df['high_quality'] = (df['low_temporal_resolution_0_5h'] == 0).astype(float)
    
    # Risk composite
    df['risk_composite'] = (
        df['alignment_abs'] * closing / (df['dist_min_ci_0_5h'] + eps) * 3600
        + df['radial_growth_rate_m_per_h'] / (df['dist_min_ci_0_5h'] + eps)
    )
    df['log_risk'] = np.log1p(df['risk_composite'].clip(0))
    
    # Distance bins
    for km in [5, 10, 20, 50, 100]:
        df[f'within_{km}km'] = (df['dist_min_ci_0_5h'] < km*1000).astype(float)
    
    # Expected arrival bins
    for h in [12, 24, 48, 72]:
        df[f'exp_hit_{h}h'] = (df['time_to_reach_h'] <= h).astype(float)
    
    # Season
    df['fire_season'] = ((df['event_start_month']>=6)&(df['event_start_month']<=11)).astype(float)
    
    # Closing speed features
    df['closing_sq'] = df['closing_speed_m_per_h']**2
    df['dist_inv'] = 1.0 / (df['dist_min_ci_0_5h'] + 1000)
    df['accel_threat'] = df['dist_accel_m_per_h2'] * df['alignment_abs']
    
    return df


print("Engineering features...")
train = engineer_features(train)
test  = engineer_features(test)

EXCLUDE = ['event_id', 'time_to_hit_hours', 'event']
FEATURE_COLS = [c for c in train.columns if c not in EXCLUDE]
print(f"Features: {len(FEATURE_COLS)}")

# Impute
for col in FEATURE_COLS:
    med = train[col].median()
    train[col] = train[col].fillna(med)
    test[col]  = test[col].fillna(med)

X = train[FEATURE_COLS].values
y_time  = train['time_to_hit_hours'].values
y_event = train['event'].values.astype(bool)
X_test  = test[FEATURE_COLS].values

if HAS_SKSURV:
    y_surv = Surv.from_arrays(y_event, y_time)


# ─── HELPERS ──────────────────────────────────────────────────────────────────
def make_labels(y_time, y_event, horizon):
    return ((y_event == 1) & (y_time <= horizon)).astype(int)

def enforce_monotone(probs):
    p = probs.copy()
    for i in range(1, p.shape[1]):
        p[:, i] = np.maximum(p[:, i], p[:, i-1])
    return p

def clip_p(p, lo=1e-5, hi=1-1e-5):
    return np.clip(p, lo, hi)

def multi_horizon_logloss(y_time, y_event, probs):
    losses = []
    for j, h in enumerate(HORIZONS):
        y_h = make_labels(y_time, y_event, h)
        if len(np.unique(y_h)) < 2:
            # Degenerate fold: compute manually
            p = clip_p(probs[:, j])
            if y_h[0] == 0:
                ll = -np.mean(np.log(1 - p))
            else:
                ll = -np.mean(np.log(p))
        else:
            ll = log_loss(y_h, clip_p(probs[:, j]), labels=[0, 1])
        losses.append(ll)
    return np.mean(losses), losses

def platt_scale(oof_raw, test_raw, y_binary):
    """Platt scaling: fit sigmoid on logit(oof) -> predict test."""
    lr = LogisticRegression(C=1.0, fit_intercept=True, max_iter=1000)
    X_oof_logit = logit(clip_p(oof_raw)).reshape(-1, 1)
    X_test_logit = logit(clip_p(test_raw)).reshape(-1, 1)
    lr.fit(X_oof_logit, y_binary)
    return lr.predict_proba(X_test_logit)[:, 1], lr.predict_proba(X_oof_logit)[:, 1]


# ─── CROSS-VALIDATION SETUP ───────────────────────────────────────────────────
N_SPLITS = 5
N_REPEATS = 3  # Repeated CV for stability
CV = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
RCV = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=42)

# ─── SCALER ───────────────────────────────────────────────────────────────────
scaler = RobustScaler()
X_scaled = scaler.fit_transform(X)
X_test_scaled = scaler.transform(X_test)

# ─── COLLECT OOF AND TEST PREDICTIONS ─────────────────────────────────────────
# Each model produces: oof_probs [n_train, 4], test_probs [n_test, 4]
model_oofs  = {}
model_tests = {}


# =====================================================================
# MODEL A: Random Survival Forest
# =====================================================================
if HAS_SKSURV:
    print("\n" + "="*70)
    print("MODEL A: Random Survival Forest")
    
    # We'll use OOF from CV folds for proper evaluation
    oof_a  = np.zeros((len(X), 4))
    test_a = np.zeros((len(X_test), 4))
    
    # For test: average over folds (bagging)
    test_fold_preds = []
    
    for fold, (tr, va) in enumerate(CV.split(X_scaled, y_event.astype(int))):
        rsf = RandomSurvivalForest(
            n_estimators=300, min_samples_split=6, min_samples_leaf=3,
            max_features='sqrt', n_jobs=-1, random_state=fold
        )
        y_surv_tr = Surv.from_arrays(y_event[tr], y_time[tr])
        rsf.fit(X_scaled[tr], y_surv_tr)
        
        # Val predictions
        val_fns = rsf.predict_survival_function(X_scaled[va], return_array=False)
        for i, fn in enumerate(val_fns):
            for j, h in enumerate(HORIZONS):
                idx = np.searchsorted(fn.x, h, 'right') - 1
                idx = max(0, min(idx, len(fn.y)-1))
                oof_a[va[i], j] = 1 - fn.y[idx]
        
        # Test predictions
        test_fns = rsf.predict_survival_function(X_test_scaled, return_array=False)
        fold_test = np.zeros((len(X_test), 4))
        for i, fn in enumerate(test_fns):
            for j, h in enumerate(HORIZONS):
                idx = np.searchsorted(fn.x, h, 'right') - 1
                idx = max(0, min(idx, len(fn.y)-1))
                fold_test[i, j] = 1 - fn.y[idx]
        test_fold_preds.append(fold_test)
        
        ll_fold, _ = multi_horizon_logloss(y_event[va], y_time[va], oof_a[va])
        print(f"  Fold {fold+1}: OOF log-loss = {ll_fold:.4f}")
    
    test_a = np.mean(test_fold_preds, axis=0)
    
    m_oof, _ = multi_horizon_logloss(y_event, y_time, oof_a)
    print(f"RSF OOF log-loss: {m_oof:.4f}")
    
    model_oofs['rsf']  = oof_a
    model_tests['rsf'] = test_a


# =====================================================================
# MODEL B: GradientBoosting Survival
# =====================================================================
if HAS_SKSURV:
    print("\n" + "="*70)
    print("MODEL B: GradientBoosting Survival")
    
    oof_b  = np.zeros((len(X), 4))
    test_b_folds = []
    
    for fold, (tr, va) in enumerate(CV.split(X_scaled, y_event.astype(int))):
        gbs = GradientBoostingSurvivalAnalysis(
            n_estimators=200, learning_rate=0.05, max_depth=3,
            min_samples_split=5, min_samples_leaf=4,
            subsample=0.8, max_features='sqrt', random_state=fold
        )
        y_surv_tr = Surv.from_arrays(y_event[tr], y_time[tr])
        gbs.fit(X_scaled[tr], y_surv_tr)
        
        val_fns = gbs.predict_survival_function(X_scaled[va], return_array=False)
        for i, fn in enumerate(val_fns):
            for j, h in enumerate(HORIZONS):
                idx = np.searchsorted(fn.x, h, 'right') - 1
                idx = max(0, min(idx, len(fn.y)-1))
                oof_b[va[i], j] = 1 - fn.y[idx]
        
        test_fns = gbs.predict_survival_function(X_test_scaled, return_array=False)
        fold_test = np.zeros((len(X_test), 4))
        for i, fn in enumerate(test_fns):
            for j, h in enumerate(HORIZONS):
                idx = np.searchsorted(fn.x, h, 'right') - 1
                idx = max(0, min(idx, len(fn.y)-1))
                fold_test[i, j] = 1 - fn.y[idx]
        test_b_folds.append(fold_test)
    
    test_b = np.mean(test_b_folds, axis=0)
    
    m_oof_b, _ = multi_horizon_logloss(y_event, y_time, oof_b)
    print(f"GBS OOF log-loss: {m_oof_b:.4f}")
    
    model_oofs['gbs']  = oof_b
    model_tests['gbs'] = test_b


# =====================================================================
# MODEL C: XGBoost per-horizon (with CV)
# =====================================================================
print("\n" + "="*70)
print("MODEL C: XGBoost per-horizon")

oof_c  = np.zeros((len(X), 4))
test_c = np.zeros((len(X_test), 4))

for j, h in enumerate(HORIZONS):
    y_h = make_labels(y_time, y_event, h)
    pos_weight = max(1.0, (y_h==0).sum() / max(1, (y_h==1).sum()))
    
    oof_j = np.zeros(len(X))
    test_j_folds = []
    
    params = dict(
        objective='binary:logistic',
        n_estimators=500,
        learning_rate=0.03,
        max_depth=4,
        min_child_weight=6,
        subsample=0.8,
        colsample_bytree=0.6,
        reg_alpha=1.0,
        reg_lambda=3.0,
        scale_pos_weight=pos_weight,
        random_state=42,
        n_jobs=-1,
    )
    
    for fold, (tr, va) in enumerate(CV.split(X_scaled, y_h)):
        m = xgb.XGBClassifier(**params)
        m.fit(
            X_scaled[tr], y_h[tr],
            eval_set=[(X_scaled[va], y_h[va])],
            verbose=False
        )
        oof_j[va] = m.predict_proba(X_scaled[va])[:, 1]
        test_j_folds.append(m.predict_proba(X_test_scaled)[:, 1])
    
    oof_c[:, j] = oof_j
    test_c[:, j] = np.mean(test_j_folds, axis=0)
    ll_j = log_loss(y_h, clip_p(oof_j))
    print(f"  h={h}h: OOF log-loss = {ll_j:.4f}  (event rate {y_h.mean():.3f})")

m_oof_c, _ = multi_horizon_logloss(y_event, y_time, oof_c)
print(f"XGB OOF log-loss: {m_oof_c:.4f}")
model_oofs['xgb']  = oof_c
model_tests['xgb'] = test_c


# =====================================================================
# MODEL D: LightGBM per-horizon
# =====================================================================
print("\n" + "="*70)
print("MODEL D: LightGBM per-horizon")

oof_d  = np.zeros((len(X), 4))
test_d = np.zeros((len(X_test), 4))

for j, h in enumerate(HORIZONS):
    y_h = make_labels(y_time, y_event, h)
    
    oof_j = np.zeros(len(X))
    test_j_folds = []
    
    params = dict(
        objective='binary',
        metric='binary_logloss',
        n_estimators=600,
        learning_rate=0.02,
        max_depth=5,
        num_leaves=20,
        min_child_samples=10,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.6,
        reg_alpha=0.5,
        reg_lambda=2.0,
        is_unbalance=True,
        verbosity=-1,
        random_state=42,
        n_jobs=-1,
    )
    
    for fold, (tr, va) in enumerate(CV.split(X_scaled, y_h)):
        m = lgb.LGBMClassifier(**params)
        m.fit(
            X_scaled[tr], y_h[tr],
            eval_set=[(X_scaled[va], y_h[va])],
            callbacks=[
                lgb.early_stopping(80, verbose=False),
                lgb.log_evaluation(period=-1)
            ]
        )
        oof_j[va] = m.predict_proba(X_scaled[va])[:, 1]
        test_j_folds.append(m.predict_proba(X_test_scaled)[:, 1])
    
    oof_d[:, j] = oof_j
    test_d[:, j] = np.mean(test_j_folds, axis=0)
    ll_j = log_loss(y_h, clip_p(oof_j))
    print(f"  h={h}h: OOF log-loss = {ll_j:.4f}")

m_oof_d, _ = multi_horizon_logloss(y_event, y_time, oof_d)
print(f"LGB OOF log-loss: {m_oof_d:.4f}")
model_oofs['lgb']  = oof_d
model_tests['lgb'] = test_d


# =====================================================================
# MODEL E: Cox PH (lifelines) with CV
# =====================================================================
print("\n" + "="*70)
print("MODEL E: Cox PH per-fold")

COX_FEATS = [
    'log_dist_min', 'log_time_to_reach', 'closing_speed_m_per_h',
    'alignment_abs', 'log_area', 'area_growth_rate_ha_per_h',
    'radial_growth_rate_m_per_h', 'threat_score', 'dist_frac_closed',
    'month_sin', 'month_cos', 'hour_sin', 'high_quality',
    'log_risk', 'within_10km', 'within_50km',
]
COX_FEATS = [f for f in COX_FEATS if f in FEATURE_COLS]

oof_e  = np.zeros((len(X), 4))
test_e_folds = []

for fold, (tr, va) in enumerate(CV.split(X, y_event.astype(int))):
    sc = StandardScaler()
    X_cox_tr = sc.fit_transform(train[COX_FEATS].values[tr])
    X_cox_va = sc.transform(train[COX_FEATS].values[va])
    X_cox_te = sc.transform(test[COX_FEATS].values)
    
    df_tr = pd.DataFrame(X_cox_tr, columns=COX_FEATS)
    df_tr['duration'] = y_time[tr]
    df_tr['event']    = y_event[tr].astype(int)
    
    cph = CoxPHFitter(penalizer=0.5, l1_ratio=0.1)
    cph.fit(df_tr, duration_col='duration', event_col='event')
    
    df_va = pd.DataFrame(X_cox_va, columns=COX_FEATS)
    surv_va = cph.predict_survival_function(df_va, times=HORIZONS)
    oof_e[va] = (1 - surv_va.T.values)
    
    df_te = pd.DataFrame(X_cox_te, columns=COX_FEATS)
    surv_te = cph.predict_survival_function(df_te, times=HORIZONS)
    test_e_folds.append(1 - surv_te.T.values)

test_e = np.mean(test_e_folds, axis=0)
m_oof_e, _ = multi_horizon_logloss(y_event, y_time, oof_e)
print(f"Cox PH OOF log-loss: {m_oof_e:.4f}")
model_oofs['cox']  = oof_e
model_tests['cox'] = test_e


# =====================================================================
# MODEL F: Logistic Regression (strong baseline) per-horizon
# =====================================================================
print("\n" + "="*70)
print("MODEL F: Logistic Regression per-horizon")

LR_FEATS = [
    'log_dist_min', 'log_time_to_reach', 'closing_speed_m_per_h',
    'alignment_abs', 'log_area', 'area_growth_rate_ha_per_h',
    'radial_growth_rate_m_per_h', 'threat_score', 'dist_frac_closed',
    'month_sin', 'month_cos', 'hour_sin', 'hour_cos',
    'high_quality', 'log_risk', 'within_5km', 'within_10km',
    'within_20km', 'within_50km',
    'exp_hit_12h', 'exp_hit_24h', 'exp_hit_48h', 'exp_hit_72h',
    'proj_adv_normed', 'closing_sq', 'dist_inv', 'fire_season',
    'threat_normed',
]
LR_FEATS = [f for f in LR_FEATS if f in FEATURE_COLS]

scaler_lr = StandardScaler()
X_lr = scaler_lr.fit_transform(train[LR_FEATS].values)
X_test_lr = scaler_lr.transform(test[LR_FEATS].values)

oof_f  = np.zeros((len(X), 4))
test_f = np.zeros((len(X_test), 4))

for j, h in enumerate(HORIZONS):
    y_h = make_labels(y_time, y_event, h)
    oof_j = np.zeros(len(X))
    test_j_folds = []
    
    for fold, (tr, va) in enumerate(CV.split(X_lr, y_h)):
        m = LogisticRegression(C=0.5, penalty='l2', class_weight='balanced',
                                max_iter=2000, random_state=42)
        m.fit(X_lr[tr], y_h[tr])
        oof_j[va] = m.predict_proba(X_lr[va])[:, 1]
        test_j_folds.append(m.predict_proba(X_test_lr)[:, 1])
    
    oof_f[:, j] = oof_j
    test_f[:, j] = np.mean(test_j_folds, axis=0)

m_oof_f, _ = multi_horizon_logloss(y_event, y_time, oof_f)
print(f"LR OOF log-loss: {m_oof_f:.4f}")
model_oofs['lr']  = oof_f
model_tests['lr'] = test_f


# ─── EVALUATE ALL MODELS ──────────────────────────────────────────────────────
print("\n" + "="*70)
print("OOF PERFORMANCE SUMMARY (proper OOF, not train):")
print("-"*50)
for name, oof in model_oofs.items():
    m, per = multi_horizon_logloss(y_event, y_time, clip_p(oof))
    print(f"  {name:5s}: {m:.4f}  [{', '.join(f'{p:.4f}' for p in per)}]")


# ─── OPTIMAL ENSEMBLE WEIGHTS (using OOF) ─────────────────────────────────────
print("\n" + "="*70)
print("Optimizing ensemble weights using OOF log-loss...")

names = list(model_oofs.keys())
oofs  = [model_oofs[n] for n in names]
tests = [model_tests[n] for n in names]
n_models = len(names)

def neg_logloss_ensemble(w, oofs, y_time, y_event, j):
    h = HORIZONS[j]
    y_h = make_labels(y_time, y_event, h)
    w = np.abs(w)
    w = w / (w.sum() + 1e-9)
    preds = sum(wi * o[:, j] for wi, o in zip(w, oofs))
    return log_loss(y_h, clip_p(preds))

# Optimize per horizon
best_weights = np.zeros((4, n_models))

for j, h in enumerate(HORIZONS):
    # Try multiple starts to find global optimum
    best_loss = np.inf
    best_w = np.ones(n_models) / n_models
    
    for seed in range(10):
        np.random.seed(seed * 17 + j * 100)
        w0 = np.random.dirichlet(np.ones(n_models))
        
        result = minimize(
            lambda w: neg_logloss_ensemble(w, oofs, y_time, y_event, j),
            x0=w0,
            method='Nelder-Mead',
            options={'maxiter': 10000, 'xatol': 1e-8, 'fatol': 1e-8, 'adaptive': True}
        )
        
        w_cand = np.abs(result.x) / (np.abs(result.x).sum() + 1e-9)
        loss_cand = neg_logloss_ensemble(w_cand, oofs, y_time, y_event, j)
        
        if loss_cand < best_loss:
            best_loss = loss_cand
            best_w = w_cand
    
    best_weights[j] = best_w
    wstr = '  '.join(f'{n}:{w:.3f}' for n, w in zip(names, best_w))
    print(f"  h={h}h: {wstr}  OOF-loss={best_loss:.4f}")

# Build weighted ensemble
ens_oof  = np.zeros((len(X), 4))
ens_test = np.zeros((len(X_test), 4))

for j in range(4):
    for k, (o, t) in enumerate(zip(oofs, tests)):
        ens_oof[:, j]  += best_weights[j, k] * o[:, j]
        ens_test[:, j] += best_weights[j, k] * t[:, j]

m_ens, per_ens = multi_horizon_logloss(y_event, y_time, clip_p(ens_oof))
print(f"\nWeighted ensemble OOF log-loss: {m_ens:.4f}  [{', '.join(f'{p:.4f}' for p in per_ens)}]")

# Also try simple average
avg_oof  = np.mean(oofs, axis=0)
avg_test = np.mean(tests, axis=0)
m_avg, per_avg = multi_horizon_logloss(y_event, y_time, clip_p(avg_oof))
print(f"Simple average OOF log-loss:    {m_avg:.4f}  [{', '.join(f'{p:.4f}' for p in per_avg)}]")


# ─── STACKING META-LEARNER ────────────────────────────────────────────────────
print("\n" + "="*70)
print("Stacking meta-learner...")

# Use OOF model predictions as meta-features
meta_oof   = np.hstack(oofs)   # [n_train, n_models * 4]
meta_test  = np.hstack(tests)  # [n_test, n_models * 4]

# Also add engineered features for meta-learner
KEY_META_FEATS = ['log_dist_min', 'log_time_to_reach', 'alignment_abs',
                   'log_risk', 'within_10km', 'within_50km', 'exp_hit_72h']
KEY_META_FEATS = [f for f in KEY_META_FEATS if f in FEATURE_COLS]

scaler_meta = StandardScaler()
X_meta_extra = scaler_meta.fit_transform(train[KEY_META_FEATS].values)
X_test_meta_extra = scaler_meta.transform(test[KEY_META_FEATS].values)

meta_oof_full  = np.hstack([meta_oof, X_meta_extra])
meta_test_full = np.hstack([meta_test, X_test_meta_extra])

# Train meta-learner per horizon
stack_oof  = np.zeros((len(X), 4))
stack_test = np.zeros((len(X_test), 4))

CV_meta = StratifiedKFold(n_splits=5, shuffle=True, random_state=99)

for j, h in enumerate(HORIZONS):
    y_h = make_labels(y_time, y_event, h)
    
    oof_j = np.zeros(len(X))
    test_j_folds = []
    
    for fold, (tr, va) in enumerate(CV_meta.split(meta_oof_full, y_h)):
        # LightGBM meta-learner
        m = lgb.LGBMClassifier(
            objective='binary', metric='binary_logloss',
            n_estimators=200, learning_rate=0.05,
            max_depth=3, num_leaves=10,
            min_child_samples=8, subsample=0.8,
            reg_alpha=1.0, reg_lambda=2.0,
            is_unbalance=True, verbosity=-1,
            random_state=fold*7+j
        )
        m.fit(
            meta_oof_full[tr], y_h[tr],
            eval_set=[(meta_oof_full[va], y_h[va])],
            callbacks=[lgb.early_stopping(30, verbose=False),
                       lgb.log_evaluation(-1)]
        )
        oof_j[va] = m.predict_proba(meta_oof_full[va])[:, 1]
        test_j_folds.append(m.predict_proba(meta_test_full)[:, 1])
    
    stack_oof[:, j]  = oof_j
    stack_test[:, j] = np.mean(test_j_folds, axis=0)

m_stack, per_stack = multi_horizon_logloss(y_event, y_time, clip_p(stack_oof))
print(f"Stacking OOF log-loss:          {m_stack:.4f}  [{', '.join(f'{p:.4f}' for p in per_stack)}]")


# ─── FINAL BLEND ──────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("Final blend...")

# Compare all approaches on OOF
results = {
    'weighted_ensemble': (m_ens, ens_oof, ens_test),
    'simple_average':    (m_avg, avg_oof, avg_test),
    'stacking':          (m_stack, stack_oof, stack_test),
}

# Print comparison
for name, (m, oof, _) in sorted(results.items(), key=lambda x: x[1][0]):
    print(f"  {name}: {m:.4f}")

# Try blending: stack + weighted_ensemble
for alpha in [0.3, 0.4, 0.5, 0.6, 0.7]:
    blend_oof = alpha * stack_oof + (1-alpha) * ens_oof
    m_b, _ = multi_horizon_logloss(y_event, y_time, clip_p(blend_oof))
    results[f'blend_stack_{alpha:.1f}'] = (
        m_b,
        blend_oof,
        alpha * stack_test + (1-alpha) * ens_test
    )
    print(f"  blend(stack={alpha:.1f}): {m_b:.4f}")

# Also try blend with simple average
for alpha in [0.3, 0.5, 0.7]:
    blend_oof = alpha * stack_oof + (1-alpha) * avg_oof
    m_b, _ = multi_horizon_logloss(y_event, y_time, clip_p(blend_oof))
    results[f'blend_avg_{alpha:.1f}'] = (
        m_b,
        blend_oof,
        alpha * stack_test + (1-alpha) * avg_test
    )
    print(f"  blend(avg={alpha:.1f}):   {m_b:.4f}")

# Pick best
best_name = min(results, key=lambda k: results[k][0])
best_m, best_oof, best_test = results[best_name]
print(f"\nBest approach: {best_name} (OOF={best_m:.4f})")


# ─── PLATT SCALING CALIBRATION ───────────────────────────────────────────────
print("\n" + "="*70)
print("Platt scaling calibration...")

calibrated_test = np.zeros_like(best_test)
calibrated_oof  = np.zeros_like(best_oof)

for j, h in enumerate(HORIZONS):
    y_h = make_labels(y_time, y_event, h)
    
    # Platt scaling: fit logistic on logit(oof_pred) → calibrated
    oof_raw  = clip_p(best_oof[:, j])
    test_raw = clip_p(best_test[:, j])
    
    lr_cal = LogisticRegression(C=1.0, fit_intercept=True, max_iter=1000)
    lr_cal.fit(logit(oof_raw).reshape(-1, 1), y_h)
    
    calibrated_test[:, j] = lr_cal.predict_proba(logit(test_raw).reshape(-1, 1))[:, 1]
    calibrated_oof[:, j]  = lr_cal.predict_proba(logit(oof_raw).reshape(-1, 1))[:, 1]

m_cal, per_cal = multi_horizon_logloss(y_event, y_time, clip_p(calibrated_oof))
print(f"After Platt calibration OOF: {m_cal:.4f}  [{', '.join(f'{p:.4f}' for p in per_cal)}]")

# Use calibrated if better
if m_cal < best_m * 1.05:  # Allow slight degradation (OOF calibration is inherently noisy)
    final_test = calibrated_test
    final_oof  = calibrated_oof
    print("Using Platt-calibrated predictions")
else:
    final_test = best_test
    final_oof  = best_oof
    print("Keeping uncalibrated predictions")


# ─── MONOTONICITY ─────────────────────────────────────────────────────────────
final_test = enforce_monotone(final_test)
final_test = clip_p(final_test, 1e-5, 1-1e-5)

m_final, per_final = multi_horizon_logloss(y_event, y_time, clip_p(final_oof))
print(f"\nFinal OOF log-loss: {m_final:.4f}  [{', '.join(f'{p:.4f}' for p in per_final)}]")

# Violations check
violations = sum(
    1 for i in range(len(final_test))
    for j in range(3)
    if final_test[i, j] > final_test[i, j+1] + 1e-6
)
print(f"Monotonicity violations: {violations}")


# ─── SUBMISSION ───────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("Creating submission...")

sub = pd.DataFrame({
    'event_id': test['event_id'],
    'prob_12h':  final_test[:, 0],
    'prob_24h':  final_test[:, 1],
    'prob_48h':  final_test[:, 2],
    'prob_72h':  final_test[:, 3],
})

assert list(sub['event_id']) == list(sample_sub['event_id']), "ID mismatch!"
assert sub.isnull().sum().sum() == 0

sub_path = SUBMISSIONS_DIR / "submission_v2_stack.csv"
sub.to_csv(sub_path, index=False)
print(f"Saved: {sub_path}")

print("\nProbability distributions:")
for col in HORIZON_COLS:
    print(f"  {col}: min={sub[col].min():.4f}  mean={sub[col].mean():.4f}  max={sub[col].max():.4f}  "
          f"  >0.5: {(sub[col]>0.5).sum()}")

print("\nSample (first 15):")
print(sub.head(15).to_string())

# Save intermediate results
all_preds_dict = {'event_id': test['event_id']}
if 'rsf' in model_tests:
    for j, c in enumerate(HORIZON_COLS):
        all_preds_dict[f'rsf_{c}'] = model_tests['rsf'][:, j]
for j, c in enumerate(HORIZON_COLS):
    all_preds_dict[f'lgb_{c}'] = model_tests['lgb'][:, j]
    all_preds_dict[f'xgb_{c}'] = model_tests['xgb'][:, j]
    all_preds_dict[f'ens_{c}'] = ens_test[:, j]
    all_preds_dict[f'final_{c}'] = final_test[:, j]
all_preds = pd.DataFrame(all_preds_dict)
all_preds.to_csv(SUBMISSIONS_DIR / "all_predictions_v2.csv", index=False)

print("\nSolution V2 complete!")
print(f"Best OOF log-loss: {m_final:.4f}")
