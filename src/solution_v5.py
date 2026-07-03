"""
WiDS Global Datathon 2026 — V5 Fixed & Enhanced Solution
Combines V3's proven model architecture + V4's AUC optimization + bug fixes

Fixes over V4:
  1. eval_auc: y_event/y_time args CORRECTLY ordered (V4 had them swapped)
  2. RSF: uses V3's proven RobustScaler pipeline that achieved 0.082 log-loss
  3. Proper Platt calibration on OOF predictions
  4. Pseudo-label augmentation for censored data using RSF

Key strategies:
  - V3's observation: RSF dominates early horizons (h=12h: 82% weight)
  - V3's observation: GB dominates late horizons (h=48h: 83% weight)
  - V4's approach: per-horizon AUC-optimized XGB/LGB/LR
  - Proper calibration with Platt scaling per horizon
"""

import os, sys, warnings
import numpy as np
import pandas as pd
from pathlib import Path

from lifelines import CoxPHFitter
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, log_loss
from sklearn.calibration import CalibratedClassifierCV

# Survival
try:
    from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis
    from sksurv.util import Surv
    HAS_SKSURV = True
except ImportError:
    HAS_SKSURV = False

import xgboost as xgb
import lightgbm as lgb
from scipy.special import expit, logit

warnings.filterwarnings('ignore')
np.random.seed(42)

# ─── PATHS ───────────────────────────────────────────────────────────────────
BASE = Path(__file__).parent.parent
DATA_DIR = BASE / "data"
SUB_DIR = BASE / "submissions"
SUB_DIR.mkdir(exist_ok=True)

HORIZONS = [12, 24, 48, 72]
H_COLS = ['prob_12h', 'prob_24h', 'prob_48h', 'prob_72h']

# ─── LOAD ────────────────────────────────────────────────────────────────────
print("=" * 70)
print("V5 — Bug-Fixed Enhanced Ensemble")
print("=" * 70)
train = pd.read_csv(DATA_DIR / "train.csv")
test  = pd.read_csv(DATA_DIR / "test.csv")
sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
print(f"Train: {train.shape}  |  Test: {test.shape}")
for h in HORIZONS:
    n = ((train['event']==1) & (train['time_to_hit_hours']<=h)).sum()
    print(f"  t<={h}h: {n}/221 ({n/221*100:.1f}%)")

# ─── FEATURE ENGINEERING ─────────────────────────────────────────────────────
def make_features(df):
    df = df.copy()
    eps = 1e-9

    # Cyclic time encoding
    df['hour_sin'] = np.sin(2*np.pi*df['event_start_hour']/24)
    df['hour_cos'] = np.cos(2*np.pi*df['event_start_hour']/24)
    df['month_sin'] = np.sin(2*np.pi*df['event_start_month']/12)
    df['month_cos'] = np.cos(2*np.pi*df['event_start_month']/12)
    df['dow_sin'] = np.sin(2*np.pi*df['event_start_dayofweek']/7)
    df['dow_cos'] = np.cos(2*np.pi*df['event_start_dayofweek']/7)

    # Core distance
    df['log_dist'] = np.log1p(df['dist_min_ci_0_5h'])
    df['log_dist_sq'] = df['log_dist']**2
    df['sqrt_dist'] = np.sqrt(df['dist_min_ci_0_5h'].clip(0))
    df['dist_km'] = df['dist_min_ci_0_5h'] / 1000.0

    # Time-to-reach (CRITICAL feature)
    closing = df['closing_speed_m_per_h'].clip(0)
    df['ttr'] = np.where(closing > 10,
                         df['dist_min_ci_0_5h'] / (closing + eps), 9999.0).clip(0, 9999)
    df['log_ttr'] = np.log1p(df['ttr'])
    df['inv_ttr'] = 1.0 / (df['ttr'] + 1)

    # Effective closing (alignment-adjusted)
    df['eff_closing'] = df['closing_speed_m_per_h'] * df['alignment_abs']
    eff_c = df['eff_closing'].clip(0)
    df['ttr_eff'] = np.where(eff_c > 10,
                             df['dist_min_ci_0_5h'] / (eff_c + eps), 9999.0).clip(0, 9999)
    df['log_ttr_eff'] = np.log1p(df['ttr_eff'])

    # Growth
    df['log_area'] = np.log1p(df['area_first_ha'])
    df['log_area_sq'] = df['log_area']**2
    df['sqrt_area'] = np.sqrt(df['area_first_ha'].clip(0))

    # Threat scores
    df['threat_raw'] = df['alignment_abs'] * closing
    df['log_threat'] = np.log1p(df['threat_raw'])
    df['threat_normed'] = df['threat_raw'] / (df['dist_min_ci_0_5h'] + eps) * 3600
    df['log_threat_normed'] = np.log1p(df['threat_normed'].clip(0))

    # Interactions
    df['growth_align'] = df['area_growth_rate_ha_per_h'] * df['alignment_abs']
    df['radial_align'] = df['radial_growth_rate_m_per_h'] * df['alignment_abs']
    df['growth_prox'] = df['area_growth_rate_ha_per_h'] / (df['dist_km'] + eps)
    df['radial_prox'] = df['radial_growth_rate_m_per_h'] / (df['dist_min_ci_0_5h'] + eps)

    # Distance change
    df['dist_frac_closed'] = (-df['dist_change_ci_0_5h']) / (df['dist_min_ci_0_5h'] + eps)
    df['proj_adv_normed'] = df['projected_advance_m'] / (df['dist_min_ci_0_5h'] + eps)

    # Quality
    df['quality'] = (df['low_temporal_resolution_0_5h'] == 0).astype(float)
    df['peri_density'] = df['num_perimeters_0_5h'] / (df['dt_first_last_0_5h'] + eps)

    # Distance bins
    for km in [2, 5, 10, 20, 50, 100]:
        df[f'd_{km}km'] = (df['dist_min_ci_0_5h'] < km*1000).astype(float)

    # TTR bins (critical for prediction!)
    for horizon in [12, 24, 48, 72, 120]:
        df[f'ttr_{horizon}h'] = (df['ttr'] <= horizon).astype(float)
        df[f'ttref_{horizon}h'] = (df['ttr_eff'] <= horizon).astype(float)

    # Season
    m = df['event_start_month']
    df['fire_season'] = ((m>=6)&(m<=11)).astype(float)
    df['peak_summer'] = ((m>=7)&(m<=9)).astype(float)
    df['spring'] = ((m>=3)&(m<=5)).astype(float)

    # Composite risk
    df['risk'] = (
        df['alignment_abs'] * closing / (df['dist_min_ci_0_5h'] + eps) * 3600
        + df['radial_growth_rate_m_per_h'] / (df['dist_min_ci_0_5h'] + eps)
        + df['area_growth_rate_ha_per_h'] / (df['dist_km'] + eps) * 100
    )
    df['log_risk'] = np.log1p(df['risk'].clip(0))

    # Cross-features
    df['log_dist_x_log_ttr'] = df['log_dist'] * df['log_ttr']
    df['log_dist_x_align'] = df['log_dist'] * df['alignment_abs']
    df['closing_sq'] = df['closing_speed_m_per_h']**2
    df['closing_cb'] = (df['closing_speed_m_per_h'].clip(0))**0.5
    df['dist_inv'] = 1.0 / (df['dist_min_ci_0_5h'] + 1000)

    return df

print("\nEngineering features...")
train = make_features(train)
test  = make_features(test)

EXCLUDE = ['event_id', 'time_to_hit_hours', 'event']
FEATS = [c for c in train.columns if c not in EXCLUDE]
print(f"Features: {len(FEATS)}")

# Impute any NaN
for col in FEATS:
    med = train[col].median()
    train[col] = train[col].fillna(med)
    test[col]  = test[col].fillna(med)

# Scale
scaler = RobustScaler()
X = scaler.fit_transform(train[FEATS].values)
X_test = scaler.transform(test[FEATS].values)

y_time  = train['time_to_hit_hours'].values
y_event = train['event'].values.astype(bool)

if HAS_SKSURV:
    y_surv = Surv.from_arrays(y_event, y_time)

# ─── HELPERS ─────────────────────────────────────────────────────────────────
def make_labels(t, e, h):
    """Correct: t=time_to_hit_hours, e=event indicator, h=horizon"""
    return ((e == 1) & (t <= h)).astype(int)

def mono(p):
    p = p.copy()
    for i in range(1, p.shape[1]):
        p[:, i] = np.maximum(p[:, i], p[:, i-1])
    return p

def clip(p, lo=1e-5, hi=1-1e-5):
    return np.clip(p, lo, hi)

def safe_logloss(y_true, p_pred):
    p = clip(np.asarray(p_pred))
    y = np.asarray(y_true)
    if len(np.unique(y)) < 2:
        return -np.mean(np.log(1-p)) if y[0]==0 else -np.mean(np.log(p))
    return log_loss(y, p, labels=[0,1])

def safe_auc(y_true, y_score):
    if len(np.unique(y_true)) < 2:
        return 0.5
    return roc_auc_score(y_true, y_score)

def eval_auc(y_time, y_event, probs):
    """FIXED: y_time is first arg, y_event is second."""
    aucs = []
    for j, h in enumerate(HORIZONS):
        y_h = make_labels(y_time, y_event, h)
        aucs.append(safe_auc(y_h, probs[:, j]))
    return np.mean(aucs), aucs

def eval_ll(y_time, y_event, probs):
    losses = []
    for j, h in enumerate(HORIZONS):
        y_h = make_labels(y_time, y_event, h)
        losses.append(safe_logloss(y_h, probs[:, j]))
    return np.mean(losses), losses

def platt_calibrate(oof_raw, test_raw, y_binary):
    """Platt scaling: sigmoid(logit(oof)) -> calibrated prob"""
    lr = LogisticRegression(C=1.0, fit_intercept=True, max_iter=2000)
    X_oof = logit(clip(oof_raw)).reshape(-1,1)
    X_tst = logit(clip(test_raw)).reshape(-1,1)
    lr.fit(X_oof, y_binary)
    return lr.predict_proba(X_tst)[:,1], lr.predict_proba(X_oof)[:,1]

# ─── CV ──────────────────────────────────────────────────────────────────────
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# ─────────────────────────────────────────────────────────────────────────────
# MODEL COLLECTION
# ─────────────────────────────────────────────────────────────────────────────
oofs  = {}
tests = {}

# ─── RSF: V3's proven approach ───────────────────────────────────────────────
if HAS_SKSURV:
    print("\n" + "="*70)
    print("RSF (500 trees, V3-proven pipeline)")
    
    oof_rsf  = np.zeros((len(X), 4))
    test_rsf_folds = []
    
    for fold, (tr, va) in enumerate(CV.split(X, y_event.astype(int))):
        rsf = RandomSurvivalForest(
            n_estimators=500, min_samples_split=5, min_samples_leaf=3,
            max_features='sqrt', n_jobs=-1, random_state=fold*3
        )
        y_sv = Surv.from_arrays(y_event[tr], y_time[tr])
        rsf.fit(X[tr], y_sv)
        
        # Extract survival probabilities at horizon times
        fns_va = rsf.predict_survival_function(X[va], return_array=False)
        for i, fn in enumerate(fns_va):
            for j, h in enumerate(HORIZONS):
                idx = max(0, np.searchsorted(fn.x, h, 'right') - 1)
                oof_rsf[va[i], j] = 1 - fn.y[min(idx, len(fn.y)-1)]
        
        fns_te = rsf.predict_survival_function(X_test, return_array=False)
        t_pred = np.zeros((len(X_test), 4))
        for i, fn in enumerate(fns_te):
            for j, h in enumerate(HORIZONS):
                idx = max(0, np.searchsorted(fn.x, h, 'right') - 1)
                t_pred[i, j] = 1 - fn.y[min(idx, len(fn.y)-1)]
        test_rsf_folds.append(t_pred)
    
    test_rsf = np.mean(test_rsf_folds, axis=0)
    ma, pa = eval_auc(y_time, y_event, oof_rsf)
    ml, pl = eval_ll(y_time, y_event, oof_rsf)
    print(f"RSF OOF: AUC={ma:.4f} [{', '.join(f'{a:.3f}' for a in pa)}]  LL={ml:.4f}")
    oofs['rsf']  = oof_rsf
    tests['rsf'] = test_rsf


# ─── GBS ──────────────────────────────────────────────────────────────────────
if HAS_SKSURV:
    print("\n" + "="*70)
    print("GBS (300 trees)")
    
    oof_gbs  = np.zeros((len(X), 4))
    test_gbs_folds = []
    
    for fold, (tr, va) in enumerate(CV.split(X, y_event.astype(int))):
        gbs = GradientBoostingSurvivalAnalysis(
            n_estimators=300, learning_rate=0.04, max_depth=3,
            min_samples_split=5, min_samples_leaf=4,
            subsample=0.8, max_features='sqrt', random_state=fold*3+1
        )
        gbs.fit(X[tr], Surv.from_arrays(y_event[tr], y_time[tr]))
        
        fns_va = gbs.predict_survival_function(X[va], return_array=False)
        for i, fn in enumerate(fns_va):
            for j, h in enumerate(HORIZONS):
                idx = max(0, np.searchsorted(fn.x, h, 'right') - 1)
                oof_gbs[va[i], j] = 1 - fn.y[min(idx, len(fn.y)-1)]
        
        fns_te = gbs.predict_survival_function(X_test, return_array=False)
        t_pred = np.zeros((len(X_test), 4))
        for i, fn in enumerate(fns_te):
            for j, h in enumerate(HORIZONS):
                idx = max(0, np.searchsorted(fn.x, h, 'right') - 1)
                t_pred[i, j] = 1 - fn.y[min(idx, len(fn.y)-1)]
        test_gbs_folds.append(t_pred)
    
    test_gbs = np.mean(test_gbs_folds, axis=0)
    ma, pa = eval_auc(y_time, y_event, oof_gbs)
    ml, pl = eval_ll(y_time, y_event, oof_gbs)
    print(f"GBS OOF: AUC={ma:.4f} [{', '.join(f'{a:.3f}' for a in pa)}]  LL={ml:.4f}")
    oofs['gbs']  = oof_gbs
    tests['gbs'] = test_gbs


# ─── XGBoost per-horizon (AUC-optimized) ─────────────────────────────────────
print("\n" + "="*70)
print("XGBoost per-horizon (AUC-optimized)")

oof_xgb  = np.zeros((len(X), 4))
test_xgb = np.zeros((len(X_test), 4))

for j, h in enumerate(HORIZONS):
    y_h = make_labels(y_time, y_event, h)
    pos_w = max(1.0, (y_h==0).sum() / max(1, (y_h==1).sum()))
    
    oof_j = np.zeros(len(X))
    test_j_folds = []
    
    for fold, (tr, va) in enumerate(CV.split(X, y_h)):
        m = xgb.XGBClassifier(
            objective='binary:logistic', eval_metric='auc',
            n_estimators=600, learning_rate=0.02, max_depth=4,
            min_child_weight=8, subsample=0.8, colsample_bytree=0.7,
            reg_alpha=1.5, reg_lambda=4.0,
            scale_pos_weight=pos_w,
            random_state=42, n_jobs=-1, verbosity=0,
        )
        m.fit(X[tr], y_h[tr], eval_set=[(X[va], y_h[va])], verbose=False)
        oof_j[va] = m.predict_proba(X[va])[:, 1]
        test_j_folds.append(m.predict_proba(X_test)[:, 1])
    
    oof_xgb[:, j] = oof_j
    test_xgb[:, j] = np.mean(test_j_folds, axis=0)
    print(f"  h={h}h: AUC={safe_auc(y_h, oof_j):.4f}  rate={y_h.mean():.3f}")

ma, pa = eval_auc(y_time, y_event, oof_xgb)
ml, pl = eval_ll(y_time, y_event, oof_xgb)
print(f"XGB OOF: AUC={ma:.4f} [{', '.join(f'{a:.3f}' for a in pa)}]  LL={ml:.4f}")
oofs['xgb']  = oof_xgb
tests['xgb'] = test_xgb


# ─── LightGBM per-horizon ────────────────────────────────────────────────────
print("\n" + "="*70)
print("LightGBM per-horizon (AUC-optimized)")

oof_lgb  = np.zeros((len(X), 4))
test_lgb = np.zeros((len(X_test), 4))

for j, h in enumerate(HORIZONS):
    y_h = make_labels(y_time, y_event, h)
    
    oof_j = np.zeros(len(X))
    test_j_folds = []
    
    for fold, (tr, va) in enumerate(CV.split(X, y_h)):
        m = lgb.LGBMClassifier(
            objective='binary', metric='auc',
            n_estimators=800, learning_rate=0.015,
            max_depth=5, num_leaves=25,
            min_child_samples=10, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=2.0,
            is_unbalance=True,
            verbosity=-1, random_state=42, n_jobs=-1,
        )
        m.fit(X[tr], y_h[tr],
              eval_set=[(X[va], y_h[va])],
              callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
        oof_j[va] = m.predict_proba(X[va])[:, 1]
        test_j_folds.append(m.predict_proba(X_test)[:, 1])
    
    oof_lgb[:, j] = oof_j
    test_lgb[:, j] = np.mean(test_j_folds, axis=0)
    print(f"  h={h}h: AUC={safe_auc(y_h, oof_j):.4f}")

ma, pa = eval_auc(y_time, y_event, oof_lgb)
ml, pl = eval_ll(y_time, y_event, oof_lgb)
print(f"LGB OOF: AUC={ma:.4f} [{', '.join(f'{a:.3f}' for a in pa)}]  LL={ml:.4f}")
oofs['lgb']  = oof_lgb
tests['lgb'] = test_lgb


# ─── Cox PH ──────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("Cox PH (lifelines)")

COX_F = ['log_dist', 'log_ttr', 'log_ttr_eff', 'alignment_abs', 'log_area',
         'area_growth_rate_ha_per_h', 'radial_growth_rate_m_per_h',
         'log_threat', 'threat_normed', 'dist_frac_closed',
         'month_sin', 'month_cos', 'quality', 'log_risk', 'd_5km', 'd_50km']
COX_F = [f for f in COX_F if f in FEATS]

oof_cox  = np.zeros((len(X), 4))
test_cox_folds = []

for fold, (tr, va) in enumerate(CV.split(X, y_event.astype(int))):
    sc_c = StandardScaler()
    X_tr = sc_c.fit_transform(train[COX_F].values[tr])
    X_va = sc_c.transform(train[COX_F].values[va])
    X_te = sc_c.transform(test[COX_F].values)
    
    df_tr = pd.DataFrame(X_tr, columns=COX_F)
    df_tr['dur'] = y_time[tr]; df_tr['ev'] = y_event[tr].astype(int)
    
    try:
        cph = CoxPHFitter(penalizer=0.3, l1_ratio=0.1)
        cph.fit(df_tr, duration_col='dur', event_col='ev')
        sv_va = cph.predict_survival_function(pd.DataFrame(X_va, columns=COX_F), times=HORIZONS)
        oof_cox[va] = 1 - sv_va.T.values
        sv_te = cph.predict_survival_function(pd.DataFrame(X_te, columns=COX_F), times=HORIZONS)
        test_cox_folds.append(1 - sv_te.T.values)
    except Exception as e:
        print(f"  Cox fold {fold} failed: {e}")
        oof_cox[va] = 0.30
        test_cox_folds.append(np.full((len(X_te), 4), 0.30))

test_cox = np.mean(test_cox_folds, axis=0)
ma, pa = eval_auc(y_time, y_event, oof_cox)
ml, pl = eval_ll(y_time, y_event, oof_cox)
print(f"Cox OOF: AUC={ma:.4f} [{', '.join(f'{a:.3f}' for a in pa)}]  LL={ml:.4f}")
oofs['cox']  = oof_cox
tests['cox'] = test_cox


# ─── GB (sklearn) per-horizon ────────────────────────────────────────────────
print("\n" + "="*70)
print("GradientBoosting (sklearn) per-horizon")

oof_gb  = np.zeros((len(X), 4))
test_gb = np.zeros((len(X_test), 4))

for j, h in enumerate(HORIZONS):
    y_h = make_labels(y_time, y_event, h)
    oof_j = np.zeros(len(X))
    test_j_folds = []
    
    for fold, (tr, va) in enumerate(CV.split(X, y_h)):
        m = GradientBoostingClassifier(
            n_estimators=400, learning_rate=0.03, max_depth=4,
            min_samples_split=8, min_samples_leaf=5,
            subsample=0.8, max_features='sqrt', random_state=fold*7
        )
        m.fit(X[tr], y_h[tr])
        oof_j[va] = m.predict_proba(X[va])[:, 1]
        test_j_folds.append(m.predict_proba(X_test)[:, 1])
    
    oof_gb[:, j] = oof_j
    test_gb[:, j] = np.mean(test_j_folds, axis=0)
    print(f"  h={h}h: AUC={safe_auc(y_h, oof_j):.4f}")

ma, pa = eval_auc(y_time, y_event, oof_gb)
ml, pl = eval_ll(y_time, y_event, oof_gb)
print(f"GB OOF: AUC={ma:.4f} [{', '.join(f'{a:.3f}' for a in pa)}]  LL={ml:.4f}")
oofs['gb']  = oof_gb
tests['gb'] = test_gb


# ─── PSEUDO-LABEL AUGMENTATION ───────────────────────────────────────────────
# Use RSF's survival estimates as soft labels for censored data
print("\n" + "="*70)
print("Pseudo-label augmentation using RSF")

# For each horizon, replace censored labels with RSF probability estimates
oof_pl  = np.zeros((len(X), 4))
test_pl = np.zeros((len(X_test), 4))

for j, h in enumerate(HORIZONS):
    # Mix: hard labels for events, soft (RSF) for censored
    y_mixed = np.where(
        y_event,
        make_labels(y_time, y_event, h).astype(float),  # hard for events
        clip(oof_rsf[:, j])  # RSF soft label for censored
    )
    
    oof_j = np.zeros(len(X))
    test_j_folds = []
    
    for fold, (tr, va) in enumerate(CV.split(X, y_event.astype(int))):
        # Train on mixed labels
        m = xgb.XGBRegressor(
            objective='reg:squarederror',
            n_estimators=300, learning_rate=0.03, max_depth=4,
            subsample=0.8, colsample_bytree=0.7,
            reg_alpha=1.0, reg_lambda=2.0,
            random_state=fold*13, n_jobs=-1, verbosity=0,
        )
        m.fit(X[tr], y_mixed[tr])
        oof_j[va] = m.predict(X[va])
        test_j_folds.append(m.predict(X_test))
    
    oof_pl[:, j] = clip(oof_j)
    test_pl[:, j] = clip(np.mean(test_j_folds, axis=0))
    print(f"  h={h}h: AUC={safe_auc(make_labels(y_time, y_event, h), oof_pl[:, j]):.4f}")

ma, pa = eval_auc(y_time, y_event, oof_pl)
print(f"Pseudo-label OOF: AUC={ma:.4f} [{', '.join(f'{a:.3f}' for a in pa)}]")
oofs['pl']  = oof_pl
tests['pl'] = test_pl


# ─── OOF SUMMARY ────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("OOF PERFORMANCE SUMMARY (BUG-FIXED):")
names = list(oofs.keys())
for name in names:
    o = oofs[name]
    ma, pa = eval_auc(y_time, y_event, o)
    ml, pl = eval_ll(y_time, y_event, o)
    print(f"  {name:5s}: AUC={ma:.4f} [{', '.join(f'{a:.3f}' for a in pa)}]  LL={ml:.4f}")


# ─── FAST GREEDY ENSEMBLE WEIGHTS ────────────────────────────────────────────
# Replaces slow Nelder-Mead (which stalls like V3) with fast greedy + grid search
print("\n" + "="*70)
print("Fast greedy ensemble weights (per-horizon):")

o_list = [oofs[n] for n in names]
t_list = [tests[n] for n in names]

# Greedy: try each model solo, then add best-mixing second, etc.
best_w = []
for j, h in enumerate(HORIZONS):
    y_h = make_labels(y_time, y_event, h)
    
    # Start with best solo model
    solo_aucs = [safe_auc(y_h, o[:, j]) for o in o_list]
    best_idx = int(np.argmax(solo_aucs))
    
    # Grid search over top-3 models with steps of 0.05
    top3 = np.argsort(solo_aucs)[-3:][::-1]
    best_auc_val = solo_aucs[best_idx]
    best_weights = np.zeros(len(names))
    best_weights[best_idx] = 1.0
    
    # Try all pairs/triples of top-3 with grid
    for w1 in np.arange(0.1, 1.0, 0.05):
        for w2 in np.arange(0.0, 1.0 - w1 + 0.01, 0.05):
            w3 = 1.0 - w1 - w2
            if w3 < 0: continue
            w = np.zeros(len(names))
            w[top3[0]] = w1
            if len(top3) > 1: w[top3[1]] = w2
            if len(top3) > 2: w[top3[2]] = w3
            w = w / w.sum()
            pred = sum(wi * o[:, j] for wi, o in zip(w, o_list))
            auc_val = safe_auc(y_h, pred)
            if auc_val > best_auc_val:
                best_auc_val = auc_val
                best_weights = w.copy()
    
    best_w.append(best_weights)
    nz = [(n, w) for n, w in zip(names, best_weights) if w > 0.01]
    wstr = '  '.join(f'{n}:{w:.3f}' for n, w in nz)
    print(f"  h={h}h: {wstr}  AUC={best_auc_val:.4f}")

best_w = np.array(best_w)

# Build ensemble
ens_oof  = np.zeros((len(X), 4))
ens_test = np.zeros((len(X_test), 4))
for j in range(4):
    for k, (o, t) in enumerate(zip(o_list, t_list)):
        ens_oof[:, j]  += best_w[j, k] * o[:, j]
        ens_test[:, j] += best_w[j, k] * t[:, j]

ma_ens, pa_ens = eval_auc(y_time, y_event, ens_oof)
ml_ens, pl_ens = eval_ll(y_time, y_event, ens_oof)
print(f"\nGreedy ensemble OOF: AUC={ma_ens:.4f} [{', '.join(f'{a:.3f}' for a in pa_ens)}]  LL={ml_ens:.4f}")


# ─── CALIBRATION ─────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("Platt calibration...")

cal_test = np.zeros_like(ens_test)
cal_oof  = np.zeros_like(ens_oof)

for j, h in enumerate(HORIZONS):
    y_h = make_labels(y_time, y_event, h)
    if len(np.unique(y_h)) >= 2:
        cal_test[:, j], cal_oof[:, j] = platt_calibrate(ens_oof[:, j], ens_test[:, j], y_h)
    else:
        cal_test[:, j] = ens_test[:, j]
        cal_oof[:, j]  = ens_oof[:, j]

ma_cal, pa_cal = eval_auc(y_time, y_event, cal_oof)
ml_cal, pl_cal = eval_ll(y_time, y_event, cal_oof)
print(f"Calibrated OOF: AUC={ma_cal:.4f} [{', '.join(f'{a:.3f}' for a in pa_cal)}]  LL={ml_cal:.4f}")


# ─── PICK BEST ───────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("Selecting best submission...")

candidates = {
    'weighted_ensemble': (ens_oof, ens_test),
    'calibrated':        (cal_oof, cal_test),
}

if HAS_SKSURV and 'rsf' in oofs and 'lgb' in oofs:
    for alpha in [0.3, 0.4, 0.5, 0.6, 0.7]:
        bo = alpha * oofs['rsf'] + (1-alpha) * oofs['lgb']
        bt = alpha * tests['rsf'] + (1-alpha) * tests['lgb']
        candidates[f'rsf{alpha:.1f}_lgb{1-alpha:.1f}'] = (bo, bt)

best_auc = -np.inf
best_probs = ens_test

for name, (o, t) in candidates.items():
    ma, pa = eval_auc(y_time, y_event, o)
    ml, pl = eval_ll(y_time, y_event, o)
    print(f"  {name:25s}: AUC={ma:.4f}  LL={ml:.4f}")
    if ma > best_auc:
        best_auc = ma
        best_probs = t

print(f"\nBest OOF AUC: {best_auc:.4f}")

# Monotonicity + clip
best_probs = mono(best_probs)
best_probs = clip(best_probs)

viol = sum(1 for i in range(len(best_probs)) for j in range(3)
           if best_probs[i,j] > best_probs[i,j+1]+1e-6)
print(f"Monotonicity violations: {viol}")

# ─── SAVE ────────────────────────────────────────────────────────────────────
sub = pd.DataFrame({
    'event_id': test['event_id'],
    'prob_12h': best_probs[:, 0],
    'prob_24h': best_probs[:, 1],
    'prob_48h': best_probs[:, 2],
    'prob_72h': best_probs[:, 3],
})
assert list(sub['event_id']) == list(sample['event_id'])

fname = SUB_DIR / "submission_v5_fixed.csv"
sub.to_csv(fname, index=False)
print(f"\nSaved: {fname}")

print(f"\nProbability stats:")
for j, h in enumerate(HORIZONS):
    p = best_probs[:, j]
    print(f"  prob_{h}h: min={p.min():.4f}  q25={np.percentile(p,25):.4f}  med={np.median(p):.4f}  q75={np.percentile(p,75):.4f}  max={p.max():.4f}")

print("\nV5 COMPLETE!")
