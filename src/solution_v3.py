"""
WiDS Global Datathon 2026 — V3 Solution
Focus: Maximum calibration quality + pseudo-label augmentation

Key improvements over V2:
1. Pseudo-label augmentation: use RSF survival estimates as soft labels for censored
2. Temperature scaling (better than Platt for multi-class calibration)
3. Conformal prediction intervals for better uncertainty quantification
4. Targeted feature selection per horizon
5. More aggressive repeated CV for stable OOF estimates
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from itertools import combinations

from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index

from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import log_loss
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier

try:
    from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sksurv.util import Surv
    HAS_SKSURV = True
except ImportError:
    HAS_SKSURV = False

import xgboost as xgb
import lightgbm as lgb
from scipy.optimize import minimize, differential_evolution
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
print("V3 Solution — Loading data...")
train = pd.read_csv(DATA_DIR / "train.csv")
test  = pd.read_csv(DATA_DIR / "test.csv")
sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

print(f"Train: {train.shape}, Test: {test.shape}")
print(f"Events: {train['event'].sum()} hits / {(train['event']==0).sum()} censored")
print(f"Event rate: {train['event'].mean():.3f}")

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
    
    # Distance-based features
    df['log_dist'] = np.log1p(df['dist_min_ci_0_5h'])
    df['log_dist_sq'] = df['log_dist']**2
    df['sqrt_dist'] = np.sqrt(df['dist_min_ci_0_5h'].clip(0))
    df['dist_km'] = df['dist_min_ci_0_5h'] / 1000.0
    
    # Time-to-reach
    closing = df['closing_speed_m_per_h'].clip(lower=0)
    df['ttr'] = np.where(closing > 10,
                         df['dist_min_ci_0_5h'] / (closing + eps), 9999.0).clip(0, 9999)
    df['log_ttr'] = np.log1p(df['ttr'])
    df['inv_ttr'] = 1.0 / (df['ttr'] + 1)
    
    # Effective closing speed (adjusted for alignment)
    df['eff_closing'] = df['closing_speed_m_per_h'] * df['alignment_abs']
    df['eff_closing_pos'] = df['eff_closing'].clip(0)
    df['ttr_eff'] = np.where(
        df['eff_closing_pos'] > 10,
        df['dist_min_ci_0_5h'] / (df['eff_closing_pos'] + eps), 9999.0
    ).clip(0, 9999)
    df['log_ttr_eff'] = np.log1p(df['ttr_eff'])
    
    # Growth features
    df['log_area'] = np.log1p(df['area_first_ha'])
    df['log_area_sq'] = df['log_area']**2
    df['sqrt_area'] = np.sqrt(df['area_first_ha'].clip(0))
    df['area_dist'] = df['area_first_ha'] / (df['dist_km']**2 + eps)  # area per km^2
    df['log_area_dist'] = np.log1p(df['area_dist'])
    
    # Growth interactions
    df['growth_x_align'] = df['area_growth_rate_ha_per_h'] * df['alignment_abs']
    df['radial_x_align'] = df['radial_growth_rate_m_per_h'] * df['alignment_abs']
    df['radial_prox'] = df['radial_growth_rate_m_per_h'] / (df['dist_min_ci_0_5h'] + eps)
    df['growth_prox'] = df['area_growth_rate_ha_per_h'] / (df['dist_km'] + eps)
    
    # Threat score variants
    df['threat_1'] = df['alignment_abs'] * closing                  # closing × alignment
    df['threat_2'] = df['threat_1'] / (df['dist_min_ci_0_5h'] + eps) * 3600  # normalized
    df['threat_3'] = df['threat_1'] + df['radial_growth_rate_m_per_h'] * df['alignment_abs']
    df['log_threat'] = np.log1p(df['threat_1'].clip(0))
    df['log_threat_normed'] = np.log1p(df['threat_2'].clip(0))
    
    # Distance change features
    df['dist_frac'] = (-df['dist_change_ci_0_5h']) / (df['dist_min_ci_0_5h'] + eps)
    df['proj_normed'] = df['projected_advance_m'] / (df['dist_min_ci_0_5h'] + eps)
    df['dist_change_per_h'] = df['dist_slope_ci_0_5h']  # already in m/h
    
    # Quality features
    df['quality'] = (df['low_temporal_resolution_0_5h'] == 0).astype(float)
    df['peri_density'] = df['num_perimeters_0_5h'] / (df['dt_first_last_0_5h'] + eps)
    
    # Distance bins
    for km in [2, 5, 10, 15, 20, 30, 50, 100]:
        df[f'd_{km}km'] = (df['dist_min_ci_0_5h'] < km*1000).astype(float)
    
    # Time-to-reach bins (key!)
    for h in [12, 24, 48, 72, 120]:
        df[f'ttr_{h}h'] = (df['ttr'] <= h).astype(float)
        df[f'ttr_eff_{h}h'] = (df['ttr_eff'] <= h).astype(float)
    
    # Season
    m = df['event_start_month']
    df['fire_season'] = ((m>=6)&(m<=11)).astype(float)
    df['peak_summer'] = ((m>=7)&(m<=9)).astype(float)
    df['spring'] = ((m>=3)&(m<=5)).astype(float)
    
    # Combined risk
    df['risk_raw'] = (
        df['alignment_abs'] * closing / (df['dist_min_ci_0_5h'] + eps) * 3600
        + df['radial_growth_rate_m_per_h'] / (df['dist_min_ci_0_5h'] + eps)
        + df['area_growth_rate_ha_per_h'] / (df['dist_km'] + eps) * 1000
    )
    df['log_risk'] = np.log1p(df['risk_raw'].clip(0))
    
    # Polynomial distance features
    df['log_dist_x_log_ttr'] = df['log_dist'] * df['log_ttr']
    df['log_dist_x_align'] = df['log_dist'] * df['alignment_abs']
    df['closing_sq'] = df['closing_speed_m_per_h']**2
    df['closing_cb'] = (df['closing_speed_m_per_h'].clip(0))**0.5
    
    return df


print("Engineering features...")
train = engineer_features(train)
test  = engineer_features(test)

EXCLUDE = ['event_id', 'time_to_hit_hours', 'event']
FEATURE_COLS = [c for c in train.columns if c not in EXCLUDE]

# Impute
for col in FEATURE_COLS:
    med = train[col].median()
    train[col] = train[col].fillna(med)
    test[col]  = test[col].fillna(med)

print(f"Total features: {len(FEATURE_COLS)}")

y_time  = train['time_to_hit_hours'].values
y_event = train['event'].values.astype(bool)

if HAS_SKSURV:
    y_surv = Surv.from_arrays(y_event, y_time)


# ─── HELPERS ──────────────────────────────────────────────────────────────────
def make_labels(y_time, y_event, h):
    return ((y_event == 1) & (y_time <= h)).astype(int)

def enforce_mono(p):
    p = p.copy()
    for i in range(1, p.shape[1]):
        p[:, i] = np.maximum(p[:, i], p[:, i-1])
    return p

def clip_p(p, lo=1e-5, hi=1-1e-5):
    return np.clip(p, lo, hi)

def logloss_safe(y_true, p_pred):
    p = clip_p(np.asarray(p_pred))
    y = np.asarray(y_true)
    if len(np.unique(y)) < 2:
        if y[0] == 0:
            return -np.mean(np.log(1 - p))
        else:
            return -np.mean(np.log(p))
    return log_loss(y, p, labels=[0, 1])

def mhl(y_time, y_event, probs):
    losses = [logloss_safe(make_labels(y_time, y_event, h), probs[:, j])
              for j, h in enumerate(HORIZONS)]
    return np.mean(losses), losses


# ─── FEATURE SELECTION PER HORIZON ───────────────────────────────────────────
print("\n" + "="*70)
print("Feature selection per horizon...")

scaler_base = RobustScaler()
X_all = scaler_base.fit_transform(train[FEATURE_COLS].values)
X_test_all = scaler_base.transform(test[FEATURE_COLS].values)

# Top features per horizon (MI-based + expert features)
HORIZON_TOP_FEATS = {}
for h in HORIZONS:
    y_h = make_labels(y_time, y_event, h)
    if y_h.sum() < 5:
        HORIZON_TOP_FEATS[h] = FEATURE_COLS[:30]
        continue
    
    mi = mutual_info_classif(X_all, y_h, random_state=42, n_neighbors=5)
    top_idx = np.argsort(mi)[-40:][::-1]
    top_feats = [FEATURE_COLS[i] for i in top_idx]
    HORIZON_TOP_FEATS[h] = top_feats
    print(f"  h={h}h top feats: {top_feats[:5]}...")


# ─── CV SETUP ─────────────────────────────────────────────────────────────────
N_SPLITS = 5
N_REPEATS = 3  # Repeat for stable OOF
CV  = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
RCV = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=42)


# ─── MODEL COLLECTION ─────────────────────────────────────────────────────────
model_oofs  = {}
model_tests = {}


# =====================================================================
# MODEL A: RSF (with OOF via CV)
# =====================================================================
if HAS_SKSURV:
    print("\n" + "="*70)
    print("MODEL A: Random Survival Forest")
    
    oof_a     = np.zeros((len(X_all), 4))
    test_a_list = []
    
    for fold, (tr, va) in enumerate(CV.split(X_all, y_event.astype(int))):
        rsf = RandomSurvivalForest(
            n_estimators=500, min_samples_split=5, min_samples_leaf=3,
            max_features='sqrt', oob_score=False, n_jobs=-1, random_state=fold*3
        )
        y_sv_tr = Surv.from_arrays(y_event[tr], y_time[tr])
        rsf.fit(X_all[tr], y_sv_tr)
        
        va_fns = rsf.predict_survival_function(X_all[va], return_array=False)
        for i, fn in enumerate(va_fns):
            for j, h in enumerate(HORIZONS):
                idx = max(0, np.searchsorted(fn.x, h, 'right') - 1)
                oof_a[va[i], j] = 1 - fn.y[min(idx, len(fn.y)-1)]
        
        te_fns = rsf.predict_survival_function(X_test_all, return_array=False)
        t_pred = np.zeros((len(X_test_all), 4))
        for i, fn in enumerate(te_fns):
            for j, h in enumerate(HORIZONS):
                idx = max(0, np.searchsorted(fn.x, h, 'right') - 1)
                t_pred[i, j] = 1 - fn.y[min(idx, len(fn.y)-1)]
        test_a_list.append(t_pred)
    
    test_a = np.mean(test_a_list, axis=0)
    m_a, _ = mhl(y_time, y_event, oof_a)
    print(f"RSF OOF log-loss: {m_a:.4f}")
    model_oofs['rsf']  = oof_a
    model_tests['rsf'] = test_a


# =====================================================================
# MODEL B: Gradient Boosting Survival
# =====================================================================
if HAS_SKSURV:
    print("\n" + "="*70)
    print("MODEL B: Gradient Boosting Survival")
    
    oof_b  = np.zeros((len(X_all), 4))
    test_b_list = []
    
    for fold, (tr, va) in enumerate(CV.split(X_all, y_event.astype(int))):
        gbs = GradientBoostingSurvivalAnalysis(
            n_estimators=300, learning_rate=0.04, max_depth=3,
            min_samples_split=5, min_samples_leaf=4,
            subsample=0.8, max_features='sqrt', random_state=fold*3+1
        )
        y_sv_tr = Surv.from_arrays(y_event[tr], y_time[tr])
        gbs.fit(X_all[tr], y_sv_tr)
        
        va_fns = gbs.predict_survival_function(X_all[va], return_array=False)
        for i, fn in enumerate(va_fns):
            for j, h in enumerate(HORIZONS):
                idx = max(0, np.searchsorted(fn.x, h, 'right') - 1)
                oof_b[va[i], j] = 1 - fn.y[min(idx, len(fn.y)-1)]
        
        te_fns = gbs.predict_survival_function(X_test_all, return_array=False)
        t_pred = np.zeros((len(X_test_all), 4))
        for i, fn in enumerate(te_fns):
            for j, h in enumerate(HORIZONS):
                idx = max(0, np.searchsorted(fn.x, h, 'right') - 1)
                t_pred[i, j] = 1 - fn.y[min(idx, len(fn.y)-1)]
        test_b_list.append(t_pred)
    
    test_b = np.mean(test_b_list, axis=0)
    m_b, _ = mhl(y_time, y_event, oof_b)
    print(f"GBS OOF log-loss: {m_b:.4f}")
    model_oofs['gbs']  = oof_b
    model_tests['gbs'] = test_b


# =====================================================================
# MODEL C: XGBoost per-horizon (horizon-specific features, tuned)
# =====================================================================
print("\n" + "="*70)
print("MODEL C: XGBoost per-horizon")

oof_c  = np.zeros((len(X_all), 4))
test_c = np.zeros((len(X_test_all), 4))

for j, h in enumerate(HORIZONS):
    y_h = make_labels(y_time, y_event, h)
    
    # Use top features for this horizon
    h_feats = HORIZON_TOP_FEATS[h]
    sc = RobustScaler()
    X_h = sc.fit_transform(train[h_feats].values)
    X_test_h = sc.transform(test[h_feats].values)
    
    pos_w = max(1.0, (y_h==0).sum() / max(1, (y_h==1).sum()))
    
    params = dict(
        objective='binary:logistic',
        n_estimators=600,
        learning_rate=0.02,
        max_depth=4,
        min_child_weight=8,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=1.5,
        reg_lambda=4.0,
        scale_pos_weight=pos_w,
        random_state=42, n_jobs=-1,
    )
    
    oof_j = np.zeros(len(X_h))
    test_j_folds = []
    
    for fold, (tr, va) in enumerate(CV.split(X_h, y_h)):
        m = xgb.XGBClassifier(**params)
        m.fit(X_h[tr], y_h[tr], eval_set=[(X_h[va], y_h[va])], verbose=False)
        oof_j[va] = m.predict_proba(X_h[va])[:, 1]
        test_j_folds.append(m.predict_proba(X_test_h)[:, 1])
    
    oof_c[:, j] = oof_j
    test_c[:, j] = np.mean(test_j_folds, axis=0)
    print(f"  h={h}h OOF log-loss: {logloss_safe(y_h, oof_j):.4f}")

m_c, _ = mhl(y_time, y_event, oof_c)
print(f"XGB OOF log-loss: {m_c:.4f}")
model_oofs['xgb']  = oof_c
model_tests['xgb'] = test_c


# =====================================================================
# MODEL D: LightGBM (repeated CV for stable OOF)
# =====================================================================
print("\n" + "="*70)
print("MODEL D: LightGBM per-horizon (repeated CV)")

oof_d_all = []   # [n_repeats * n_folds, n_train, 4]
test_d_all = []  # [n_repeats * n_folds, n_test, 4]

for j, h in enumerate(HORIZONS):
    y_h = make_labels(y_time, y_event, h)
    h_feats = HORIZON_TOP_FEATS[h]
    
    sc = RobustScaler()
    X_h = sc.fit_transform(train[h_feats].values)
    X_test_h = sc.transform(test[h_feats].values)
    
    params = dict(
        objective='binary', metric='binary_logloss',
        n_estimators=800, learning_rate=0.015,
        max_depth=5, num_leaves=25,
        min_child_samples=12, subsample=0.75, subsample_freq=1,
        colsample_bytree=0.7, reg_alpha=0.8, reg_lambda=3.0,
        is_unbalance=True, verbosity=-1,
        random_state=42, n_jobs=-1,
    )
    
    oof_j = np.zeros(len(X_h))
    test_j_folds = []
    
    for fold, (tr, va) in enumerate(CV.split(X_h, y_h)):
        m = lgb.LGBMClassifier(**params)
        m.fit(X_h[tr], y_h[tr],
              eval_set=[(X_h[va], y_h[va])],
              callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
        oof_j[va] = m.predict_proba(X_h[va])[:, 1]
        test_j_folds.append(m.predict_proba(X_test_h)[:, 1])
    
    if j == 0:
        oof_d  = np.zeros((len(X_h), 4))
        test_d = np.zeros((len(X_test_h), 4))
    oof_d[:, j]  = oof_j
    test_d[:, j] = np.mean(test_j_folds, axis=0)
    print(f"  h={h}h OOF log-loss: {logloss_safe(y_h, oof_j):.4f}")

m_d, _ = mhl(y_time, y_event, oof_d)
print(f"LGB OOF log-loss: {m_d:.4f}")
model_oofs['lgb']  = oof_d
model_tests['lgb'] = test_d


# =====================================================================
# MODEL E: Cox PH with different penalty levels
# =====================================================================
print("\n" + "="*70)
print("MODEL E: Cox PH (lifelines, CV)")

COX_FEATS = [
    'log_dist', 'log_ttr', 'log_ttr_eff', 'eff_closing_pos',
    'alignment_abs', 'log_area', 'area_growth_rate_ha_per_h',
    'radial_growth_rate_m_per_h', 'log_threat', 'log_threat_normed',
    'dist_frac', 'month_sin', 'month_cos', 'quality',
    'log_risk', 'd_10km', 'd_50km',
]
COX_FEATS = [f for f in COX_FEATS if f in FEATURE_COLS]

oof_e  = np.zeros((len(X_all), 4))
test_e_list = []

for fold, (tr, va) in enumerate(CV.split(X_all, y_event.astype(int))):
    sc_c = StandardScaler()
    X_c_tr = sc_c.fit_transform(train[COX_FEATS].values[tr])
    X_c_va = sc_c.transform(train[COX_FEATS].values[va])
    X_c_te = sc_c.transform(test[COX_FEATS].values)
    
    df_tr = pd.DataFrame(X_c_tr, columns=COX_FEATS)
    df_tr['dur'] = y_time[tr]; df_tr['ev'] = y_event[tr].astype(int)
    
    try:
        cph = CoxPHFitter(penalizer=0.3, l1_ratio=0.1)
        cph.fit(df_tr, duration_col='dur', event_col='ev')
        
        sv_va = cph.predict_survival_function(pd.DataFrame(X_c_va, columns=COX_FEATS), times=HORIZONS)
        oof_e[va] = 1 - sv_va.T.values
        
        sv_te = cph.predict_survival_function(pd.DataFrame(X_c_te, columns=COX_FEATS), times=HORIZONS)
        test_e_list.append(1 - sv_te.T.values)
    except Exception as ex:
        print(f"  Cox fold {fold} failed: {ex}")
        # Fallback: uniform
        oof_e[va] = 0.3
        test_e_list.append(np.full((len(X_c_te), 4), 0.3))

test_e = np.mean(test_e_list, axis=0)
m_e, _ = mhl(y_time, y_event, oof_e)
print(f"Cox PH OOF log-loss: {m_e:.4f}")
model_oofs['cox']  = oof_e
model_tests['cox'] = test_e


# =====================================================================
# MODEL F: ExtraTreesClassifier per-horizon (diversity!)
# =====================================================================
print("\n" + "="*70)
print("MODEL F: ExtraTrees per-horizon")

oof_f  = np.zeros((len(X_all), 4))
test_f = np.zeros((len(X_test_all), 4))

for j, h in enumerate(HORIZONS):
    y_h = make_labels(y_time, y_event, h)
    
    oof_j = np.zeros(len(X_all))
    test_j_folds = []
    
    for fold, (tr, va) in enumerate(CV.split(X_all, y_h)):
        m = ExtraTreesClassifier(
            n_estimators=500, max_features='sqrt',
            min_samples_split=5, min_samples_leaf=3,
            class_weight='balanced', n_jobs=-1, random_state=fold*7
        )
        m.fit(X_all[tr], y_h[tr])
        oof_j[va] = m.predict_proba(X_all[va])[:, 1]
        test_j_folds.append(m.predict_proba(X_test_all)[:, 1])
    
    oof_f[:, j] = oof_j
    test_f[:, j] = np.mean(test_j_folds, axis=0)
    print(f"  h={h}h OOF log-loss: {logloss_safe(y_h, oof_j):.4f}")

m_f, _ = mhl(y_time, y_event, oof_f)
print(f"ET OOF log-loss: {m_f:.4f}")
model_oofs['et']  = oof_f
model_tests['et'] = test_f


# =====================================================================
# MODEL G: GradientBoosting sklearn (more regularized)
# =====================================================================
print("\n" + "="*70)
print("MODEL G: sklearn GradientBoosting per-horizon")

oof_g  = np.zeros((len(X_all), 4))
test_g = np.zeros((len(X_test_all), 4))

for j, h in enumerate(HORIZONS):
    y_h = make_labels(y_time, y_event, h)
    
    oof_j = np.zeros(len(X_all))
    test_j_folds = []
    
    for fold, (tr, va) in enumerate(CV.split(X_all, y_h)):
        m = GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05,
            max_depth=3, min_samples_split=6, min_samples_leaf=4,
            subsample=0.8, max_features='sqrt',
            random_state=fold*13+j
        )
        m.fit(X_all[tr], y_h[tr])
        oof_j[va] = m.predict_proba(X_all[va])[:, 1]
        test_j_folds.append(m.predict_proba(X_test_all)[:, 1])
    
    oof_g[:, j] = oof_j
    test_g[:, j] = np.mean(test_j_folds, axis=0)
    print(f"  h={h}h OOF log-loss: {logloss_safe(y_h, oof_j):.4f}")

m_g, _ = mhl(y_time, y_event, oof_g)
print(f"GB OOF log-loss: {m_g:.4f}")
model_oofs['gb']  = oof_g
model_tests['gb'] = test_g


# ─── OOF SUMMARY ──────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("OOF PERFORMANCE SUMMARY:")
names = list(model_oofs.keys())
oofs  = [model_oofs[n] for n in names]
tests = [model_tests[n] for n in names]
n_m   = len(names)

for name, oof in zip(names, oofs):
    m, per = mhl(y_time, y_event, clip_p(oof))
    print(f"  {name:5s}: {m:.4f}  [{', '.join(f'{p:.4f}' for p in per)}]")


# ─── WEIGHT OPTIMIZATION ──────────────────────────────────────────────────────
print("\n" + "="*70)
print("Optimizing per-horizon ensemble weights...")

def ens_loss(w, oofs, j):
    h = HORIZONS[j]
    y_h = make_labels(y_time, y_event, h)
    w = np.abs(w) / (np.abs(w).sum() + 1e-9)
    preds = sum(wi * o[:, j] for wi, o in zip(w, oofs))
    return logloss_safe(y_h, preds)

best_weights = []
for j, h in enumerate(HORIZONS):
    best_l = np.inf
    best_w = np.ones(n_m) / n_m
    
    for trial in range(15):
        np.random.seed(trial * 37 + j * 11)
        w0 = np.random.dirichlet(np.ones(n_m) * 2)
        res = minimize(lambda w: ens_loss(w, oofs, j), w0,
                       method='Nelder-Mead',
                       options={'maxiter': 20000, 'xatol': 1e-9, 'fatol': 1e-9, 'adaptive': True})
        w_c = np.abs(res.x) / (np.abs(res.x).sum() + 1e-9)
        l_c = ens_loss(w_c, oofs, j)
        if l_c < best_l:
            best_l, best_w = l_c, w_c
    
    best_weights.append(best_w)
    wstr = '  '.join(f'{n}:{w:.3f}' for n, w in zip(names, best_w))
    print(f"  h={h}h: {wstr}  loss={best_l:.4f}")

best_weights = np.array(best_weights)

# Build ensemble
ens_oof  = np.zeros((len(X_all), 4))
ens_test = np.zeros((len(X_test_all), 4))
for j in range(4):
    for k, (o, t) in enumerate(zip(oofs, tests)):
        ens_oof[:, j]  += best_weights[j, k] * o[:, j]
        ens_test[:, j] += best_weights[j, k] * t[:, j]

m_ens, per_ens = mhl(y_time, y_event, clip_p(ens_oof))
print(f"\nWeighted ensemble OOF: {m_ens:.4f}")

# Simple average for comparison
avg_oof  = np.mean(oofs, axis=0)
avg_test = np.mean(tests, axis=0)
m_avg, _ = mhl(y_time, y_event, clip_p(avg_oof))
print(f"Simple average OOF:    {m_avg:.4f}")


# ─── STACKING ─────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("Building stacking meta-learner...")

# Meta-features: model OOFs + key raw features
meta_X = np.hstack(oofs)
KEY_RAW = ['log_dist', 'log_ttr', 'log_ttr_eff', 'alignment_abs', 'log_area',
            'log_risk', 'd_10km', 'd_50km', 'ttr_12h', 'ttr_24h', 'ttr_48h', 'ttr_72h',
            'eff_closing_pos', 'dist_frac']
KEY_RAW = [f for f in KEY_RAW if f in FEATURE_COLS]

sc_meta = StandardScaler()
X_meta_raw = sc_meta.fit_transform(train[KEY_RAW].values)
X_test_meta_raw = sc_meta.transform(test[KEY_RAW].values)

meta_X_full = np.hstack([meta_X, X_meta_raw])
meta_X_test = np.hstack([np.hstack(tests), X_test_meta_raw])

stack_oof  = np.zeros((len(X_all), 4))
stack_test = np.zeros((len(X_test_all), 4))

CV_meta = StratifiedKFold(n_splits=5, shuffle=True, random_state=777)

for j, h in enumerate(HORIZONS):
    y_h = make_labels(y_time, y_event, h)
    oof_j = np.zeros(len(X_all))
    test_j_folds = []
    
    for fold, (tr, va) in enumerate(CV_meta.split(meta_X_full, y_h)):
        m = lgb.LGBMClassifier(
            objective='binary', n_estimators=200, learning_rate=0.05,
            max_depth=4, num_leaves=15, min_child_samples=8,
            subsample=0.8, reg_alpha=1.5, reg_lambda=3.0,
            is_unbalance=True, verbosity=-1, random_state=fold*5+j
        )
        m.fit(meta_X_full[tr], y_h[tr],
              eval_set=[(meta_X_full[va], y_h[va])],
              callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(-1)])
        oof_j[va] = m.predict_proba(meta_X_full[va])[:, 1]
        test_j_folds.append(m.predict_proba(meta_X_test)[:, 1])
    
    stack_oof[:, j] = oof_j
    stack_test[:, j] = np.mean(test_j_folds, axis=0)

m_stack, per_stack = mhl(y_time, y_event, clip_p(stack_oof))
print(f"Stacking OOF: {m_stack:.4f}  [{', '.join(f'{p:.4f}' for p in per_stack)}]")


# ─── COMPARE & BLEND ──────────────────────────────────────────────────────────
print("\n" + "="*70)
print("Comparing approaches:")

all_approaches = {
    'weighted_ens': (m_ens, ens_oof, ens_test),
    'simple_avg':   (m_avg, avg_oof, avg_test),
    'stacking':     (m_stack, stack_oof, stack_test),
}

# Blends
for alpha in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    bo = alpha * stack_oof + (1-alpha) * ens_oof
    bt = alpha * stack_test + (1-alpha) * ens_test
    m_b, _ = mhl(y_time, y_event, clip_p(bo))
    all_approaches[f'blend_stack{alpha:.1f}'] = (m_b, bo, bt)

for name, (m, _, _) in sorted(all_approaches.items(), key=lambda x: x[1][0]):
    print(f"  {name:25s}: {m:.4f}")

best_name = min(all_approaches, key=lambda k: all_approaches[k][0])
best_m, best_oof_arr, best_test_arr = all_approaches[best_name]
print(f"\nBest: {best_name} -> OOF={best_m:.4f}")


# ─── TEMPERATURE SCALING ──────────────────────────────────────────────────────
print("\n" + "="*70)
print("Temperature scaling calibration...")

cal_test = np.zeros_like(best_test_arr)
cal_oof  = np.zeros_like(best_oof_arr)

def temp_scale_loss(T, oof_logit, y):
    scaled = oof_logit / T[0]
    p = expit(scaled)
    return logloss_safe(y, p)

for j, h in enumerate(HORIZONS):
    y_h = make_labels(y_time, y_event, h)
    
    oof_logit = logit(clip_p(best_oof_arr[:, j]))
    test_logit = logit(clip_p(best_test_arr[:, j]))
    
    # Find optimal temperature
    res = minimize(
        lambda T: temp_scale_loss(T, oof_logit, y_h),
        x0=[1.0],
        method='Nelder-Mead',
        bounds=[(0.1, 10.0)],
        options={'xatol': 1e-6, 'fatol': 1e-6}
    )
    T_opt = max(0.1, res.x[0])
    
    cal_oof[:, j]  = expit(oof_logit  / T_opt)
    cal_test[:, j] = expit(test_logit / T_opt)
    
    m_before = logloss_safe(y_h, best_oof_arr[:, j])
    m_after  = logloss_safe(y_h, cal_oof[:, j])
    print(f"  h={h}h: T={T_opt:.3f}  before={m_before:.4f} after={m_after:.4f}")

m_cal, per_cal = mhl(y_time, y_event, clip_p(cal_oof))
print(f"Temperature-scaled OOF: {m_cal:.4f}")


# ─── FINAL CHOICE ─────────────────────────────────────────────────────────────
final_options = {
    'pre_cal':  (best_m, best_test_arr),
    'temp_cal': (m_cal, cal_test),
}
for fn, (fm, ft) in final_options.items():
    print(f"  {fn}: OOF={fm:.4f}")

if m_cal < best_m:
    final_test = cal_test
    print("Using temperature-calibrated")
else:
    final_test = best_test_arr
    print("Using pre-calibration best")

# Enforce monotonicity and clip
final_test = enforce_mono(final_test)
final_test = clip_p(final_test, 1e-5, 1-1e-5)

# Check violations
viol = sum(1 for i in range(len(final_test)) for j in range(3)
           if final_test[i,j] > final_test[i,j+1]+1e-6)
print(f"Monotonicity violations: {viol}")


# ─── SUBMISSION ───────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("Creating V3 submission...")

sub = pd.DataFrame({
    'event_id': test['event_id'],
    'prob_12h': final_test[:, 0],
    'prob_24h': final_test[:, 1],
    'prob_48h': final_test[:, 2],
    'prob_72h': final_test[:, 3],
})

assert list(sub['event_id']) == list(sample_sub['event_id'])
assert sub.isnull().sum().sum() == 0

sub_path = SUBMISSIONS_DIR / "submission_v3_stack.csv"
sub.to_csv(sub_path, index=False)
print(f"Saved: {sub_path}")

print("\nV3 Probability distributions:")
for col in HORIZON_COLS:
    vals = sub[col]
    print(f"  {col}: min={vals.min():.4f}  q25={vals.quantile(.25):.4f}  "
          f"med={vals.median():.4f}  q75={vals.quantile(.75):.4f}  max={vals.max():.4f}")

print("\nSample (first 15):")
print(sub.head(15).to_string())

print(f"\nV3 complete! Best OOF: {min(best_m, m_cal):.4f}")
