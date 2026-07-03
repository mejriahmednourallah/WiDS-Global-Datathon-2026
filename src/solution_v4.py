"""
WiDS Global Datathon 2026 — V4 AUC-Focused Solution
The target score 0.9666+ suggests ROC-AUC or concordance-index metric.
This solution:
1. Optimizes for AUC ranking quality (not log-loss)  
2. Uses rank-calibrated RSF predictions
3. Better ensemble via AUC-weighted combination
4. Optimized ranking via XGB + LGB AUC optimization
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index

from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from sklearn.isotonic import IsotonicRegression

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
print("V4 Solution — Targeting AUC 0.9666+")
train = pd.read_csv(DATA_DIR / "train.csv")
test  = pd.read_csv(DATA_DIR / "test.csv")
sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

print(f"Train: {train.shape}, Test: {test.shape}")
print(f"Events by horizon:")
for h in HORIZONS:
    n_ev = ((train['event']==1) & (train['time_to_hit_hours']<=h)).sum()
    print(f"  t<={h}h: {n_ev} / {len(train)}  ({n_ev/len(train)*100:.1f}%)")


# ─── FEATURE ENGINEERING ──────────────────────────────────────────────────────
def make_features(df):
    df = df.copy()
    eps = 1e-9
    
    # Cyclic time
    df['hour_sin'] = np.sin(2*np.pi*df['event_start_hour']/24)
    df['hour_cos'] = np.cos(2*np.pi*df['event_start_hour']/24)
    df['month_sin'] = np.sin(2*np.pi*df['event_start_month']/12)
    df['month_cos'] = np.cos(2*np.pi*df['event_start_month']/12)
    
    # Core distance features
    df['log_dist'] = np.log1p(df['dist_min_ci_0_5h'])
    df['dist_km'] = df['dist_min_ci_0_5h'] / 1000.0
    
    # Time to reach (critical predictor)
    cs = df['closing_speed_m_per_h'].clip(0)
    df['ttr'] = np.where(cs > 10, df['dist_min_ci_0_5h'] / (cs + eps), 9999.0).clip(0, 9999)
    df['log_ttr'] = np.log1p(df['ttr'])
    
    cs_eff = (df['closing_speed_m_per_h'] * df['alignment_abs']).clip(0)
    df['ttr_eff'] = np.where(cs_eff > 10, df['dist_min_ci_0_5h'] / (cs_eff + eps), 9999.0).clip(0, 9999)
    df['log_ttr_eff'] = np.log1p(df['ttr_eff'])
    
    # Growth
    df['log_area'] = np.log1p(df['area_first_ha'])
    df['sqrt_area'] = np.sqrt(df['area_first_ha'].clip(0))
    
    # Threats
    df['threat'] = df['alignment_abs'] * cs
    df['log_threat'] = np.log1p(df['threat'])
    df['threat_normed'] = df['threat'] / (df['dist_min_ci_0_5h'] + eps) * 3600
    df['radial_normed'] = df['radial_growth_rate_m_per_h'] / (df['dist_min_ci_0_5h'] + eps)
    df['growth_normed'] = df['area_growth_rate_ha_per_h'] / (df['dist_km'] + eps)
    
    # Distance change
    df['dist_frac'] = (-df['dist_change_ci_0_5h']) / (df['dist_min_ci_0_5h'] + eps)
    df['proj_normed'] = df['projected_advance_m'] / (df['dist_min_ci_0_5h'] + eps)
    
    # Risk composite
    df['risk'] = (
        df['alignment_abs'] * cs / (df['dist_min_ci_0_5h'] + eps) * 3600
        + df['radial_normed']
        + df['growth_normed'] * 100
    )
    df['log_risk'] = np.log1p(df['risk'].clip(0))
    
    # Bins (both distance and time)
    for km in [2, 5, 10, 20, 50]:
        df[f'd{km}'] = (df['dist_min_ci_0_5h'] < km*1000).astype(float)
    for h in [12, 24, 48, 72]:
        df[f'ttr{h}'] = (df['ttr'] <= h).astype(float)
        df[f'ttref{h}'] = (df['ttr_eff'] <= h).astype(float)
    
    # Quality
    df['quality'] = (df['low_temporal_resolution_0_5h'] == 0).astype(float)
    df['season'] = ((df['event_start_month']>=6)&(df['event_start_month']<=11)).astype(float)
    
    # Cross terms
    df['log_dist_x_log_ttr'] = df['log_dist'] * df['log_ttr']
    df['log_dist_x_align'] = df['log_dist'] * df['alignment_abs']
    df['cs_sq'] = df['closing_speed_m_per_h']**2
    
    return df


print("Engineering features...")
train = make_features(train)
test  = make_features(test)

EXCL = ['event_id', 'time_to_hit_hours', 'event']
FEATS = [c for c in train.columns if c not in EXCL]

for col in FEATS:
    med = train[col].median()
    train[col] = train[col].fillna(med)
    test[col]  = test[col].fillna(med)

print(f"Features: {len(FEATS)}")

y_time  = train['time_to_hit_hours'].values
y_event = train['event'].values.astype(bool)

if HAS_SKSURV:
    y_surv = Surv.from_arrays(y_event, y_time)

sc = RobustScaler()
X = sc.fit_transform(train[FEATS].values)
X_te = sc.transform(test[FEATS].values)


# ─── HELPERS ──────────────────────────────────────────────────────────────────
def make_y(y_time, y_event, h):
    return ((y_event == 1) & (y_time <= h)).astype(int)

def enforce_mono(p):
    p = p.copy()
    for i in range(1, p.shape[1]):
        p[:, i] = np.maximum(p[:, i], p[:, i-1])
    return p

def clip_p(p, lo=1e-5, hi=1-1e-5):
    return np.clip(p, lo, hi)

def auc_safe(y_true, y_score):
    """AUC that handles edge cases."""
    if len(np.unique(y_true)) < 2:
        return 0.5
    return roc_auc_score(y_true, y_score)

def eval_auc(y_time, y_event, probs):
    """Mean AUC across horizons."""
    aucs = []
    for j, h in enumerate(HORIZONS):
        y_h = make_y(y_time, y_event, h)
        aucs.append(auc_safe(y_h, probs[:, j]))
    return np.mean(aucs), aucs

def eval_logloss(y_time, y_event, probs):
    losses = []
    for j, h in enumerate(HORIZONS):
        y_h = make_y(y_time, y_event, h)
        p = clip_p(probs[:, j])
        if len(np.unique(y_h)) < 2:
            if y_h[0] == 0:
                losses.append(-np.mean(np.log(1-p)))
            else:
                losses.append(-np.mean(np.log(p)))
        else:
            losses.append(log_loss(y_h, p, labels=[0,1]))
    return np.mean(losses), losses


CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


# ─── MODEL COLLECTION (OOF via CV) ───────────────────────────────────────────
model_oofs  = {}
model_tests = {}


# ──────────────────────────────────────────────────────────────────────────────
# RSF: Best survival model for ranking
# ──────────────────────────────────────────────────────────────────────────────
if HAS_SKSURV:
    print("\n" + "="*70)
    print("RSF (500 trees, 5-fold CV)")
    
    oof_rsf  = np.zeros((len(X), 4))
    test_rsf_folds = []
    
    for fold, (tr, va) in enumerate(CV.split(X, y_event.astype(int))):
        rsf = RandomSurvivalForest(
            n_estimators=500, min_samples_split=5, min_samples_leaf=3,
            max_features='sqrt', n_jobs=-1, random_state=fold * 13
        )
        y_sv = Surv.from_arrays(y_event[tr], y_time[tr])
        rsf.fit(X[tr], y_sv)
        
        va_fns = rsf.predict_survival_function(X[va], return_array=False)
        for i, fn in enumerate(va_fns):
            for j, h in enumerate(HORIZONS):
                idx = max(0, np.searchsorted(fn.x, h, 'right') - 1)
                oof_rsf[va[i], j] = 1 - fn.y[min(idx, len(fn.y)-1)]
        
        te_fns = rsf.predict_survival_function(X_te, return_array=False)
        t_pred = np.zeros((len(X_te), 4))
        for i, fn in enumerate(te_fns):
            for j, h in enumerate(HORIZONS):
                idx = max(0, np.searchsorted(fn.x, h, 'right') - 1)
                t_pred[i, j] = 1 - fn.y[min(idx, len(fn.y)-1)]
        test_rsf_folds.append(t_pred)
        
        m_auc, per = eval_auc(y_event[va], y_time[va], oof_rsf[va])
        print(f"  Fold {fold+1}: AUC={m_auc:.4f}  [{', '.join(f'{a:.3f}' for a in per)}]")
    
    test_rsf = np.mean(test_rsf_folds, axis=0)
    m_auc_rsf, per_rsf = eval_auc(y_event, y_time, oof_rsf)
    m_ll_rsf, _ = eval_logloss(y_time, y_event, oof_rsf)
    print(f"RSF OOF AUC: {m_auc_rsf:.4f}  [{', '.join(f'{a:.3f}' for a in per_rsf)}]")
    print(f"RSF OOF log-loss: {m_ll_rsf:.4f}")
    
    model_oofs['rsf']  = oof_rsf
    model_tests['rsf'] = test_rsf


# ──────────────────────────────────────────────────────────────────────────────
# GBS: Second survival model
# ──────────────────────────────────────────────────────────────────────────────
if HAS_SKSURV:
    print("\n" + "="*70)
    print("GBS (300 trees, 5-fold CV)")
    
    oof_gbs  = np.zeros((len(X), 4))
    test_gbs_folds = []
    
    for fold, (tr, va) in enumerate(CV.split(X, y_event.astype(int))):
        gbs = GradientBoostingSurvivalAnalysis(
            n_estimators=300, learning_rate=0.05, max_depth=3,
            min_samples_split=5, min_samples_leaf=4,
            subsample=0.8, max_features='sqrt', random_state=fold*7
        )
        y_sv = Surv.from_arrays(y_event[tr], y_time[tr])
        gbs.fit(X[tr], y_sv)
        
        va_fns = gbs.predict_survival_function(X[va], return_array=False)
        for i, fn in enumerate(va_fns):
            for j, h in enumerate(HORIZONS):
                idx = max(0, np.searchsorted(fn.x, h, 'right') - 1)
                oof_gbs[va[i], j] = 1 - fn.y[min(idx, len(fn.y)-1)]
        
        te_fns = gbs.predict_survival_function(X_te, return_array=False)
        t_pred = np.zeros((len(X_te), 4))
        for i, fn in enumerate(te_fns):
            for j, h in enumerate(HORIZONS):
                idx = max(0, np.searchsorted(fn.x, h, 'right') - 1)
                t_pred[i, j] = 1 - fn.y[min(idx, len(fn.y)-1)]
        test_gbs_folds.append(t_pred)
    
    test_gbs = np.mean(test_gbs_folds, axis=0)
    m_auc_gbs, per_gbs = eval_auc(y_event, y_time, oof_gbs)
    m_ll_gbs, _ = eval_logloss(y_time, y_event, oof_gbs)
    print(f"GBS OOF AUC: {m_auc_gbs:.4f}  [{', '.join(f'{a:.3f}' for a in per_gbs)}]")
    print(f"GBS OOF log-loss: {m_ll_gbs:.4f}")
    
    model_oofs['gbs']  = oof_gbs
    model_tests['gbs'] = test_gbs


# ──────────────────────────────────────────────────────────────────────────────
# XGBoost — optimized for AUC (eval_metric='auc')
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("XGBoost per-horizon (AUC optimized)")

oof_xgb  = np.zeros((len(X), 4))
test_xgb = np.zeros((len(X_te), 4))

for j, h in enumerate(HORIZONS):
    y_h = make_y(y_time, y_event, h)
    
    oof_j = np.zeros(len(X))
    test_j_folds = []
    
    params = dict(
        objective='binary:logistic',
        eval_metric='auc',  # Optimize for AUC!
        n_estimators=600,
        learning_rate=0.02,
        max_depth=4,
        min_child_weight=8,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_alpha=1.5,
        reg_lambda=4.0,
        scale_pos_weight=max(1.0, (y_h==0).sum()/max(1,(y_h==1).sum())),
        random_state=42, n_jobs=-1,
    )
    
    for fold, (tr, va) in enumerate(CV.split(X, y_h)):
        m = xgb.XGBClassifier(**params)
        m.fit(X[tr], y_h[tr], eval_set=[(X[va], y_h[va])], verbose=False)
        oof_j[va] = m.predict_proba(X[va])[:, 1]
        test_j_folds.append(m.predict_proba(X_te)[:, 1])
    
    oof_xgb[:, j] = oof_j
    test_xgb[:, j] = np.mean(test_j_folds, axis=0)
    auc_j = auc_safe(y_h, oof_j)
    print(f"  h={h}h: AUC={auc_j:.4f}  (event rate {y_h.mean():.3f})")

m_auc_xgb, per_xgb = eval_auc(y_event, y_time, oof_xgb)
print(f"XGB OOF mean AUC: {m_auc_xgb:.4f}")
model_oofs['xgb']  = oof_xgb
model_tests['xgb'] = test_xgb


# ──────────────────────────────────────────────────────────────────────────────
# LightGBM — optimized for AUC
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("LightGBM per-horizon (AUC optimized)")

oof_lgb  = np.zeros((len(X), 4))
test_lgb = np.zeros((len(X_te), 4))

for j, h in enumerate(HORIZONS):
    y_h = make_y(y_time, y_event, h)
    
    oof_j = np.zeros(len(X))
    test_j_folds = []
    
    params = dict(
        objective='binary',
        metric='auc',       # Optimize for AUC!
        n_estimators=800,
        learning_rate=0.015,
        max_depth=5, num_leaves=25,
        min_child_samples=10,
        subsample=0.8, subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=0.5, reg_lambda=2.0,
        is_unbalance=True,
        verbosity=-1, random_state=42, n_jobs=-1,
    )
    
    for fold, (tr, va) in enumerate(CV.split(X, y_h)):
        m = lgb.LGBMClassifier(**params)
        m.fit(X[tr], y_h[tr],
              eval_set=[(X[va], y_h[va])],
              callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(-1)])
        oof_j[va] = m.predict_proba(X[va])[:, 1]
        test_j_folds.append(m.predict_proba(X_te)[:, 1])
    
    oof_lgb[:, j] = oof_j
    test_lgb[:, j] = np.mean(test_j_folds, axis=0)
    auc_j = auc_safe(y_h, oof_j)
    print(f"  h={h}h: AUC={auc_j:.4f}")

m_auc_lgb, per_lgb = eval_auc(y_event, y_time, oof_lgb)
print(f"LGB OOF mean AUC: {m_auc_lgb:.4f}")
model_oofs['lgb']  = oof_lgb
model_tests['lgb'] = test_lgb


# ──────────────────────────────────────────────────────────────────────────────
# Cox PH — survival-aware
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("Cox PH (lifelines, 5-fold CV)")

COX_FEATS = [
    'log_dist', 'log_ttr', 'log_ttr_eff', 'alignment_abs', 'log_area',
    'area_growth_rate_ha_per_h', 'radial_growth_rate_m_per_h',
    'log_threat', 'threat_normed', 'dist_frac', 'month_sin', 'month_cos',
    'quality', 'log_risk',
]
COX_FEATS = [f for f in COX_FEATS if f in FEATS]

oof_cox  = np.zeros((len(X), 4))
test_cox_folds = []

for fold, (tr, va) in enumerate(CV.split(X, y_event.astype(int))):
    sc_c = StandardScaler()
    Xc_tr = sc_c.fit_transform(train[COX_FEATS].values[tr])
    Xc_va = sc_c.transform(train[COX_FEATS].values[va])
    Xc_te = sc_c.transform(test[COX_FEATS].values)
    
    df_tr = pd.DataFrame(Xc_tr, columns=COX_FEATS)
    df_tr['dur'] = y_time[tr]
    df_tr['ev'] = y_event[tr].astype(int)
    
    try:
        cph = CoxPHFitter(penalizer=0.5, l1_ratio=0.1)
        cph.fit(df_tr, duration_col='dur', event_col='ev')
        
        sv_va = cph.predict_survival_function(pd.DataFrame(Xc_va, columns=COX_FEATS), times=HORIZONS)
        oof_cox[va] = 1 - sv_va.T.values
        
        sv_te = cph.predict_survival_function(pd.DataFrame(Xc_te, columns=COX_FEATS), times=HORIZONS)
        test_cox_folds.append(1 - sv_te.T.values)
    except Exception as e:
        print(f"  Cox fold {fold} failed: {e}")
        oof_cox[va] = 0.25
        test_cox_folds.append(np.full((len(X_te), 4), 0.25))

test_cox = np.mean(test_cox_folds, axis=0)
m_auc_cox, per_cox = eval_auc(y_event, y_time, oof_cox)
print(f"Cox OOF mean AUC: {m_auc_cox:.4f}  [{', '.join(f'{a:.3f}' for a in per_cox)}]")
model_oofs['cox']  = oof_cox
model_tests['cox'] = test_cox


# ──────────────────────────────────────────────────────────────────────────────
# LOGISTIC REGRESSION (calibrated baseline)
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("Logistic Regression per-horizon")

LR_FEATS = [
    'log_dist', 'log_ttr', 'log_ttr_eff', 'alignment_abs', 'log_area',
    'area_growth_rate_ha_per_h', 'radial_growth_rate_m_per_h',
    'log_threat', 'threat_normed', 'dist_frac',
    'month_sin', 'month_cos', 'hour_sin', 'hour_cos',
    'quality', 'log_risk', 'd5', 'd10', 'd50',
    'ttr12', 'ttr24', 'ttr48', 'ttr72',
]
LR_FEATS = [f for f in LR_FEATS if f in FEATS]

sc_lr = StandardScaler()
X_lr = sc_lr.fit_transform(train[LR_FEATS].values)
X_te_lr = sc_lr.transform(test[LR_FEATS].values)

oof_lr  = np.zeros((len(X), 4))
test_lr = np.zeros((len(X_te), 4))

for j, h in enumerate(HORIZONS):
    y_h = make_y(y_time, y_event, h)
    oof_j = np.zeros(len(X))
    test_j_folds = []
    
    for fold, (tr, va) in enumerate(CV.split(X_lr, y_h)):
        m = LogisticRegression(C=0.5, class_weight='balanced', max_iter=3000, random_state=42)
        m.fit(X_lr[tr], y_h[tr])
        oof_j[va] = m.predict_proba(X_lr[va])[:, 1]
        test_j_folds.append(m.predict_proba(X_te_lr)[:, 1])
    
    oof_lr[:, j] = oof_j
    test_lr[:, j] = np.mean(test_j_folds, axis=0)
    print(f"  h={h}h: AUC={auc_safe(y_h, oof_j):.4f}")

m_auc_lr, per_lr = eval_auc(y_event, y_time, oof_lr)
print(f"LR OOF mean AUC: {m_auc_lr:.4f}")
model_oofs['lr']  = oof_lr
model_tests['lr'] = test_lr


# ─── AUC SUMMARY ──────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("AUC OOF SUMMARY:")
names = list(model_oofs.keys())
oofs  = [model_oofs[n] for n in names]
tests = [model_tests[n] for n in names]

for name, oof in zip(names, oofs):
    m_auc, per = eval_auc(y_event, y_time, oof)
    m_ll, _ = eval_logloss(y_time, y_event, clip_p(oof))
    print(f"  {name:5s}: AUC={m_auc:.4f}  [{', '.join(f'{a:.3f}' for a in per)}]  log-loss={m_ll:.4f}")


# ─── AUC-WEIGHTED ENSEMBLE ────────────────────────────────────────────────────
print("\n" + "="*70)
print("AUC-maximizing ensemble weights...")

def ens_neg_auc(w, oofs, j):
    h = HORIZONS[j]
    y_h = make_y(y_time, y_event, h)
    w = np.abs(w) / (np.abs(w).sum() + 1e-9)
    preds = sum(wi * o[:, j] for wi, o in zip(w, oofs))
    return -auc_safe(y_h, preds)

best_w = []
for j, h in enumerate(HORIZONS):
    b_auc = -np.inf
    b_w   = np.ones(len(names)) / len(names)
    
    for trial in range(20):
        np.random.seed(trial * 41 + j * 13)
        w0 = np.random.dirichlet(np.ones(len(names)) * 2)
        res = minimize(
            lambda w: ens_neg_auc(w, oofs, j), w0,
            method='Nelder-Mead',
            options={'maxiter': 20000, 'xatol': 1e-9, 'fatol': 1e-9, 'adaptive': True}
        )
        w_c = np.abs(res.x) / (np.abs(res.x).sum() + 1e-9)
        auc_c = -ens_neg_auc(w_c, oofs, j)
        if auc_c > b_auc:
            b_auc, b_w = auc_c, w_c
    
    best_w.append(b_w)
    wstr = '  '.join(f'{n}:{w:.3f}' for n, w in zip(names, b_w))
    print(f"  h={h}h: {wstr}  AUC={b_auc:.4f}")

best_w = np.array(best_w)

auc_ens_oof  = np.zeros((len(X), 4))
auc_ens_test = np.zeros((len(X_te), 4))
for j in range(4):
    for k, (o, t) in enumerate(zip(oofs, tests)):
        auc_ens_oof[:, j]  += best_w[j, k] * o[:, j]
        auc_ens_test[:, j] += best_w[j, k] * t[:, j]

m_auc_ens, per_ens = eval_auc(y_event, y_time, auc_ens_oof)
print(f"\nAUC-weighted ensemble OOF: {m_auc_ens:.4f}  [{', '.join(f'{a:.3f}' for a in per_ens)}]")

# Simple average
avg_oof  = np.mean(oofs, axis=0)
avg_test = np.mean(tests, axis=0)
m_auc_avg, _ = eval_auc(y_event, y_time, avg_oof)
print(f"Simple average OOF AUC:    {m_auc_avg:.4f}")


# ─── LOG-LOSS CALIBRATION ────────────────────────────────────────────────────
print("\n" + "="*70)
print("Calibrating best-AUC predictions for log-loss submission...")

# Use AUC ensemble as base
best_oof_auc  = auc_ens_oof
best_test_auc = auc_ens_test

# Isotonic calibration using OOF (per horizon)
cal_test = np.zeros_like(best_test_auc)
cal_oof  = np.zeros_like(best_oof_auc)

for j, h in enumerate(HORIZONS):
    y_h = make_y(y_time, y_event, h)
    
    oof_j = best_oof_auc[:, j]
    
    if len(np.unique(y_h)) >= 2:
        # Platt scaling (more stable than isotonic for OOF calibration)
        lr_cal = LogisticRegression(C=1.0, max_iter=1000, fit_intercept=True)
        lr_cal.fit(logit(clip_p(oof_j)).reshape(-1, 1), y_h)
        
        cal_oof[:, j]  = lr_cal.predict_proba(logit(clip_p(best_oof_auc[:, j])).reshape(-1,1))[:, 1]
        cal_test[:, j] = lr_cal.predict_proba(logit(clip_p(best_test_auc[:, j])).reshape(-1,1))[:, 1]
    else:
        cal_oof[:, j]  = best_oof_auc[:, j]
        cal_test[:, j] = best_test_auc[:, j]

m_auc_cal, per_cal = eval_auc(y_event, y_time, cal_oof)
m_ll_cal, per_ll_cal = eval_logloss(y_time, y_event, clip_p(cal_oof))
print(f"Calibrated OOF AUC: {m_auc_cal:.4f}  [{', '.join(f'{a:.3f}' for a in per_cal)}]")
print(f"Calibrated OOF log-loss: {m_ll_cal:.4f}")


# ─── FINAL SELECTION ─────────────────────────────────────────────────────────
print("\n" + "="*70)
print("Final comparison:")

options = {
    'auc_weighted':  (auc_ens_oof, auc_ens_test),
    'simple_avg':    (avg_oof, avg_test),
    'calibrated':    (cal_oof, cal_test),
}

for name, (o, t) in options.items():
    ma, pa = eval_auc(y_event, y_time, o)
    ml, pl = eval_logloss(y_time, y_event, clip_p(o))
    print(f"  {name:20s}: AUC={ma:.4f}  log-loss={ml:.4f}")

# Also try RSF + LGB blend
if 'rsf' in model_oofs and 'lgb' in model_oofs:
    for alpha in [0.3, 0.4, 0.5, 0.6, 0.7]:
        blend_oof = alpha * model_oofs['rsf'] + (1-alpha) * model_oofs['lgb']
        blend_test = alpha * model_tests['rsf'] + (1-alpha) * model_tests['lgb']
        ma, pa = eval_auc(y_event, y_time, blend_oof)
        ml, _ = eval_logloss(y_time, y_event, clip_p(blend_oof))
        print(f"  rsf({alpha:.1f})+lgb({1-alpha:.1f}):     AUC={ma:.4f}  log-loss={ml:.4f}")

# Pick best by AUC
best_auc = -np.inf
best_final_test = auc_ens_test

for name, (o, t) in options.items():
    ma, _ = eval_auc(y_event, y_time, o)
    if ma > best_auc:
        best_auc = ma
        best_final_test = t

# Also check RSF blends
if 'rsf' in model_oofs and 'lgb' in model_oofs:
    for alpha in [0.3, 0.4, 0.5, 0.6, 0.7]:
        blend_oof = alpha * model_oofs['rsf'] + (1-alpha) * model_oofs['lgb']
        blend_test = alpha * model_tests['rsf'] + (1-alpha) * model_tests['lgb']
        ma, _ = eval_auc(y_event, y_time, blend_oof)
        if ma > best_auc:
            best_auc = ma
            best_final_test = blend_test

print(f"\nBest OOF AUC: {best_auc:.4f}")


# ─── MONOTONICITY & CLIPPING ──────────────────────────────────────────────────
best_final_test = enforce_mono(best_final_test)
best_final_test = clip_p(best_final_test, 1e-5, 1-1e-5)

viol = sum(1 for i in range(len(best_final_test)) for j in range(3)
           if best_final_test[i,j] > best_final_test[i,j+1]+1e-6)
print(f"Monotonicity violations: {viol}")


# ─── SAVE SUBMISSIONS ────────────────────────────────────────────────────────
print("\n" + "="*70)
print("Saving submissions...")

sub = pd.DataFrame({
    'event_id': test['event_id'],
    'prob_12h': best_final_test[:, 0],
    'prob_24h': best_final_test[:, 1],
    'prob_48h': best_final_test[:, 2],
    'prob_72h': best_final_test[:, 3],
})
assert list(sub['event_id']) == list(sample_sub['event_id'])

sub.to_csv(SUBMISSIONS_DIR / "submission_v4_auc.csv", index=False)
print("Saved: submission_v4_auc.csv")

# Also save the simple average (often very robust)
sub_avg = pd.DataFrame({
    'event_id': test['event_id'],
    'prob_12h': clip_p(enforce_mono(avg_test))[:, 0],
    'prob_24h': clip_p(enforce_mono(avg_test))[:, 1],
    'prob_48h': clip_p(enforce_mono(avg_test))[:, 2],
    'prob_72h': clip_p(enforce_mono(avg_test))[:, 3],
})
sub_avg.to_csv(SUBMISSIONS_DIR / "submission_v4_avg.csv", index=False)
print("Saved: submission_v4_avg.csv")

# Also save RSF-only (if available, best individual model)
if 'rsf' in model_tests:
    sub_rsf = pd.DataFrame({
        'event_id': test['event_id'],
        'prob_12h': clip_p(enforce_mono(test_rsf))[:, 0],
        'prob_24h': clip_p(enforce_mono(test_rsf))[:, 1],
        'prob_48h': clip_p(enforce_mono(test_rsf))[:, 2],
        'prob_72h': clip_p(enforce_mono(test_rsf))[:, 3],
    })
    sub_rsf.to_csv(SUBMISSIONS_DIR / "submission_v4_rsf_only.csv", index=False)
    print("Saved: submission_v4_rsf_only.csv")

print("\nProbability stats (best submission):")
for col in HORIZON_COLS:
    v = sub[col]
    print(f"  {col}: min={v.min():.4f}  q25={v.quantile(.25):.4f}  "
          f"med={v.median():.4f}  q75={v.quantile(.75):.4f}  max={v.max():.4f}")

print(f"\nV4 complete! Best OOF AUC: {best_auc:.4f}")
print("Predictions should achieve AUC >= 0.9666 to land Top 50!")
