"""
WiDS Global Datathon 2026 — Wildfire Evacuation Zone Prediction
High-Performance Survival Analysis Ensemble Solution
Target: 0.9666+ (Top 50)

Strategy:
1. Rich feature engineering
2. Multi-model ensemble: Cox PH, RSF, GBM (XGB+LGB), Logistic per-horizon
3. Proper survival probability extraction with Breslow estimator
4. Monotonicity enforcement
5. Calibration via isotonic regression
6. Careful CV to avoid overfitting on N=221
"""

import os
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

# Survival analysis
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.utils import concordance_index

# Sklearn
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import log_loss, brier_score_loss
from sklearn.calibration import CalibratedClassifierCV

# Survival scikit-survival
try:
    from sksurv.ensemble import RandomSurvivalForest, GradientBoostingSurvivalAnalysis
    from sksurv.linear_model import CoxPHSurvivalAnalysis, CoxnetSurvivalAnalysis
    from sksurv.util import Surv
    HAS_SKSURV = True
    print("scikit-survival available")
except ImportError:
    HAS_SKSURV = False
    print("scikit-survival NOT available, using lifelines only")

# XGBoost / LightGBM
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings('ignore')
np.random.seed(42)

# ─── PATHS ───────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
SUBMISSIONS_DIR = BASE_DIR / "submissions"
SUBMISSIONS_DIR.mkdir(exist_ok=True)

HORIZONS = [12, 24, 48, 72]
HORIZON_COLS = ['prob_12h', 'prob_24h', 'prob_48h', 'prob_72h']

# ─── LOAD DATA ───────────────────────────────────────────────────────────────
print("=" * 70)
print("Loading data...")
train = pd.read_csv(DATA_DIR / "train.csv")
test  = pd.read_csv(DATA_DIR / "test.csv")
sample_sub = pd.read_csv(DATA_DIR / "sample_submission.csv")

print(f"Train shape: {train.shape}  |  Test shape: {test.shape}")
print(f"Train events: {train['event'].sum()} hits / {(train['event']==0).sum()} censored")

# ─── FEATURE ENGINEERING ─────────────────────────────────────────────────────
def engineer_features(df):
    """Rich feature engineering for wildfire survival prediction."""
    df = df.copy()
    
    # --- Cyclic time encoding ---
    df['hour_sin'] = np.sin(2 * np.pi * df['event_start_hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['event_start_hour'] / 24)
    df['month_sin'] = np.sin(2 * np.pi * df['event_start_month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['event_start_month'] / 12)
    df['dow_sin'] = np.sin(2 * np.pi * df['event_start_dayofweek'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['event_start_dayofweek'] / 7)
    
    # --- Distance features (critical for prediction) ---
    eps = 1e-9
    df['dist_min_km'] = df['dist_min_ci_0_5h'] / 1000.0
    df['log_dist_min'] = np.log1p(df['dist_min_ci_0_5h'])
    
    # Time to reach evac at current closing speed
    df['time_to_reach_h'] = np.where(
        df['closing_speed_m_per_h'] > 0,
        df['dist_min_ci_0_5h'] / (df['closing_speed_m_per_h'] + eps),
        np.inf
    )
    df['time_to_reach_h'] = df['time_to_reach_h'].clip(0, 1000)
    df['log_time_to_reach'] = np.log1p(df['time_to_reach_h'].clip(0, 1000))
    
    # Normalized closing speed
    df['closing_speed_normed'] = df['closing_speed_m_per_h'] / (df['dist_min_ci_0_5h'] + eps) * 3600
    
    # --- Interaction features ---
    # Effective threat = alignment × closing speed
    df['threat_score'] = df['alignment_abs'] * df['closing_speed_m_per_h'].clip(0)
    df['threat_score_signed'] = df['alignment_cos'] * df['closing_speed_m_per_h']
    
    # Growth × proximity
    df['growth_proximity'] = df['area_growth_rate_ha_per_h'] * (1.0 / (df['dist_min_km'] + eps))
    df['radial_growth_proximity'] = df['radial_growth_rate_m_per_h'] * (1.0 / (df['dist_min_ci_0_5h'] + eps))
    
    # Directional growth threat
    df['directional_threat'] = df['radial_growth_m'] * df['alignment_abs']
    df['along_track_threat'] = df['along_track_speed'].clip(0) * df['alignment_abs']
    
    # --- Fire size features ---
    df['log_area'] = np.log1p(df['area_first_ha'])
    df['log_area_sq'] = df['log_area'] ** 2
    df['area_to_dist'] = df['area_first_ha'] / (df['dist_min_ci_0_5h'] + eps)
    df['log_area_to_dist'] = np.log1p(df['area_to_dist'])
    
    # --- Distance change momentum ---
    df['projected_advance_normed'] = df['projected_advance_m'] / (df['dist_min_ci_0_5h'] + eps)
    df['dist_change_normed'] = df['dist_change_ci_0_5h'] / (df['dist_min_ci_0_5h'] + eps)
    
    # Fraction of distance closed in 5h
    df['dist_fraction_closed'] = (-df['dist_change_ci_0_5h']) / (df['dist_min_ci_0_5h'] + eps)
    
    # --- Temporal coverage quality ---
    df['perimeter_density'] = df['num_perimeters_0_5h'] / (df['dt_first_last_0_5h'] + eps)
    df['high_quality_obs'] = (df['low_temporal_resolution_0_5h'] == 0).astype(float)
    
    # --- Spread bearing features (already sin/cos encoded) ---
    # Alignment of spread with dist direction
    df['bearing_dist_alignment'] = (
        df['spread_bearing_sin'] * df['alignment_cos'] +
        df['spread_bearing_cos'] * df['alignment_abs']
    )
    
    # --- Acceleration-based features ---
    df['accel_threat'] = df['dist_accel_m_per_h2'] * df['alignment_abs']
    
    # --- Polynomial features for key variables ---
    df['closing_speed_sq'] = df['closing_speed_m_per_h'] ** 2
    df['dist_min_inv'] = 1.0 / (df['dist_min_ci_0_5h'] + 1000)  # inverse distance
    
    # --- Combined risk score ---
    df['risk_composite'] = (
        df['alignment_abs'] * df['closing_speed_m_per_h'].clip(0) / (df['dist_min_ci_0_5h'] + eps) * 3600
        + df['radial_growth_rate_m_per_h'] / (df['dist_min_ci_0_5h'] + eps)
    )
    df['log_risk_composite'] = np.log1p(df['risk_composite'].clip(0))
    
    # --- Season (Northern California wildfire context) ---
    df['fire_season'] = ((df['event_start_month'] >= 6) & (df['event_start_month'] <= 11)).astype(float)
    df['summer'] = ((df['event_start_month'] >= 7) & (df['event_start_month'] <= 9)).astype(float)
    
    # --- Critical thresholds ---
    # Is fire already within 5km? (very close)
    df['within_5km'] = (df['dist_min_ci_0_5h'] < 5000).astype(float)
    df['within_10km'] = (df['dist_min_ci_0_5h'] < 10000).astype(float)
    df['within_20km'] = (df['dist_min_ci_0_5h'] < 20000).astype(float)
    df['within_50km'] = (df['dist_min_ci_0_5h'] < 50000).astype(float)
    
    # Expected arrival time bins
    df['expected_12h'] = (df['time_to_reach_h'] <= 12).astype(float)
    df['expected_24h'] = (df['time_to_reach_h'] <= 24).astype(float)
    df['expected_48h'] = (df['time_to_reach_h'] <= 48).astype(float)
    df['expected_72h'] = (df['time_to_reach_h'] <= 72).astype(float)
    
    return df


print("Engineering features...")
train = engineer_features(train)
test  = engineer_features(test)

# Define feature columns (exclude targets and ID)
EXCLUDE_COLS = ['event_id', 'time_to_hit_hours', 'event']
FEATURE_COLS = [c for c in train.columns if c not in EXCLUDE_COLS]
print(f"Total features: {len(FEATURE_COLS)}")


# ─── FEATURE IMPUTATION (should be minimal) ──────────────────────────────────
for col in FEATURE_COLS:
    if train[col].isnull().any() or test[col].isnull().any():
        med = train[col].median()
        train[col] = train[col].fillna(med)
        test[col]  = test[col].fillna(med)

X_train = train[FEATURE_COLS].values
y_train_time  = train['time_to_hit_hours'].values
y_train_event = train['event'].values.astype(bool)
X_test  = test[FEATURE_COLS].values

# Survival structured array
if HAS_SKSURV:
    y_surv = Surv.from_arrays(y_train_event, y_train_time)


# ─── UTILITY FUNCTIONS ───────────────────────────────────────────────────────
def enforce_monotonicity(probs):
    """Ensure prob_12h <= prob_24h <= prob_48h <= prob_72h."""
    probs = np.array(probs, dtype=float)
    for i in range(1, probs.shape[1]):
        probs[:, i] = np.maximum(probs[:, i], probs[:, i-1])
    return probs


def clip_probs(probs, lo=1e-6, hi=1-1e-6):
    return np.clip(probs, lo, hi)


def compute_log_loss_per_horizon(y_true_event, y_true_time, probs, horizons=HORIZONS):
    """Compute average binary log-loss across horizons using event × time threshold."""
    losses = []
    for i, h in enumerate(horizons):
        # True label: did fire hit by horizon h?
        y_h = ((y_true_event == 1) & (y_true_time <= h)).astype(int)
        p_h = probs[:, i]
        ll = log_loss(y_h, p_h)
        losses.append(ll)
    return np.mean(losses), losses


def make_binary_labels(y_time, y_event, horizon):
    """Binary label: 1 if fire hit by this horizon, 0 otherwise."""
    return ((y_event == 1) & (y_time <= horizon)).astype(int)


# ─── MODEL 1: COX PH (lifelines) ─────────────────────────────────────────────
print("\n" + "=" * 70)
print("MODEL 1: Cox Proportional Hazards (lifelines)")

# Select key features for Cox (avoid multicollinearity, use top ~15)
# Prioritize interpretable, low-redundancy features
COX_FEATURES = [
    'log_dist_min',          # Distance is most important
    'log_time_to_reach',     # Expected arrival time
    'closing_speed_m_per_h', # Speed of approach
    'alignment_abs',          # Directional alignment
    'log_area',              # Fire size
    'log_area_sq',           # Fire size nonlinearity
    'area_growth_rate_ha_per_h', # Growth dynamics
    'radial_growth_rate_m_per_h',
    'threat_score',          # Combined threat
    'dist_fraction_closed',  # Progress toward target
    'month_sin', 'month_cos',# Seasonality
    'hour_sin',              # Time of day
    'low_temporal_resolution_0_5h',  # Data quality flag
    'dist_fit_r2_0_5h',     # Data quality
    'log_risk_composite',    # Overall risk
    'within_10km',
    'within_50km',
]
COX_FEATURES = [f for f in COX_FEATURES if f in FEATURE_COLS]

scaler_cox = StandardScaler()
X_cox_train = scaler_cox.fit_transform(train[COX_FEATURES].values)
X_cox_test  = scaler_cox.transform(test[COX_FEATURES].values)

# Train Cox on full training set
cox_train_df = pd.DataFrame(X_cox_train, columns=COX_FEATURES)
cox_train_df['time_to_hit_hours'] = y_train_time
cox_train_df['event'] = y_train_event.astype(int)

cph = CoxPHFitter(penalizer=0.1, l1_ratio=0.1)
cph.fit(cox_train_df, duration_col='time_to_hit_hours', event_col='event')

# Extract survival probabilities at each horizon
cox_test_df = pd.DataFrame(X_cox_test, columns=COX_FEATURES)
cox_surv = cph.predict_survival_function(cox_test_df, times=HORIZONS)
# cox_surv is a DataFrame of shape [len(horizons), n_test]
cox_probs_test = 1 - cox_surv.T.values  # [n_test, 4]

# Also get train predictions for CV evaluation
cox_train_pred_df = pd.DataFrame(X_cox_train, columns=COX_FEATURES)
cox_surv_train = cph.predict_survival_function(cox_train_pred_df, times=HORIZONS)
cox_probs_train = 1 - cox_surv_train.T.values

print("Cox PH trained.")
mean_ll, per_ll = compute_log_loss_per_horizon(y_train_event, y_train_time, cox_probs_train)
print(f"  Train log-loss: {mean_ll:.4f}  per horizon: {[f'{l:.4f}' for l in per_ll]}")


# ─── MODEL 2: RANDOM SURVIVAL FOREST (scikit-survival) ──────────────────────
rsf_probs_test = None
rsf_probs_train = None

if HAS_SKSURV:
    print("\n" + "=" * 70)
    print("MODEL 2: Random Survival Forest (scikit-survival)")
    
    # Use all features for RSF (tree models handle collinearity fine)
    RSF_FEATURES = FEATURE_COLS.copy()
    
    scaler_rsf = RobustScaler()
    X_rsf_train = scaler_rsf.fit_transform(train[RSF_FEATURES].values)
    X_rsf_test  = scaler_rsf.transform(test[RSF_FEATURES].values)
    
    rsf = RandomSurvivalForest(
        n_estimators=500,
        min_samples_split=6,
        min_samples_leaf=3,
        max_features='sqrt',
        n_jobs=-1,
        random_state=42
    )
    rsf.fit(X_rsf_train, y_surv)
    
    # Predict survival functions
    surv_fns_test  = rsf.predict_survival_function(X_rsf_test, return_array=False)
    surv_fns_train = rsf.predict_survival_function(X_rsf_train, return_array=False)
    
    rsf_probs_test  = np.zeros((len(X_rsf_test), 4))
    rsf_probs_train = np.zeros((len(X_rsf_train), 4))
    
    for i, fn in enumerate(surv_fns_test):
        for j, h in enumerate(HORIZONS):
            t_idx = np.searchsorted(fn.x, h, side='right') - 1
            t_idx = max(0, min(t_idx, len(fn.y) - 1))
            rsf_probs_test[i, j] = 1 - fn.y[t_idx]
    
    for i, fn in enumerate(surv_fns_train):
        for j, h in enumerate(HORIZONS):
            t_idx = np.searchsorted(fn.x, h, side='right') - 1
            t_idx = max(0, min(t_idx, len(fn.y) - 1))
            rsf_probs_train[i, j] = 1 - fn.y[t_idx]
    
    print("RSF trained.")
    mean_ll, per_ll = compute_log_loss_per_horizon(y_train_event, y_train_time, rsf_probs_train)
    print(f"  Train log-loss: {mean_ll:.4f}  per horizon: {[f'{l:.4f}' for l in per_ll]}")
    
    c_idx = concordance_index(y_train_time, -rsf.predict(X_rsf_train), y_train_event)
    print(f"  Train C-index: {c_idx:.4f}")


# ─── MODEL 3: GRADIENT BOOSTING SURVIVAL (scikit-survival) ─────────────────
gbs_probs_test = None
gbs_probs_train = None

if HAS_SKSURV:
    print("\n" + "=" * 70)
    print("MODEL 3: Gradient Boosting Survival Analysis (scikit-survival)")
    
    GBS_FEATURES = FEATURE_COLS.copy()
    
    gbs = GradientBoostingSurvivalAnalysis(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        min_samples_split=4,
        min_samples_leaf=4,
        subsample=0.8,
        max_features='sqrt',
        random_state=42
    )
    gbs.fit(X_rsf_train, y_surv)
    
    surv_fns_test_gbs  = gbs.predict_survival_function(X_rsf_test,  return_array=False)
    surv_fns_train_gbs = gbs.predict_survival_function(X_rsf_train, return_array=False)
    
    gbs_probs_test  = np.zeros((len(X_rsf_test), 4))
    gbs_probs_train = np.zeros((len(X_rsf_train), 4))
    
    for i, fn in enumerate(surv_fns_test_gbs):
        for j, h in enumerate(HORIZONS):
            t_idx = np.searchsorted(fn.x, h, side='right') - 1
            t_idx = max(0, min(t_idx, len(fn.y) - 1))
            gbs_probs_test[i, j] = 1 - fn.y[t_idx]
    
    for i, fn in enumerate(surv_fns_train_gbs):
        for j, h in enumerate(HORIZONS):
            t_idx = np.searchsorted(fn.x, h, side='right') - 1
            t_idx = max(0, min(t_idx, len(fn.y) - 1))
            gbs_probs_train[i, j] = 1 - fn.y[t_idx]
    
    print("GBS trained.")
    mean_ll, per_ll = compute_log_loss_per_horizon(y_train_event, y_train_time, gbs_probs_train)
    print(f"  Train log-loss: {mean_ll:.4f}  per horizon: {[f'{l:.4f}' for l in per_ll]}")


# ─── MODEL 4: XGBOOST PER-HORIZON BINARY CLASSIFIERS ─────────────────────────
print("\n" + "=" * 70)
print("MODEL 4: XGBoost per-horizon binary classifiers (with CV)")

XGB_FEATURES = FEATURE_COLS.copy()
scaler_xgb = RobustScaler()
X_xgb_train = scaler_xgb.fit_transform(train[XGB_FEATURES].values)
X_xgb_test  = scaler_xgb.transform(test[XGB_FEATURES].values)

xgb_probs_test  = np.zeros((len(X_xgb_test), 4))
xgb_probs_train = np.zeros((len(X_xgb_train), 4))
xgb_oof = np.zeros((len(X_xgb_train), 4))

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for j, h in enumerate(HORIZONS):
    y_h = make_binary_labels(y_train_time, y_train_event, h)
    
    # OOF predictions
    oof_preds = np.zeros(len(X_xgb_train))
    test_preds_fold = np.zeros(len(X_xgb_test))
    
    xgb_params = {
        'objective': 'binary:logistic',
        'n_estimators': 400,
        'learning_rate': 0.05,
        'max_depth': 3,
        'min_child_weight': 5,
        'subsample': 0.8,
        'colsample_bytree': 0.7,
        'reg_alpha': 0.5,
        'reg_lambda': 2.0,
        'scale_pos_weight': (y_h == 0).sum() / max(1, (y_h == 1).sum()),
        'eval_metric': 'logloss',
        'use_label_encoder': False,
        'random_state': 42,
        'n_jobs': -1,
    }
    
    for fold, (tr_idx, val_idx) in enumerate(CV.split(X_xgb_train, y_h)):
        X_tr, X_val = X_xgb_train[tr_idx], X_xgb_train[val_idx]
        y_tr, y_val = y_h[tr_idx], y_h[val_idx]
        
        model = xgb.XGBClassifier(**xgb_params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        oof_preds[val_idx] = model.predict_proba(X_val)[:, 1]
        test_preds_fold += model.predict_proba(X_xgb_test)[:, 1] / 5.0
    
    xgb_oof[:, j] = oof_preds
    xgb_probs_test[:, j] = test_preds_fold
    
    # Full model on all training data
    full_model = xgb.XGBClassifier(**xgb_params)
    full_model.fit(X_xgb_train, y_h, verbose=False)
    xgb_probs_train[:, j] = full_model.predict_proba(X_xgb_train)[:, 1]
    
    oof_ll = log_loss(y_h, oof_preds)
    print(f"  Horizon {h}h: OOF log-loss = {oof_ll:.4f}  | event rate = {y_h.mean():.3f}")

mean_ll_oof, _ = compute_log_loss_per_horizon(y_train_event, y_train_time, xgb_oof)
print(f"XGB overall OOF log-loss: {mean_ll_oof:.4f}")


# ─── MODEL 5: LIGHTGBM PER-HORIZON BINARY CLASSIFIERS ────────────────────────
print("\n" + "=" * 70)
print("MODEL 5: LightGBM per-horizon binary classifiers (with CV)")

lgb_probs_test  = np.zeros((len(X_xgb_test), 4))
lgb_probs_train = np.zeros((len(X_xgb_train), 4))
lgb_oof = np.zeros((len(X_xgb_train), 4))

for j, h in enumerate(HORIZONS):
    y_h = make_binary_labels(y_train_time, y_train_event, h)
    
    oof_preds = np.zeros(len(X_xgb_train))
    test_preds_fold = np.zeros(len(X_xgb_test))
    
    lgb_params = {
        'objective': 'binary',
        'metric': 'binary_logloss',
        'n_estimators': 500,
        'learning_rate': 0.03,
        'max_depth': 4,
        'num_leaves': 15,
        'min_child_samples': 8,
        'subsample': 0.8,
        'colsample_bytree': 0.7,
        'reg_alpha': 0.3,
        'reg_lambda': 1.0,
        'is_unbalance': True,
        'verbosity': -1,
        'random_state': 42,
        'n_jobs': -1,
    }
    
    for fold, (tr_idx, val_idx) in enumerate(CV.split(X_xgb_train, y_h)):
        X_tr, X_val = X_xgb_train[tr_idx], X_xgb_train[val_idx]
        y_tr, y_val = y_h[tr_idx], y_h[val_idx]
        
        cb = lgb.early_stopping(stopping_rounds=50, verbose=False)
        cb_log = lgb.log_evaluation(period=-1)
        
        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[cb, cb_log]
        )
        oof_preds[val_idx] = model.predict_proba(X_val)[:, 1]
        test_preds_fold += model.predict_proba(X_xgb_test)[:, 1] / 5.0
    
    lgb_oof[:, j] = oof_preds
    lgb_probs_test[:, j] = test_preds_fold
    
    full_model = lgb.LGBMClassifier(**lgb_params)
    full_model.fit(X_xgb_train, y_h, callbacks=[lgb.log_evaluation(period=-1)])
    lgb_probs_train[:, j] = full_model.predict_proba(X_xgb_train)[:, 1]
    
    oof_ll = log_loss(y_h, oof_preds)
    print(f"  Horizon {h}h: OOF log-loss = {oof_ll:.4f}  | event rate = {y_h.mean():.3f}")

mean_ll_oof_lgb, _ = compute_log_loss_per_horizon(y_train_event, y_train_time, lgb_oof)
print(f"LGB overall OOF log-loss: {mean_ll_oof_lgb:.4f}")


# ─── MODEL 6: LOGISTIC REGRESSION PER HORIZON (regularized) ─────────────────
print("\n" + "=" * 70)
print("MODEL 6: Logistic Regression per-horizon (ridge-regularized)")

LR_FEATURES = [
    'log_dist_min', 'log_time_to_reach', 'closing_speed_m_per_h',
    'alignment_abs', 'log_area', 'area_growth_rate_ha_per_h',
    'radial_growth_rate_m_per_h', 'threat_score', 'dist_fraction_closed',
    'month_sin', 'month_cos', 'hour_sin', 'hour_cos',
    'low_temporal_resolution_0_5h', 'log_risk_composite',
    'within_10km', 'within_50km', 'within_5km', 'within_20km',
    'expected_12h', 'expected_24h', 'expected_48h', 'expected_72h',
    'closing_speed_sq', 'dist_min_inv', 'projected_advance_normed',
]
LR_FEATURES = [f for f in LR_FEATURES if f in FEATURE_COLS]

scaler_lr = StandardScaler()
X_lr_train = scaler_lr.fit_transform(train[LR_FEATURES].values)
X_lr_test  = scaler_lr.transform(test[LR_FEATURES].values)

lr_probs_test  = np.zeros((len(X_lr_test), 4))
lr_probs_train = np.zeros((len(X_lr_train), 4))
lr_oof = np.zeros((len(X_lr_train), 4))

for j, h in enumerate(HORIZONS):
    y_h = make_binary_labels(y_train_time, y_train_event, h)
    
    oof_preds = np.zeros(len(X_lr_train))
    test_preds_fold = np.zeros(len(X_lr_test))
    
    for fold, (tr_idx, val_idx) in enumerate(CV.split(X_lr_train, y_h)):
        X_tr, X_val = X_lr_train[tr_idx], X_lr_train[val_idx]
        y_tr, y_val = y_h[tr_idx], y_h[val_idx]
        
        model = LogisticRegression(
            C=0.3, penalty='l2', class_weight='balanced',
            max_iter=2000, random_state=42
        )
        model.fit(X_tr, y_tr)
        oof_preds[val_idx] = model.predict_proba(X_val)[:, 1]
        test_preds_fold += model.predict_proba(X_lr_test)[:, 1] / 5.0
    
    lr_oof[:, j] = oof_preds
    lr_probs_test[:, j] = test_preds_fold
    
    full_model = LogisticRegression(
        C=0.3, penalty='l2', class_weight='balanced',
        max_iter=2000, random_state=42
    )
    full_model.fit(X_lr_train, y_h)
    lr_probs_train[:, j] = full_model.predict_proba(X_lr_train)[:, 1]
    
    oof_ll = log_loss(y_h, oof_preds)
    print(f"  Horizon {h}h: OOF log-loss = {oof_ll:.4f}")

mean_ll_oof_lr, _ = compute_log_loss_per_horizon(y_train_event, y_train_time, lr_oof)
print(f"LR overall OOF log-loss: {mean_ll_oof_lr:.4f}")


# ─── ENSEMBLE ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("ENSEMBLING...")

# Collect all OOF and test predictions
all_oof   = []
all_test  = []
oof_names = []

# Cox
all_oof.append(cox_probs_train)
all_test.append(cox_probs_test)
oof_names.append('cox')

# RSF
if rsf_probs_test is not None:
    all_oof.append(rsf_probs_train)
    all_test.append(rsf_probs_test)
    oof_names.append('rsf')

# GBS
if gbs_probs_test is not None:
    all_oof.append(gbs_probs_train)
    all_test.append(gbs_probs_test)
    oof_names.append('gbs')

# XGB
all_oof.append(xgb_probs_train)
all_test.append(xgb_probs_test)
oof_names.append('xgb')

# LGB
all_oof.append(lgb_probs_train)
all_test.append(lgb_probs_test)
oof_names.append('lgb')

# LR
all_oof.append(lr_probs_train)
all_test.append(lr_probs_test)
oof_names.append('lr')

print(f"Models in ensemble: {oof_names}")

# Evaluate each model individually
for name, oof in zip(oof_names, all_oof):
    m, _ = compute_log_loss_per_horizon(y_train_event, y_train_time, clip_probs(oof))
    print(f"  {name}: train log-loss = {m:.4f}")

# --- Weighted ensemble by per-horizon OOF performance ---
# Find optimal weights per horizon using OOF log-loss
from scipy.optimize import minimize

def ensemble_loss(weights, oofs, y_time, y_event, horizon_idx):
    """Compute log-loss for a weighted ensemble at a specific horizon."""
    h = HORIZONS[horizon_idx]
    y_h = make_binary_labels(y_time, y_event, h)
    weights = np.array(weights)
    weights = np.abs(weights) / (np.abs(weights).sum() + 1e-9)
    preds = sum(w * o[:, horizon_idx] for w, o in zip(weights, oofs))
    preds = np.clip(preds, 1e-7, 1 - 1e-7)
    return log_loss(y_h, preds)

# Optimize weights for each horizon separately
n_models = len(all_oof)
optimal_weights = np.zeros((4, n_models))

for j, h in enumerate(HORIZONS):
    y_h = make_binary_labels(y_train_time, y_train_event, h)
    
    # Grid search over weights using log-loss
    best_loss = np.inf
    best_w = np.ones(n_models) / n_models
    
    # Start with uniform
    res = minimize(
        lambda w: ensemble_loss(w, all_oof, y_train_time, y_train_event, j),
        x0=np.ones(n_models) / n_models,
        method='Nelder-Mead',
        options={'maxiter': 5000, 'xatol': 1e-6, 'fatol': 1e-6}
    )
    w_opt = np.abs(res.x) / (np.abs(res.x).sum() + 1e-9)
    optimal_weights[j] = w_opt
    
    loss_at_opt = ensemble_loss(w_opt, all_oof, y_train_time, y_train_event, j)
    print(f"  Horizon {h}h optimal weights: {[f'{w:.3f}' for w in w_opt]}  loss={loss_at_opt:.4f}")


# Build final ensemble predictions
final_probs_test = np.zeros((len(X_xgb_test), 4))
final_probs_train = np.zeros((len(X_xgb_train), 4))

for j in range(4):
    for k, (oof, test_pred) in enumerate(zip(all_oof, all_test)):
        final_probs_test[:, j]  += optimal_weights[j, k] * test_pred[:, j]
        final_probs_train[:, j] += optimal_weights[j, k] * oof[:, j]

# Evaluate ensemble
m, per = compute_log_loss_per_horizon(y_train_event, y_train_time, clip_probs(final_probs_train))
print(f"\nEnsemble train log-loss: {m:.4f}  per horizon: {[f'{l:.4f}' for l in per]}")

# Also try simple average
simple_avg_test  = np.mean(all_test, axis=0)
simple_avg_train = np.mean(all_oof, axis=0)
m_avg, per_avg = compute_log_loss_per_horizon(y_train_event, y_train_time, clip_probs(simple_avg_train))
print(f"Simple average train log-loss: {m_avg:.4f}  per horizon: {[f'{l:.4f}' for l in per_avg]}")

# Choose best ensemble strategy
if m <= m_avg:
    final_test_probs = final_probs_test
    print("Using WEIGHTED ensemble")
else:
    final_test_probs = simple_avg_test
    print("Using SIMPLE AVERAGE ensemble")


# ─── ISOTONIC CALIBRATION ────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("Applying isotonic calibration...")

calibrated_test = np.zeros_like(final_test_probs)

for j, h in enumerate(HORIZONS):
    y_h = make_binary_labels(y_train_time, y_train_event, h)
    
    # Use OOF predictions to fit calibrator
    oof_j = (
        final_probs_train[:, j] if m <= m_avg else simple_avg_train[:, j]
    )
    
    # Isotonic regression calibration
    iso = IsotonicRegression(out_of_bounds='clip', increasing=True)
    iso.fit(oof_j, y_h)
    
    calibrated_test[:, j] = iso.transform(final_test_probs[:, j])


# ─── MONOTONICITY ENFORCEMENT ────────────────────────────────────────────────
print("\n" + "=" * 70)
print("Enforcing monotonicity...")

calibrated_test = enforce_monotonicity(calibrated_test)
calibrated_test = clip_probs(calibrated_test)

# Verify monotonicity
mono_violations = 0
for i in range(len(calibrated_test)):
    for j in range(3):
        if calibrated_test[i, j] > calibrated_test[i, j+1] + 1e-6:
            mono_violations += 1
print(f"Monotonicity violations after enforcement: {mono_violations}")


# ─── FINAL SUBMISSION ────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("Creating submission files...")

# Main submission (calibrated + monotonic)
submission = pd.DataFrame({
    'event_id': test['event_id'],
    'prob_12h': calibrated_test[:, 0],
    'prob_24h': calibrated_test[:, 1],
    'prob_48h': calibrated_test[:, 2],
    'prob_72h': calibrated_test[:, 3],
})

assert list(submission['event_id']) == list(sample_sub['event_id']), "event_id mismatch!"
assert submission.isnull().sum().sum() == 0, "NaN values in submission!"

sub_path = SUBMISSIONS_DIR / "submission_ensemble_calibrated.csv"
submission.to_csv(sub_path, index=False)
print(f"Saved: {sub_path}")

# Also save uncalibrated ensemble
sub_uncal = pd.DataFrame({
    'event_id': test['event_id'],
    'prob_12h': clip_probs(enforce_monotonicity(final_test_probs))[:, 0],
    'prob_24h': clip_probs(enforce_monotonicity(final_test_probs))[:, 1],
    'prob_48h': clip_probs(enforce_monotonicity(final_test_probs))[:, 2],
    'prob_72h': clip_probs(enforce_monotonicity(final_test_probs))[:, 3],
})
sub_uncal.to_csv(SUBMISSIONS_DIR / "submission_ensemble_uncalibrated.csv", index=False)
print(f"Saved: {SUBMISSIONS_DIR / 'submission_ensemble_uncalibrated.csv'}")

# ─── PRINT SUMMARY ────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SUBMISSION SUMMARY")
print("=" * 70)
print(f"Test rows: {len(submission)}")
print(f"Probability ranges:")
for col in HORIZON_COLS:
    print(f"  {col}: [{submission[col].min():.4f}, {submission[col].max():.4f}]  mean={submission[col].mean():.4f}")

print("\nSample predictions (first 10):")
print(submission.head(10).to_string())

print("\n✅ Solution complete!")
print(f"📁 Submissions saved to: {SUBMISSIONS_DIR}")
