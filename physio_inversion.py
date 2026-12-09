# -*- coding: utf-8 -*-
"""
PlotPheno Physiological Inversion & CK-Anchored Cross-Year Domain Adaptation Engine.

Provides three operational modes directly inside PlotPheno:
  1. Direct Built-in Inversion ('direct', 0% ground sampling):
     Uses the pre-trained multi-modal ensemble bundle (50-feature RGB+MS+GLCM+LiDAR+Fusion
     with automatic 33-feature Optical+Texture fallback when LiDAR CHM is absent) guarded
     by calibration-domain feature Winsorization.
  2. Unsupervised CK Feature Alignment ('ck_l2', 0% ground sampling):
     Aligns target-year UAV features against the reference check cultivar (CK, e.g., Qimin 58)
     source distribution prior to physiological prediction.
  3. Supervised CK-Anchored Cross-Year Calibration ('ck_affine', L3/L4 recommended):
     Combines CK feature alignment with regularized affine / stage-residual recalibration
     anchored on 1-3+ target-year CK ground-truth measurements (LAI, SPAD, CCC).
  4. Custom Local Model Retraining (`train_custom_physio_model`):
     Trains and serializes a new PlotPheno-compatible `.joblib` physiological bundle from
     user-supplied PlotPheno phenotype Excel table(s) and ground-truth physiological readings.
"""

import os
import datetime
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ==============================================================================
# Feature & Target Specifications (Strict Match to PlotPheno core_engine.py)
# ==============================================================================
FEAT_RGB = ['FVC', 'Area', 'EXG', 'MExG', 'ExGR', 'CIVE', 'VDVI', 'NGBDI', 'CARI']
FEAT_MS = ['NDVI', 'DVI', 'RVI', 'GNDVI', 'SAVI', 'CIRE', 'NDRE', 'LCI', 'OSAVI', 'EVI2', 'MTCI', 'CIgreen']
FEAT_TEX = [
    'RGB_Contrast', 'RGB_Dissimilarity', 'RGB_Homogeneity', 'RGB_Energy', 'RGB_Correlation', 'RGB_Entropy',
    'NIR_Contrast', 'NIR_Homogeneity', 'NIR_Entropy', 'RE_Contrast', 'RE_Homogeneity', 'RE_Entropy'
]
FEAT_LIDAR = ['PH', 'PH_P25', 'PH_P50', 'PH_P75', 'PH_P90', 'PH_Mean', 'PH_Std', 'PH_CV', 'PH_Roughness', 'CRR', 'Volume']
FEAT_FUSION = ['NDVI_PH', 'NDRE_PH', 'EVI2_PH', 'CIRE_PH', 'NDVI_FVC', 'NDRE_FVC']

FEAT_ALL50 = FEAT_RGB + FEAT_MS + FEAT_TEX + FEAT_LIDAR + FEAT_FUSION
FEAT_OPTICAL33 = FEAT_RGB + FEAT_MS + FEAT_TEX
PHYSIO_TARGETS = ['LAI', 'SPAD', 'CCC']
PHYSIO_PRED_COLS = ['LAI_pred', 'SPAD_pred', 'CCC_pred']

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, 'models', 'physio_wheat_v1.joblib')

# Canonical growth-stage aliases (CN & EN -> canonical key used in CK reference stats)
STAGE_ALIAS_MAP = {
    '拔节期': 'Jointing', '拔节': 'Jointing', 'jointing': 'Jointing', 'bajie': 'Jointing',
    '孕穗期': 'Booting', '孕穗': 'Booting', 'booting': 'Booting', 'yunsui': 'Booting',
    '抽穗期': 'Heading', '抽穗': 'Heading', 'heading': 'Heading', 'chousui': 'Heading',
    '开花期': 'Flowering', '开花': 'Flowering', 'flowering': 'Flowering', 'anthesis': 'Flowering', 'kaihua': 'Flowering',
    '灌浆期': 'Filling', '灌浆': 'Filling', 'filling': 'Filling', 'grain filling': 'Filling', 'guanjiang': 'Filling',
    '全生育期/自动': 'Pooled', '自动': 'Pooled', 'auto': 'Pooled', 'pooled': 'Pooled', '': 'Pooled',
}


def canonical_stage_name(stage_str):
    if stage_str is None:
        return 'Pooled'
    s = str(stage_str).strip().lower()
    if s in STAGE_ALIAS_MAP:
        return STAGE_ALIAS_MAP[s]
    for k, v in STAGE_ALIAS_MAP.items():
        if k and k in s:
            return v
    return 'Pooled'


# ==============================================================================
# Picklable Ensemble & Winsorization Estimators (Eq. 6 of Paper 3)
# ==============================================================================
class BlendRegressor:
    """Weighted ensemble combining Ridge (L2 linear), ExtraTrees, and Gradient Boosting."""

    def __init__(self, weights=(0.34, 0.33, 0.33), seed=42):
        self.weights = weights
        self.seed = seed

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        w0, w1, w2 = self.weights
        self.m_ridge = None
        self.m_et = None
        self.m_gbr = None
        if w0 > 0:
            self.m_ridge = Pipeline([
                ('scaler', StandardScaler()),
                ('ridge', RidgeCV(alphas=np.logspace(-2, 4, 25)))
            ])
            self.m_ridge.fit(X, y)
        if w1 > 0:
            self.m_et = ExtraTreesRegressor(
                n_estimators=300, min_samples_leaf=2, random_state=self.seed, n_jobs=1
            )
            self.m_et.fit(X, y)
        if w2 > 0:
            self.m_gbr = GradientBoostingRegressor(
                n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=self.seed
            )
            self.m_gbr.fit(X, y)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        w0, w1, w2 = self.weights
        out = np.zeros(X.shape[0], dtype=float)
        if w0 > 0 and self.m_ridge is not None:
            out += w0 * self.m_ridge.predict(X)
        if w1 > 0 and self.m_et is not None:
            out += w1 * self.m_et.predict(X)
        if w2 > 0 and self.m_gbr is not None:
            out += w2 * self.m_gbr.predict(X)
        return out


class DomainClippedRegressor:
    """Calibration-domain feature Winsorization guard (Paper 3 Eq. 6) around any regressor."""

    def __init__(self, base_estimator, margin=0.05):
        self.base_estimator = base_estimator
        self.margin = float(margin)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        self.feat_median_ = np.nanmedian(X, axis=0)
        self.feat_median_ = np.where(np.isfinite(self.feat_median_), self.feat_median_, 0.0)
        X_clean = np.where(np.isfinite(X), X, self.feat_median_)
        lo = np.percentile(X_clean, 1, axis=0)
        hi = np.percentile(X_clean, 99, axis=0)
        span = np.maximum(hi - lo, 1e-6)
        self.clip_lo_ = np.minimum(X_clean.min(axis=0), lo) - self.margin * span
        self.clip_hi_ = np.maximum(X_clean.max(axis=0), hi) + self.margin * span
        self.base_estimator.fit(X_clean, y)
        return self

    def clip_features(self, X):
        X = np.asarray(X, dtype=float)
        X_clean = np.where(np.isfinite(X), X, self.feat_median_)
        Xc = np.clip(X_clean, self.clip_lo_, self.clip_hi_)
        clipped_frac = float(np.mean(Xc != X_clean))
        return Xc, clipped_frac

    def predict(self, X):
        Xc, _ = self.clip_features(X)
        return np.asarray(self.base_estimator.predict(Xc), dtype=float).ravel()


# ==============================================================================
# Model I/O & Utility Helpers
# ==============================================================================
def load_physio_bundle(model_path=None):
    path = model_path or DEFAULT_MODEL_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"Physiological inversion model bundle not found: {path}")
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or 'feature_sets' not in bundle:
        raise ValueError(f"Invalid PlotPheno physiological model bundle format: {path}")
    return bundle


def inspect_physio_bundle(model_path=None):
    """Return human-readable summary metadata for UI display."""
    b = load_physio_bundle(model_path)
    suites = list(b.get('feature_sets', {}).keys())
    primary = 'M7_All50' if 'M7_All50' in suites else suites[0]
    cv = b['feature_sets'][primary].get('cv_metrics', {})
    return {
        'path': model_path or DEFAULT_MODEL_PATH,
        'version': b.get('version', '1.0'),
        'created_at': b.get('created_at', ''),
        'trained_on': b.get('trained_on', ''),
        'ck_cultivar': b.get('ck_cultivar', 'Qimin 58 (CK)'),
        'n_samples': b.get('n_samples', 0),
        'suites': suites,
        'primary_cv': cv,
    }


def _read_table(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.xlsx', '.xls'):
        xl = pd.ExcelFile(path)
        for cand in ('汇总_AllStages', 'Physio_Inversion', 'Sheet1'):
            if cand in xl.sheet_names:
                return pd.read_excel(xl, sheet_name=cand)
        return pd.read_excel(xl, sheet_name=xl.sheet_names[0])
    return pd.read_csv(path)


def parse_ck_ids_from_planting_map(map_path, ck_keyword='CK', plot_origin='bottom_left'):
    """Parse PlotPheno planting map Excel and return sorted Plot_IDs matching `ck_keyword`."""
    df = pd.read_excel(map_path)
    if df.shape[1] < 2:
        raise ValueError("Planting map must have row index in column 1 and column indices in header.")
    ck_key = str(ck_keyword).strip().lower()
    ck_ids = []
    for _, row in df.iterrows():
        r_raw = row.iloc[0]
        if pd.isna(r_raw):
            continue
        try:
            r_num = int(float(r_raw))
        except Exception:
            continue
        for c_idx in range(1, df.shape[1]):
            c_raw = df.columns[c_idx]
            try:
                c_num = int(float(c_raw))
            except Exception:
                continue
            val = row.iloc[c_idx]
            if pd.isna(val):
                continue
            v_str = str(val).strip().lower()
            if v_str == ck_key or (ck_key == 'ck' and ('ck' == v_str or '对照' in v_str)):
                ck_ids.append(f"{r_num}-{c_num}")
    ck_ids = sorted(set(ck_ids), key=lambda pid: tuple(int(x) for x in pid.split('-')))
    return ck_ids


def parse_ck_id_string(ck_str):
    """Parse comma / semicolon / whitespace separated Plot_ID string into normalized list."""
    if not ck_str:
        return []
    toks = str(ck_str).replace('，', ',').replace(';', ',').replace('；', ',').replace('\n', ',').split(',')
    out = []
    for tok in toks:
        for sub in tok.strip().split():
            s = sub.strip()
            if s:
                out.append(s)
    return list(dict.fromkeys(out))


def _calc_metrics(y_true, y_pred):
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    if yt.size == 0:
        return {}
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    mae = float(mean_absolute_error(yt, yp))
    mean_y = float(np.mean(yt))
    rrmse = float(rmse / mean_y * 100.0) if abs(mean_y) > 1e-9 else 0.0
    bias = float(np.mean(yp - yt))
    r2 = float(r2_score(yt, yp)) if yt.size >= 2 and np.std(yt) > 1e-10 else float('nan')
    return {
        'R2': round(r2, 4) if np.isfinite(r2) else None,
        'RMSE': round(rmse, 4),
        'RRMSE_%': round(rrmse, 2),
        'MAE': round(mae, 4),
        'Bias': round(bias, 4),
    }


def _select_feature_suite(df_pheno, bundle):
    """Automatically choose M7_All50 when all 50 traits & valid CHM exist; else M4_OpticalTex."""
    fsets = bundle['feature_sets']
    has_all50 = ('M7_All50' in fsets) and all(c in df_pheno.columns for c in FEAT_ALL50)
    if has_all50:
        ph_vals = pd.to_numeric(df_pheno['PH'], errors='coerce').fillna(0.0).values
        if np.any(ph_vals > 0.01):
            return 'M7_All50', FEAT_ALL50, False
    if 'M4_OpticalTex' in fsets and all(c in df_pheno.columns for c in FEAT_OPTICAL33):
        return 'M4_OpticalTex', FEAT_OPTICAL33, True
    # Last resort: use whichever suite has all required columns
    for sname, sspec in fsets.items():
        cols = sspec['features']
        if all(c in df_pheno.columns for c in cols):
            return sname, cols, (sname != 'M7_All50')
    missing50 = [c for c in FEAT_ALL50 if c not in df_pheno.columns]
    raise ValueError(
        f"Input phenotype table is missing required traits for physiological inversion. "
        f"Missing columns (for M7_All50): {missing50[:12]}{'...' if len(missing50) > 12 else ''}"
    )


def _shrunk_affine_fit_apply(y_pred_cal, y_true_cal, y_pred_all):
    """
    Regularized CK affine recalibration (Paper 3 Eq. 8):
      - When n_cal < 4 (e.g., single-stage 1-3 CK plots), fixes slope a=1.0 and fits pure
        unbiased CK intercept shift b = mean(y_true - y_pred) to prevent small-sample slope blowup.
      - When n_cal >= 4 (multi-stage CK anchors), applies regularized slope shrinkage toward 1.0
        matching Paper 3's validated L3/L4 formulation.
    """
    xp = np.asarray(y_pred_cal, dtype=float).ravel()
    yt = np.asarray(y_true_cal, dtype=float).ravel()
    yall = np.asarray(y_pred_all, dtype=float).ravel()
    if xp.size == 0:
        return yall.copy(), 1.0, 0.0
    if xp.size < 4 or np.std(xp) < 1e-8 or np.std(yt) < 1e-8:
        a = 1.0
        b = float(np.mean(yt - xp))
        return yall + b, a, b
    xm, ym = float(np.mean(xp)), float(np.mean(yt))
    dx = xp - xm
    dy = yt - ym
    lam = 2.5 * float(np.var(xp)) + 1e-6
    a = float((np.sum(dx * dy) + lam * 0.85) / (np.sum(dx * dx) + lam))
    a = float(np.clip(a, 0.25, 1.35))
    b = float(ym - a * xm)
    return a * yall + b, a, b


def _apply_l2_ck_feature_alignment(X_raw, df_pheno, ck_mask, ck_stats, stage_hint='Pooled'):
    """
    Unsupervised CK feature distribution alignment (Paper 3 Eq. 7 / Stage-matched CK mean shift).
    Uses stage-matched shift when Stage column is present and matched; otherwise uses stage_hint
    or Pooled CK reference. Safeguards small-sample variance by using mean-shift for single-stage
    CK sets (n_ck < 6) and bounded mean+SD alignment when multi-stage CK sets (n_ck >= 6) exist.
    """
    X_aligned = X_raw.copy()
    ck_by_stage = ck_stats.get('by_stage', {})
    pooled_mean = np.asarray(ck_stats['pooled_mean'], dtype=float)
    pooled_std = np.asarray(ck_stats['pooled_std'], dtype=float)

    n_ck_total = int(np.sum(ck_mask))
    if n_ck_total == 0:
        return X_aligned, {'applied': False, 'reason': 'No matching CK Plot_IDs found in phenotype table.'}

    has_stage_col = ('Stage' in df_pheno.columns) and (df_pheno['Stage'].nunique() > 1)
    aligned_stages = []
    if has_stage_col:
        canon_stages = df_pheno['Stage'].apply(canonical_stage_name).values
        for st in pd.unique(canon_stages):
            m_st = (canon_stages == st)
            m_ck_st = m_st & ck_mask
            if np.sum(m_ck_st) == 0:
                continue
            ref = ck_by_stage.get(st, None)
            if ref is None and st == 'Filling' and 'Flowering' in ck_by_stage:
                ref = ck_by_stage['Flowering']
            if ref is None and st == 'Flowering' and 'Filling' in ck_by_stage:
                ref = ck_by_stage['Filling']
            ref_mean = np.asarray(ref['mean'], dtype=float) if ref is not None else pooled_mean
            dx = np.nanmean(X_raw[m_ck_st], axis=0) - ref_mean
            dx = np.where(np.isfinite(dx), dx, 0.0)
            X_aligned[m_st] = X_raw[m_st] - dx
            aligned_stages.append(f"{st}(n_ck={int(np.sum(m_ck_st))})")
        return X_aligned, {'applied': True, 'strategy': 'stage_matched_ck_shift', 'stages': aligned_stages}

    # Single-stage table
    st_key = canonical_stage_name(stage_hint)
    ref = ck_by_stage.get(st_key, None)
    if ref is None and st_key == 'Filling' and 'Flowering' in ck_by_stage:
        ref = ck_by_stage['Flowering']
    if ref is not None:
        ref_mean = np.asarray(ref['mean'], dtype=float)
        used_key = st_key
    else:
        ref_mean = pooled_mean
        used_key = 'Pooled'

    if n_ck_total >= 6 and used_key == 'Pooled':
        tgt_mean = np.nanmean(X_raw[ck_mask], axis=0)
        tgt_std = np.nanstd(X_raw[ck_mask], axis=0)
        scale = np.where(tgt_std > 1e-6, pooled_std / tgt_std, 1.0)
        scale = np.clip(scale, 0.5, 2.0)
        X_aligned = ref_mean + scale * (X_raw - tgt_mean)
        return X_aligned, {'applied': True, 'strategy': 'pooled_ck_mean_sd_eq7', 'ref_stage': used_key, 'n_ck': n_ck_total}

    dx = np.nanmean(X_raw[ck_mask], axis=0) - ref_mean
    dx = np.where(np.isfinite(dx), dx, 0.0)
    X_aligned = X_raw - dx
    return X_aligned, {'applied': True, 'strategy': 'single_stage_ck_mean_shift', 'ref_stage': used_key, 'n_ck': n_ck_total}


# ==============================================================================
# Main Physiological Inversion API
# ==============================================================================
def invert_physiological_traits(
    df_pheno,
    model_bundle_path=None,
    mode='direct',
    ck_plot_ids=None,
    ck_ground_truth_df=None,
    stage_hint='Pooled',
    progress_callback=None,
):
    """
    Invert ground-level LAI, SPAD, and CCC from PlotPheno-extracted multi-modal features.

    Parameters
    ----------
    df_pheno : pd.DataFrame
        Must contain `Plot_ID` and either all 50 PlotPheno traits (M7_All50) or 33 optical+texture traits.
    model_bundle_path : str or None
        Path to `.joblib` bundle (defaults to built-in `models/physio_wheat_v1.joblib`).
    mode : {'direct', 'ck_l2', 'ck_affine'}
        - 'direct': Built-in pre-trained ensemble inversion with Eq. (6) Winsorization guard.
        - 'ck_l2': Unsupervised CK feature distribution alignment (Eq. 7) + ensemble inversion.
        - 'ck_affine': Supervised CK-anchored cross-year calibration (L2 + Eq. 8 affine/residual anchor).
    ck_plot_ids : list[str] or None
        Plot_IDs corresponding to the check cultivar (CK) for L2 alignment.
    ck_ground_truth_df : pd.DataFrame or None
        Measured target-year CK ground truth containing `Plot_ID` (optional `Stage`), `LAI`, `SPAD` (optional `CCC`).
    stage_hint : str
        Growth stage name ('Jointing', 'Booting', 'Heading', 'Filling', 'Flowering', or 'Pooled')
        for single-stage CK alignment.
    """
    def _prog(val, msg):
        if progress_callback is not None:
            progress_callback(val, msg)

    if df_pheno is None or len(df_pheno) == 0:
        raise ValueError("Input phenotype dataframe is empty.")
    if 'Plot_ID' not in df_pheno.columns:
        raise ValueError("Input phenotype dataframe must contain a 'Plot_ID' column.")

    _prog(10, "正在加载生理反演模型包..." )
    bundle = load_physio_bundle(model_bundle_path)
    suite_name, feat_cols, used_fallback = _select_feature_suite(df_pheno, bundle)
    suite = bundle['feature_sets'][suite_name]

    df_work = df_pheno.copy().reset_index(drop=True)
    df_work['Plot_ID'] = df_work['Plot_ID'].astype(str).str.strip()
    X_raw = df_work[feat_cols].apply(pd.to_numeric, errors='coerce').values.astype(float)

    # Identify CK rows if provided directly or via ground-truth table
    ck_id_set = set(str(x).strip() for x in (ck_plot_ids or []) if str(x).strip())
    gt_clean = None
    if ck_ground_truth_df is not None and len(ck_ground_truth_df) > 0:
        gt_clean = ck_ground_truth_df.copy()
        gt_clean.columns = [str(c).strip() for c in gt_clean.columns]
        # Allow flexible column naming (Plot_ID / 小区号, LAI, SPAD, CCC, Stage / 生育期)
        col_rename = {}
        for c in gt_clean.columns:
            cl = c.lower()
            if cl in ('plot_id', 'plotid', '小区号', '小区编号', 'id'):
                col_rename[c] = 'Plot_ID'
            elif cl in ('stage', '生育期', '时期'):
                col_rename[c] = 'Stage'
            elif cl in ('lai', '叶面积指数'):
                col_rename[c] = 'LAI'
            elif cl in ('spad', '叶绿素', '叶绿素相对含量'):
                col_rename[c] = 'SPAD'
            elif cl in ('ccc', '冠层叶绿素含量'):
                col_rename[c] = 'CCC'
        gt_clean = gt_clean.rename(columns=col_rename)
        if 'Plot_ID' not in gt_clean.columns:
            raise ValueError("CK ground-truth table must contain a 'Plot_ID' column.")
        gt_clean['Plot_ID'] = gt_clean['Plot_ID'].astype(str).str.strip()
        for col in ('LAI', 'SPAD', 'CCC'):
            if col in gt_clean.columns:
                gt_clean[col] = pd.to_numeric(gt_clean[col], errors='coerce')
        if 'CCC' not in gt_clean.columns and 'LAI' in gt_clean.columns and 'SPAD' in gt_clean.columns:
            gt_clean['CCC'] = gt_clean['LAI'] * gt_clean['SPAD']
        ck_id_set.update(gt_clean['Plot_ID'].dropna().unique().tolist())

    ck_mask = df_work['Plot_ID'].isin(ck_id_set).values if ck_id_set else np.zeros(len(df_work), dtype=bool)

    mode = str(mode or 'direct').strip().lower()
    if mode not in ('direct', 'ck_l2', 'ck_affine'):
        mode = 'direct'

    # Step 1: Optional L2 CK feature distribution alignment
    _prog(30, "正在执行特征边界保护与域对齐...")
    X_infer = X_raw
    l2_info = {'applied': False}
    if mode in ('ck_l2', 'ck_affine') and 'ck_stats' in suite and np.any(ck_mask):
        X_infer, l2_info = _apply_l2_ck_feature_alignment(
            X_raw, df_work, ck_mask, suite['ck_stats'], stage_hint=stage_hint
        )

    # Step 2: Base ensemble prediction with Eq. (6) calibration-domain Winsorization guard
    _prog(55, f"正在运行 {suite_name} 集成模型反演 LAI / SPAD / CCC...")
    raw_preds = {}
    clip_stats = {}
    for tgt in PHYSIO_TARGETS:
        reg = suite['models'][tgt]
        _, cfrac = reg.clip_features(X_infer)
        clip_stats[tgt] = round(cfrac * 100.0, 2)
        raw_preds[tgt] = reg.predict(X_infer)

    # Step 3: Optional L3/L4 Supervised CK Affine + Stage-Residual Calibration (Eq. 8)
    final_preds = {t: raw_preds[t].copy() for t in PHYSIO_TARGETS}
    cal_report = {}

    if mode == 'ck_affine' and gt_clean is not None and len(gt_clean) > 0:
        _prog(75, "正在执行 CK 锚定仿射重校准 (Eq. 8)...")
        has_both_stage = ('Stage' in df_work.columns) and ('Stage' in gt_clean.columns)
        if has_both_stage:
            df_key = df_work['Plot_ID'] + '||' + df_work['Stage'].apply(canonical_stage_name)
            gt_clean = gt_clean.copy()
            gt_clean['_join_key'] = gt_clean['Plot_ID'] + '||' + gt_clean['Stage'].apply(canonical_stage_name)
        else:
            df_key = df_work['Plot_ID']
            gt_clean = gt_clean.copy()
            gt_clean['_join_key'] = gt_clean['Plot_ID']

        # Average duplicate Plot_ID rows in ground truth if any
        gt_agg_cols = [c for c in PHYSIO_TARGETS if c in gt_clean.columns]
        gt_map_df = gt_clean.groupby('_join_key', as_index=False)[gt_agg_cols].mean(numeric_only=True)
        gt_lookup = gt_map_df.set_index('_join_key')

        for tgt in PHYSIO_TARGETS:
            if tgt not in gt_lookup.columns:
                cal_report[tgt] = {'calibrated': False, 'reason': f'No ground-truth {tgt} column provided.'}
                continue
            matched_idx = []
            matched_y = []
            for i, k in enumerate(df_key):
                if k in gt_lookup.index:
                    yv = gt_lookup.loc[k, tgt]
                    if pd.notna(yv) and np.isfinite(yv):
                        matched_idx.append(i)
                        matched_y.append(float(yv))
            if not matched_idx:
                cal_report[tgt] = {'calibrated': False, 'reason': f'No Plot_ID overlap for {tgt}.'}
                continue

            idx_arr = np.array(matched_idx, dtype=int)
            y_ck_true = np.array(matched_y, dtype=float)
            p0 = raw_preds[tgt]
            pre_metrics = _calc_metrics(y_ck_true, p0[idx_arr])

            p_cal, alpha_hat, beta_hat = _shrunk_affine_fit_apply(p0[idx_arr], y_ck_true, p0)

            # Stage-matched residual anchor when multi-stage CK anchors exist
            if has_both_stage and df_work['Stage'].nunique() > 1:
                canon_st = df_work['Stage'].apply(canonical_stage_name).values
                for st in pd.unique(canon_st):
                    st_mask = (canon_st == st)
                    st_ck_pos = [pos for pos, ridx in enumerate(idx_arr) if st_mask[ridx]]
                    if st_ck_pos:
                        ridxs = idx_arr[st_ck_pos]
                        res_shift = float(np.mean(y_ck_true[st_ck_pos] - p_cal[ridxs]))
                        weight = 0.5 if len(st_ck_pos) == 1 else 1.0
                        p_cal[st_mask] += weight * res_shift

            post_metrics = _calc_metrics(y_ck_true, p_cal[idx_arr])
            final_preds[tgt] = p_cal
            cal_report[tgt] = {
                'calibrated': True,
                'n_ck_anchors': int(len(idx_arr)),
                'alpha_hat': round(float(alpha_hat), 4),
                'beta_hat': round(float(beta_hat), 4),
                'ck_pre': pre_metrics,
                'ck_post': post_metrics,
            }

        # If LAI and SPAD were calibrated but CCC was not explicitly provided, update CCC = LAI_pred * SPAD_pred
        if not cal_report.get('CCC', {}).get('calibrated') and (
            cal_report.get('LAI', {}).get('calibrated') or cal_report.get('SPAD', {}).get('calibrated')
        ):
            final_preds['CCC'] = final_preds['LAI'] * final_preds['SPAD']
            cal_report['CCC'] = {'calibrated': True, 'derived_from': 'LAI_pred * SPAD_pred'}

    # Physical lower bounds (strictly non-negative biological quantities)
    final_preds['LAI'] = np.clip(final_preds['LAI'], 0.05, 15.0)
    final_preds['SPAD'] = np.clip(final_preds['SPAD'], 5.0, 90.0)
    final_preds['CCC'] = np.clip(final_preds['CCC'], 1.0, 1200.0)

    # Assemble clean output DataFrame placing LAI_pred, SPAD_pred, CCC_pred right after Plot_ID
    df_out = df_work.copy()
    insert_pos = 1
    for col_name, tgt in [('LAI_pred', 'LAI'), ('SPAD_pred', 'SPAD'), ('CCC_pred', 'CCC')]:
        vals = np.round(final_preds[tgt], 4)
        if col_name in df_out.columns:
            df_out[col_name] = vals
        else:
            df_out.insert(insert_pos, col_name, vals)
            insert_pos += 1
        if mode != 'direct':
            raw_col = f'{tgt}_pred_raw'
            df_out[raw_col] = np.round(raw_preds[tgt], 4)

    summary = {
        'model_path': model_bundle_path or DEFAULT_MODEL_PATH,
        'model_version': bundle.get('version', '1.0'),
        'trained_on': bundle.get('trained_on', ''),
        'ck_cultivar': bundle.get('ck_cultivar', 'Qimin 58 (CK)'),
        'suite_used': suite_name,
        'used_optical_fallback': used_fallback,
        'mode': mode,
        'stage_hint': canonical_stage_name(stage_hint),
        'n_plots': int(len(df_out)),
        'n_ck_matched': int(np.sum(ck_mask)),
        'winsorized_feature_pct': clip_stats,
        'l2_alignment': l2_info,
        'ck_calibration': cal_report,
        'pred_stats': {
            col: {
                'mean': round(float(df_out[col].mean()), 3),
                'std': round(float(df_out[col].std()), 3),
                'min': round(float(df_out[col].min()), 3),
                'max': round(float(df_out[col].max()), 3),
            }
            for col in PHYSIO_PRED_COLS
        },
    }
    _prog(95, "生理参数反演计算完成！")
    return df_out, summary


# ==============================================================================
# Custom Local Model Training API (Mode C)
# ==============================================================================
def _compute_ck_stats(df, feat_cols, ck_mask):
    X = df[feat_cols].apply(pd.to_numeric, errors='coerce').values.astype(float)
    use_mask = ck_mask if np.any(ck_mask) else np.ones(len(df), dtype=bool)
    p_mean = np.nanmean(X[use_mask], axis=0)
    p_std = np.nanstd(X[use_mask], axis=0)
    by_stage = {}
    if 'Stage' in df.columns:
        canon = df['Stage'].apply(canonical_stage_name).values
        for st in pd.unique(canon):
            m = (canon == st) & use_mask
            if np.any(m):
                by_stage[st] = {
                    'n': int(np.sum(m)),
                    'mean': np.nanmean(X[m], axis=0).tolist(),
                    'std': np.nanstd(X[m], axis=0).tolist(),
                }
    return {
        'n_ck_rows': int(np.sum(use_mask)),
        'used_all_as_fallback': not bool(np.any(ck_mask)),
        'pooled_mean': p_mean.tolist(),
        'pooled_std': p_std.tolist(),
        'by_stage': by_stage,
    }


def _fit_suite_bundle(df, feat_cols, ck_mask, seed=42):
    X = df[feat_cols].apply(pd.to_numeric, errors='coerce').values.astype(float)
    n = len(df)
    n_splits = min(5, max(2, n // 6))
    if 'Stage' in df.columns and df['Stage'].nunique() > 1 and n >= n_splits * df['Stage'].nunique():
        strat_lbl = df['Stage'].astype(str)
        if 'Year' in df.columns:
            strat_lbl = df['Year'].astype(str) + '_' + strat_lbl
        vc = strat_lbl.value_counts()
        if int(vc.min()) >= n_splits:
            splits = list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, strat_lbl.values))
        else:
            splits = list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X))
    else:
        splits = list(KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X))

    # Best Paper 3 architectures: ET+GBR for structural/canopy LAI & CCC; Ridge+ET+GBR for SPAD
    weight_map = {
        'LAI': (0.0, 0.5, 0.5),
        'SPAD': (0.34, 0.33, 0.33),
        'CCC': (0.0, 0.5, 0.5),
    }

    models = {}
    cv_metrics = {}
    for tgt in PHYSIO_TARGETS:
        y = pd.to_numeric(df[tgt], errors='coerce').values.astype(float)
        valid = np.isfinite(y)
        Xv, yv = X[valid], y[valid]
        w = weight_map[tgt]

        # Honest out-of-fold CV evaluation
        oof = np.zeros_like(yv)
        if valid.all():
            cv_splits = splits
        else:
            cv_splits = list(KFold(n_splits=min(5, max(2, len(yv) // 4)), shuffle=True, random_state=seed).split(Xv))
        for tr_i, te_i in cv_splits:
            est = DomainClippedRegressor(BlendRegressor(weights=w, seed=seed), margin=0.05)
            est.fit(Xv[tr_i], yv[tr_i])
            oof[te_i] = est.predict(Xv[te_i])
        cv_metrics[tgt] = _calc_metrics(yv, oof)

        # Final production fit on full dataset
        final_est = DomainClippedRegressor(BlendRegressor(weights=w, seed=seed), margin=0.05)
        final_est.fit(Xv, yv)
        models[tgt] = final_est

    ck_stats = _compute_ck_stats(df, feat_cols, ck_mask)
    return {
        'features': list(feat_cols),
        'models': models,
        'cv_metrics': cv_metrics,
        'ck_stats': ck_stats,
    }


def train_custom_physio_model(
    pheno_paths,
    gt_path,
    out_bundle_path,
    ck_plot_ids=None,
    ck_cultivar='CK',
    dataset_note='Custom PlotPheno Training Set',
    progress_callback=None,
):
    """
    Train and save a reusable PlotPheno `.joblib` physiological inversion bundle
    from one or more PlotPheno phenotype Excel tables and paired ground-truth readings.
    """
    def _prog(v, msg):
        if progress_callback is not None:
            progress_callback(v, msg)

    if isinstance(pheno_paths, str):
        pheno_paths = [pheno_paths]
    if not pheno_paths:
        raise ValueError("Please provide at least one PlotPheno phenotype Excel file.")

    _prog(10, "正在读取表型特征与地面实测数据...")
    uav_dfs = []
    for p in pheno_paths:
        d = _read_table(p)
        d['Plot_ID'] = d['Plot_ID'].astype(str).str.strip()
        if 'Stage' not in d.columns and len(pheno_paths) > 1:
            d['Stage'] = canonical_stage_name(os.path.basename(p))
        uav_dfs.append(d)
    df_uav = pd.concat(uav_dfs, ignore_index=True)

    df_gt = _read_table(gt_path)
    df_gt.columns = [str(c).strip() for c in df_gt.columns]
    rename_map = {}
    for c in df_gt.columns:
        cl = c.lower()
        if cl in ('plot_id', 'plotid', '小区号', '小区编号', 'id'):
            rename_map[c] = 'Plot_ID'
        elif cl in ('stage', '生育期', '时期'):
            rename_map[c] = 'Stage'
        elif cl in ('variety', '品种', 'genotype'):
            rename_map[c] = 'Variety'
        elif cl in ('lai', '叶面积指数'):
            rename_map[c] = 'LAI'
        elif cl in ('spad', '叶绿素'):
            rename_map[c] = 'SPAD'
        elif cl in ('ccc', '冠层叶绿素含量'):
            rename_map[c] = 'CCC'
    df_gt = df_gt.rename(columns=rename_map)
    if 'Plot_ID' not in df_gt.columns or 'LAI' not in df_gt.columns or 'SPAD' not in df_gt.columns:
        raise ValueError("Ground-truth file must contain 'Plot_ID', 'LAI', and 'SPAD' columns.")
    df_gt['Plot_ID'] = df_gt['Plot_ID'].astype(str).str.strip()
    df_gt['LAI'] = pd.to_numeric(df_gt['LAI'], errors='coerce')
    df_gt['SPAD'] = pd.to_numeric(df_gt['SPAD'], errors='coerce')
    if 'CCC' not in df_gt.columns:
        df_gt['CCC'] = df_gt['LAI'] * df_gt['SPAD']
    else:
        df_gt['CCC'] = pd.to_numeric(df_gt['CCC'], errors='coerce').fillna(df_gt['LAI'] * df_gt['SPAD'])

    join_cols = ['Plot_ID']
    if 'Stage' in df_uav.columns and 'Stage' in df_gt.columns:
        df_uav['_StageCanon'] = df_uav['Stage'].apply(canonical_stage_name)
        df_gt['_StageCanon'] = df_gt['Stage'].apply(canonical_stage_name)
        join_cols = ['Plot_ID', '_StageCanon']

    merged = pd.merge(df_gt, df_uav, on=join_cols, how='inner', suffixes=('', '_uav'))
    if '_StageCanon' in merged.columns:
        merged['Stage'] = merged['_StageCanon']
    merged = merged.dropna(subset=['LAI', 'SPAD', 'CCC']).reset_index(drop=True)
    if len(merged) < 12:
        raise ValueError(
            f"Matched training samples too few ({len(merged)} < 12). "
            "Check that Plot_ID (and Stage, if multi-stage) match between phenotype and ground-truth tables."
        )

    # Identify CK rows
    ck_id_set = set(str(x).strip() for x in (ck_plot_ids or []) if str(x).strip())
    if ck_id_set:
        ck_mask = merged['Plot_ID'].isin(ck_id_set).values
    elif 'Variety' in merged.columns:
        ck_mask = merged['Variety'].astype(str).str.strip().str.upper().str.contains('CK').values
    else:
        ck_mask = np.zeros(len(merged), dtype=bool)

    feature_sets = {}
    has50 = all(c in merged.columns for c in FEAT_ALL50) and np.any(
        pd.to_numeric(merged['PH'], errors='coerce').fillna(0.0).values > 0.01
    )
    has33 = all(c in merged.columns for c in FEAT_OPTICAL33)
    if not has50 and not has33:
        raise ValueError("Phenotype table lacks required 33 optical+texture or 50 multi-modal PlotPheno columns.")

    if has50:
        _prog(35, "正在训练 50 特征全模态集成模型 (M7_All50)...")
        feature_sets['M7_All50'] = _fit_suite_bundle(merged, FEAT_ALL50, ck_mask, seed=42)
    if has33:
        _prog(70, "正在训练 33 特征光学+纹理备选模型 (M4_OpticalTex)...")
        feature_sets['M4_OpticalTex'] = _fit_suite_bundle(merged, FEAT_OPTICAL33, ck_mask, seed=42)

    bundle = {
        'version': '1.0',
        'created_at': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'trained_on': dataset_note,
        'ck_cultivar': ck_cultivar,
        'n_samples': int(len(merged)),
        'feature_sets': feature_sets,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_bundle_path)), exist_ok=True)
    joblib.dump(bundle, out_bundle_path, compress=3)
    _prog(100, "自定义生理反演模型训练与保存完成！")
    return inspect_physio_bundle(out_bundle_path)
