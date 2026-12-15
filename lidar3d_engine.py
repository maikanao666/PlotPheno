# -*- coding: utf-8 -*-
"""
PlotPheno Single-Sensor UAV LiDAR 3D & Active 905 nm Phenotyping Engine (Paper 4 Module).

Implements an end-to-end, GIS-free single-sensor LiDAR processing and physiological inversion
pipeline directly from raw DJI Zenmuse L1 (.las) point clouds:
  1. Zero-copy numpy memmap streaming reader (LAS 1.2 / 1.4, formats 0-3).
  2. Mask-free alley-spanning 2.5 m morphological 1st-percentile DTM + bilinear interpolation
     to eliminate closed-canopy single-return ground occlusion (with optional 0.5 m local DEM).
  3. Unsupervised per-flight 905 nm scan-angle radiometric calibration:
       - C5_EmpLUT: 1-degree empirical canopy angular LUT removing 0-29 deg attenuation and
         31-35 deg erectophile backscatter upturn (recommended within-season mode).
       - C4_SelfCos_Soil: canopy cosine normalization anchored by bare-alley nadir soil intensity
         (recommended tarp-free cross-year mode).
       - C3_SelfCos and C0_Raw supported for diagnostics.
  4. Density-invariant 3D structural, 905 nm active intensity, and L1 colorized RGB/hybrid
     feature extraction (36 predictors) with uniform point-density standardization (default 500 pts/m2).
  5. Embedded Winsorized heterogeneous ensemble inversion (LAI, SPAD, CCC) with explicit
     within-season (S4 @500) vs. cross-year pure-active (S3_C4_Soil) operational presets.
"""

import os
import json
import time
import struct
import pickle
import datetime
import joblib
import numpy as np
import pandas as pd
import cv2
from scipy.stats import skew, kurtosis
from scipy.interpolate import griddata

from sklearn.model_selection import StratifiedKFold, GroupKFold, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error


# ==============================================================================
# Feature & Operational Suite Definitions (Exact Match to Paper 4)
# ==============================================================================
FEAT_L1_STRUCT = [
    'L_P95', 'L_P75', 'L_P50', 'L_P25', 'L_Hmean', 'L_Hsd', 'L_Hcv',
    'L_Skew', 'L_Kurt', 'L_Vent', 'L_GridVol10', 'L_GridFVC10', 'L_Gap05',
    'L_F1', 'L_F2', 'L_F3', 'L_F4',
]

FEAT_L1_INT = [
    'I_Mean', 'I_SD', 'I_P10', 'I_P50', 'I_P90', 'I_Up', 'I_Lo', 'I_x_H', 'I_x_GVol',
    'I_CV', 'I_Skew', 'I_IQRn', 'I_P90_P10', 'I_UpLo',
]

FEAT_L1_RGB = ['Act_NDVI', 'Act_GNDVI', 'LAS_ExG', 'LAS_NGBDI', 'LAS_VDVI']

FEAT_L1_S3 = FEAT_L1_STRUCT + FEAT_L1_INT              # 31 pure active LiDAR features
FEAT_L1_S4 = FEAT_L1_STRUCT + FEAT_L1_INT + FEAT_L1_RGB  # 36 single-sensor L1 full features

L1_TARGETS = ['LAI', 'SPAD', 'CCC']
L1_DEFAULT_HEATMAPS = ['I_P90', 'L_P95', 'L_GridVol10', 'LAI_pred', 'SPAD_pred', 'CCC_pred']

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_L1_MODEL_PATH = os.path.join(BASE_DIR, 'models', 'lidar3d_l1_wheat_v1.joblib')


# ==============================================================================
# Picklable Winsorized Heterogeneous Ensemble (Exact Match to Paper 4 Step 4)
# ==============================================================================
class L1WinsorizedEnsemble:
    """
    Calibration-domain Winsorized heterogeneous ensemble for full-field single-sensor L1 deployment:
      - LAI:  0.50 ExtraTrees + 0.50 GBR
      - SPAD: 0.40 ExtraTrees + 0.20 GBR + 0.40 Ridge (standardized, clipped to [P1, P99])
      - CCC:  0.40 ExtraTrees + 0.30 GBR + 0.30 Ridge (standardized, clipped to [P1, P99])
    """

    def __init__(self, target='CCC', seed=42):
        self.target = str(target)
        self.seed = int(seed)
        self.et = ExtraTreesRegressor(n_estimators=250, random_state=self.seed, n_jobs=1)
        self.gbr = GradientBoostingRegressor(
            n_estimators=120, max_depth=3, learning_rate=0.06, subsample=0.85, random_state=self.seed
        )
        self.ridge = make_pipeline(StandardScaler(), Ridge(alpha=25.0))
        self.feat_median_ = None
        self.lo_ = None
        self.hi_ = None

    def _clean(self, X):
        X = np.asarray(X, dtype=np.float64)
        if self.feat_median_ is None:
            med = np.nanmedian(X, axis=0)
            self.feat_median_ = np.where(np.isfinite(med), med, 0.0)
        return np.where(np.isfinite(X), X, self.feat_median_)

    def fit(self, X, y):
        Xc_raw = self._clean(X)
        y = np.asarray(y, dtype=np.float64).ravel()
        self.lo_ = np.percentile(Xc_raw, 1.0, axis=0)
        self.hi_ = np.percentile(Xc_raw, 99.0, axis=0)
        Xc = np.clip(Xc_raw, self.lo_, self.hi_)
        self.et.fit(Xc_raw, y)
        self.gbr.fit(Xc_raw, y)
        self.ridge.fit(Xc, y)
        return self

    def predict(self, X):
        Xc_raw = self._clean(X)
        Xc = np.clip(Xc_raw, self.lo_, self.hi_)
        p_et = self.et.predict(Xc_raw)
        p_gbr = self.gbr.predict(Xc_raw)
        p_ri = self.ridge.predict(Xc)
        if self.target == 'LAI':
            return 0.50 * p_et + 0.50 * p_gbr
        if self.target == 'SPAD':
            return 0.40 * p_et + 0.20 * p_gbr + 0.40 * p_ri
        return 0.40 * p_et + 0.30 * p_gbr + 0.30 * p_ri


# ==============================================================================
# Plot Polygon Loaders (Memory / .pproj / .pkl / .geojson)
# ==============================================================================
def _sort_plot_entries(plist):
    def _key(p):
        pid = str(p['plot_id']).strip()
        if '-' in pid:
            parts = pid.split('-')
            try:
                return (int(parts[0]), int(parts[1]), pid)
            except Exception:
                pass
        return (999999, 999999, pid)
    return sorted(plist, key=_key)


def load_plot_polygons(source):
    """
    Load plot UTM polygon list `[{'plot_id': str, 'geometry': shapely Polygon}, ...]`.
    Accepts an in-memory list of dicts, a PlotPheno .pproj file, a _seg_cache .pkl file,
    or a GeoJSON polygon file in the same CRS as the .las point cloud.
    """
    from shapely import wkt
    from shapely.geometry import shape

    if isinstance(source, (list, tuple)):
        out = []
        for item in source:
            geom = item.get('geometry')
            if geom is None:
                continue
            if isinstance(geom, str):
                geom = wkt.loads(geom)
            pid = str(item.get('plot_id', item.get('Plot_ID', ''))).strip()
            if pid and not geom.is_empty:
                out.append({'plot_id': pid, 'geometry': geom})
        if not out:
            raise ValueError("In-memory plot list contains no valid georeferenced UTM geometries.")
        return _sort_plot_entries(out)

    path = str(source)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Plot geometry file not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    out = []

    if ext == '.pkl':
        with open(path, 'rb') as f:
            raw = pickle.load(f)
        for item in raw:
            geom = item.get('geometry')
            if geom is None:
                continue
            if isinstance(geom, str):
                geom = wkt.loads(geom)
            pid = str(item.get('plot_id', item.get('Plot_ID', ''))).strip()
            if pid and not geom.is_empty:
                out.append({'plot_id': pid, 'geometry': geom})
    elif ext == '.pproj':
        with open(path, 'r', encoding='utf-8') as f:
            d = json.load(f)
        for item in d.get('current_plot_data', []):
            geom = item.get('geometry')
            if geom is None:
                continue
            if isinstance(geom, str):
                geom = wkt.loads(geom)
            pid = str(item.get('plot_id', item.get('Plot_ID', ''))).strip()
            if pid and not geom.is_empty:
                out.append({'plot_id': pid, 'geometry': geom})
    elif ext in ('.geojson', '.json'):
        with open(path, 'r', encoding='utf-8') as f:
            gj = json.load(f)
        for idx, feat in enumerate(gj.get('features', []), start=1):
            props = feat.get('properties', {}) or {}
            pid = str(props.get('Plot_ID', props.get('plot_id', f'1-{idx}'))).strip()
            geom = shape(feat['geometry'])
            if not geom.is_empty:
                out.append({'plot_id': pid, 'geometry': geom})
    else:
        raise ValueError(f"Unsupported plot boundary format: {ext} (supported: .pproj, .pkl, .geojson)")

    if not out:
        raise ValueError(f"No valid plot polygons found in: {path}")
    return _sort_plot_entries(out)


def _rasterize_plots(plist, res=0.05, pad=2.0):
    bnds = np.array([p['geometry'].bounds for p in plist], dtype=np.float64)
    minx = float(bnds[:, 0].min()) - pad
    miny = float(bnds[:, 1].min()) - pad
    maxx = float(bnds[:, 2].max()) + pad
    maxy = float(bnds[:, 3].max()) + pad
    nx = int(np.ceil((maxx - minx) / res)) + 1
    ny = int(np.ceil((maxy - miny) / res)) + 1
    grid = np.zeros((ny, nx), dtype=np.uint16)

    for idx, p in enumerate(plist, start=1):
        geom = p['geometry']
        polys = [geom] if geom.geom_type == 'Polygon' else list(geom.geoms)
        for poly in polys:
            coords = np.asarray(poly.exterior.coords, dtype=np.float64)
            px = np.round((coords[:, 0] - minx) / res).astype(np.int32)
            py = np.round((coords[:, 1] - miny) / res).astype(np.int32)
            pts = np.column_stack([px, py]).reshape(-1, 1, 2)
            cv2.fillPoly(grid, [pts], color=int(idx))
    return grid, minx, miny, maxx, maxy, res


def _open_las_spec(las_path):
    with open(las_path, 'rb') as f:
        hdr = f.read(227)
        if len(hdr) < 227 or hdr[:4] != b'LASF':
            raise ValueError(f"Invalid LAS header: {las_path}")
        ver_maj, ver_min = struct.unpack_from('<BB', hdr, 24)
        offset = struct.unpack_from('<I', hdr, 96)[0]
        pt_fmt, rec_len, n_leg = struct.unpack_from('<BHI', hdr, 104)
        xs, ys, zs = struct.unpack_from('<ddd', hdr, 131)
        xo, yo, zo = struct.unpack_from('<ddd', hdr, 155)
        if ver_maj == 1 and ver_min >= 4:
            f.seek(247)
            n_pts = struct.unpack('<Q', f.read(8))[0]
        else:
            n_pts = n_leg

    has_rgb = False
    fields = [
        ('x', '<i4'), ('y', '<i4'), ('z', '<i4'),
        ('intensity', '<u2'), ('flags', 'u1'), ('cls', 'u1'),
        ('scan_angle', 'i1'), ('user_data', 'u1'), ('pt_src', '<u2'),
    ]
    used = 20
    if pt_fmt in (1, 3):
        fields.append(('gps_time', '<f8'))
        used += 8
    if pt_fmt in (2, 3) and rec_len >= used + 6:
        fields.extend([('R', '<u2'), ('G', '<u2'), ('B', '<u2')])
        used += 6
        has_rgb = True
    if rec_len > used:
        fields.append(('pad', f'V{rec_len - used}'))
    dt = np.dtype(fields)
    if dt.itemsize != rec_len:
        raise ValueError(f"Unsupported LAS point record format={pt_fmt}, rec_len={rec_len}")
    return dt, offset, int(n_pts), (xs, ys, zs), (xo, yo, zo), has_rgb


# ==============================================================================
# Per-Plot Density-Invariant Feature Computation (36 + 3 SoilNorm Features)
# ==============================================================================
def _compute_one_plot_features(
    px, py, ph, pi_corr, i_soil_nadir, pa, pR, pG, pB,
    area, plot_id, stage, gamma_used, target_dens=500.0, rng=None, has_rgb=True
):
    n_raw = len(ph)
    if target_dens is not None and target_dens > 0 and rng is not None:
        n_keep = int(round(float(target_dens) * area))
        if n_raw > n_keep and n_keep >= 30:
            sel = rng.choice(n_raw, size=n_keep, replace=False)
            px, py, ph = px[sel], py[sel], ph[sel]
            pi_corr, pa = pi_corr[sel], pa[sel]
            if has_rgb:
                pR, pG, pB = pR[sel], pG[sel], pB[sel]

    n = len(ph)
    cm = ph > 0.05
    hc = ph[cm] if cm.sum() >= 20 else ph
    ic = pi_corr[cm] if cm.sum() >= 20 else pi_corr

    p95 = float(np.percentile(hc, 95))
    h_mean = float(np.mean(hc))
    h_sd = float(np.std(hc))

    # Vertical density strata fractions (density-invariant)
    q_edges = [0.0, 0.25 * p95, 0.50 * p95, 0.75 * p95, max(p95 * 1.5, 0.1)]
    l_f1 = float(np.mean((ph >= q_edges[0]) & (ph < q_edges[1])))
    l_f2 = float(np.mean((ph >= q_edges[1]) & (ph < q_edges[2])))
    l_f3 = float(np.mean((ph >= q_edges[2]) & (ph < q_edges[3])))
    l_f4 = float(np.mean((ph >= q_edges[3]) & (ph < q_edges[4])))

    # Density-invariant 0.10 m 2D gridded canopy volume
    px_c = px[cm] if cm.sum() >= 20 else px
    py_c = py[cm] if cm.sum() >= 20 else py
    gx10 = np.floor((px_c - px_c.min()) / 0.10).astype(np.int64)
    gy10 = np.floor((py_c - py_c.min()) / 0.10).astype(np.int64)
    cell_id = gy10 * 10000 + gx10
    uniq_c, inv_c = np.unique(cell_id, return_inverse=True)
    cell_max = np.zeros(len(uniq_c), dtype=np.float64)
    np.maximum.at(cell_max, inv_c, hc)
    grid_vol10 = float(cell_max.sum() * 0.01)
    grid_fvc10 = float(len(uniq_c) * 0.01 / (area + 1e-6))

    # Vertical Shannon entropy (5 cm height bins)
    hist, _ = np.histogram(hc, bins=np.arange(0.0, 1.55, 0.05))
    p_h = hist[hist > 0] / max(1, hist.sum())
    v_ent = float(-np.sum(p_h * np.log(p_h))) if len(p_h) else 0.0

    # Calibrated 905 nm active intensity profile
    m_up = ph >= 0.75 * p95
    m_lo = (ph > 0.05) & (ph < 0.50 * p95)
    i_up = float(np.mean(pi_corr[m_up])) if m_up.sum() >= 10 else float(np.mean(ic))
    i_lo = float(np.mean(pi_corr[m_lo])) if m_lo.sum() >= 10 else float(np.mean(ic))
    i_p10, i_p25, i_p50, i_p75, i_p90 = [float(v) for v in np.percentile(ic, [10, 25, 50, 75, 90])]
    i_mean = float(np.mean(ic))
    i_sd = float(np.std(ic))
    i_cv = i_sd / (i_mean + 1e-6)
    i_iqrn = (i_p75 - i_p25) / (i_p50 + 1e-6)
    i_p90_p10 = i_p90 / (i_p10 + 1e-6)

    # L1 colorized RGB + Active-Passive NIR hybrid indices
    if has_rgb and pR is not None:
        rc = pR[cm] if cm.sum() >= 20 else pR
        gc = pG[cm] if cm.sum() >= 20 else pG
        bc = pB[cm] if cm.sum() >= 20 else pB
        rn, gn, bn = rc / 65535.0, gc / 65535.0, bc / 65535.0
        in_ = np.clip(ic / 65535.0, 0.0, 1.0)
        s = rn + gn + bn + 1e-6
        act_ndvi = float(np.mean((in_ - rn) / (in_ + rn + 1e-6)))
        act_gndvi = float(np.mean((in_ - gn) / (in_ + gn + 1e-6)))
        las_exg = float(np.mean(2.0 * gn / s - rn / s - bn / s))
        las_ngbdi = float(np.mean((gn - bn) / (gn + bn + 1e-6)))
        las_vdvi = float(np.mean((2.0 * gn - rn - bn) / (2.0 * gn + rn + bn + 1e-6)))
    else:
        act_ndvi = act_gndvi = las_exg = las_ngbdi = las_vdvi = np.nan

    r_num, c_num = (0, 0)
    if '-' in str(plot_id):
        try:
            r_num, c_num = map(int, str(plot_id).split('-')[:2])
        except Exception:
            pass

    return {
        'Plot_ID': str(plot_id), 'Row': r_num, 'Col': c_num, 'Stage': str(stage),
        'N_pts': int(n), 'Dens': round(n / (area + 1e-6), 1), 'Area_m2': round(float(area), 3),
        'Mean_Ang': round(float(np.mean(pa)), 3), 'Gamma': round(float(gamma_used), 4),
        # Density-invariant 3D Structural (17)
        'L_P95': p95, 'L_P75': float(np.percentile(hc, 75)),
        'L_P50': float(np.percentile(hc, 50)), 'L_P25': float(np.percentile(hc, 25)),
        'L_Hmean': h_mean, 'L_Hsd': h_sd, 'L_Hcv': h_sd / (h_mean + 1e-6),
        'L_Skew': float(skew(hc)), 'L_Kurt': float(kurtosis(hc)),
        'L_Vent': v_ent, 'L_GridVol10': grid_vol10, 'L_GridFVC10': grid_fvc10,
        'L_Gap05': float(np.mean(ph < 0.05)),
        'L_F1': l_f1, 'L_F2': l_f2, 'L_F3': l_f3, 'L_F4': l_f4,
        # 905 nm Active Intensity (14 core + 3 soil-anchored)
        'I_Mean': i_mean, 'I_SD': i_sd, 'I_CV': i_cv,
        'I_P10': i_p10, 'I_P50': i_p50, 'I_P90': i_p90, 'I_Skew': float(skew(ic)),
        'I_IQRn': i_iqrn, 'I_P90_P10': i_p90_p10,
        'I_Up': i_up, 'I_Lo': i_lo, 'I_UpLo': i_up / (i_lo + 1e-6),
        'I_x_H': i_mean * h_mean, 'I_x_GVol': i_mean * grid_vol10,
        'I_SoilNorm': i_mean / (i_soil_nadir + 1e-6),
        'I_P90_Soil': i_p90 / (i_soil_nadir + 1e-6),
        'I_SD_Soil': i_sd / (i_soil_nadir + 1e-6),
        # L1 Colorized RGB + Active-Passive Hybrid (5)
        'Act_NDVI': act_ndvi, 'Act_GNDVI': act_gndvi,
        'LAS_ExG': las_exg, 'LAS_NGBDI': las_ngbdi, 'LAS_VDVI': las_vdvi,
    }


# ==============================================================================
# Core Single-Flight Streaming LAS Processor
# ==============================================================================
def process_single_las_to_3d_features(
    las_path,
    plot_source,
    stage='Unknown',
    dtm_mode='alley_2.5m',
    calib_mode='C5_EmpLUT',
    target_dens=500.0,
    seed=42,
    progress_callback=None,
):
    """
    Stream a raw .las point cloud once via zero-copy numpy memmap, construct ground-normalized
    canopy height via mask-free alley-spanning 2.5 m DTM (or local 0.5 m DEM), perform unsupervised
    905 nm scan-angle calibration, and extract density-invariant 3D & 905 nm features per plot.

    Returns
    -------
    df_feat : pd.DataFrame
    df_curve : pd.DataFrame (2-degree scan-angle attenuation curves for canopy & bare alley soil)
    meta : dict (flight calibration statistics, residual angular correlation, runtime)
    """
    def _prog(v, msg):
        if progress_callback is not None:
            progress_callback(int(v), str(msg))

    t0 = time.time()
    _prog(3, f"Loading plot geometries for {os.path.basename(las_path)}...")
    plist = load_plot_polygons(plot_source)
    grid, minx, miny, maxx, maxy, res = _rasterize_plots(plist, res=0.05, pad=2.0)
    ny, nx = grid.shape

    dt, offset, n_pts, (xs, ys, zs), (xo, yo, zo), has_rgb = _open_las_spec(las_path)
    ix_min = int(np.floor((minx - xo) / xs))
    ix_max = int(np.ceil((maxx - xo) / xs))
    iy_min = int(np.floor((miny - yo) / ys))
    iy_max = int(np.ceil((maxy - yo) / ys))

    dem_res = 2.50 if dtm_mode == 'alley_2.5m' else 0.50
    dnx = int(np.ceil((maxx - minx) / dem_res)) + 1
    dny = int(np.ceil((maxy - miny) / dem_res)) + 1

    dem_cells, dem_zs = [], []
    p_x, p_y, p_z, p_i, p_a, p_id = [], [], [], [], [], []
    p_r, p_g, p_b = [], [], []
    al_gx, al_gy, al_z, al_i, al_a = [], [], [], [], []

    step = 12_000_000
    with open(las_path, 'rb') as fh:
        mm = np.memmap(fh, dtype=dt, mode='r', offset=offset, shape=(n_pts,))
        for start in range(0, n_pts, step):
            pct = 5 + int(45.0 * start / max(1, n_pts))
            _prog(pct, f"Streaming {os.path.basename(las_path)} ({start / 1e6:.1f}/{n_pts / 1e6:.1f}M pts)...")
            sl = mm[start:min(start + step, n_pts)]
            m = (sl['x'] >= ix_min) & (sl['x'] <= ix_max) & (sl['y'] >= iy_min) & (sl['y'] <= iy_max)
            if not m.any():
                continue
            sub = sl[m]
            fx = sub['x'] * xs + xo
            fy = sub['y'] * ys + yo
            fz = (sub['z'] * zs + zo).astype(np.float32)

            stride_dem = 4 if n_pts > 80_000_000 else 1
            dgx = np.clip(np.floor((fx[::stride_dem] - minx) / dem_res).astype(np.int32), 0, dnx - 1)
            dgy = np.clip(np.floor((fy[::stride_dem] - miny) / dem_res).astype(np.int32), 0, dny - 1)
            dem_cells.append(dgy * dnx + dgx)
            dem_zs.append(fz[::stride_dem])

            gx = np.clip(np.floor((fx - minx) / res).astype(np.int32), 0, nx - 1)
            gy = np.clip(np.floor((fy - miny) / res).astype(np.int32), 0, ny - 1)
            pids = grid[gy, gx]
            in_plot = pids > 0

            if in_plot.any():
                idx_in = np.where(in_plot)[0]
                if n_pts > 100_000_000:
                    idx_in = idx_in[::2]
                p_x.append((fx[idx_in] - minx).astype(np.float32))
                p_y.append((fy[idx_in] - miny).astype(np.float32))
                p_z.append(fz[idx_in])
                p_i.append(sub['intensity'][idx_in].astype(np.uint16))
                p_a.append(sub['scan_angle'][idx_in].astype(np.int8))
                p_id.append(pids[idx_in])
                if has_rgb:
                    p_r.append(sub['R'][idx_in].astype(np.uint16))
                    p_g.append(sub['G'][idx_in].astype(np.uint16))
                    p_b.append(sub['B'][idx_in].astype(np.uint16))

            out_idx = np.where(~in_plot)[0][::(20 if n_pts > 80_000_000 else 5)]
            if len(out_idx):
                al_gx.append((fx[out_idx] - minx).astype(np.float32))
                al_gy.append((fy[out_idx] - miny).astype(np.float32))
                al_z.append(fz[out_idx])
                al_i.append(sub['intensity'][out_idx].astype(np.uint16))
                al_a.append(sub['scan_angle'][out_idx].astype(np.int8))
        del mm

    if not p_x:
        raise ValueError(
            f"No LiDAR points overlapped the provided plot polygons in {os.path.basename(las_path)}. "
            "Verify that the .las cloud and plot geometries share the same UTM CRS (e.g., EPSG:32650)."
        )

    # 2. Construct Ground Surface DTM
    _prog(55, f"Constructing {dtm_mode} ground surface DTM...")
    dc = np.concatenate(dem_cells)
    dz = np.concatenate(dem_zs)
    del dem_cells, dem_zs

    if dtm_mode == 'alley_2.5m':
        dgy_c = dc // dnx
        dgx_c = dc % dnx
        dfg = pd.DataFrame({'c': dc, 'gx': dgx_c, 'gy': dgy_c, 'z': dz})
        gstats = dfg.groupby('c').agg(
            gx=('gx', 'first'), gy=('gy', 'first'),
            z01=('z', lambda s: np.percentile(s, 1.0))
        ).reset_index()
        pts_g = np.column_stack([
            (gstats['gx'].values + 0.5) * dem_res,
            (gstats['gy'].values + 0.5) * dem_res,
        ])
        r_res = 0.50
        rx = np.arange(0.0, (maxx - minx) + r_res, r_res)
        ry = np.arange(0.0, (maxy - miny) + r_res, r_res)
        RX, RY = np.meshgrid(rx, ry)
        Z_dtm_grid = griddata(pts_g, gstats['z01'].values, (RX, RY), method='linear')
        nm = np.isnan(Z_dtm_grid)
        if nm.any():
            Z_dtm_grid[nm] = griddata(pts_g, gstats['z01'].values, (RX[nm], RY[nm]), method='nearest')
        Z_dtm_grid = Z_dtm_grid.astype(np.float32)

        def _lookup_dtm(lx, ly):
            fx_ = np.clip(lx / r_res, 0.0, Z_dtm_grid.shape[1] - 1.0001)
            fy_ = np.clip(ly / r_res, 0.0, Z_dtm_grid.shape[0] - 1.0001)
            ix_ = fx_.astype(np.int32)
            iy_ = fy_.astype(np.int32)
            dx_ = fx_ - ix_
            dy_ = fy_ - iy_
            return (
                Z_dtm_grid[iy_, ix_] * (1.0 - dx_) * (1.0 - dy_)
                + Z_dtm_grid[iy_, ix_ + 1] * dx_ * (1.0 - dy_)
                + Z_dtm_grid[iy_ + 1, ix_] * (1.0 - dx_) * dy_
                + Z_dtm_grid[iy_ + 1, ix_ + 1] * dx_ * dy_
            )
    else:
        dfg = pd.DataFrame({'c': dc, 'z': dz})
        dem_map = dfg.groupby('c')['z'].quantile(0.02)
        dem_arr = np.full(dnx * dny, float(np.percentile(dz, 2.0)), dtype=np.float32)
        dem_arr[dem_map.index.values.astype(np.int64)] = dem_map.values.astype(np.float32)

        def _lookup_dtm(lx, ly):
            gx_ = np.clip(np.floor(lx / dem_res).astype(np.int32), 0, dnx - 1)
            gy_ = np.clip(np.floor(ly / dem_res).astype(np.int32), 0, dny - 1)
            return dem_arr[gy_ * dnx + gx_]

    del dc, dz, dfg

    X = np.concatenate(p_x); Y = np.concatenate(p_y); Z = np.concatenate(p_z)
    I_raw = np.concatenate(p_i).astype(np.float64)
    ANG = np.concatenate(p_a).astype(np.float64)
    PID = np.concatenate(p_id)
    if has_rgb:
        R = np.concatenate(p_r).astype(np.float64)
        G = np.concatenate(p_g).astype(np.float64)
        B = np.concatenate(p_b).astype(np.float64)
    else:
        R = G = B = None
    del p_x, p_y, p_z, p_i, p_a, p_id, p_r, p_g, p_b

    H = np.clip(Z - _lookup_dtm(X, Y), 0.0, 2.5).astype(np.float32)
    del Z

    # 3. Unsupervised Per-Flight 905 nm Radiometric Calibration
    _prog(66, f"Fitting unsupervised 905 nm scan-angle calibration ({calib_mode})...")
    ang_abs = np.abs(ANG)
    m_can = (H > 0.10) & (I_raw > 0) & (ang_abs <= 35.0)
    if m_can.sum() >= 100:
        xc = np.log(np.cos(np.deg2rad(ang_abs[m_can])))
        yc = np.log(I_raw[m_can])
        gamma_can = float(np.sum((xc - xc.mean()) * (yc - yc.mean())) / (np.sum((xc - xc.mean()) ** 2) + 1e-12))
    else:
        gamma_can = 1.5

    # Bare-alley soil curve & nadir soil reference intensity
    if al_gx:
        AX = np.concatenate(al_gx).astype(np.float32)
        AY = np.concatenate(al_gy).astype(np.float32)
        AH = np.clip(np.concatenate(al_z) - _lookup_dtm(AX, AY), 0.0, 2.5)
        AI = np.concatenate(al_i).astype(np.float64)
        AA = np.abs(np.concatenate(al_a).astype(np.float64))
        m_soil = (AH <= 0.03) & (AI > 0) & (AA <= 35.0)
    else:
        AI = I_raw; AA = ang_abs
        m_soil = (H <= 0.03) & (I_raw > 0) & (ang_abs <= 35.0)

    if m_soil.sum() >= 100:
        xs_s = np.log(np.cos(np.deg2rad(AA[m_soil])))
        ys_s = np.log(AI[m_soil])
        gamma_soil = float(np.sum((xs_s - xs_s.mean()) * (ys_s - ys_s.mean())) / (np.sum((xs_s - xs_s.mean()) ** 2) + 1e-12))
        m_sn = m_soil & (AA < 5.0)
        i_soil_nadir = float(np.mean(AI[m_sn])) if m_sn.sum() >= 50 else float(np.median(AI[m_soil]))
    else:
        gamma_soil = np.nan
        m_cn = m_can & (ang_abs <= 5.0)
        i_soil_nadir = float(np.mean(I_raw[m_cn])) if m_cn.sum() >= 50 else float(np.mean(I_raw))

    # Build 1-degree empirical canopy LUT (C5_EmpLUT)
    ang_int = np.clip(np.round(ang_abs).astype(np.int32), 0, 36)
    lut = np.ones(37, dtype=np.float64)
    m_can_nad = m_can & (ang_abs <= 4.0)
    i_nadir_ref = float(np.mean(I_raw[m_can_nad])) if m_can_nad.sum() >= 100 else float(np.mean(I_raw[m_can]))
    for deg in range(37):
        md = m_can & (ang_int == deg)
        if md.sum() >= 50:
            lut[deg] = i_nadir_ref / float(np.mean(I_raw[md]))
        elif deg > 0:
            lut[deg] = lut[deg - 1]
    I_lut = I_raw * lut[ang_int]
    cos_t = np.cos(np.deg2rad(np.clip(ang_abs, 0.0, 40.0)))
    I_cos = I_raw / np.power(cos_t, gamma_can)

    if calib_mode == 'C0_Raw':
        I_corr = I_raw
        gamma_used = 0.0
    elif calib_mode == 'C3_SelfCos':
        I_corr = I_cos
        gamma_used = gamma_can
    elif calib_mode == 'C4_SelfCos_Soil':
        I_corr = I_cos / (i_soil_nadir + 1e-6) * 15000.0
        gamma_used = gamma_can
    elif calib_mode == 'C5_EmpLUT':
        I_corr = I_lut
        gamma_used = gamma_can
    else:
        raise ValueError(f"Unsupported 905 nm calibration mode: {calib_mode}")

    # Record 2-degree scan-angle attenuation curves (0-36 deg)
    curve_rows = []
    for lo in range(0, 36, 2):
        hi = lo + 2
        mc_b = m_can & (ang_abs >= lo) & (ang_abs < hi)
        ms_b = m_soil & (AA >= lo) & (AA < hi)
        curve_rows.append({
            'Stage': str(stage), 'Angle_Mid_deg': lo + 1,
            'Canopy_N': int(mc_b.sum()),
            'Canopy_I_Raw': round(float(np.mean(I_raw[mc_b])), 2) if mc_b.sum() >= 30 else np.nan,
            'Canopy_I_CosCorr': round(float(np.mean(I_cos[mc_b])), 2) if mc_b.sum() >= 30 else np.nan,
            'Canopy_I_EmpLUT': round(float(np.mean(I_lut[mc_b])), 2) if mc_b.sum() >= 30 else np.nan,
            'Soil_N': int(ms_b.sum()),
            'Soil_I_Raw': round(float(np.mean(AI[ms_b])), 2) if ms_b.sum() >= 30 else np.nan,
        })
    df_curve = pd.DataFrame(curve_rows)

    # 4. Contiguous O(N) per-plot extraction
    _prog(75, f"Extracting density-invariant 3D & 905 nm features for {len(plist)} plots...")
    order = np.argsort(PID, kind='mergesort')
    PID_s = PID[order]
    X_s, Y_s, H_s = X[order], Y[order], H[order]
    IR_s, IC_s, A_s = I_raw[order], I_corr[order], ang_abs[order]
    if has_rgb:
        R_s, G_s, B_s = R[order], G[order], B[order]
    else:
        R_s = G_s = B_s = None

    bounds_idx = np.searchsorted(PID_s, np.arange(1, len(plist) + 2))
    rng = np.random.default_rng(int(seed) + len(str(stage)) * 17)
    rows = []
    raw_means, cal_means, plot_angs = [], [], []

    for idx, p_info in enumerate(plist):
        s_i, e_i = int(bounds_idx[idx]), int(bounds_idx[idx + 1])
        if e_i - s_i < 30:
            continue
        pid_str = str(p_info['plot_id'])
        area = float(p_info['geometry'].area)
        px, py, ph = X_s[s_i:e_i], Y_s[s_i:e_i], H_s[s_i:e_i]
        pir, pic, pa = IR_s[s_i:e_i], IC_s[s_i:e_i], A_s[s_i:e_i]
        pr = R_s[s_i:e_i] if has_rgb else None
        pg = G_s[s_i:e_i] if has_rgb else None
        pb = B_s[s_i:e_i] if has_rgb else None

        cm_p = ph > 0.05
        raw_means.append(float(np.mean(pir[cm_p])) if cm_p.sum() >= 10 else float(np.mean(pir)))
        cal_means.append(float(np.mean(pic[cm_p])) if cm_p.sum() >= 10 else float(np.mean(pic)))
        plot_angs.append(float(np.mean(pa)))

        rows.append(_compute_one_plot_features(
            px, py, ph, pic, i_soil_nadir, pa, pr, pg, pb,
            area, pid_str, stage, gamma_used,
            target_dens=target_dens, rng=rng, has_rgb=has_rgb
        ))

    df_feat = pd.DataFrame(rows)
    r_raw = float(np.corrcoef(raw_means, plot_angs)[0, 1]) if len(raw_means) >= 5 else np.nan
    r_cal = float(np.corrcoef(cal_means, plot_angs)[0, 1]) if len(cal_means) >= 5 else np.nan

    meta = {
        'LAS_File': os.path.basename(las_path),
        'Stage': str(stage),
        'Total_LAS_Pts': int(n_pts),
        'Extracted_Plots': int(len(df_feat)),
        'Total_Plots': int(len(plist)),
        'DTM_Mode': str(dtm_mode),
        'Calib_Mode': str(calib_mode),
        'Target_Dens_pts_m2': 'Raw' if (target_dens is None or target_dens <= 0) else float(target_dens),
        'Has_RGB': bool(has_rgb),
        'Gamma_Canopy': round(float(gamma_can), 4),
        'Gamma_Soil': round(float(gamma_soil), 4) if np.isfinite(gamma_soil) else np.nan,
        'I_Soil_Nadir': round(float(i_soil_nadir), 1),
        'Mean_Canopy_Angle_deg': round(float(np.mean(ang_abs[m_can])), 2) if m_can.any() else np.nan,
        'r_Raw_vs_Angle': round(r_raw, 4) if np.isfinite(r_raw) else np.nan,
        'r_Calib_vs_Angle': round(r_cal, 4) if np.isfinite(r_cal) else np.nan,
        'Elapsed_sec': round(time.time() - t0, 2),
    }
    _prog(95, f"Extracted {len(df_feat)}/{len(plist)} plots in {meta['Elapsed_sec']:.1f}s.")
    return df_feat, df_curve, meta


# ==============================================================================
# Model Bundle I/O, Inversion, Diagnostic Figure & Custom Training
# ==============================================================================
def load_l1_bundle(model_path=None):
    path = model_path or DEFAULT_L1_MODEL_PATH
    if not os.path.exists(path):
        raise FileNotFoundError(f"Single-sensor LiDAR model bundle not found: {path}")
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or 'suites' not in bundle:
        raise ValueError(f"Invalid PlotPheno LiDAR 3D model bundle: {path}")
    return bundle


def inspect_l1_bundle(model_path=None):
    b = load_l1_bundle(model_path)
    suites = list(b.get('suites', {}).keys())
    s_main = 'S4_SingleL1_Dens500' if 'S4_SingleL1_Dens500' in suites else suites[0]
    return {
        'path': model_path or DEFAULT_L1_MODEL_PATH,
        'version': b.get('version', '1.0'),
        'created_at': b.get('created_at', ''),
        'trained_on': b.get('trained_on', ''),
        'ck_cultivar': b.get('ck_cultivar', 'Qimin 58 (CK)'),
        'suites': suites,
        'primary_cv': b['suites'][s_main].get('cv_metrics', {}),
    }


def _fit_one_l1_suite(df_train, cols, ck_mask, seed=42):
    X = df_train[cols].fillna(0.0).values.astype(np.float64)
    has_stage = 'Stage' in df_train.columns and df_train['Stage'].nunique() > 1
    has_var = 'Variety' in df_train.columns and df_train['Variety'].nunique() >= 4
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed) if has_stage else KFold(n_splits=5, shuffle=True, random_state=seed)
    split_y = df_train['Stage'].values if has_stage else None

    models = {}
    cv_metrics = {}
    for tgt in L1_TARGETS:
        if tgt not in df_train.columns:
            continue
        y = df_train[tgt].values.astype(np.float64)
        p5 = np.zeros(len(y), dtype=np.float64)
        for tr, te in (skf.split(X, split_y) if has_stage else skf.split(X)):
            m = L1WinsorizedEnsemble(tgt, seed=seed).fit(X[tr], y[tr])
            p5[te] = m.predict(X[te])
        rmse = float(np.sqrt(mean_squared_error(y, p5)))
        r2 = float(r2_score(y, p5))
        rrmse = rmse / (float(np.mean(y)) + 1e-12) * 100.0
        lovo_r2 = np.nan
        if has_var:
            n_g = min(11, int(df_train['Variety'].nunique()))
            gkf = GroupKFold(n_splits=n_g)
            pl = np.zeros(len(y), dtype=np.float64)
            for tr, te in gkf.split(X, y, df_train['Variety'].values):
                m = L1WinsorizedEnsemble(tgt, seed=seed).fit(X[tr], y[tr])
                pl[te] = m.predict(X[te])
            lovo_r2 = float(r2_score(y, pl))
        cv_metrics[tgt] = {
            'R2': round(r2, 4),
            'RMSE': round(rmse, 4),
            'RRMSE_%': round(rrmse, 2),
            'LOVO_R2': round(lovo_r2, 4) if np.isfinite(lovo_r2) else None,
        }
        models[tgt] = L1WinsorizedEnsemble(tgt, seed=seed).fit(X, y)

    ck_stats = {'n_ck_rows': int(np.sum(ck_mask))}
    if np.sum(ck_mask) >= 2:
        X_ck = X[ck_mask]
        ck_stats['mean'] = X_ck.mean(axis=0).tolist()
        ck_stats['std'] = (X_ck.std(axis=0) + 1e-6).tolist()
    return {
        'features': list(cols),
        'models': models,
        'cv_metrics': cv_metrics,
        'ck_stats': ck_stats,
    }


def invert_l1_features(df_feat, model_bundle_path=None, suite_key='auto', ck_align_ids=None):
    """Predict LAI_pred, SPAD_pred, CCC_pred directly from extracted single-sensor L1 features."""
    bundle = load_l1_bundle(model_bundle_path)
    suites = bundle['suites']
    has_rgb_vals = all(c in df_feat.columns and df_feat[c].notna().any() for c in FEAT_L1_RGB)

    if suite_key == 'auto':
        if has_rgb_vals and 'S4_SingleL1_Dens500' in suites:
            suite_used = 'S4_SingleL1_Dens500'
        elif 'S3_PureActive_C4Soil' in suites:
            suite_used = 'S3_PureActive_C4Soil'
        else:
            suite_used = list(suites.keys())[0]
    else:
        if suite_key not in suites:
            raise ValueError(f"Requested L1 suite '{suite_key}' not in bundle (available: {list(suites.keys())})")
        suite_used = suite_key

    sdict = suites[suite_used]
    cols = sdict['features']
    missing = [c for c in cols if c not in df_feat.columns]
    if missing:
        raise ValueError(f"Input L1 table missing required features for {suite_used}: {missing[:5]}")

    X = df_feat[cols].fillna(0.0).values.astype(np.float64)
    ck_aligned = False
    if ck_align_ids:
        ck_set = {str(p).strip() for p in ck_align_ids}
        ck_m = df_feat['Plot_ID'].astype(str).str.strip().isin(ck_set).values
        ck_ref = sdict.get('ck_stats', {})
        if ck_m.sum() >= 2 and 'mean' in ck_ref and 'std' in ck_ref:
            mu_s = np.asarray(ck_ref['mean'], dtype=np.float64)
            sd_s = np.asarray(ck_ref['std'], dtype=np.float64)
            mu_t = X[ck_m].mean(axis=0)
            sd_t = X[ck_m].std(axis=0) + 1e-6
            X = (X - mu_t) / sd_t * sd_s + mu_s
            ck_aligned = True

    df_out = df_feat.copy()
    pred_stats = {}
    for tgt in L1_TARGETS:
        mdl = sdict['models'].get(tgt)
        if mdl is None:
            continue
        p = np.asarray(mdl.predict(X), dtype=np.float64).ravel()
        col_p = f'{tgt}_pred'
        df_out[col_p] = np.round(p, 4)
        pred_stats[col_p] = {
            'mean': round(float(np.mean(p)), 3),
            'std': round(float(np.std(p)), 3),
            'min': round(float(np.min(p)), 3),
            'max': round(float(np.max(p)), 3),
        }

    return df_out, {
        'suite_used': suite_used,
        'n_features': len(cols),
        'ck_aligned': ck_aligned,
        'pred_stats': pred_stats,
        'cv_metrics': sdict.get('cv_metrics', {}),
    }


def render_scan_angle_diagnostic_png(df_curve, meta, out_png_path):
    """Render a compact 300-DPI diagnostic chart showing raw vs calibrated 905 nm angular profiles."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'mathtext.default': 'it',
        'mathtext.fontset': 'dejavusans',
    })
    fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=300)
    sub = df_curve.sort_values('Angle_Mid_deg')
    if sub['Canopy_I_Raw'].notna().any():
        ax.plot(sub['Angle_Mid_deg'], sub['Canopy_I_Raw'] / 1000.0, '-o', ms=3.8, lw=1.35,
                color='#7F7F7F', mfc='white', mew=1.0,
                label=f"Canopy raw ($r = {meta.get('r_Raw_vs_Angle')}$)")
    if sub['Canopy_I_CosCorr'].notna().any():
        ax.plot(sub['Angle_Mid_deg'], sub['Canopy_I_CosCorr'] / 1000.0, '-^', ms=3.8, lw=1.35,
                color='#E64B35', mfc='white', mew=1.0,
                label=f"Self-cosine ($\\gamma = {meta.get('Gamma_Canopy')}$)")
    if sub['Canopy_I_EmpLUT'].notna().any():
        ax.plot(sub['Angle_Mid_deg'], sub['Canopy_I_EmpLUT'] / 1000.0, '-s', ms=3.6, lw=1.55,
                color='#3C5488',
                label=f"Empirical LUT $\\mathrm{{C}}_5$ ($r = {meta.get('r_Calib_vs_Angle')}$)")
    if sub['Soil_I_Raw'].notna().any():
        ax.plot(sub['Angle_Mid_deg'], sub['Soil_I_Raw'] / 1000.0, '--d', ms=3.4, lw=1.25,
                color='#222222',
                label=f"Bare alley soil ($\\gamma = {meta.get('Gamma_Soil')}$)")

    ax.axvspan(30.5, 36.2, color='#EFEFEF', alpha=0.85, zorder=0)
    ax.set_xlim(0, 36.2)
    ax.set_xlabel(r'Scan angle $|\theta|$ (°)', fontsize=9.5)
    ax.set_ylabel(r'Mean 905 nm intensity ($\times 10^3$ DN)', fontsize=9.5)
    ax.tick_params(direction='in', top=True, right=True, length=3.5, width=0.8, labelsize=8.5)
    for sp in ax.spines.values():
        sp.set_linewidth(0.85)
        sp.set_color('#222222')
    ax.legend(frameon=False, fontsize=8.0, loc='lower left')
    fig.tight_layout()
    fig.savefig(out_png_path, dpi=300, facecolor='white')
    plt.close(fig)
    return out_png_path


def run_single_lidar3d_pipeline(
    las_paths,
    plot_source,
    out_dir,
    cache_dir,
    params,
    dtm_mode='alley_2.5m',
    calib_mode='C5_EmpLUT',
    target_dens=500.0,
    run_inversion=True,
    model_bundle_path=None,
    suite_key='auto',
    ck_align_ids=None,
    render_heatmaps=True,
    render_angle_chart=True,
    progress_callback=None,
):
    """
    End-to-end PlotPheno single-sensor LiDAR 3D & 905 nm workflow across one or more .las flights.
    Outputs PlotPheno-compatible Excel workbooks, 300-DPI heatmaps, and scan-angle diagnostic charts.
    """
    from core_engine import re_render_heatmaps

    def _prog(v, m):
        if progress_callback is not None:
            progress_callback(int(v), str(m))

    if isinstance(las_paths, str):
        las_paths = [las_paths]
    if not las_paths:
        raise ValueError("No .las file selected.")

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    out_excels = []
    all_heatmaps = {}
    angle_charts = []
    metas = []
    inv_summaries = []

    n_files = len(las_paths)
    for idx, lp in enumerate(las_paths):
        stem = os.path.splitext(os.path.basename(lp))[0]
        base_p = int(idx / n_files * 100)
        span_p = 100.0 / n_files

        df_feat, df_curve, meta = process_single_las_to_3d_features(
            las_path=lp,
            plot_source=plot_source,
            stage=stem,
            dtm_mode=dtm_mode,
            calib_mode=calib_mode,
            target_dens=target_dens,
            seed=42,
            progress_callback=lambda v, m, bp=base_p, sp=span_p: _prog(bp + int(v * 0.70 * sp / 100.0), m),
        )

        inv_info = {}
        if run_inversion:
            _prog(base_p + int(0.75 * span_p), f"Running single-sensor L1 physiological inversion ({stem})...")
            df_feat, inv_info = invert_l1_features(
                df_feat=df_feat,
                model_bundle_path=model_bundle_path,
                suite_key=suite_key,
                ck_align_ids=ck_align_ids,
            )
            inv_summaries.append(inv_info)

        dens_tag = 'Raw' if (target_dens is None or target_dens <= 0) else f'D{int(target_dens)}'
        out_name = f"LiDAR3D_{stem}_{calib_mode}_{dens_tag}.xlsx"
        out_xlsx = os.path.join(out_dir, out_name)

        meta_df = pd.DataFrame([meta])
        with pd.ExcelWriter(out_xlsx, engine='openpyxl') as writer:
            df_feat.to_excel(writer, sheet_name='LiDAR3D_Physio', index=False)
            meta_df.to_excel(writer, sheet_name='Calibration_Meta', index=False)
            df_curve.to_excel(writer, sheet_name='ScanAngle_Curve_2deg', index=False)
        out_excels.append(out_xlsx)
        metas.append(meta)

        if render_angle_chart:
            chart_path = os.path.join(cache_dir, f"{os.path.splitext(out_name)[0]}_AngleCalib.png")
            render_scan_angle_diagnostic_png(df_curve, meta, chart_path)
            angle_charts.append(chart_path)

        if render_heatmaps:
            hm_metrics = [m for m in L1_DEFAULT_HEATMAPS if m in df_feat.columns]
            ui_rows = df_feat[['Plot_ID'] + hm_metrics].to_dict(orient='records')
            hm = re_render_heatmaps(
                ui_rows,
                hm_metrics,
                cache_dir,
                params,
                progress_callback=lambda v, m, bp=base_p, sp=span_p: _prog(bp + int((0.80 + 0.18 * v / 100.0) * sp), m),
                base_name=os.path.splitext(out_name)[0],
            )
            all_heatmaps[out_name] = hm

    _prog(100, "Single-sensor LiDAR 3D & 905 nm phenotyping complete!")
    return out_excels, all_heatmaps, angle_charts, metas, inv_summaries


def train_custom_lidar3d_bundle(
    feature_excel_paths,
    gt_excel_path,
    out_bundle_path,
    ck_cultivar='Qimin 58 (CK)',
    dataset_note='Custom Single-L1 Dataset',
    progress_callback=None,
):
    """Train and serialize a custom PlotPheno single-sensor L1 physiological inversion bundle (.joblib)."""
    def _prog(v, m):
        if progress_callback is not None:
            progress_callback(int(v), str(m))

    _prog(10, "Loading LiDAR 3D feature tables and ground truth...")
    if isinstance(feature_excel_paths, str):
        feature_excel_paths = [feature_excel_paths]
    dfs = []
    for p in feature_excel_paths:
        xl = pd.ExcelFile(p)
        sh = 'LiDAR3D_Physio' if 'LiDAR3D_Physio' in xl.sheet_names else xl.sheet_names[0]
        d = pd.read_excel(xl, sheet_name=sh)
        d['Plot_ID'] = d['Plot_ID'].astype(str).str.strip()
        dfs.append(d)
    df_f = pd.concat(dfs, ignore_index=True)

    xl_gt = pd.ExcelFile(gt_excel_path)
    sh_gt = '汇总_AllStages' if '汇总_AllStages' in xl_gt.sheet_names else xl_gt.sheet_names[0]
    df_gt = pd.read_excel(xl_gt, sheet_name=sh_gt)
    df_gt['Plot_ID'] = df_gt['Plot_ID'].astype(str).str.strip()
    if 'CCC' not in df_gt.columns and {'LAI', 'SPAD'}.issubset(df_gt.columns):
        df_gt['CCC'] = df_gt['LAI'] * df_gt['SPAD']

    join_cols = ['Plot_ID', 'Stage'] if ('Stage' in df_f.columns and 'Stage' in df_gt.columns) else ['Plot_ID']
    merged = pd.merge(df_gt, df_f, on=join_cols, how='inner', suffixes=('', '_l1'))
    if len(merged) < 20:
        raise ValueError(f"Too few matched calibration rows ({len(merged)}). Verify Plot_ID and Stage columns.")

    ck_mask = (merged['Variety'].astype(str).str.strip().str.upper() == 'CK').values if 'Variety' in merged.columns else np.zeros(len(merged), dtype=bool)
    suites = {}

    _prog(45, "Fitting S4 Single-L1 Full suite (36 features)...")
    if all(c in merged.columns and merged[c].notna().any() for c in FEAT_L1_S4):
        suites['S4_SingleL1_Dens500'] = _fit_one_l1_suite(merged, FEAT_L1_S4, ck_mask, seed=42)

    _prog(75, "Fitting S3 Pure-Active LiDAR suite (31 features)...")
    suites['S3_PureActive_C4Soil'] = _fit_one_l1_suite(merged, FEAT_L1_S3, ck_mask, seed=42)

    bundle = {
        'version': '1.0',
        'created_at': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'trained_on': str(dataset_note),
        'ck_cultivar': str(ck_cultivar),
        'n_samples': int(len(merged)),
        'suites': suites,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_bundle_path)), exist_ok=True)
    joblib.dump(bundle, out_bundle_path, compress=3)
    _prog(100, "Custom single-sensor L1 model bundle saved!")
    return inspect_l1_bundle(out_bundle_path)
