# -*- coding: utf-8 -*-
"""
Build the official pre-trained PlotPheno physiological inversion bundle:
    models/physio_wheat_v1.joblib

Trained strictly inside PlotPheno's Python environment on the pooled 2025 + 2026
wheat multi-modal dataset (N = 264, dual_modal_chm, CK = Qimin 58), including:
  - M7_All50 (50 RGB + MS + GLCM + LiDAR 3D + Cross-Modal features)
  - M4_OpticalTex (33 RGB + MS + GLCM features, automatic fallback without LiDAR CHM)
  - Per-stage and pooled Qimin 58 (CK) reference feature statistics for L2/L3/L4 cross-year adaptation.
"""

import os
import sys
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'
_conda_bin = os.path.join(os.path.dirname(sys.executable), 'Library', 'bin')
if os.path.exists(_conda_bin):
    os.environ['PATH'] = _conda_bin + os.pathsep + os.environ.get('PATH', '')
    if hasattr(os, 'add_dll_directory'):
        os.add_dll_directory(_conda_bin)
import warnings
warnings.filterwarnings('ignore')
import datetime
import joblib
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import physio_inversion as pi

UAV_25_DIR = os.path.join(ROOT, 'Paper3', '25UAV')
UAV_26_DIR = os.path.join(ROOT, 'Paper3', '26UAV')
GT_25_PATH = os.path.join(UAV_25_DIR, '25年地面实测SPAD&LAI.xlsx')
GT_26_PATH = os.path.join(UAV_26_DIR, '26年地面实测SPAD&LAI.xlsx')
OUT_PATH = os.path.join(ROOT, 'models', 'physio_wheat_v1.joblib')

STAGE_MAP_25 = {'Jointing': '25bajie', 'Booting': '25yunsui', 'Heading': '25chousui', 'Flowering': '25kaihua'}
STAGE_MAP_26 = {'Jointing': '26bajie', 'Booting': '26yunsui', 'Heading': '26chousui', 'Filling': '26guanjiang'}


def _load_year(year):
    if year == 2026:
        gt = pd.read_excel(GT_26_PATH, sheet_name='汇总_AllStages')
        smap, udir = STAGE_MAP_26, UAV_26_DIR
    else:
        gt = pd.read_excel(GT_25_PATH, sheet_name='汇总_AllStages')
        smap, udir = STAGE_MAP_25, UAV_25_DIR
    gt['Year'] = year
    gt['CCC'] = gt['LAI'] * gt['SPAD']
    gt['Variety'] = gt['Variety'].astype(str).str.strip()
    gt['Plot_ID'] = gt['Plot_ID'].astype(str).str.strip()

    uav_list = []
    for st, prefix in smap.items():
        fp = os.path.join(udir, f'Phenotypes_{prefix}_dual_modal_chm.xlsx')
        df_u = pd.read_excel(fp)
        df_u['Plot_ID'] = df_u['Plot_ID'].astype(str).str.strip()
        df_u['Stage'] = st
        uav_list.append(df_u)
    uav_all = pd.concat(uav_list, ignore_index=True)
    merged = pd.merge(gt, uav_all, on=['Plot_ID', 'Stage'], how='inner')
    assert len(merged) == 132, f"Year {year}: expected 132 rows, got {len(merged)}"
    return merged


def main():
    df25 = _load_year(2025)
    df26 = _load_year(2026)
    df_pool = pd.concat([df25, df26], ignore_index=True)
    ck_mask = (df_pool['Variety'] == 'CK').values
    print(f"Loaded pooled training set: N={len(df_pool)} (2025=132, 2026=132), CK rows={int(ck_mask.sum())}")

    suite_50 = pi._fit_suite_bundle(df_pool, pi.FEAT_ALL50, ck_mask, seed=42)
    suite_33 = pi._fit_suite_bundle(df_pool, pi.FEAT_OPTICAL33, ck_mask, seed=42)

    bundle = {
        'version': '1.0',
        'created_at': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'trained_on': 'Pooled 2025 + 2026 Wheat (N = 264, Dual-Modal CHM)',
        'ck_cultivar': 'Qimin 58 (CK)',
        'n_samples': int(len(df_pool)),
        'feature_sets': {
            'M7_All50': suite_50,
            'M4_OpticalTex': suite_33,
        },
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    joblib.dump(bundle, OUT_PATH, compress=3)
    sz_mb = os.path.getsize(OUT_PATH) / (1024 * 1024)
    print(f"\nSaved built-in model bundle: {OUT_PATH} ({sz_mb:.2f} MB)")
    for sname, sdict in bundle['feature_sets'].items():
        print(f"  [{sname}] 5-Fold CV:")
        for tgt, m in sdict['cv_metrics'].items():
            print(f"    {tgt}: R2={m['R2']}, RMSE={m['RMSE']}, RRMSE={m['RRMSE_%']}%")
        print(f"    CK reference stages: {list(sdict['ck_stats']['by_stage'].keys())} (total CK rows={sdict['ck_stats']['n_ck_rows']})")


if __name__ == '__main__':
    main()
