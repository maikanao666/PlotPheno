# -*- coding: utf-8 -*-
"""
Build the official pre-trained PlotPheno Single-Sensor LiDAR 3D & 905 nm model bundle:
    models/lidar3d_l1_wheat_v1.joblib

Includes both operational suites established in Paper 4:
  1. S4_SingleL1_Dens500 (36 features: 3D struct + C5_EmpLUT 905 nm intensity + L1 RGB/hybrid
     standardized at 500 pts/m2; recommended within-season breeding deployment mode).
  2. S3_PureActive_C4Soil (31 features: 3D struct + bare-alley soil-anchored 905 nm intensity
     with zero passive RGB camera; recommended tarp-free cross-year transfer mode).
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
import datetime
import warnings
warnings.filterwarnings('ignore')

import joblib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import lidar3d_engine as l3d

PAPER4_DATA = r'E:\project\Paper4\data'
GT_26 = os.path.join(ROOT, 'Paper3', '26UAV', '26年地面实测SPAD&LAI.xlsx')
GT_25 = os.path.join(ROOT, 'Paper3', '25UAV', '25年地面实测SPAD&LAI.xlsx')
OUT_PATH = os.path.join(ROOT, 'models', 'lidar3d_l1_wheat_v1.joblib')


def main():
    # 1. Load 2026 calibration 132 records for S4_SingleL1_Dens500 (exact Paper 4 Step 4 data)
    df_r3 = pd.read_csv(os.path.join(PAPER4_DATA, 'FullField570_L1_R3_GeomCorr_Dens500_2026.csv'))
    df_r3['Plot_ID'] = df_r3['Plot_ID'].astype(str).str.strip()

    gt26 = pd.read_excel(GT_26, sheet_name='汇总_AllStages')
    gt26['Plot_ID_orig'] = gt26['Plot_ID'].astype(str).str.strip()
    gt26['Row_570'] = gt26['Plot_ID_orig'].str.split('-').str[0].astype(int) + 3
    gt26['Col_570'] = gt26['Plot_ID_orig'].str.split('-').str[1].astype(int)
    gt26['Plot_ID'] = gt26['Row_570'].astype(str) + '-' + gt26['Col_570'].astype(str)
    gt26['Variety'] = gt26['Variety'].astype(str).str.strip()
    gt26['CCC'] = gt26['LAI'] * gt26['SPAD']

    cal_s4 = df_r3.merge(gt26[['Plot_ID', 'Stage', 'Variety', 'LAI', 'SPAD', 'CCC']], on=['Plot_ID', 'Stage'], how='inner')
    assert len(cal_s4) == 132, f"Expected 132 rows for S4, got {len(cal_s4)}"
    ck_s4 = (cal_s4['Variety'] == 'CK').values

    print("Fitting S4_SingleL1_Dens500 (N=132, 36 features)...")
    suite_s4 = l3d._fit_one_l1_suite(cal_s4, l3d.FEAT_L1_S4, ck_s4, seed=42)

    # 2. Build pooled 2025 + 2026 C4_SelfCos_Soil pure-active dataset (N=88+132=220) using Paper 4 core extractor
    sys.path.insert(0, r'E:\project\Paper4\scripts')
    import run_paper4_core_experiments as exp_core

    d25_c4 = exp_core.load_year_table(2025, calib_mode='C4_SelfCos_Soil', target_dens=500.0, seed=42)
    d26_c4 = exp_core.load_year_table(2026, calib_mode='C4_SelfCos_Soil', target_dens=500.0, seed=42)

    gt25 = pd.read_excel(GT_25, sheet_name='汇总_AllStages')
    gt25['Plot_ID'] = gt25['Plot_ID'].astype(str).str.strip()
    gt25['Variety'] = gt25['Variety'].astype(str).str.strip()
    gt25['CCC'] = gt25['LAI'] * gt25['SPAD']

    gt26_orig = pd.read_excel(GT_26, sheet_name='汇总_AllStages')
    gt26_orig['Plot_ID'] = gt26_orig['Plot_ID'].astype(str).str.strip()
    gt26_orig['Variety'] = gt26_orig['Variety'].astype(str).str.strip()
    gt26_orig['CCC'] = gt26_orig['LAI'] * gt26_orig['SPAD']

    m25 = gt25[['Plot_ID', 'Stage', 'Variety', 'LAI', 'SPAD', 'CCC']].merge(d25_c4, on=['Plot_ID', 'Stage'])
    m26 = gt26_orig[['Plot_ID', 'Stage', 'Variety', 'LAI', 'SPAD', 'CCC']].merge(d26_c4, on=['Plot_ID', 'Stage'])
    cal_s3_pool = pd.concat([m25, m26], ignore_index=True)
    ck_s3 = (cal_s3_pool['Variety'] == 'CK').values

    print(f"Fitting S3_PureActive_C4Soil (Pooled 2025+2026 N={len(cal_s3_pool)}, 31 pure-active features)...")
    suite_s3 = l3d._fit_one_l1_suite(cal_s3_pool, l3d.FEAT_L1_S3, ck_s3, seed=42)

    bundle = {
        'version': '1.0',
        'created_at': datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'trained_on': '2026 S4 @500 (N=132, C5_EmpLUT) + Pooled 2025-2026 S3 Pure-Active (N=220, C4_SelfCos_Soil)',
        'ck_cultivar': 'Qimin 58 (CK)',
        'n_samples': int(len(cal_s4)),
        'suites': {
            'S4_SingleL1_Dens500': suite_s4,
            'S3_PureActive_C4Soil': suite_s3,
        },
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    joblib.dump(bundle, OUT_PATH, compress=3)
    sz_mb = os.path.getsize(OUT_PATH) / (1024 * 1024)
    print(f"\nSaved built-in single-sensor L1 bundle: {OUT_PATH} ({sz_mb:.2f} MB)")
    for sname, sdict in bundle['suites'].items():
        print(f"  [{sname}] 5-Fold & LOVO CV:")
        for tgt, m in sdict['cv_metrics'].items():
            print(f"    {tgt:4s}: R2={m['R2']:.4f}, RMSE={m['RMSE']:.4f}, RRMSE={m['RRMSE_%']:.2f}%, LOVO_R2={m['LOVO_R2']}")


if __name__ == '__main__':
    main()
