import os
import sys
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
_conda_bin = os.path.join(os.path.dirname(sys.executable), 'Library', 'bin')
if os.path.exists(_conda_bin):
    os.environ['PATH'] = _conda_bin + os.pathsep + os.environ.get('PATH', '')
    if hasattr(os, 'add_dll_directory'):
        os.add_dll_directory(_conda_bin)
import re
import shutil
import struct
import subprocess
import cv2
import numpy as np
import rasterio
import rasterio.mask
from rasterio.windows import Window
from rasterio.warp import transform_geom
import pandas as pd
from mmdet.apis import init_detector, inference_detector
import math
from shapely.geometry import Polygon, mapping
from PIL import Image, ImageDraw, ImageFont
import warnings
import torch
import random
import tempfile
import time
import psutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import ticker as mticker

warnings.filterwarnings('ignore')
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, 'models', 'st_prnet.py')
CHECKPOINT_PATH = os.path.join(BASE_DIR, 'models', 'weight.pth')
DEVICE = 'cuda:0'

RGB_TASKS = ['FVC', 'Area', 'EXG', 'MExG', 'ExGR', 'CIVE', 'VDVI', 'NGBDI', 'CARI']
MS_TASKS = ['NDVI', 'DVI', 'RVI', 'GNDVI', 'SAVI', 'CIRE', 'NDRE', 'LCI', 'OSAVI', 'EVI2', 'MTCI', 'CIgreen']
TEXTURE_RGB_TASKS = ['RGB_Contrast', 'RGB_Dissimilarity', 'RGB_Homogeneity', 'RGB_Energy', 'RGB_Correlation', 'RGB_Entropy']
TEXTURE_MS_TASKS = ['NIR_Contrast', 'NIR_Homogeneity', 'NIR_Entropy', 'RE_Contrast', 'RE_Homogeneity', 'RE_Entropy']
TEXTURE_TASKS = TEXTURE_RGB_TASKS + TEXTURE_MS_TASKS
LIDAR_TASKS = ['PH', 'PH_P25', 'PH_P50', 'PH_P75', 'PH_P90', 'PH_Mean', 'PH_Std', 'PH_CV', 'PH_Roughness', 'CRR', 'Volume']
FUSION_TASKS = ['NDVI_PH', 'NDRE_PH', 'EVI2_PH', 'CIRE_PH', 'NDVI_FVC', 'NDRE_FVC']
PHYSIO_TASKS = ['LAI_pred', 'SPAD_pred', 'CCC_pred']
# 热力图单元格内显示 4 位小数的指标（Excel 导出所有数值指标均统一保留 4 位高精度以便机器学习反演）
HIGH_PRECISION_METRICS = [
    'Area', 'Volume', 'EXG', 'MExG', 'ExGR', 'CIVE', 'VDVI', 'NGBDI', 'CARI', 'DVI',
    'PH_Std', 'PH_CV', 'PH_Roughness', 'CRR', 'RGB_Homogeneity', 'RGB_Energy',
    'NIR_Homogeneity', 'RE_Homogeneity'
]
CANOPY_MASK_MODES = ('exg_otsu', 'dual_modal_chm', 'chm_only', 'raw_plot', 'exg_legacy')

ALL_STAGES_ORDER = ["返青期", "拔节期", "孕穗期", "抽穗期", "开花期", "灌浆期"]
STAGE_ORDER = ALL_STAGES_ORDER
STAGE_NAME_EN = {
    "返青期": "Regreening",
    "拔节期": "Jointing",
    "孕穗期": "Booting",
    "抽穗期": "Heading",
    "开花期": "Flowering",
    "灌浆期": "Filling"
}
STAGE_MAP_EN = STAGE_NAME_EN

STAGE_INTERVAL_DEFS = [
    ("返青期", "拔节期", "DT_GREENUP_JOINTING", "12"),
    ("拔节期", "孕穗期", "DT_JOINTING_BOOTING", "10"),
    ("孕穗期", "抽穗期", "DT_BOOTING_HEADING", "10"),
    ("抽穗期", "开花期", "DT_HEADING_ANTHESIS", "5"),
    ("开花期", "灌浆期", "DT_ANTHESIS_FILLING", "5"),
]

# 各时序指标的默认起止生育期（已按两年共有4期：拔节-孕穗-抽穗-灌浆对齐优化）
KINETICS_DEFAULT_STAGES = {
    # 1. 营养扩张与绿度生长速率 (RGB: 拔节期 -> 孕穗期)
    'V_FVC': ('拔节期', '孕穗期'),
    'V_EXG': ('拔节期', '孕穗期'),
    'V_MExG': ('拔节期', '孕穗期'),
    'V_ExGR': ('拔节期', '孕穗期'),
    'V_CIVE': ('拔节期', '孕穗期'),
    'V_VDVI': ('拔节期', '孕穗期'),
    'V_NGBDI': ('拔节期', '孕穗期'),
    'V_CARI': ('拔节期', '孕穗期'),
    # 2. 株型定型与中后期冠层活力/红边衰老速率 (MS)
    'V_SAVI': ('孕穗期', '抽穗期'),
    'V_OSAVI': ('孕穗期', '抽穗期'),
    'V_EVI2': ('孕穗期', '抽穗期'),
    'V_EVI': ('孕穗期', '抽穗期'),
    'V_NDVI': ('抽穗期', '灌浆期'),
    'V_DVI': ('抽穗期', '灌浆期'),
    'V_RVI': ('抽穗期', '灌浆期'),
    'V_GNDVI': ('抽穗期', '灌浆期'),
    'V_CIRE': ('抽穗期', '灌浆期'),
    'V_NDRE': ('抽穗期', '灌浆期'),
    'V_LCI': ('抽穗期', '灌浆期'),
    'V_MTCI': ('抽穗期', '灌浆期'),
    'V_CIgreen': ('抽穗期', '灌浆期'),
    # 3. 三维结构与跨模态耦合生长动态 (LiDAR & Fusion: 拔节期 -> 抽穗期/灌浆期)
    'V_PH': ('拔节期', '抽穗期'),
    'V_PH_Mean': ('拔节期', '抽穗期'),
    'V_Volume': ('拔节期', '抽穗期'),
    'V_NDVI_PH': ('拔节期', '抽穗期'),
    'V_NDRE_PH': ('抽穗期', '灌浆期'),
    # 4. 时序曲线下面积 (AUC 统一对齐两年共有4期: 拔节期 -> 灌浆期)
    'AUC_FVC': ('拔节期', '灌浆期'),
    'AUC_EXG': ('拔节期', '灌浆期'),
    'AUC_MExG': ('拔节期', '灌浆期'),
    'AUC_ExGR': ('拔节期', '灌浆期'),
    'AUC_CIVE': ('拔节期', '灌浆期'),
    'AUC_VDVI': ('拔节期', '灌浆期'),
    'AUC_NGBDI': ('拔节期', '灌浆期'),
    'AUC_CARI': ('拔节期', '灌浆期'),
    'AUC_NDVI': ('拔节期', '灌浆期'),
    'AUC_DVI': ('拔节期', '灌浆期'),
    'AUC_RVI': ('拔节期', '灌浆期'),
    'AUC_GNDVI': ('拔节期', '灌浆期'),
    'AUC_SAVI': ('拔节期', '灌浆期'),
    'AUC_CIRE': ('拔节期', '灌浆期'),
    'AUC_NDRE': ('拔节期', '灌浆期'),
    'AUC_LCI': ('拔节期', '灌浆期'),
    'AUC_OSAVI': ('拔节期', '灌浆期'),
    'AUC_EVI2': ('拔节期', '灌浆期'),
    'AUC_EVI': ('拔节期', '灌浆期'),
    'AUC_MTCI': ('拔节期', '灌浆期'),
    'AUC_CIgreen': ('拔节期', '灌浆期'),
    'AUC_PH': ('拔节期', '灌浆期'),
    'AUC_PH_Mean': ('拔节期', '灌浆期'),
    'AUC_Volume': ('拔节期', '灌浆期'),
    'AUC_NDVI_PH': ('拔节期', '灌浆期'),
    'AUC_NDRE_PH': ('拔节期', '灌浆期'),
}

def compute_stage_delta_days(start_stage, end_stage, params):
    """根据设置中的相邻生育期间隔天数，自动累加任意两个生育期之间的总天数 Δt"""
    if start_stage not in ALL_STAGES_ORDER or end_stage not in ALL_STAGES_ORDER:
        return 10.0
    i_start = ALL_STAGES_ORDER.index(start_stage)
    i_end = ALL_STAGES_ORDER.index(end_stage)
    if i_end <= i_start:
        return 0.0
    total_days = 0.0
    for idx in range(i_start, i_end):
        _, _, key, default_val = STAGE_INTERVAL_DEFS[idx]
        try:
            val = float(params.get(key, default_val))
        except (TypeError, ValueError):
            val = float(default_val)
        total_days += max(0.0, val)
    return total_days


def get_bounding_box(cnt):
    return cv2.boundingRect(cnt)


def rotate_point(cx, cy, angle_degrees):
    angle_rad = math.radians(angle_degrees)
    rx = cx * math.cos(angle_rad) - cy * math.sin(angle_rad)
    ry = cx * math.sin(angle_rad) + cy * math.cos(angle_rad)
    return rx, ry


def pixel_to_geo(contour, transform):
    return Polygon([(transform[0] * p[0][0] + transform[1] * p[0][1] + transform[2],
                     transform[3] * p[0][0] + transform[4] * p[0][1] + transform[5]) for p in contour])


def _is_valid_nodata(nodata_val):
    return (
        nodata_val is not None
        and isinstance(nodata_val, (int, float, np.number))
        and not np.isnan(nodata_val)
    )


def _compute_pixel_area_m2(src, manual_pixel_area):
    """
    自动计算栅格单像元物理面积 (m²)：
      - 投影坐标系 (如 EPSG:32650)：直接按米制分辨率 dx * dy 计算；
      - 地理坐标系 (如大疆智慧农业平台导出的 EPSG:4326)：按中心纬度 WGS84 椭球精确换算为米制面积；
      - 无地理参考普通图像：回退使用手动配置的 manual_pixel_area。
    """
    try:
        dx = abs(float(src.transform[0]))
        dy = abs(float(src.transform[4]))
        if dx <= 0 or dy <= 0 or (math.isclose(dx, 1.0) and math.isclose(dy, 1.0)):
            return float(manual_pixel_area)
        if src.crs is not None and src.crs.is_geographic:
            lat_deg = 0.5 * (float(src.bounds.bottom) + float(src.bounds.top))
            lat_rad = math.radians(lat_deg)
            m_per_deg_lat = 111132.92 - 559.82 * math.cos(2.0 * lat_rad) + 1.175 * math.cos(4.0 * lat_rad)
            m_per_deg_lon = 111412.84 * math.cos(lat_rad) - 93.5 * math.cos(3.0 * lat_rad)
            area_m2 = (dx * m_per_deg_lon) * (dy * m_per_deg_lat)
            if area_m2 > 1e-8:
                return float(area_m2)
        else:
            area_m2 = dx * dy
            if area_m2 > 1e-7 and not math.isclose(area_m2, 1.0):
                return float(area_m2)
    except Exception:
        pass
    return float(manual_pixel_area)


def _infer_global_band_scale(src_ds, band_idx=1, is_rgb_band=False, scale_cache=None, fixed_ms_scale=None):
    """
    基于固定反射率标定系数或全图缩略图全局推断波段归一化分母，确保跨年、跨生育期、跨平台(大疆智图/智慧农业)尺度严格一致。
    """
    cache_key = (id(src_ds), band_idx, is_rgb_band, fixed_ms_scale)
    if scale_cache is not None and cache_key in scale_cache:
        return scale_cache[cache_key]

    b_dtype = src_ds.dtypes[band_idx - 1] if len(src_ds.dtypes) >= band_idx else src_ds.dtypes[0]
    dtype_str = str(b_dtype).lower()

    out_h = min(512, src_ds.height)
    out_w = min(512, src_ds.width)
    thumb = src_ds.read(band_idx, out_shape=(out_h, out_w)).astype(np.float64)
    if _is_valid_nodata(src_ds.nodata):
        thumb[thumb == src_ds.nodata] = np.nan
    valid_thumb = thumb[np.isfinite(thumb)]
    p99_val = float(np.percentile(valid_thumb, 99)) if valid_thumb.size > 0 else 1.0

    if is_rgb_band:
        if p99_val <= 1.5:
            scale = 1.0
        elif p99_val <= 255.0:
            scale = 255.0
        elif p99_val <= 10000.0:
            scale = 10000.0
        else:
            scale = 65535.0
    elif 'uint8' in dtype_str:
        scale = 255.0
    elif fixed_ms_scale is not None and fixed_ms_scale > 0:
        # 优先使用跨年/跨平台统一固定定标系数（如 10000.0），若影像本身已是 [0,1] 反射率则保持 1.0
        scale = 1.0 if p99_val <= 1.5 else float(fixed_ms_scale)
    elif 'uint16' in dtype_str or 'int16' in dtype_str:
        scale = 10000.0 if p99_val <= 10000.0 else 65535.0
    else:
        if p99_val <= 1.5:
            scale = 1.0
        elif p99_val <= 255.0:
            scale = 255.0
        elif p99_val <= 10000.0:
            scale = 10000.0
        else:
            scale = 65535.0

    if scale_cache is not None:
        scale_cache[cache_key] = scale
    return scale


def _compute_otsu_exg_mask(r_n, g_n, b_n, plot_mask):
    """严格对齐 COMPAG 3.5 节：基于归一化色度坐标计算 ExG 并使用小区局部 Otsu 动态阈值提取纯冠层"""
    exg_norm = 2.0 * g_n - r_n - b_n
    in_plot = (plot_mask == 255) & np.isfinite(exg_norm)
    valid_vals = exg_norm[in_plot]
    if valid_vals.size < 8:
        return np.zeros_like(plot_mask, dtype=np.uint8)
    vmin = float(np.percentile(valid_vals, 1))
    vmax = float(np.percentile(valid_vals, 99))
    if vmax - vmin < 1e-5:
        return ((exg_norm > 0.05) & in_plot).astype(np.uint8) * 255
    scaled = np.clip((valid_vals - vmin) / (vmax - vmin) * 255.0, 0, 255).astype(np.uint8)
    otsu_u8, _ = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t_adaptive = vmin + (float(otsu_u8) / 255.0) * (vmax - vmin)
    return ((exg_norm > t_adaptive) & in_plot).astype(np.uint8) * 255


def _compute_masked_glcm_features(img_2d, valid_mask, levels=32):
    """
    向量化 Masked GLCM（4 方向 0°/45°/90°/135° 对称平均，32 级量化）：
    严格仅统计两端像元均位于 valid_mask 内的像元对，彻底消除小区轮廓外黑色背景对纹理的污染。
    返回: Contrast, Dissimilarity, Homogeneity, Energy, Correlation, Entropy
    """
    zeros = {
        'Contrast': 0.0, 'Dissimilarity': 0.0, 'Homogeneity': 0.0,
        'Energy': 0.0, 'Correlation': 0.0, 'Entropy': 0.0
    }
    if img_2d is None or valid_mask is None or img_2d.size == 0:
        return zeros
    if valid_mask.shape != img_2d.shape:
        valid_mask = cv2.resize(valid_mask.astype(np.uint8), (img_2d.shape[1], img_2d.shape[0]),
                                interpolation=cv2.INTER_NEAREST) > 0
    mask_bool = valid_mask.astype(bool) & np.isfinite(img_2d)
    valid_vals = img_2d[mask_bool]
    if valid_vals.size < 16:
        return zeros

    h, w = img_2d.shape
    max_side = max(h, w)
    if max_side > 512:
        scale_f = 512.0 / max_side
        nh, nw = max(8, int(round(h * scale_f))), max(8, int(round(w * scale_f)))
        img_work = cv2.resize(np.nan_to_num(img_2d, nan=0.0).astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
        mask_bool = cv2.resize(mask_bool.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
        valid_vals = img_work[mask_bool]
        if valid_vals.size < 16:
            return zeros
    else:
        img_work = img_2d

    p_lo = float(np.percentile(valid_vals, 2))
    p_hi = float(np.percentile(valid_vals, 98))
    if p_hi - p_lo < 1e-6:
        return {
            'Contrast': 0.0, 'Dissimilarity': 0.0, 'Homogeneity': 1.0,
            'Energy': 1.0, 'Correlation': 1.0, 'Entropy': 0.0
        }

    q = np.clip(((img_work - p_lo) / (p_hi - p_lo)) * (levels - 1), 0, levels - 1).astype(np.int32)
    glcm_acc = np.zeros((levels, levels), dtype=np.float64)
    offsets = [(0, 1), (1, 1), (1, 0), (1, -1)]
    n_valid_dirs = 0

    for dr, dc in offsets:
        r0_s, r0_e = (0, q.shape[0] - dr) if dr >= 0 else (-dr, q.shape[0])
        r1_s, r1_e = (dr, q.shape[0]) if dr >= 0 else (0, q.shape[0] + dr)
        c0_s, c0_e = (0, q.shape[1] - dc) if dc >= 0 else (-dc, q.shape[1])
        c1_s, c1_e = (dc, q.shape[1]) if dc >= 0 else (0, q.shape[1] + dc)
        if r0_e <= r0_s or c0_e <= c0_s:
            continue
        pair_mask = mask_bool[r0_s:r0_e, c0_s:c0_e] & mask_bool[r1_s:r1_e, c1_s:c1_e]
        if not np.any(pair_mask):
            continue
        q1 = q[r0_s:r0_e, c0_s:c0_e][pair_mask]
        q2 = q[r1_s:r1_e, c1_s:c1_e][pair_mask]
        hist = np.bincount(q1 * levels + q2, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
        sym = hist + hist.T
        total = sym.sum()
        if total > 0:
            glcm_acc += sym / total
            n_valid_dirs += 1

    if n_valid_dirs == 0:
        return zeros

    P = glcm_acc / float(n_valid_dirs)
    idx = np.arange(levels, dtype=np.float64)
    ii, jj = np.meshgrid(idx, idx, indexing='ij')
    diff = ii - jj
    abs_diff = np.abs(diff)
    sq_diff = diff * diff

    contrast = float(np.sum(sq_diff * P))
    dissimilarity = float(np.sum(abs_diff * P))
    homogeneity = float(np.sum(P / (1.0 + sq_diff)))
    asm = float(np.sum(P * P))
    energy = float(math.sqrt(max(0.0, asm)))
    nz = P > 0
    entropy = float(-np.sum(P[nz] * np.log(P[nz])))

    mu = float(np.sum(ii * P))
    var = float(np.sum(((ii - mu) ** 2) * P))
    if var > 1e-10:
        correlation = float(np.sum(((ii - mu) * (jj - mu)) * P) / var)
    else:
        correlation = 1.0

    return {
        'Contrast': contrast,
        'Dissimilarity': dissimilarity,
        'Homogeneity': homogeneity,
        'Energy': energy,
        'Correlation': correlation,
        'Entropy': entropy
    }


def _normalize_ms_band(arr, src_dtype=None, is_rgb_band=False, fixed_scale=None):
    """根据全局尺度(fixed_scale)或波段数据类型统一归一化至[0, 1]区间"""
    if arr is None or arr.size == 0:
        return arr
    arr = arr.astype(np.float64)
    if np.all(np.isnan(arr)):
        return arr
    if fixed_scale is not None and fixed_scale > 0:
        return arr / float(fixed_scale)

    max_val = np.nanmax(arr)
    if is_rgb_band:
        if max_val <= 1.5:
            return arr
        elif max_val <= 255.0:
            return arr / 255.0
        elif max_val <= 10000.0:
            return arr / 10000.0
        else:
            return arr / 65535.0

    if src_dtype is not None:
        dtype_str = str(src_dtype).lower()
        if 'uint8' in dtype_str:
            return arr / 255.0
        elif 'uint16' in dtype_str or 'int16' in dtype_str:
            return arr / 65535.0

    if max_val > 10000.0:
        return arr / 65535.0
    elif max_val > 255.0:
        return arr / 10000.0
    elif max_val > 1.5:
        return arr / 255.0
    return arr


def _calibrate_rgb_blue_to_ms(rgb_blue_2d, rgb_red_2d, ms_red_2d):
    """当蓝波段来自可见光RGB(Band3)而红/近红外来自多光谱时，利用同小区MS_Red/RGB_Red比值将其标定至多光谱线性反射率量纲"""
    if rgb_blue_2d is None:
        return None
    if rgb_red_2d is not None and ms_red_2d is not None:
        r_rgb, r_ms, b_rgb = rgb_red_2d, ms_red_2d, rgb_blue_2d
        th, tw = b_rgb.shape
        if r_rgb.shape != (th, tw):
            r_rgb = cv2.resize(r_rgb, (tw, th), interpolation=cv2.INTER_NEAREST)
        if r_ms.shape != (th, tw):
            r_ms = cv2.resize(r_ms, (tw, th), interpolation=cv2.INTER_NEAREST)
        valid_r = (~np.isnan(r_rgb)) & (r_rgb > 1e-3) & (~np.isnan(r_ms)) & (r_ms > 1e-5)
        if np.any(valid_r):
            med_rgb = float(np.median(r_rgb[valid_r]))
            med_ms = float(np.median(r_ms[valid_r]))
            if med_rgb > 1e-4:
                ratio = med_ms / med_rgb
                if 0.001 < ratio < 2.0:
                    return b_rgb * ratio
    return rgb_blue_2d


def _align_and_mask_bands(*bands):
    """将多个多光谱2D波段数组进行空间对齐并提取共同有效像元"""
    if any(b is None for b in bands):
        return None
    target_h, target_w = bands[0].shape
    if target_h == 0 or target_w == 0:
        return None
    aligned = []
    for b in bands:
        if b.shape != (target_h, target_w):
            b = cv2.resize(b, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        aligned.append(b)
    valid = np.ones((target_h, target_w), dtype=bool)
    for b in aligned:
        valid &= ~np.isnan(b)
    if not np.any(valid):
        return None
    return [b[valid] for b in aligned]


def check_overlap_and_merge_logic(item1, item2, iou_thr, ioa_thr):
    x1, y1, w1, h1 = item1['bbox']
    x2, y2, w2, h2 = item2['bbox']
    x1_max, y1_max = x1 + w1, y1 + h1
    x2_max, y2_max = x2 + w2, y2 + h2
    if (x1 > x2_max + 5 or x2 > x1_max + 5 or y1 > y2_max + 5 or y2 > y1_max + 5):
        return False, 0.0
    w, h = max(x1_max, x2_max) - min(x1, x2) + 20, max(y1_max, y2_max) - min(y1, y2) + 20
    m1, m2 = np.zeros((h, w), dtype=np.uint8), np.zeros((h, w), dtype=np.uint8)
    ox, oy = min(x1, x2) - 10, min(y1, y2) - 10
    cv2.drawContours(m1, [item1['contour']], -1, 1, -1, offset=(-ox, -oy))
    cv2.drawContours(m2, [item2['contour']], -1, 1, -1, offset=(-ox, -oy))
    inter = np.logical_and(m1, m2).sum()
    if inter == 0:
        return False, 0.0
    iou = inter / np.logical_or(m1, m2).sum()
    ioa = inter / min(m1.sum(), m2.sum()) if min(m1.sum(), m2.sum()) > 0 else 0
    return (iou > iou_thr or ioa > ioa_thr), iou


def process_and_sever_watershed(raw_detections, iou_thr, ioa_thr, watershed_shrink_ratio, progress_callback):
    n = len(raw_detections)
    parent = list(range(n))

    def find(i):
        if parent[i] != i:
            parent[i] = find(parent[i])
        return parent[i]

    for i in range(n):
        raw_detections[i]['bbox'] = get_bounding_box(raw_detections[i]['contour'])
    CELL_SIZE, gap = 1000, 20
    grid = {}
    for i in range(n):
        x, y, w, h = raw_detections[i]['bbox']
        for r in range(max(0, y - gap) // CELL_SIZE, (y + h + gap) // CELL_SIZE + 1):
            for c in range(max(0, x - gap) // CELL_SIZE, (x + w + gap) // CELL_SIZE + 1):
                grid.setdefault((r, c), []).append(i)
    candidate_pairs = set()
    for indices in grid.values():
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                candidate_pairs.add(tuple(sorted([indices[i], indices[j]])))
    progress_callback(30, "合并重叠小区...")
    for (i, j) in candidate_pairs:
        if find(i) != find(j) and check_overlap_and_merge_logic(raw_detections[i], raw_detections[j], iou_thr, ioa_thr)[0]:
            parent[find(j)] = find(i)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(raw_detections[i])
    final_items = []
    progress_callback(35, "执行分水岭精细分离...")
    for items in groups.values():
        contours_list = [x['contour'] for x in items]
        min_x = min([cv2.boundingRect(c)[0] for c in contours_list])
        min_y = min([cv2.boundingRect(c)[1] for c in contours_list])
        max_x = max([cv2.boundingRect(c)[0] + cv2.boundingRect(c)[2] for c in contours_list])
        max_y = max([cv2.boundingRect(c)[1] + cv2.boundingRect(c)[3] for c in contours_list])
        pad = 50
        mask = np.zeros((max_y - min_y + pad * 2, max_x - min_x + pad * 2), dtype=np.uint8)
        off_x, off_y = min_x - pad, min_y - pad
        for cnt in contours_list:
            cv2.drawContours(mask, [cnt], -1, 255, -1, offset=(-off_x, -off_y))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        dist_transform = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist_transform, watershed_shrink_ratio * dist_transform.max(), 255, 0)
        sure_bg = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)
        unknown = cv2.subtract(sure_bg, np.uint8(sure_fg))
        ret, markers = cv2.connectedComponents(np.uint8(sure_fg))
        markers = markers + 1
        markers[unknown == 255] = 0
        markers = cv2.watershed(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), markers)
        for label in range(2, ret + 1):
            single_mask = np.zeros_like(mask)
            single_mask[markers == label] = 255
            cnts, _ = cv2.findContours(single_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts and cv2.contourArea(max(cnts, key=cv2.contourArea)) > 30:
                final_items.append({'contour': max(cnts, key=cv2.contourArea) + [off_x, off_y]})
    return final_items


def extract_plot_2d_robust(src, contour, geo_polygon, rgb_crs, rgb_w, rgb_h, custom_canopy_mask=None, band_idx=1):
    try:
        geom_dict = mapping(geo_polygon)
        if rgb_crs is not None and src.crs is not None and rgb_crs != src.crs:
            geom_dict = transform_geom(rgb_crs, src.crs, geom_dict)
        out_masked, _ = rasterio.mask.mask(src, [geom_dict], crop=True, filled=False, indexes=[band_idx])
        out_img = np.ma.filled(out_masked[0].astype(np.float64), np.nan)
        if _is_valid_nodata(src.nodata):
            out_img[out_img == src.nodata] = np.nan
        if custom_canopy_mask is not None and out_img.shape[0] > 0 and out_img.shape[1] > 0:
            mask_u8 = custom_canopy_mask.astype(np.uint8)
            if mask_u8.shape == out_img.shape:
                out_img[mask_u8 == 0] = np.nan
            else:
                resized_mask = cv2.resize(
                    mask_u8,
                    (out_img.shape[1], out_img.shape[0]),
                    interpolation=cv2.INTER_NEAREST
                )
                out_img[resized_mask == 0] = np.nan
        if np.any(~np.isnan(out_img)):
            return out_img
    except Exception as e:
        print(f"[extract_plot_2d_robust mask warning] band={band_idx}: {e}")

    if src.width == rgb_w and src.height == rgb_h:
        try:
            bx, by, bw, bh = cv2.boundingRect(contour)
            bx, by = max(0, bx), max(0, by)
            bw, bh = min(bw, rgb_w - bx), min(bh, rgb_h - by)
            window_data = src.read(band_idx, window=Window(bx, by, bw, bh)).astype(np.float64)
            mask = np.zeros((bh, bw), dtype=np.uint8)
            cv2.drawContours(mask, [contour], -1, 255, -1, offset=(-int(bx), -int(by)))
            if custom_canopy_mask is not None and mask.shape[0] > 0 and mask.shape[1] > 0:
                mask_u8 = custom_canopy_mask.astype(np.uint8)
                if mask_u8.shape == mask.shape:
                    mask = cv2.bitwise_and(mask, mask_u8)
                else:
                    resized_mask = cv2.resize(mask_u8, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)
                    mask = cv2.bitwise_and(mask, resized_mask)
            window_data[mask != 255] = np.nan
            if _is_valid_nodata(src.nodata):
                window_data[window_data == src.nodata] = np.nan
            if np.any(~np.isnan(window_data)):
                return window_data
        except Exception as e:
            print(f"[extract_plot_2d_robust window warning] band={band_idx}: {e}")
            return None
    return None


def extract_plot_data_robust(src, contour, geo_polygon, rgb_crs, rgb_w, rgb_h, custom_canopy_mask=None, band_idx=1):
    arr_2d = extract_plot_2d_robust(src, contour, geo_polygon, rgb_crs, rgb_w, rgb_h,
                                    custom_canopy_mask=custom_canopy_mask, band_idx=band_idx)
    if arr_2d is None:
        return None
    valid_px = arr_2d[~np.isnan(arr_2d)]
    return valid_px if len(valid_px) > 0 else None


def _convert_rgb_bands_to_uint8_bgr(img_d, nodata=None, known_max=None):
    """将 rasterio 读取的 (C, H, W) 数组安全转为 uint8 BGR，避免额外的全幅 float32 拷贝"""
    if img_d.shape[0] >= 3:
        rgb = np.moveaxis(img_d[:3], 0, -1)
        if rgb.dtype != np.uint8:
            rgb_f = rgb.astype(np.float32, copy=True)
            if _is_valid_nodata(nodata):
                rgb_f[rgb_f == nodata] = 0.0
            np.nan_to_num(rgb_f, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            max_v = float(known_max) if known_max is not None else (float(np.max(rgb_f)) if rgb_f.size > 0 else 0.0)
            if 0.0 < max_v <= 1.5:
                rgb_f *= 255.0
            elif max_v > 255.0:
                rgb_f *= (255.0 / 65535.0 if max_v > 1000.0 else 255.0 / max_v)
            np.clip(rgb_f, 0.0, 255.0, out=rgb_f)
            rgb = rgb_f.astype(np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    else:
        gray = img_d[0]
        if gray.dtype != np.uint8:
            gray_f = gray.astype(np.float32, copy=True)
            if _is_valid_nodata(nodata):
                gray_f[gray_f == nodata] = 0.0
            np.nan_to_num(gray_f, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
            max_v = float(known_max) if known_max is not None else (float(np.max(gray_f)) if gray_f.size > 0 else 0.0)
            if 0.0 < max_v <= 1.5:
                gray_f *= 255.0
            elif max_v > 255.0:
                gray_f *= (255.0 / 65535.0 if max_v > 1000.0 else 255.0 / max_v)
            np.clip(gray_f, 0.0, 255.0, out=gray_f)
            gray = gray_f.astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _probe_rgb_max_val(src):
    """快速抽样中心条带获取 RGB 量纲上限（无需读入整幅大图）"""
    if src.dtypes[0] == 'uint8':
        return 255.0
    bands = (1, 2, 3) if src.count >= 3 else (1,)
    mid_r = max(0, (src.height // 2) - 128)
    h_c = min(256, src.height - mid_r)
    arr = src.read(bands, window=Window(0, mid_r, src.width, h_c)).astype(np.float32)
    if _is_valid_nodata(src.nodata):
        arr[arr == src.nodata] = np.nan
    v = arr[np.isfinite(arr)]
    return float(np.max(v)) if v.size > 0 else 255.0


def _read_rgb_uint8_bgr(src, window=None, known_max=None):
    """从3波段或5/7/8波段栅格读取前3个RGB波段，超大整幅自动按条带流式读取防 OOM"""
    bands = (1, 2, 3) if src.count >= 3 else (1,)
    if window is not None:
        img_d = src.read(bands, window=window)
        return _convert_rgb_bands_to_uint8_bgr(img_d, nodata=src.nodata, known_max=known_max)

    if int(src.width) * int(src.height) > 20_000_000:
        max_v = known_max if known_max is not None else _probe_rgb_max_val(src)
        out = np.zeros((src.height, src.width, 3), dtype=np.uint8)
        strip_h = 2048
        for r0 in range(0, src.height, strip_h):
            h_cur = min(strip_h, src.height - r0)
            img_d = src.read(bands, window=Window(0, r0, src.width, h_cur))
            out[r0:r0 + h_cur, :, :] = _convert_rgb_bands_to_uint8_bgr(img_d, nodata=src.nodata, known_max=max_v)
            del img_d
        return out

    img_d = src.read(bands)
    return _convert_rgb_bands_to_uint8_bgr(img_d, nodata=src.nodata, known_max=known_max)


def _read_rgb_uint8_bgr_downsampled(src, max_dim=8192):
    """流式降采样读取整幅 RGB 为 uint8 BGR（用于超大影像 Overlay/Mask 可视化，峰值内存 < 180 MB）"""
    w_img, h_img = src.width, src.height
    scale = min(1.0, float(max_dim) / float(max(w_img, h_img)))
    if scale >= 0.999:
        return _read_rgb_uint8_bgr(src), 1.0
    out_w = max(1, int(round(w_img * scale)))
    out_h = max(1, int(round(h_img * scale)))
    bands = (1, 2, 3) if src.count >= 3 else (1,)
    max_v = _probe_rgb_max_val(src)
    out = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    strip_h = 1024
    for r0 in range(0, h_img, strip_h):
        h_cur = min(strip_h, h_img - r0)
        y0 = int(round(r0 * out_h / float(h_img)))
        y1 = int(round((r0 + h_cur) * out_h / float(h_img)))
        if y1 <= y0:
            continue
        img_d = src.read(bands, window=Window(0, r0, w_img, h_cur))
        strip_bgr = _convert_rgb_bands_to_uint8_bgr(img_d, nodata=src.nodata, known_max=max_v)
        out[y0:y1, :, :] = cv2.resize(strip_bgr, (out_w, y1 - y0), interpolation=cv2.INTER_AREA)
        del img_d, strip_bgr
    return out, scale


def compute_rotation_matrix_and_sizes(w, h, angle_degrees):
    rad = math.radians(angle_degrees)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)
    new_w = int(abs(w * cos_a) + abs(h * sin_a))
    new_h = int(abs(w * sin_a) + abs(h * cos_a))
    M = np.zeros((2, 3), dtype=np.float32)
    M[0, 0] = cos_a
    M[0, 1] = sin_a
    M[0, 2] = - (w / 2.0) * cos_a - (h / 2.0) * sin_a + (new_w / 2.0)
    M[1, 0] = -sin_a
    M[1, 1] = cos_a
    M[1, 2] = (w / 2.0) * sin_a - (h / 2.0) * cos_a + (new_h / 2.0)
    return M, new_w, new_h


def _split_merged_plot_contour(item, m_k, M_affine, src_transform, pixel_area_m2, w_img, h_img):
    """将冠层粘连的 m_k 连体小区沿纠偏后的列方向等距几何切分为 m_k 个独立子小区轮廓"""
    from shapely.geometry import box as shapely_box
    pts = item['contour'].reshape(-1, 2).astype(np.float64)
    pts_ones = np.hstack([pts, np.ones((len(pts), 1))])
    rot_pts = M_affine.dot(pts_ones.T).T
    poly_rot = Polygon(rot_pts).buffer(0)
    if poly_rot.is_empty or poly_rot.area <= 1.0:
        return [item.copy() for _ in range(m_k)]

    min_rx, min_ry, max_rx, max_ry = poly_rot.bounds
    step = (max_rx - min_rx) / float(m_k)
    M_inv = cv2.invertAffineTransform(M_affine)
    sub_items = []
    for s in range(m_k):
        xl = min_rx + s * step
        xr = min_rx + (s + 1) * step
        strip = shapely_box(xl, min_ry - 50.0, xr, max_ry + 50.0)
        part = poly_rot.intersection(strip)
        if part.geom_type in ('MultiPolygon', 'GeometryCollection'):
            polys = [g for g in part.geoms if g.geom_type == 'Polygon' and g.area > 1.0]
            part = max(polys, key=lambda g: g.area) if polys else Polygon()
        if part.is_empty or part.geom_type != 'Polygon' or part.area <= 10.0:
            sub = item.copy()
            sub['area_m2'] = item['area_m2'] / float(m_k)
            sub_items.append(sub)
            continue
        p_rot_xy = np.asarray(part.exterior.coords, dtype=np.float64)
        p_ones = np.hstack([p_rot_xy, np.ones((len(p_rot_xy), 1))])
        orig_xy = M_inv.dot(p_ones.T).T
        orig_xy[:, 0] = np.clip(orig_xy[:, 0], 0.0, float(w_img - 1))
        orig_xy[:, 1] = np.clip(orig_xy[:, 1], 0.0, float(h_img - 1))
        sub_cnt = np.round(orig_xy).reshape(-1, 1, 2).astype(np.int32)
        bx, by, bw, bh = cv2.boundingRect(sub_cnt)
        M_m = cv2.moments(sub_cnt)
        cx, cy = (int(M_m['m10'] / M_m['m00']), int(M_m['m01'] / M_m['m00'])) if M_m['m00'] != 0 else (bx + bw // 2, by + bh // 2)
        rx = float(M_affine[0, 0] * cx + M_affine[0, 1] * cy + M_affine[0, 2])
        ry = float(M_affine[1, 0] * cx + M_affine[1, 1] * cy + M_affine[1, 2])
        area_m2 = float(cv2.contourArea(sub_cnt) * pixel_area_m2)
        sub_items.append({
            'contour': sub_cnt, 'cx': cx, 'cy': cy, 'rx': rx, 'ry': ry,
            'geometry': pixel_to_geo(sub_cnt, src_transform),
            'bx': bx, 'by': by, 'bw': bw, 'bh': bh,
            'area_m2': area_m2 if area_m2 > 0 else (item['area_m2'] / float(m_k)),
        })
    return sub_items


def generate_mask_only(rgb_path, output_dir, params, progress_callback):
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_start_seg = time.perf_counter()
    slice_size = int(params.get('SLICE_SIZE', 1500))
    stride = int(params.get('STRIDE', 500))
    score_thr = float(params.get('SCORE_THR', 0.65))
    merge_iou_thr = float(params.get('MERGE_IOU_THR', 0.05))
    merge_ioa_thr = float(params.get('MERGE_IOA_THR', 0.65))
    field_rotate_angle = float(params.get('FIELD_ROTATE_ANGLE', 0))
    row_tolerance = float(params.get('ROW_TOLERANCE', 400))
    plot_origin = params.get('PLOT_ORIGIN', 'bottom_left')
    manual_pixel_area = float(params.get('PIXEL_AREA', 0.00002601))
    standard_plot_area = float(params.get('STANDARD_PLOT_AREA', 13.5))
    min_area_thr = min(3.0, max(1.0, 0.35 * standard_plot_area)) if standard_plot_area > 0 else 3.0
    min_solidity_thr = 0.45
    watershed_shrink_ratio = 0.35
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    progress_callback(5, "正在初始化实例分割模型...")
    model = init_detector(CONFIG_PATH, CHECKPOINT_PATH, device=DEVICE)
    raw = []
    with rasterio.open(rgb_path) as src:
        w_img, h_img, src_transform = src.width, src.height, src.transform
        pixel_area_m2 = _compute_pixel_area_m2(src, manual_pixel_area)
        rgb_max_val = _probe_rgb_max_val(src)
        wins = [(x, y) for y in range(0, h_img, stride) for x in range(0, w_img, stride)]
        for idx, (x, y) in enumerate(wins):
            w_c, h_c = min(slice_size, w_img - x), min(slice_size, h_img - y)
            img = _read_rgb_uint8_bgr(src, window=Window(x, y, w_c, h_c), known_max=rgb_max_val)
            with torch.no_grad():
                res = inference_detector(model, img)
            if hasattr(res, 'pred_instances') and res.pred_instances.masks is not None:
                masks, scores = res.pred_instances.masks.cpu().numpy(), res.pred_instances.scores.cpu().numpy()
                for i, s in enumerate(scores):
                    if s >= score_thr:
                        cnts, _ = cv2.findContours(masks[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        for c in cnts:
                            if cv2.contourArea(c) > 30:
                                raw.append({'contour': c + [x, y], 'score': s})
            del res
            torch.cuda.empty_cache()
            progress_callback(5 + int((idx / len(wins)) * 25), f"RGB 切片推理中... ({idx + 1}/{len(wins)})")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    import gc
    gc.collect()
    final = process_and_sever_watershed(raw, merge_iou_thr, merge_ioa_thr, watershed_shrink_ratio, progress_callback)
    progress_callback(40, "正在过滤小区并排序...")
    valid_items = []
    for item in final:
        cnt = item['contour']
        calc_val = cv2.contourArea(cnt) * pixel_area_m2
        if calc_val < min_area_thr:
            continue
        hull = cv2.convexHull(cnt)
        if (cv2.contourArea(cnt) / cv2.contourArea(hull) if cv2.contourArea(hull) > 0 else 0) < min_solidity_thr:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        M = cv2.moments(cnt)
        cx, cy = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])) if M["m00"] != 0 else (bx + bw // 2, by + bh // 2)
        valid_items.append({
            'contour': cnt, 'cx': cx, 'cy': cy, 'geometry': pixel_to_geo(cnt, src_transform),
            'bx': bx, 'by': by, 'bw': bw, 'bh': bh, 'area_m2': calc_val
        })
    # 过滤灌浆期倒伏/切片边缘产生的小面积正交方向误检（仅当全田小区主方向高度一致时生效）
    if len(valid_items) >= 20 and standard_plot_area > 0:
        ratios = [it['bh'] / max(1.0, float(it['bw'])) for it in valid_items]
        med_ratio = float(np.median(ratios))
        if med_ratio >= 2.2:
            valid_items = [
                it for it in valid_items
                if not (it['area_m2'] < 0.45 * standard_plot_area and it['bw'] > it['bh'])
            ]
        elif med_ratio <= 0.45:
            valid_items = [
                it for it in valid_items
                if not (it['area_m2'] < 0.45 * standard_plot_area and it['bh'] > it['bw'])
            ]
    center = (w_img / 2.0, h_img / 2.0)
    rad = math.radians(field_rotate_angle)
    new_w = int(abs(w_img * math.cos(rad)) + abs(h_img * math.sin(rad)))
    new_h = int(abs(w_img * math.sin(rad)) + abs(h_img * math.cos(rad)))
    M_affine = cv2.getRotationMatrix2D(center, -field_rotate_angle, 1.0)
    M_affine[0, 2] += (new_w / 2.0) - center[0]
    M_affine[1, 2] += (new_h / 2.0) - center[1]
    for item in valid_items:
        cx, cy = item['cx'], item['cy']
        item['rx'] = M_affine[0, 0] * cx + M_affine[0, 1] * cy + M_affine[0, 2]
        item['ry'] = M_affine[1, 0] * cx + M_affine[1, 1] * cy + M_affine[1, 2]

    reverse_y = (plot_origin != 'top_left')
    sorted_by_y = sorted(valid_items, key=lambda k: k['ry'], reverse=reverse_y)
    rows = []
    for item in sorted_by_y:
        placed = False
        for r in rows:
            row_avg_y = sum(x['ry'] for x in r) / len(r)
            if abs(item['ry'] - row_avg_y) <= row_tolerance:
                r.append(item)
                placed = True
                break
        if not placed:
            rows.append([item])
    rows.sort(key=lambda r: sum(x['ry'] for x in r) / len(r), reverse=reverse_y)
    for r in rows:
        r.sort(key=lambda k: k['rx'])

    flattened_plots = []
    overlay_draw_items = []
    for r_id, row in enumerate(rows):
        cur_col = 1
        for item in row:
            eta = (item['area_m2'] / standard_plot_area if standard_plot_area > 0 else 1.0)
            if eta < 1.3:
                m_k = 1
            elif eta < 2.1:
                m_k = 2
            elif eta < 2.9:
                m_k = 3
            else:
                m_k = max(1, int(round(eta)))

            if m_k == 1:
                pid = f'{r_id + 1}-{cur_col}'
                item['plot_id'] = pid
                item['display_id'] = pid
                flattened_plots.append(item)
                overlay_draw_items.append(item)
            else:
                # 沿纠偏后的列方向几何切分连体粘连小区，使每个小区拥有独立轮廓与独立表型值
                sub_items = _split_merged_plot_contour(item, m_k, M_affine, src_transform, pixel_area_m2, w_img, h_img)
                for s, sub_item in enumerate(sub_items):
                    pid = f'{r_id + 1}-{cur_col + s}'
                    sub_item['plot_id'] = pid
                    sub_item['display_id'] = pid
                    flattened_plots.append(sub_item)
                    overlay_draw_items.append(sub_item)

            cur_col += m_k

    progress_callback(60, "正在生成 Overlay 及 Mask 图像...")
    base_name = os.path.splitext(os.path.basename(rgb_path))[0]
    overlay_path = os.path.join(output_dir, f"{base_name}_overlay.png")
    mask_path = os.path.join(output_dir, f"{base_name}_mask.png")
    with rasterio.open(rgb_path) as src:
        vis, vis_scale = _read_rgb_uint8_bgr_downsampled(src, max_dim=8192)
    vh, vw = vis.shape[:2]
    vis_m = np.zeros((vh, vw, 3), np.uint8)
    Image.MAX_IMAGE_PIXELS = None
    vis_pil = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    rotated_pil = vis_pil.rotate(-field_rotate_angle, resample=Image.BILINEAR, expand=True, fillcolor=(0, 0, 0))
    rotated_vis = cv2.cvtColor(np.array(rotated_pil), cv2.COLOR_RGB2BGR)
    del vis_pil, rotated_pil, vis

    rot_h_vis, rot_w_vis = rotated_vis.shape[:2]
    center_v = (vw / 2.0, vh / 2.0)
    M_affine_vis = cv2.getRotationMatrix2D(center_v, -field_rotate_angle, 1.0)
    M_affine_vis[0, 2] += (rot_w_vis / 2.0) - center_v[0]
    M_affine_vis[1, 2] += (rot_h_vis / 2.0) - center_v[1]

    if overlay_draw_items:
        median_minor_dim = float(np.median([min(it['bw'], it['bh']) for it in overlay_draw_items])) * vis_scale
        contour_thickness = max(2, min(8, int(round(median_minor_dim * 0.025))))
    else:
        contour_thickness = 4

    for item in overlay_draw_items:
        col = (random.randint(50, 255), random.randint(50, 255), random.randint(50, 255))
        pts_scaled = (item['contour'].reshape(-1, 2).astype(np.float64) * vis_scale)
        cnt_scaled = np.round(pts_scaled).reshape(-1, 1, 2).astype(np.int32)
        cv2.drawContours(vis_m, [cnt_scaled], -1, col, -1)
        pts_ones = np.hstack([pts_scaled, np.ones((len(pts_scaled), 1))])
        transformed_pts = M_affine_vis.dot(pts_ones.T).T
        new_cnt = np.round(transformed_pts).reshape(-1, 1, 2).astype(np.int32)

        cv2.drawContours(rotated_vis, [new_cnt], -1, col, contour_thickness)

        M_new = cv2.moments(new_cnt)
        cx_rot = int(M_new["m10"] / M_new["m00"]) if M_new["m00"] != 0 else int(item['rx'] * vis_scale)
        cy_rot = int(M_new["m01"] / M_new["m00"]) if M_new["m00"] != 0 else int(item['ry'] * vis_scale)

        _, _, rw, rh = cv2.boundingRect(new_cnt)
        txt = item['display_id']
        (base_w, base_h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, 1.0, 2)
        target_w = max(12.0, rw * 0.65)
        target_h = max(10.0, rh * 0.45)
        adaptive_scale = min(target_w / max(base_w, 1), target_h / max(base_h, 1))
        adaptive_scale = max(0.35, min(1.8, adaptive_scale))
        text_thickness = max(1, int(round(adaptive_scale * 1.8)))
        outline_thickness = text_thickness + max(2, int(round(adaptive_scale * 3.0)))

        (t_w, t_h), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, adaptive_scale, text_thickness)
        tx = int(cx_rot - t_w / 2)
        ty = int(cy_rot + t_h / 2)
        cv2.putText(rotated_vis, txt, (tx, ty), cv2.FONT_HERSHEY_DUPLEX, adaptive_scale, (0, 0, 0), outline_thickness, cv2.LINE_AA)
        cv2.putText(rotated_vis, txt, (tx, ty), cv2.FONT_HERSHEY_DUPLEX, adaptive_scale, (255, 255, 255), text_thickness, cv2.LINE_AA)

    vis_m_pil = Image.fromarray(vis_m)
    rotated_mask_pil = vis_m_pil.rotate(-field_rotate_angle, resample=Image.NEAREST, expand=True, fillcolor=(0, 0, 0))
    rotated_vis_m = cv2.cvtColor(np.array(rotated_mask_pil), cv2.COLOR_RGB2BGR)
    del vis_m, vis_m_pil, rotated_mask_pil
    cv2.imencode('.png', rotated_vis)[1].tofile(overlay_path)
    cv2.imencode('.png', rotated_vis_m)[1].tofile(mask_path)
    del rotated_vis, rotated_vis_m
    gc.collect()
    progress_callback(100, "掩码生成成功！")
    t_cost = time.perf_counter() - t_start_seg
    vram_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0)
    ram_gb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 3)
    print(
        f'\n[全田块分割实测性能] 图像尺寸: {w_img}x{h_img} | 小区数:'
        f' {len(flattened_plots)} | 总耗时: {t_cost:.2f} s | 峰值显存:'
        f' {vram_gb:.2f} GB | 峰值内存: {ram_gb:.2f} GB | 吞吐量:'
        f' {len(flattened_plots) / t_cost:.1f} plots/s\n'
    )
    return flattened_plots, overlay_path, mask_path


def extract_selected_phenotypes(flattened_plots, rgb_path, bound_tasks, output_dir, params, progress_callback,
                                exg_rgb_path=None):
    results_for_ui = []
    total_plots = len(flattened_plots)
    manual_pixel_area = float(params.get('PIXEL_AREA', 0.00002601))
    standard_plot_area = float(params.get('STANDARD_PLOT_AREA', 13.5))
    mask_mode = str(params.get('CANOPY_MASK_MODE', 'exg_otsu')).strip().lower()
    if mask_mode not in CANOPY_MASK_MODES:
        mask_mode = 'exg_otsu'
    chm_canopy_thr = float(params.get('CHM_CANOPY_THR', 0.05))
    chm_min_thr = float(params.get('CHM_MIN_THR', 0.02))
    chm_max_thr = float(params.get('CHM_MAX_THR', 2.0))
    ms_scale_raw = str(params.get('MS_REFLECTANCE_SCALE', '10000')).strip().lower()
    try:
        fixed_ms_scale = None if ms_scale_raw in ('', 'auto', 'none', '0') else float(ms_scale_raw)
    except ValueError:
        fixed_ms_scale = 10000.0

    area_source_path = bound_tasks.get('Area', rgb_path) if bound_tasks.get('Area') else rgb_path
    with rasterio.open(rgb_path) as src:
        rgb_w, rgb_h, rgb_crs = src.width, src.height, src.crs
        rgb_pixel_area_m2 = _compute_pixel_area_m2(src, manual_pixel_area)
    with rasterio.open(area_source_path) as src:
        pixel_area_m2 = _compute_pixel_area_m2(src, manual_pixel_area)
    target_rgb_src = rgb_path if exg_rgb_path is None else exg_rgb_path
    open_srcs = {}
    opened_by_path = {}
    src_pixel_area_cache = {}

    def _get_open_src(fpath):
        if fpath not in opened_by_path:
            ds = rasterio.open(fpath)
            opened_by_path[fpath] = ds
            src_pixel_area_cache[id(ds)] = _compute_pixel_area_m2(ds, manual_pixel_area)
        return opened_by_path[fpath]

    # 按小区窗口按需读取 RGB（彻底避免整幅 15-18 GB BigTIFF 读入内存导致 OOM），纯冠层全图按 <=8192 px 绘制
    rgb_roi_src = _get_open_src(target_rgb_src)
    rgb_roi_max_val = _probe_rgb_max_val(rgb_roi_src)
    pure_vis_scale = min(1.0, 8192.0 / float(max(rgb_w, rgb_h)))
    pure_h = max(1, int(round(rgb_h * pure_vis_scale)))
    pure_w = max(1, int(round(rgb_w * pure_vis_scale)))
    pure_full_image = np.full((pure_h, pure_w, 3), 255, dtype=np.uint8)

    for task, t_path in bound_tasks.items():
        if task in RGB_TASKS or task in TEXTURE_RGB_TASKS:
            continue
        if isinstance(t_path, dict):
            open_srcs[task] = {}
            for band_name, b_path in t_path.items():
                if b_path and os.path.exists(b_path):
                    open_srcs[task][band_name] = _get_open_src(b_path)
        elif t_path and os.path.exists(t_path):
            open_srcs[task] = _get_open_src(t_path)

    # 定位用于双模态掩码 / LiDAR 特征的 CHM 数据源（优先已绑定的 LiDAR 任务，其次 8 波段底图）
    chm_mask_src = None
    for lt in LIDAR_TASKS + ['NDVI_PH', 'NDRE_PH', 'EVI2_PH', 'CIRE_PH']:
        cand = open_srcs.get(lt, None)
        if cand is not None and not isinstance(cand, dict):
            if cand.count == 1 or cand.count >= 8:
                chm_mask_src = cand
                break
    if chm_mask_src is None:
        for fallback_p in (target_rgb_src, rgb_path):
            if fallback_p and os.path.exists(fallback_p):
                cand = _get_open_src(fallback_p)
                if cand.count >= 8:
                    chm_mask_src = cand
                    break

    global_scale_cache = {}
    print(f"[PlotPheno] 掩码模式={mask_mode} | 像元面积={pixel_area_m2:.8f} m² | MS定标={fixed_ms_scale} | CHM范围=[{chm_min_thr}, {chm_max_thr}] m")

    for idx, plot in enumerate(flattened_plots):
        plot_dict = {"Plot_ID": plot['plot_id']}
        plot_dict['contour'] = plot['contour']
        plot_dict['cx'], plot_dict['cy'] = plot['cx'], plot['cy']
        bx0 = max(0, int(plot['bx']))
        by0 = max(0, int(plot['by']))
        bw0 = min(int(plot['bw']), rgb_roi_src.width - bx0)
        bh0 = min(int(plot['bh']), rgb_roi_src.height - by0)
        plot_roi = _read_rgb_uint8_bgr(rgb_roi_src, window=Window(bx0, by0, bw0, bh0), known_max=rgb_roi_max_val)
        plot_mask = np.zeros((bh0, bw0), np.uint8)
        cv2.drawContours(plot_mask, [plot['contour']], -1, 255, -1, offset=(-bx0, -by0))
        roi_blur = cv2.medianBlur(plot_roi, 3)

        b_raw, g_raw, r_raw = cv2.split(roi_blur.astype(np.float32))
        r_01 = r_raw / 255.0
        g_01 = g_raw / 255.0
        b_01 = b_raw / 255.0
        rgb_sum = r_01 + g_01 + b_01
        rgb_sum_safe = np.where(rgb_sum == 0, 1e-6, rgb_sum)
        r_n = r_01 / rgb_sum_safe
        g_n = g_01 / rgb_sum_safe
        b_n = b_01 / rgb_sum_safe

        # --- 冠层掩码生成（支持 raw_plot / exg_otsu / dual_modal_chm / chm_only / exg_legacy 五种消融模式） ---
        if mask_mode == 'raw_plot':
            canopy_binary = plot_mask.copy()
        elif mask_mode == 'exg_legacy':
            exg_raw_matrix = 2 * g_raw - r_raw - b_raw
            valid_exg_values = exg_raw_matrix[plot_mask == 255]
            if len(valid_exg_values) > 0:
                p_min = np.percentile(valid_exg_values, 40)
                p_max = np.percentile(valid_exg_values, 60)
                adaptive_threshold = float(np.clip((p_min + p_max) / 2.0, 15.0, 22.0))
                canopy_binary = ((exg_raw_matrix > adaptive_threshold) & (g_raw > r_raw) & (plot_mask == 255)).astype(np.uint8) * 255
            else:
                canopy_binary = np.zeros_like(plot_mask)
        else:
            otsu_mask = _compute_otsu_exg_mask(r_n, g_n, b_n, plot_mask)
            if mask_mode in ('dual_modal_chm', 'chm_only') and chm_mask_src is not None:
                chm_b_idx = 8 if chm_mask_src.count >= 8 else 1
                chm_2d_raw = extract_plot_2d_robust(
                    chm_mask_src, plot['contour'], plot['geometry'],
                    rgb_crs, rgb_w, rgb_h, custom_canopy_mask=None, band_idx=chm_b_idx
                )
                if chm_2d_raw is not None and chm_2d_raw.size > 0:
                    if chm_2d_raw.shape != plot_mask.shape:
                        chm_2d_resized = cv2.resize(
                            np.nan_to_num(chm_2d_raw, nan=-1.0).astype(np.float32),
                            (plot_mask.shape[1], plot_mask.shape[0]),
                            interpolation=cv2.INTER_LINEAR
                        )
                    else:
                        chm_2d_resized = np.nan_to_num(chm_2d_raw, nan=-1.0)
                    chm_bool = (chm_2d_resized >= chm_canopy_thr) & (chm_2d_resized <= chm_max_thr) & (plot_mask == 255)
                    if mask_mode == 'chm_only':
                        canopy_binary = chm_bool.astype(np.uint8) * 255
                    else:
                        canopy_binary = (((otsu_mask == 255) | chm_bool) & (plot_mask == 255)).astype(np.uint8) * 255
                else:
                    canopy_binary = otsu_mask
            else:
                canopy_binary = otsu_mask

        if np.any(canopy_binary == 255):
            if pure_vis_scale >= 0.999:
                white_roi = pure_full_image[by0:by0 + bh0, bx0:bx0 + bw0]
                white_roi[canopy_binary == 255] = plot_roi[canopy_binary == 255]
                pure_full_image[by0:by0 + bh0, bx0:bx0 + bw0] = white_roi
            else:
                px0 = max(0, int(round(bx0 * pure_vis_scale)))
                py0 = max(0, int(round(by0 * pure_vis_scale)))
                px1 = min(pure_w, max(px0 + 1, int(round((bx0 + bw0) * pure_vis_scale))))
                py1 = min(pure_h, max(py0 + 1, int(round((by0 + bh0) * pure_vis_scale))))
                tw, th = px1 - px0, py1 - py0
                roi_s = cv2.resize(plot_roi, (tw, th), interpolation=cv2.INTER_AREA)
                msk_s = cv2.resize(canopy_binary, (tw, th), interpolation=cv2.INTER_NEAREST) == 255
                white_roi = pure_full_image[py0:py1, px0:px1]
                white_roi[msk_s] = roi_s[msk_s]
                pure_full_image[py0:py1, px0:px1] = white_roi

        canopy_mask_bool = (canopy_binary == 255)
        fvc_val = min((np.sum(canopy_mask_bool) * rgb_pixel_area_m2 / standard_plot_area) * 100.0, 100.0) if standard_plot_area > 0 else 0.0

        # --- 1. 可见光表型 (RGB) ---
        if 'Area' in bound_tasks:
            plot_area_calc = float(cv2.contourArea(plot['contour']) * pixel_area_m2)
            plot_dict['Area'] = round(plot_area_calc if plot_area_calc > 0 else float(plot['area_m2']), 4)
        if 'FVC' in bound_tasks:
            plot_dict['FVC'] = float(fvc_val)

        if 'EXG' in bound_tasks:
            exg_norm_mat = 2.0 * g_n - r_n - b_n
            valid_px = exg_norm_mat[canopy_mask_bool]
            plot_dict['EXG'] = float(np.mean(valid_px)) if len(valid_px) > 0 else 0.0

        if 'MExG' in bound_tasks:
            mexg_mat = 1.262 * g_n - 0.884 * r_n - 0.311 * b_n
            valid_px = mexg_mat[canopy_mask_bool]
            plot_dict['MExG'] = float(np.mean(valid_px)) if len(valid_px) > 0 else 0.0

        if 'ExGR' in bound_tasks:
            exgr_mat = 3.0 * g_n - 2.4 * r_n - b_n
            valid_px = exgr_mat[canopy_mask_bool]
            plot_dict['ExGR'] = float(np.mean(valid_px)) if len(valid_px) > 0 else 0.0

        if 'CIVE' in bound_tasks:
            cive_mat = 0.441 * r_n - 0.811 * g_n + 0.385 * b_n + 18.78745
            valid_px = cive_mat[canopy_mask_bool]
            plot_dict['CIVE'] = float(np.mean(valid_px)) if len(valid_px) > 0 else 0.0

        if 'VDVI' in bound_tasks:
            denom = 2.0 * g_n + r_n + b_n
            denom = np.where(denom == 0, 1e-6, denom)
            vdvi_mat = (2.0 * g_n - r_n - b_n) / denom
            valid_px = vdvi_mat[canopy_mask_bool]
            plot_dict['VDVI'] = float(np.mean(valid_px)) if len(valid_px) > 0 else 0.0

        if 'NGBDI' in bound_tasks:
            denom = g_n + b_n
            denom = np.where(denom == 0, 1e-6, denom)
            ngbdi_mat = (g_n - b_n) / denom
            valid_px = ngbdi_mat[canopy_mask_bool]
            plot_dict['NGBDI'] = float(np.mean(valid_px)) if len(valid_px) > 0 else 0.0

        if 'CARI' in bound_tasks:
            cari_mat = (g_n - r_n) - 0.2 * (g_n - b_n)
            valid_px = cari_mat[canopy_mask_bool]
            plot_dict['CARI'] = float(np.mean(valid_px)) if len(valid_px) > 0 else 0.0

        # --- 2. RGB 纹理表型 (Masked GLCM) ---
        if any(t in bound_tasks for t in TEXTURE_RGB_TASKS):
            gray_roi = cv2.cvtColor(plot_roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
            rgb_tex = _compute_masked_glcm_features(gray_roi, canopy_mask_bool, levels=32)
            for suffix in ('Contrast', 'Dissimilarity', 'Homogeneity', 'Energy', 'Correlation', 'Entropy'):
                key = f'RGB_{suffix}'
                if key in bound_tasks:
                    plot_dict[key] = float(rgb_tex[suffix])

        # --- 3. 多光谱植被指数 (MS) 与多光谱纹理 (NIR/RE GLCM) ---
        band_cache_plot = {}

        def _get_stack_layer(src_ds, b_idx, is_rgb_band=False):
            key = (id(src_ds), b_idx, is_rgb_band)
            if key not in band_cache_plot:
                raw_2d = extract_plot_2d_robust(
                    src_ds, plot['contour'], plot['geometry'],
                    rgb_crs, rgb_w, rgb_h, custom_canopy_mask=canopy_binary, band_idx=b_idx
                )
                b_dtype = src_ds.dtypes[b_idx - 1] if len(src_ds.dtypes) >= b_idx else src_ds.dtypes[0]
                g_scale = _infer_global_band_scale(
                    src_ds, band_idx=b_idx, is_rgb_band=is_rgb_band,
                    scale_cache=global_scale_cache, fixed_ms_scale=fixed_ms_scale
                )
                band_cache_plot[key] = _normalize_ms_band(raw_2d, b_dtype, is_rgb_band=is_rgb_band, fixed_scale=g_scale)
            return band_cache_plot[key]

        def _get_single_band_layer(src_ds, role='ms'):
            if role == 'blue' and src_ds.count >= 3:
                return _get_stack_layer(src_ds, 3, is_rgb_band=True)
            return _get_stack_layer(src_ds, 1, is_rgb_band=False)

        def _resolve_ms_bands(src_entry):
            """从多波段融合图或分波段字典解析 (green_2d, red_2d, re_2d, nir_2d)"""
            is_multi_stack = (not isinstance(src_entry, dict)) and (src_entry.count >= 5)
            if is_multi_stack:
                if src_entry.count >= 7:
                    # 7/8波段融合图: 1=RGB_R, 2=RGB_G, 3=RGB_B, 4=MS_G, 5=MS_R, 6=MS_RE, 7=MS_NIR (, 8=CHM)
                    g2 = _get_stack_layer(src_entry, 4, is_rgb_band=False)
                    r2 = _get_stack_layer(src_entry, 5, is_rgb_band=False)
                    re2 = _get_stack_layer(src_entry, 6, is_rgb_band=False)
                    n2 = _get_stack_layer(src_entry, 7, is_rgb_band=False)
                else:
                    # 5波段融合图: 1=R, 2=G, 3=B, 4=RE, 5=NIR
                    r2 = _get_stack_layer(src_entry, 1, is_rgb_band=True)
                    g2 = _get_stack_layer(src_entry, 2, is_rgb_band=True)
                    re2 = _get_stack_layer(src_entry, 4, is_rgb_band=False)
                    n2 = _get_stack_layer(src_entry, 5, is_rgb_band=False)
                return g2, r2, re2, n2
            elif isinstance(src_entry, dict):
                nir_key = next((k for k in src_entry.keys() if 'NIR' in k or '近红外' in k), None)
                red_key = next((k for k in src_entry.keys() if ('Red' in k and 'Edge' not in k) or '红光' in k), None)
                green_key = next((k for k in src_entry.keys() if 'Green' in k or '绿光' in k), None)
                re_key = next((k for k in src_entry.keys() if 'RedEdge' in k or 'RE' in k or '红边' in k), None)
                n2 = _get_single_band_layer(src_entry[nir_key], 'ms') if nir_key else None
                r2 = _get_single_band_layer(src_entry[red_key], 'ms') if red_key else None
                g2 = _get_single_band_layer(src_entry[green_key], 'ms') if green_key else None
                re2 = _get_single_band_layer(src_entry[re_key], 'ms') if re_key else None
                return g2, r2, re2, n2
            return None, None, None, None

        def _calc_single_ms_metric(metric_name, green_2d, red_2d, re_2d, nir_2d):
            if metric_name == 'NDVI':
                aligned = _align_and_mask_bands(nir_2d, red_2d)
                if aligned is not None:
                    nir_px, red_px = aligned
                    denom = nir_px + red_px
                    vm = denom > 1e-6
                    return float(np.mean((nir_px[vm] - red_px[vm]) / denom[vm])) if np.any(vm) else 0.0
            elif metric_name == 'DVI':
                aligned = _align_and_mask_bands(nir_2d, red_2d)
                if aligned is not None:
                    nir_px, red_px = aligned
                    return float(np.mean(nir_px - red_px))
            elif metric_name == 'RVI':
                aligned = _align_and_mask_bands(nir_2d, red_2d)
                if aligned is not None:
                    nir_px, red_px = aligned
                    vm = red_px > 1e-4
                    return float(np.mean(nir_px[vm] / red_px[vm])) if np.any(vm) else 0.0
            elif metric_name == 'GNDVI':
                aligned = _align_and_mask_bands(nir_2d, green_2d)
                if aligned is not None:
                    nir_px, green_px = aligned
                    denom = nir_px + green_px
                    vm = denom > 1e-6
                    return float(np.mean((nir_px[vm] - green_px[vm]) / denom[vm])) if np.any(vm) else 0.0
            elif metric_name == 'SAVI':
                aligned = _align_and_mask_bands(nir_2d, red_2d)
                if aligned is not None:
                    nir_px, red_px = aligned
                    L = 0.5
                    denom = nir_px + red_px + L
                    vm = denom > 1e-6
                    return float(np.mean(((nir_px[vm] - red_px[vm]) / denom[vm]) * (1.0 + L))) if np.any(vm) else 0.0
            elif metric_name == 'CIRE':
                aligned = _align_and_mask_bands(nir_2d, re_2d)
                if aligned is not None:
                    nir_px, re_px = aligned
                    vm = re_px > 1e-4
                    return float(np.mean((nir_px[vm] / re_px[vm]) - 1.0)) if np.any(vm) else 0.0
            elif metric_name == 'NDRE':
                aligned = _align_and_mask_bands(nir_2d, re_2d)
                if aligned is not None:
                    nir_px, re_px = aligned
                    denom = nir_px + re_px
                    vm = denom > 1e-6
                    return float(np.mean((nir_px[vm] - re_px[vm]) / denom[vm])) if np.any(vm) else 0.0
            elif metric_name == 'LCI':
                aligned = _align_and_mask_bands(nir_2d, re_2d, red_2d)
                if aligned is not None:
                    nir_px, re_px, red_px = aligned
                    denom = nir_px + red_px
                    vm = denom > 1e-6
                    return float(np.mean((nir_px[vm] - re_px[vm]) / denom[vm])) if np.any(vm) else 0.0
            elif metric_name == 'OSAVI':
                aligned = _align_and_mask_bands(nir_2d, red_2d)
                if aligned is not None:
                    nir_px, red_px = aligned
                    denom = nir_px + red_px + 0.16
                    vm = denom > 1e-6
                    return float(np.mean(1.16 * ((nir_px[vm] - red_px[vm]) / denom[vm]))) if np.any(vm) else 0.0
            elif metric_name in ('EVI2', 'EVI'):
                # 无需蓝波段的双波段增强植被指数 EVI2 = 2.5 * (NIR - Red) / (NIR + 2.4 * Red + 1.0)
                aligned = _align_and_mask_bands(nir_2d, red_2d)
                if aligned is not None:
                    nir_px, red_px = aligned
                    denom = nir_px + 2.4 * red_px + 1.0
                    vm = np.abs(denom) > 1e-6
                    if np.any(vm):
                        evi2_arr = 2.5 * ((nir_px[vm] - red_px[vm]) / denom[vm])
                        return float(np.mean(np.clip(evi2_arr, -1.0, 2.5)))
            elif metric_name == 'MTCI':
                # MERIS 陆地叶绿素指数 MTCI = (NIR - RE) / (RE - Red)，对高 SPAD 敏感且不易饱和
                aligned = _align_and_mask_bands(nir_2d, re_2d, red_2d)
                if aligned is not None:
                    nir_px, re_px, red_px = aligned
                    denom = re_px - red_px
                    vm = denom > 1e-3
                    if np.any(vm):
                        mtci_arr = (nir_px[vm] - re_px[vm]) / denom[vm]
                        return float(np.mean(np.clip(mtci_arr, -2.0, 20.0)))
            elif metric_name == 'CIgreen':
                # 绿波段叶绿素指数 CIgreen = (NIR / Green) - 1
                aligned = _align_and_mask_bands(nir_2d, green_2d)
                if aligned is not None:
                    nir_px, green_px = aligned
                    vm = green_px > 1e-4
                    if np.any(vm):
                        cig_arr = (nir_px[vm] / green_px[vm]) - 1.0
                        return float(np.mean(np.clip(cig_arr, -1.0, 50.0)))
            return 0.0

        computed_ms_cache = {}
        ms_tasks_to_run = list(MS_TASKS) + (['EVI'] if 'EVI' in bound_tasks else [])
        for task in ms_tasks_to_run:
            if task in bound_tasks and task in open_srcs:
                src_entry = open_srcs[task]
                if isinstance(src_entry, dict) or src_entry.count >= 5:
                    g2, r2, re2, n2 = _resolve_ms_bands(src_entry)
                    val = _calc_single_ms_metric(task, g2, r2, re2, n2)
                else:
                    valid_data = extract_plot_data_robust(
                        src_entry, plot['contour'], plot['geometry'], rgb_crs,
                        rgb_w, rgb_h, custom_canopy_mask=canopy_binary, band_idx=1
                    )
                    val = float(np.mean(valid_data)) if (valid_data is not None and len(valid_data) > 0) else 0.0
                plot_dict[task] = val
                computed_ms_cache[task] = val

        # --- 多光谱纹理 (NIR & RedEdge GLCM) ---
        nir_tex_cache = None
        for suffix in ('Contrast', 'Homogeneity', 'Entropy'):
            t_key = f'NIR_{suffix}'
            if t_key in bound_tasks and t_key in open_srcs:
                if nir_tex_cache is None:
                    src_e = open_srcs[t_key]
                    if isinstance(src_e, dict) or src_e.count >= 5:
                        _, _, _, n2 = _resolve_ms_bands(src_e)
                    else:
                        n2 = _get_single_band_layer(src_e, 'ms')
                    valid_m = (~np.isnan(n2)) if n2 is not None else None
                    nir_tex_cache = _compute_masked_glcm_features(n2, valid_m, levels=32) if n2 is not None else {'Contrast': 0.0, 'Homogeneity': 0.0, 'Entropy': 0.0}
                plot_dict[t_key] = float(nir_tex_cache[suffix])

        re_tex_cache = None
        for suffix in ('Contrast', 'Homogeneity', 'Entropy'):
            t_key = f'RE_{suffix}'
            if t_key in bound_tasks and t_key in open_srcs:
                if re_tex_cache is None:
                    src_e = open_srcs[t_key]
                    if isinstance(src_e, dict) or src_e.count >= 5:
                        _, _, re2, _ = _resolve_ms_bands(src_e)
                    else:
                        re2 = _get_single_band_layer(src_e, 'ms')
                    valid_m = (~np.isnan(re2)) if re2 is not None else None
                    re_tex_cache = _compute_masked_glcm_features(re2, valid_m, levels=32) if re2 is not None else {'Contrast': 0.0, 'Homogeneity': 0.0, 'Entropy': 0.0}
                plot_dict[t_key] = float(re_tex_cache[suffix])

        # --- 4. 激光雷达 3D 冠层垂直结构表型 (LiDAR CHM 扩容至 11 项) ---
        lidar_stats_cache = {}

        def _get_lidar_stats(src_ds):
            sid = id(src_ds)
            if sid not in lidar_stats_cache:
                b_idx = 8 if src_ds.count >= 8 else 1
                chm_px = extract_plot_data_robust(
                    src_ds, plot['contour'], plot['geometry'], rgb_crs,
                    rgb_w, rgb_h, custom_canopy_mask=canopy_binary, band_idx=b_idx
                )
                if chm_px is not None and len(chm_px) > 0:
                    chm_valid = chm_px[(chm_px > chm_min_thr) & (chm_px <= chm_max_thr)]
                else:
                    chm_valid = np.array([], dtype=np.float64)

                if chm_valid.size > 0:
                    p5, p25, p50, p75, p90, p95, p99 = np.percentile(chm_valid, [5, 25, 50, 75, 90, 95, 99])
                    h_mean = float(np.mean(chm_valid))
                    h_std = float(np.std(chm_valid, ddof=1)) if chm_valid.size > 1 else 0.0
                    h_cv = (h_std / h_mean) if h_mean > 1e-6 else 0.0
                    h_rough = float(p95 - p50)
                    crr = float(np.clip((h_mean - p5) / (p99 - p5), 0.0, 1.0)) if (p99 - p5) > 1e-4 else 0.0
                    chm_px_area = src_pixel_area_cache.get(sid, pixel_area_m2)
                    vol = float(np.sum(chm_valid) * chm_px_area)
                    lidar_stats_cache[sid] = {
                        'PH': float(p95), 'PH_P25': float(p25), 'PH_P50': float(p50),
                        'PH_P75': float(p75), 'PH_P90': float(p90), 'PH_Mean': h_mean,
                        'PH_Std': h_std, 'PH_CV': h_cv, 'PH_Roughness': h_rough,
                        'CRR': crr, 'Volume': vol
                    }
                else:
                    lidar_stats_cache[sid] = {k: 0.0 for k in LIDAR_TASKS}
            return lidar_stats_cache[sid]

        primary_ph_val = None
        for lt in LIDAR_TASKS:
            if lt in bound_tasks and lt in open_srcs:
                l_src = open_srcs[lt]
                if not isinstance(l_src, dict):
                    st_dict = _get_lidar_stats(l_src)
                    plot_dict[lt] = st_dict[lt]
                    if lt == 'PH':
                        primary_ph_val = st_dict['PH']
                else:
                    plot_dict[lt] = 0.0

        # --- 5. 跨模态物理耦合表型 (VI × PH / VI × FVC，专破高 LAI 饱和) ---
        for ft in FUSION_TASKS:
            if ft in bound_tasks:
                vi_name, struct_name = ft.split('_', 1)
                # 获取植被指数值（若已算直接复用，否则按融合任务绑定图层即时计算）
                vi_val = computed_ms_cache.get(vi_name, None)
                if vi_val is None and ft in open_srcs:
                    src_e = open_srcs[ft]
                    if isinstance(src_e, dict) or src_e.count >= 5:
                        g2, r2, re2, n2 = _resolve_ms_bands(src_e)
                        vi_val = _calc_single_ms_metric(vi_name, g2, r2, re2, n2)
                        computed_ms_cache[vi_name] = vi_val
                if vi_val is None:
                    vi_val = 0.0

                if struct_name == 'PH':
                    ph_v = primary_ph_val
                    if ph_v is None:
                        src_e = open_srcs.get(ft, chm_mask_src)
                        if src_e is not None and not isinstance(src_e, dict) and (src_e.count == 1 or src_e.count >= 8):
                            ph_v = _get_lidar_stats(src_e)['PH']
                        elif isinstance(src_e, dict):
                            chm_k = next((k for k in src_e.keys() if 'CHM' in k or '株高' in k or 'PH' in k), None)
                            if chm_k:
                                ph_v = _get_lidar_stats(src_e[chm_k])['PH']
                    plot_dict[ft] = float(vi_val * (ph_v if ph_v is not None else 0.0))
                elif struct_name == 'FVC':
                    plot_dict[ft] = float(vi_val * (fvc_val / 100.0))

        # Excel 输出统一保留 4 位小数精度，避免 2 位截断损失机器学习反演信息量
        for key, val in plot_dict.items():
            if isinstance(val, float):
                plot_dict[key] = round(val, 4)
        results_for_ui.append(plot_dict)
        progress_callback(int((idx + 1) / total_plots * 75),
                          f"提取纯净表型 ({mask_mode}): {plot['plot_id']} ({idx + 1}/{total_plots})")

    for src_obj in opened_by_path.values():
        src_obj.close()

    pure_full_path = os.path.join(output_dir, f"pure_canopy_full_map_{mask_mode}.png")
    cv2.imencode('.png', pure_full_image)[1].tofile(pure_full_path)
    del pure_full_image
    cleaned_results = []
    for item in results_for_ui:
        d = {k: v for k, v in item.items() if k not in ['contour', 'cx', 'cy']}
        cleaned_results.append(d)

    all_supported_metrics = (
        RGB_TASKS
        + MS_TASKS
        + (['EVI'] if 'EVI' in bound_tasks else [])
        + TEXTURE_TASKS
        + LIDAR_TASKS
        + FUSION_TASKS
    )
    available_metrics = [m for m in all_supported_metrics if m in bound_tasks]
    target_rgb_src = rgb_path if exg_rgb_path is None else exg_rgb_path
    base_name = f"{os.path.splitext(os.path.basename(target_rgb_src))[0]}_{mask_mode}"
    heatmap_paths = re_render_heatmaps(results_for_ui, available_metrics, output_dir, params, progress_callback,
                                       base_name=base_name)
    return cleaned_results, heatmap_paths, results_for_ui


def re_render_heatmaps(results_for_ui, available_metrics, output_dir, params, progress_callback, base_name=""):
    progress_callback(85, "正在渲染高清热力图...")
    heatmap_paths = {}
    plot_origin = params.get('PLOT_ORIGIN', 'bottom_left')
    HD_SCALE = 4
    BOX_WIDTH = int(params.get('BOX_WIDTH', 60)) * HD_SCALE
    BOX_HEIGHT = int(params.get('BOX_HEIGHT', 120)) * HD_SCALE
    BOX_GAP = int(params.get('BOX_GAP', 10)) * HD_SCALE
    MARGIN_TOP = int(params.get('MARGIN_TOP', 50)) * HD_SCALE
    MARGIN_BOTTOM = int(params.get('MARGIN_BOTTOM', 50)) * HD_SCALE
    MARGIN_LEFT = int(params.get('MARGIN_LEFT', 50)) * HD_SCALE
    MARGIN_RIGHT = int(params.get('MARGIN_RIGHT', 180)) * HD_SCALE
    TEXT_SCALE_ID = float(params.get('TEXT_SCALE_ID', 0.6)) * HD_SCALE
    TEXT_SCALE_VAL = float(params.get('TEXT_SCALE_VAL', 0.5)) * HD_SCALE
    VERTICAL_SPACING = int(params.get('VERTICAL_SPACING', 15)) * HD_SCALE
    try:
        font_path = "arial.ttf" if os.name == 'nt' else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        font_id = ImageFont.truetype(font_path, int(22 * TEXT_SCALE_ID))
        font_val = ImageFont.truetype(font_path, int(20 * TEXT_SCALE_VAL))
        font_title = ImageFont.truetype(font_path, int(26 * (float(params.get('TEXT_SCALE_ID', 0.6)) * HD_SCALE)))
    except Exception:
        font_id = ImageFont.load_default()
        font_val = ImageFont.load_default()
        font_title = ImageFont.load_default()
    LINE_THIN = max(1, int(1 * HD_SCALE * 0.5))
    CB_WIDTH = int(params.get('CB_WIDTH', 30)) * HD_SCALE
    CB_MAX_HEIGHT = int(params.get('CB_HEIGHT', 400)) * HD_SCALE
    CB_RIGHT_OFFSET = int(params.get('CB_RIGHT_OFFSET', 40)) * HD_SCALE
    UNIT_DICT = {
        'FVC': '(%)', 'Area': '(m2)', 'PH': '(m)', 'PH_P25': '(m)', 'PH_P50': '(m)',
        'PH_P75': '(m)', 'PH_P90': '(m)', 'PH_Mean': '(m)', 'PH_Std': '(m)',
        'PH_Roughness': '(m)', 'Volume': '(m3)',
        'LAI_pred': '(m2/m2)', 'SPAD_pred': '(SPAD)', 'CCC_pred': '(LAI*SPAD)',
        'I_P90': '(DN)', 'I_Mean': '(DN)', 'I_Up': '(DN)',
        'L_P95': '(m)', 'L_GridVol10': '(m3)'
    }

    for metric in available_metrics:
        vals = []
        for item in results_for_ui:
            if metric not in item:
                item[metric] = 0.0
            val = item[metric]
            if isinstance(val, (int, float, np.number)):
                vals.append(float(val))
        if not vals:
            continue
        min_v, max_v = min(vals), max(vals)
        range_v = max_v - min_v if max_v != min_v else 1.0
        max_row, max_col = 0, 0
        for item in results_for_ui:
            if 'Plot_ID' in item and '-' in str(item['Plot_ID']):
                r_str, c_str = str(item['Plot_ID']).split('-')
                max_row = max(max_row, int(r_str))
                max_col = max(max_col, int(c_str))
        if max_row == 0 or max_col == 0:
            continue

        title_str = f"{metric} {UNIT_DICT.get(metric, '')}".strip()
        _tmp_draw = ImageDraw.Draw(Image.new('RGB', (10, 10)))
        _bbox_t = _tmp_draw.textbbox((0, 0), title_str, font=font_title)
        _tw, _th = _bbox_t[2] - _bbox_t[0], _bbox_t[3] - _bbox_t[1]
        eff_margin_top = max(MARGIN_TOP, _th + 28 * HD_SCALE // 4)
        grid_w = max_col * BOX_WIDTH + (max_col - 1) * BOX_GAP
        img_w = MARGIN_LEFT + grid_w + MARGIN_RIGHT
        img_h = eff_margin_top + max_row * BOX_HEIGHT + (max_row - 1) * BOX_GAP + MARGIN_BOTTOM
        heatmap_img = np.ones((img_h, img_w, 3), dtype=np.uint8) * 255

        for item in results_for_ui:
            val = float(item.get(metric, 0.0))
            r_idx = int(str(item['Plot_ID']).split('-')[0]) - 1
            c_idx = int(str(item['Plot_ID']).split('-')[1]) - 1
            draw_r_idx = r_idx if plot_origin == 'top_left' else (max_row - 1) - r_idx
            x1 = MARGIN_LEFT + c_idx * (BOX_WIDTH + BOX_GAP)
            y1 = eff_margin_top + draw_r_idx * (BOX_HEIGHT + BOX_GAP)
            x2 = x1 + BOX_WIDTH
            y2 = y1 + BOX_HEIGHT
            ratio = (val - min_v) / range_v
            H = int(35 + ratio * 40)
            S = int(100 + ratio * 155)
            V = int(240 - ratio * 90)
            hsv_color = np.uint8([[[H, S, V]]])
            bgr_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0][0]
            col_B, col_G, col_R = int(bgr_color[0]), int(bgr_color[1]), int(bgr_color[2])
            cv2.rectangle(heatmap_img, (x1, y1), (x2, y2), (col_B, col_G, col_R), -1)
            cv2.rectangle(heatmap_img, (x1, y1), (x2, y2), (200, 200, 200), LINE_THIN)

        pil_img = Image.fromarray(cv2.cvtColor(heatmap_img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)

        # 绘制每个小区编号与数值
        for item in results_for_ui:
            val = float(item.get(metric, 0.0))
            r_idx = int(str(item['Plot_ID']).split('-')[0]) - 1
            c_idx = int(str(item['Plot_ID']).split('-')[1]) - 1
            draw_r_idx = r_idx if plot_origin == 'top_left' else (max_row - 1) - r_idx
            x1 = MARGIN_LEFT + c_idx * (BOX_WIDTH + BOX_GAP)
            y1 = eff_margin_top + draw_r_idx * (BOX_HEIGHT + BOX_GAP)
            txt_id = str(item['Plot_ID'])
            txt_val = f"{val:.4f}" if metric in HIGH_PRECISION_METRICS else f"{val:.2f}"

            bbox_id = draw.textbbox((0, 0), txt_id, font=font_id)
            w_id, h_id = bbox_id[2] - bbox_id[0], bbox_id[3] - bbox_id[1]
            bbox_val = draw.textbbox((0, 0), txt_val, font=font_val)
            w_val, h_val = bbox_val[2] - bbox_val[0], bbox_val[3] - bbox_val[1]

            cx_box = x1 + BOX_WIDTH / 2.0
            cy_box = y1 + BOX_HEIGHT / 2.0
            total_h = h_id + VERTICAL_SPACING + h_val
            y_id = cy_box - total_h / 2.0
            y_val = y_id + h_id + VERTICAL_SPACING

            draw.text((cx_box - w_id / 2.0, y_id), txt_id, fill=(20, 20, 20), font=font_id)
            draw.text((cx_box - w_val / 2.0, y_val), txt_val, fill=(30, 30, 30), font=font_val)

        # 绘制标题（水平居中于小区网格上方，垂直居中于顶部留白区，避免压线）
        bbox_t = draw.textbbox((0, 0), title_str, font=font_title)
        w_t = bbox_t[2] - bbox_t[0]
        h_t = bbox_t[3] - bbox_t[1]
        title_x = MARGIN_LEFT + (grid_w - w_t) / 2.0
        title_y = max(4, (eff_margin_top - h_t) / 2.0 - bbox_t[1])
        draw.text((title_x, title_y), title_str, fill=(0, 0, 0), font=font_title)

        # 绘制右侧色带 (Colorbar)
        cb_h = min(CB_MAX_HEIGHT, img_h - eff_margin_top - MARGIN_BOTTOM)
        cb_x1 = img_w - MARGIN_RIGHT + CB_RIGHT_OFFSET
        cb_x2 = cb_x1 + CB_WIDTH
        cb_y1 = eff_margin_top + (img_h - eff_margin_top - MARGIN_BOTTOM - cb_h) // 2
        cb_y2 = cb_y1 + cb_h
        for py in range(cb_y1, cb_y2):
            ratio = 1.0 - (py - cb_y1) / max(1, cb_h - 1)
            H = int(35 + ratio * 40)
            S = int(100 + ratio * 155)
            V = int(240 - ratio * 90)
            bgr_c = cv2.cvtColor(np.uint8([[[H, S, V]]]), cv2.COLOR_HSV2BGR)[0][0]
            draw.line([(cb_x1, py), (cb_x2, py)], fill=(int(bgr_c[2]), int(bgr_c[1]), int(bgr_c[0])), width=1)
        draw.rectangle([cb_x1, cb_y1, cb_x2, cb_y2], outline=(60, 60, 60), width=LINE_THIN)

        fmt_str = "{:.4f}" if metric in HIGH_PRECISION_METRICS else "{:.2f}"
        for tick_r, tick_y in [(1.0, cb_y1), (0.5, (cb_y1 + cb_y2) // 2), (0.0, cb_y2)]:
            t_val = min_v + tick_r * range_v
            t_txt = fmt_str.format(t_val)
            tb = draw.textbbox((0, 0), t_txt, font=font_val)
            draw.text((cb_x2 + 10 * HD_SCALE // 4, tick_y - (tb[3] - tb[1]) // 2), t_txt, fill=(0, 0, 0), font=font_val)

        prefix = f"{base_name}_" if base_name else ""
        out_path = os.path.join(output_dir, f"{prefix}{metric}.png")
        pil_img.save(out_path, dpi=(300, 300))
        heatmap_paths[metric] = (out_path, min_v, max_v)

    progress_callback(100, "热力图渲染完成！")
    return heatmap_paths


# ==============================================================================
# 3. 时序动力学分析 (Time-Series Kinetics & AUC) + 出版级图表渲染 + 矢量导出
# ==============================================================================

def _natural_variety_key(v_name):
    """自然排序键：含 CK 的对照组排在最右侧；其余优先按数字升序，其次按字母序"""
    s = str(v_name).strip()
    is_ck = 1 if 'ck' in s.lower() else 0
    parts = [int(p) if p.isdigit() else p.lower() for p in re.split(r'(\d+)', s) if p]
    norm_parts = [(0, p) if isinstance(p, int) else (1, p) for p in parts]
    return (is_ck, norm_parts, s)


def _natural_plot_id_key(pid):
    s = str(pid).strip()
    if '-' in s:
        p = s.split('-', 1)
        try:
            return (int(p[0]), int(p[1]), s)
        except ValueError:
            pass
    return (999999, 999999, s)


def _read_tabular_file(fpath):
    if fpath.lower().endswith('.csv'):
        for enc in ('utf-8-sig', 'gbk', 'utf-8'):
            try:
                return pd.read_csv(fpath, encoding=enc)
            except Exception:
                continue
        return pd.read_csv(fpath)
    return pd.read_excel(fpath)


def _parse_planting_map(map_path, plot_origin='bottom_left'):
    """智能解析田间种植图：同时支持长表(Plot_ID + Variety)与二维田间矩阵排布表"""
    df = _read_tabular_file(map_path)
    cols_lower = {str(c).strip().lower(): c for c in df.columns}

    plot_col = next((cols_lower[k] for k in cols_lower if k in ('plot_id', 'plot', '小区号', '小区编号', 'id')), None)
    var_col = next((cols_lower[k] for k in cols_lower if k in ('variety', 'cultivar', 'genotype', '品种', '品种名称', '品系', '材料')), None)

    mapping_dict = {}
    if plot_col is not None and var_col is not None:
        for _, row in df.iterrows():
            pid = str(row[plot_col]).strip()
            var = str(row[var_col]).strip()
            if pid and var and pid.lower() != 'nan' and var.lower() != 'nan':
                mapping_dict[pid] = var
        if mapping_dict:
            return mapping_dict

    # 尝试作为二维空间矩阵解析（第一行或第一列可能为行列号）
    df_raw = pd.read_csv(map_path, header=None) if map_path.lower().endswith('.csv') else pd.read_excel(map_path, header=None)
    df_raw = df_raw.dropna(how='all').dropna(axis=1, how='all')
    mat = df_raw.values
    nrows, ncols = mat.shape
    if nrows == 0 or ncols == 0:
        raise ValueError("种植图文件为空，无法解析小区与品种对应关系！")

    # 检测首行/首列是否为纯数字坐标表头
    r_start = 1 if nrows > 1 and all(str(mat[0, c]).strip().isdigit() for c in range(1, ncols) if pd.notna(mat[0, c])) else 0
    c_start = 1 if ncols > 1 and all(str(mat[r, 0]).strip().isdigit() for r in range(r_start, nrows) if pd.notna(mat[r, 0])) else 0

    data_rows = nrows - r_start
    for r in range(r_start, nrows):
        r_idx = (r - r_start)
        plot_row_num = (r_idx + 1) if plot_origin == 'top_left' else (data_rows - r_idx)
        for c in range(c_start, ncols):
            val = mat[r, c]
            if pd.notna(val):
                v_str = str(val).strip()
                if v_str and v_str.lower() != 'nan':
                    plot_col_num = (c - c_start) + 1
                    mapping_dict[f"{plot_row_num}-{plot_col_num}"] = v_str
    return mapping_dict


def _extract_stage_metric_series(stage_path, base_metric):
    """从单时期表型汇总表中精确提取指定基础指标的 {Plot_ID: float_val}"""
    df = _read_tabular_file(stage_path)
    cols_map = {str(c).strip().lower(): c for c in df.columns}
    plot_col = next((cols_map[k] for k in cols_map if k in ('plot_id', 'plot', '小区号', '小区编号')), df.columns[0])

    # 匹配目标列（精确匹配、忽略大小写，并兼容旧表中的 EVI <-> EVI2）
    target_col = cols_map.get(base_metric.lower(), None)
    if target_col is None and base_metric.upper() == 'EVI2':
        target_col = cols_map.get('evi', None)
    elif target_col is None and base_metric.upper() == 'EVI':
        target_col = cols_map.get('evi2', None)
    if target_col is None:
        return {}

    out = {}
    for _, row in df.iterrows():
        pid = str(row[plot_col]).strip()
        val = pd.to_numeric(row[target_col], errors='coerce')
        if pid and pid.lower() != 'nan' and pd.notna(val):
            out[pid] = float(val)
    return out


def _configure_matplotlib_fonts(lang='CN'):
    if lang == 'CN':
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans', 'Arial']
    else:
        plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False


def _save_fig_with_vector_sidecars(fig, png_path):
    """保存 300 DPI PNG 主图及同名的 .svg / .pdf 矢量侧车文件至缓存目录"""
    fig.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
    stem = os.path.splitext(png_path)[0]
    fig.savefig(stem + '.svg', bbox_inches='tight', facecolor='white')
    fig.savefig(stem + '.pdf', bbox_inches='tight', facecolor='white')


def _compute_auto_scale_exponent(values):
    """根据数值量级自动计算 10^exp 科学缩放因子，避免纵轴出现 0.0002 等过长小数"""
    arr = np.abs(np.asarray(values, dtype=float))
    arr = arr[np.isfinite(arr) & (arr > 0)]
    if arr.size == 0:
        return 0
    max_v = float(np.max(arr))
    if max_v < 0.005:
        return -3
    if max_v < 0.05:
        return -2
    return 0


def _render_growth_curve_chart(code, base_metric, stage_list, stage_days, variety_order, variety_plot_data,
                               out_png_path, lang='CN'):
    """绘制多品种时序生长演化折线图（含均值±SD误差棒）"""
    _configure_matplotlib_fonts(lang)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    cmap = plt.cm.get_cmap('tab20', max(10, len(variety_order)))

    x_vals = np.array([stage_days[st] for st in stage_list], dtype=float)
    x_labels = [f"{st if lang == 'CN' else STAGE_NAME_EN[st]}\n({int(round(stage_days[st]))}d)" for st in stage_list]

    for idx, var in enumerate(variety_order):
        means, sds, xs = [], [], []
        for st in stage_list:
            vals = variety_plot_data.get(var, {}).get(st, [])
            if vals:
                xs.append(stage_days[st])
                means.append(float(np.mean(vals)))
                sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        if not xs:
            continue
        is_ck = 'ck' in str(var).lower()
        color = '#D32F2F' if is_ck else cmap(idx % 20)
        lw = 2.4 if is_ck else 1.5
        ls = '--' if is_ck else '-'
        marker = 'D' if is_ck else 'o'
        ax.errorbar(xs, means, yerr=sds, label=str(var), color=color, linewidth=lw, linestyle=ls,
                    marker=marker, markersize=5, capsize=3, alpha=0.92 if is_ck else 0.8)

    ax.set_xticks(x_vals)
    ax.set_xticklabels(x_labels, fontsize=10)
    ax.set_xlabel("生育期与累积天数" if lang == 'CN' else "Growth Stage & Cumulative Days", fontsize=11, fontweight='bold')
    ax.set_ylabel(base_metric, fontsize=11, fontweight='bold')
    title_txt = f"{base_metric} 多品种时序动态曲线 ({code})" if lang == 'CN' else f"{base_metric} Multi-Variety Time-Series Trajectory ({code})"
    ax.set_title(title_txt, fontsize=13, fontweight='bold', pad=12)
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    ncol = 2 if len(variety_order) > 12 else 1
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', frameon=False, fontsize=8.5, ncol=ncol,
              title="品种" if lang == 'CN' else "Variety")
    fig.tight_layout()
    _save_fig_with_vector_sidecars(fig, out_png_path)
    plt.close(fig)


def _draw_bar_subplot(ax, code, variety_order, plot_values_by_var, s_st, e_st, dt_days, lang='CN'):
    """在指定 Axes 上绘制 new_figure.py 风格的误差棒柱状图 + 散点分布 + CK 红色高亮"""
    means, sds, raw_lists = [], [], []
    for var in variety_order:
        vals = [v for v in plot_values_by_var.get(var, []) if np.isfinite(v)]
        raw_lists.append(vals)
        if vals:
            means.append(float(np.mean(vals)))
            sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        else:
            means.append(0.0)
            sds.append(0.0)

    all_flat = [v for sub in raw_lists for v in sub] + [m + s for m, s in zip(means, sds)] + [m - s for m, s in zip(means, sds)]
    exp = _compute_auto_scale_exponent(all_flat)
    scale = 10.0 ** (-exp)

    means_s = np.array(means) * scale
    sds_s = np.array(sds) * scale
    x_pos = np.arange(len(variety_order))

    colors = ['#E57373' if 'ck' in str(v).lower() else '#66BB6A' for v in variety_order]
    edge_colors = ['#B71C1C' if 'ck' in str(v).lower() else '#2E7D32' for v in variety_order]

    ax.bar(x_pos, means_s, yerr=sds_s, width=0.62, color=colors, edgecolor=edge_colors,
           linewidth=1.0, capsize=3.5, error_kw={'ecolor': '#333333', 'elinewidth': 1.1}, alpha=0.88, zorder=2)

    rng = np.random.default_rng(42)
    for idx, vals in enumerate(raw_lists):
        if vals:
            jitter = rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(np.full(len(vals), x_pos[idx]) + jitter, np.array(vals) * scale,
                       color='#263238', s=18, alpha=0.68, zorder=3)

    ax.axhline(0, color='#666666', linewidth=0.8, zorder=1)
    valid_means = [m for m, r in zip(means_s, raw_lists) if r]
    grand_mean_s = float(np.mean(valid_means)) if valid_means else 0.0
    grand_mean_raw = grand_mean_s / scale
    ax.axhline(grand_mean_s, color='#1976D2', linestyle='--', linewidth=1.4, zorder=4)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(v) for v in variety_order], rotation=40 if len(variety_order) > 10 else 0,
                       ha='right' if len(variety_order) > 10 else 'center', fontsize=9.5)
    for tick_lbl, var in zip(ax.get_xticklabels(), variety_order):
        if 'ck' in str(var).lower():
            tick_lbl.set_color('#C62828')
            tick_lbl.set_fontweight('bold')

    # 自动预留顶部/底部空间，避免图例和误差棒重叠
    y_vals_scaled = [v * scale for v in all_flat if np.isfinite(v)]
    if y_vals_scaled:
        y_min, y_max = min(0.0, min(y_vals_scaled)), max(0.0, max(y_vals_scaled))
        span = y_max - y_min if y_max > y_min else 1.0
        pad_top = span * 0.22
        pad_bot = span * 0.12 if y_min < 0 else 0.0
        ax.set_ylim(y_min - pad_bot, y_max + pad_top)

    exp_str = f" (×10^{exp})" if exp != 0 else ""
    unit_hint = "·d" if code.startswith("AUC_") else "/d"
    ax.set_ylabel(f"{code}{exp_str}", fontsize=10.5, fontweight='bold')

    s_disp = s_st if lang == 'CN' else STAGE_NAME_EN[s_st]
    e_disp = e_st if lang == 'CN' else STAGE_NAME_EN[e_st]
    ax.set_title(f"{code}  [{s_disp} → {e_disp}, Δt={dt_days:g}d]", fontsize=11.5, fontweight='bold', pad=8)
    ax.grid(axis='y', linestyle='--', alpha=0.35, zorder=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # 右上角放置平均值虚线图例与 Mean 说明
    from matplotlib.lines import Line2D
    mean_lbl = f"Mean = {grand_mean_raw:.4g} ({unit_hint})"
    legend_handles = [Line2D([0], [0], color='#1976D2', linestyle='--', linewidth=1.4, label=mean_lbl)]
    ax.legend(handles=legend_handles, loc='upper right', frameon=True, facecolor='white',
              edgecolor='#CCCCCC', framealpha=0.88, fontsize=8.5)


def run_batch_kinetics_analysis(selected_kinetics, stage_ranges, stage_paths, map_path, params,
                                output_dir, cache_dir, lang='CN', progress_callback=None):
    """
    执行第3步时序动力学批量解算：
      1) 解析种植图与各时期表型汇总表
      2) 计算所有勾选的 V_VI (速率) 与 AUC_VI (曲线下面积)
      3) 在 output_dir 按指标类别（V / AUC）与起止生育期生成独立的 Excel 汇总表（仅保留时序结果，不含单时期列及标准差列）：
         - 速率类：V_Plot_{时期1}_{时期2}.xlsx 与 V_Variety_{时期1}_{时期2}.xlsx
         - AUC类：AUC_Plot_{开始时期}_{结束时期}.xlsx 与 AUC_Variety_{开始时期}_{结束时期}.xlsx
         （时期名称随界面中英文语言自动切换）
      4) 在 cache_dir 生成 300 DPI 生长曲线图与误差棒柱状图（含侧车矢量 .svg/.pdf），不自动写入 output_dir
    """
    def _prog(val, msg):
        if progress_callback:
            progress_callback(val, msg)

    _prog(5, "正在解析田间种植图..." if lang == 'CN' else "Parsing planting map...")
    plot_origin = params.get('PLOT_ORIGIN', 'bottom_left')
    plot_to_variety = _parse_planting_map(map_path, plot_origin=plot_origin)

    _prog(15, "正在读取各时期表型汇总表..." if lang == 'CN' else "Loading single-stage summary sheets...")
    # 提取每个指标在各时期的小区值：{base_metric: {stage: {plot_id: val}}}
    base_metrics_needed = sorted(set(c.split('_', 1)[1] for c in selected_kinetics if '_' in c))
    stage_metric_data = {bm: {} for bm in base_metrics_needed}

    for st, spath in stage_paths.items():
        if not spath or not os.path.exists(spath):
            continue
        for bm in base_metrics_needed:
            series = _extract_stage_metric_series(spath, bm)
            if series:
                stage_metric_data[bm][st] = series

    # 收集所有涉及的小区号（以种植图与表型表的交集或表型表并集为准）
    all_plots = set()
    for bm_dict in stage_metric_data.values():
        for st_dict in bm_dict.values():
            all_plots.update(st_dict.keys())
    if plot_to_variety:
        matched = [p for p in all_plots if p in plot_to_variety]
        if matched:
            all_plots = matched
    sorted_plots = sorted(all_plots, key=_natural_plot_id_key)
    if not sorted_plots:
        raise ValueError("未能从导入的表型汇总表与种植图中匹配到任何有效小区数据！")

    _prog(35, "正在计算时序速率 (V_VI) 与曲线下面积 (AUC)..." if lang == 'CN' else "Computing V_VI rates & AUC integrals...")
    plot_rows = []
    # 记录每个指标的品种级数据：{code: {var: [vals...]}}
    kinetics_by_var = {code: {} for code in selected_kinetics}

    for pid in sorted_plots:
        var = plot_to_variety.get(pid, "Unknown")
        row_d = {'Plot_ID': pid, 'Variety': var}

        # 仅计算并写入勾选的时序指标（不再写入各单时期原始提取列）
        for code in selected_kinetics:
            prefix, bm = code.split('_', 1)
            s_st, e_st = stage_ranges.get(code, KINETICS_DEFAULT_STAGES.get(code, ('拔节期', '灌浆期')))
            i_s, i_e = ALL_STAGES_ORDER.index(s_st), ALL_STAGES_ORDER.index(e_st)

            val_res = np.nan
            if prefix == 'V':
                v_s = stage_metric_data.get(bm, {}).get(s_st, {}).get(pid, np.nan)
                v_e = stage_metric_data.get(bm, {}).get(e_st, {}).get(pid, np.nan)
                dt = compute_stage_delta_days(s_st, e_st, params)
                if np.isfinite(v_s) and np.isfinite(v_e) and dt > 0:
                    val_res = (v_e - v_s) / dt
            elif prefix == 'AUC':
                sub_stages = [st for st in ALL_STAGES_ORDER[i_s:i_e + 1]
                              if st in stage_metric_data.get(bm, {}) and pid in stage_metric_data[bm][st]]
                if len(sub_stages) >= 2:
                    xs = [0.0]
                    for k in range(1, len(sub_stages)):
                        xs.append(xs[-1] + compute_stage_delta_days(sub_stages[k - 1], sub_stages[k], params))
                    ys = [stage_metric_data[bm][st][pid] for st in sub_stages]
                    val_res = float(np.trapz(ys, xs))

            if np.isfinite(val_res):
                row_d[code] = round(float(val_res), 5)
                kinetics_by_var[code].setdefault(var, []).append(float(val_res))
            else:
                row_d[code] = np.nan

        plot_rows.append(row_d)

    full_plot_df = pd.DataFrame(plot_rows)
    os.makedirs(output_dir, exist_ok=True)

    # 按 (类别 V/AUC, 起始生育期, 终止生育期) 分组保存独立的 Plot 级与 Variety 级 Excel（仅保留时序指标列）
    grouped_kinetics = {}
    for code in selected_kinetics:
        prefix = code.split('_', 1)[0]
        s_st, e_st = stage_ranges.get(code, KINETICS_DEFAULT_STAGES.get(code, ('拔节期', '灌浆期')))
        grouped_kinetics.setdefault((prefix, s_st, e_st), []).append(code)

    _prog(55, "正在汇总并保存时序结果 Excel..." if lang == 'CN' else "Aggregating & saving time-series Excel files...")
    varieties_sorted = sorted(set(r['Variety'] for r in plot_rows), key=_natural_variety_key)
    plot_xlsx_paths = []
    variety_xlsx_paths = []

    for (prefix, s_st, e_st), group_codes in grouped_kinetics.items():
        s_disp = s_st if lang == 'CN' else STAGE_NAME_EN.get(s_st, s_st)
        e_disp = e_st if lang == 'CN' else STAGE_NAME_EN.get(e_st, e_st)

        # 1) 小区级时序汇总表（仅保留 Plot_ID、Variety 及该组时序指标）
        sub_plot_df = full_plot_df[['Plot_ID', 'Variety'] + group_codes].copy()
        plot_xlsx_path = os.path.join(output_dir, f"{prefix}_Plot_{s_disp}_{e_disp}.xlsx")
        sub_plot_df.to_excel(plot_xlsx_path, index=False)
        plot_xlsx_paths.append(plot_xlsx_path)

        # 2) 品种级时序汇总表（仅保留 Variety、Replicates_n、Plot_IDs 及该组时序指标均值 Mean，不含 SD）
        variety_rows = []
        for var in varieties_sorted:
            sub_df = sub_plot_df[sub_plot_df['Variety'] == var]
            v_row = {
                'Variety': var,
                'Replicates_n': int(len(sub_df)),
                'Plot_IDs': ", ".join(sub_df['Plot_ID'].astype(str).tolist())
            }
            for code in group_codes:
                vals = pd.to_numeric(sub_df[code], errors='coerce').dropna()
                v_row[f"{code}_Mean"] = round(float(vals.mean()), 5) if len(vals) > 0 else np.nan
            variety_rows.append(v_row)

        variety_df = pd.DataFrame(variety_rows)
        variety_xlsx_path = os.path.join(output_dir, f"{prefix}_Variety_{s_disp}_{e_disp}.xlsx")
        variety_df.to_excel(variety_xlsx_path, index=False)
        variety_xlsx_paths.append(variety_xlsx_path)

    _prog(70, "正在渲染多品种生长曲线与误差棒柱状图..." if lang == 'CN' else "Rendering growth curves & error-bar charts...")
    os.makedirs(cache_dir, exist_ok=True)
    chart_paths = []
    rendered_curve_bases = set()

    for idx, code in enumerate(selected_kinetics):
        _, bm = code.split('_', 1)
        s_st, e_st = stage_ranges.get(code, KINETICS_DEFAULT_STAGES.get(code, ('拔节期', '灌浆期')))
        dt_days = compute_stage_delta_days(s_st, e_st, params)

        # 1) 生长曲线图（按基础指标去重，涵盖所有已导入时期的演化点）
        if bm not in rendered_curve_bases:
            avail_stages = [st for st in ALL_STAGES_ORDER if st in stage_metric_data.get(bm, {})]
            if len(avail_stages) >= 2:
                stage_days = {avail_stages[0]: 0.0}
                for k in range(1, len(avail_stages)):
                    stage_days[avail_stages[k]] = stage_days[avail_stages[k - 1]] + compute_stage_delta_days(
                        avail_stages[k - 1], avail_stages[k], params)
                var_stage_vals = {v: {} for v in varieties_sorted}
                for pid in sorted_plots:
                    v = plot_to_variety.get(pid, "Unknown")
                    for st in avail_stages:
                        if pid in stage_metric_data[bm][st]:
                            var_stage_vals[v].setdefault(st, []).append(stage_metric_data[bm][st][pid])
                curve_png = os.path.join(cache_dir, f"Kinetics_Curve_{bm}.png")
                _render_growth_curve_chart(code, bm, avail_stages, stage_days, varieties_sorted, var_stage_vals, curve_png, lang=lang)
                chart_paths.append(curve_png)
                rendered_curve_bases.add(bm)

        # 2) new_figure 风格单指标误差棒+散点柱状图
        bar_png = os.path.join(cache_dir, f"Kinetics_Bar_{code}.png")
        _configure_matplotlib_fonts(lang)
        fig_w = max(8.5, len(varieties_sorted) * 0.45 + 2.0)
        fig, ax = plt.subplots(figsize=(fig_w, 4.8))
        _draw_bar_subplot(ax, code, varieties_sorted, kinetics_by_var[code], s_st, e_st, dt_days, lang=lang)
        fig.tight_layout()
        _save_fig_with_vector_sidecars(fig, bar_png)
        plt.close(fig)
        chart_paths.append(bar_png)
        _prog(70 + int((idx + 1) / max(1, len(selected_kinetics)) * 20), f"渲染图表: {code}")

    # 3) 当勾选 2~4 个指标时，自动拼接发表级多子图组合柱状图
    if 2 <= len(selected_kinetics) <= 4:
        _configure_matplotlib_fonts(lang)
        n_sub = len(selected_kinetics)
        ncols = 2 if n_sub == 4 else 1
        nrows = 2 if n_sub == 4 else n_sub
        fig_w = max(9.0, len(varieties_sorted) * 0.42 + 2.0) * (1.55 if ncols == 2 else 1.0)
        fig_h = 4.2 * nrows
        fig, axes = plt.subplots(nrows, ncols, figsize=(fig_w, fig_h))
        axes_flat = np.atleast_1d(axes).ravel()
        for idx, code in enumerate(selected_kinetics):
            s_st, e_st = stage_ranges.get(code, KINETICS_DEFAULT_STAGES.get(code, ('拔节期', '灌浆期')))
            dt_days = compute_stage_delta_days(s_st, e_st, params)
            _draw_bar_subplot(axes_flat[idx], code, varieties_sorted, kinetics_by_var[code], s_st, e_st, dt_days, lang=lang)
        fig.tight_layout(pad=2.0)
        comb_png = os.path.join(cache_dir, "Kinetics_Combined_Bar.png")
        _save_fig_with_vector_sidecars(fig, comb_png)
        plt.close(fig)
        chart_paths.append(comb_png)

    _prog(100, "时序动力学分析完成！" if lang == 'CN' else "Time-series kinetics analysis complete!")
    return plot_xlsx_paths, variety_xlsx_paths, chart_paths


def _write_dib_wrapped_emf(png_path, emf_path):
    """
    纯 Python 生成标准 Windows Enhanced Metafile (.emf)：
    当系统未安装 Inkscape / LibreOffice 时，将 300 DPI 位图封装为标准 EMR_HEADER + EMR_STRETCHDIBITS + EMR_EOF，
    可直接被 Microsoft Word / PowerPoint / WPS 原生插入识别。
    """
    img = Image.open(png_path).convert('RGB')
    w, h = img.size
    # Windows DIB (BI_RGB 24-bit, bottom-up BGR, 每行4字节对齐)
    rgb_arr = np.array(img, dtype=np.uint8)
    bgr_arr = rgb_arr[:, :, ::-1]
    bgr_bottom_up = np.ascontiguousarray(bgr_arr[::-1, :, :])
    row_bytes = w * 3
    pad_bytes = (4 - (row_bytes % 4)) % 4
    if pad_bytes:
        raw_rows = np.hstack([bgr_bottom_up.reshape(h, row_bytes), np.zeros((h, pad_bytes), dtype=np.uint8)])
        bits = raw_rows.tobytes()
    else:
        bits = bgr_bottom_up.tobytes()

    bmi_header = struct.pack('<IiiHHIIiiII', 40, w, h, 1, 24, 0, len(bits), 11811, 11811, 0, 0)

    # EMR_STRETCHDIBITS (type=81)
    off_bmi = 80
    off_bits = off_bmi + len(bmi_header)
    rec_body = struct.pack(
        '<iiiiiiiiiiIIIIIIii',
        0, 0, w - 1, h - 1,          # rclBounds
        0, 0,                        # xDest, yDest
        0, 0, w, h,                  # xSrc, ySrc, cxSrc, cySrc
        off_bmi, len(bmi_header),    # offBmiSrc, cbBmiSrc
        off_bits, len(bits),         # offBitsSrc, cbBitsSrc
        0, 0x00CC0020,               # iUsageSrc (DIB_RGB_COLORS=0), dwRop (SRCCOPY)
        w, h                         # cxDest, cyDest
    )
    stretch_size = 8 + len(rec_body) + len(bmi_header) + len(bits)
    pad_rec = (4 - (stretch_size % 4)) % 4
    stretch_size_aligned = stretch_size + pad_rec
    stretch_rec = struct.pack('<II', 81, stretch_size_aligned) + rec_body + bmi_header + bits + (b'\x00' * pad_rec)

    # EMR_EOF (type=14, size=20)
    eof_rec = struct.pack('<IIIII', 14, 20, 0, 16, 20)

    # EMR_HEADER (type=1, size=108)
    header_size = 108
    total_bytes = header_size + len(stretch_rec) + len(eof_rec)
    w_mm = max(1, int(round(w * 25.4 / 300.0)))
    h_mm = max(1, int(round(h * 25.4 / 300.0)))
    w_hm, h_hm = w_mm * 100, h_mm * 100
    emr_header = struct.pack(
        '<IIiiiiiiiiIIIIIIIIHHIIiiiiii',
        1, header_size,
        0, 0, w - 1, h - 1,          # rclBounds
        0, 0, w_hm, h_hm,            # rclFrame (0.01 mm)
        0x464D4520,                  # dSignature (' EMF')
        0x00010000,                  # nVersion
        total_bytes,                 # nBytes
        3,                           # nRecords
        0, 0, 0, 0,                  # nHandles, sReserved, nDescription, offDescription
        0,                           # nPalEntries
        w, h,                        # szlDevice (pixels)
        w_mm, h_mm,                  # szlMillimeters
        0, 0, 0,                     # cbPixelFormat, offPixelFormat, bOpenGL
        w_hm * 10, h_hm * 10         # szlMicrometers
    )
    # 补齐到 108 字节（若 struct 打包不足则填充，标准 EMR_HEADER 为 108 字节）
    if len(emr_header) < header_size:
        emr_header += b'\x00' * (header_size - len(emr_header))
    else:
        emr_header = emr_header[:header_size]

    with open(emf_path, 'wb') as f:
        f.write(emr_header)
        f.write(stretch_rec)
        f.write(eof_rec)


def export_image_to_format(src_path, save_dir, fmt='png'):
    """
    将图层列表中的图像导出为指定格式：png / tif (300 DPI) / svg / pdf / emf (矢量图元)
    若缓存目录中存在同名 .svg / .pdf 矢量侧车文件，优先直接导出纯矢量！
    """
    if not src_path or not os.path.exists(src_path):
        raise FileNotFoundError(f"源文件不存在: {src_path}")

    os.makedirs(save_dir, exist_ok=True)
    fmt = fmt.lower().strip('.')
    stem = os.path.splitext(os.path.basename(src_path))[0]
    src_stem = os.path.splitext(src_path)[0]
    sidecar_svg = src_stem + '.svg'
    sidecar_pdf = src_stem + '.pdf'
    out_path = os.path.join(save_dir, f"{stem}.{fmt}")

    if fmt == 'png':
        shutil.copy2(src_path, out_path)
        return out_path

    if fmt in ('tif', 'tiff'):
        with Image.open(src_path) as im:
            im.save(out_path, format='TIFF', compression='tiff_lzw', dpi=(300, 300))
        return out_path

    if fmt == 'svg':
        if os.path.exists(sidecar_svg):
            shutil.copy2(sidecar_svg, out_path)
            return out_path
        # 位图（如热力图/Overlay）封装为 300 DPI SVG
        img = Image.open(src_path)
        w, h = img.size
        fig = plt.figure(figsize=(w / 300.0, h / 300.0), dpi=300)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(img)
        ax.axis('off')
        fig.savefig(out_path, format='svg')
        plt.close(fig)
        return out_path

    if fmt == 'pdf':
        if os.path.exists(sidecar_pdf):
            shutil.copy2(sidecar_pdf, out_path)
            return out_path
        with Image.open(src_path) as im:
            im.convert('RGB').save(out_path, format='PDF', resolution=300.0)
        return out_path

    if fmt == 'emf':
        # 优先使用 Inkscape 或 LibreOffice 将纯矢量 SVG 转为真矢量 EMF
        if os.path.exists(sidecar_svg):
            inkscape_bin = shutil.which('inkscape')
            if inkscape_bin:
                try:
                    subprocess.run([inkscape_bin, sidecar_svg, f"--export-filename={out_path}"],
                                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
                    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                        return out_path
                except Exception:
                    pass
            lo_bin = shutil.which('libreoffice') or shutil.which('soffice')
            if lo_bin:
                try:
                    with tempfile.TemporaryDirectory(prefix="lo_emf_") as lo_prof:
                        subprocess.run(
                            [lo_bin, f"-env:UserInstallation=file://{lo_prof}",
                             "--headless", "--convert-to", "emf", "--outdir", save_dir, sidecar_svg],
                            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45
                        )
                    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
                        return out_path
                except Exception:
                    pass
        # 兜底：纯 Python 生成标准 300 DPI Windows EMF 图元文件
        _write_dib_wrapped_emf(src_path, out_path)
        return out_path

    raise ValueError(f"不支持的导出格式: {fmt}")


# ==============================================================================
# 预处理工具引擎：1) 流式 LAS -> CHM  2) 多源波段融合  3) 一步式旋转多边形 ROI 裁剪
# ==============================================================================
def _read_las_header_basic(las_path):
    with open(las_path, 'rb') as f:
        hdr = f.read(375)
    vmaj, vmin = struct.unpack('<BB', hdr[24:26])
    off_pts = struct.unpack('<I', hdr[96:100])[0]
    pt_len = struct.unpack('<H', hdr[105:107])[0]
    n_pts = struct.unpack('<I', hdr[107:111])[0]
    sx, sy, sz = struct.unpack('<ddd', hdr[131:155])
    ox, oy, oz = struct.unpack('<ddd', hdr[155:179])
    xmax, xmin, ymax, ymin, zmax, zmin = struct.unpack('<dddddd', hdr[179:227])
    if vmaj == 1 and vmin >= 4 and len(hdr) >= 255:
        n14 = struct.unpack('<Q', hdr[247:255])[0]
        if n14 > 0:
            n_pts = n14
    return off_pts, pt_len, n_pts, sx, sy, sz, ox, oy, oz, (xmin, ymin, xmax, ymax)


def _grid_percentile_rc_fast(r, c, z, nrows, ncols, q=95.0, min_pts=1):
    valid = (r >= 0) & (r < nrows) & (c >= 0) & (c < ncols)
    if not np.any(valid):
        return np.full((nrows, ncols), np.nan, dtype=np.float32)
    r, c, z = r[valid].astype(np.int64), c[valid].astype(np.int64), z[valid]
    cell_id = r * ncols + c
    order = np.lexsort((z, cell_id))
    cid_s = cell_id[order]
    z_s = z[order]
    uniq_cids, start_idx, counts = np.unique(cid_s, return_index=True, return_counts=True)
    keep = counts >= min_pts
    uniq_cids, start_idx, counts = uniq_cids[keep], start_idx[keep], counts[keep]
    grid = np.full((nrows, ncols), np.nan, dtype=np.float32)
    if uniq_cids.size == 0:
        return grid
    pos = np.floor((q / 100.0) * (counts - 1)).astype(np.int64)
    grid[uniq_cids // ncols, uniq_cids % ncols] = z_s[start_idx + pos].astype(np.float32)
    return grid


def _norm_gauss_interp_2d(val_grid, mask_bool, sigma_px):
    w = mask_bool.astype(np.float32)
    v = np.where(mask_bool, val_grid, 0.0).astype(np.float32)
    num = cv2.GaussianBlur(v, (0, 0), sigmaX=sigma_px, sigmaY=sigma_px, borderType=cv2.BORDER_REPLICATE)
    den = cv2.GaussianBlur(w, (0, 0), sigmaX=sigma_px, sigmaY=sigma_px, borderType=cv2.BORDER_REPLICATE)
    out = np.full_like(v, np.nan, dtype=np.float32)
    ok = den > 1e-5
    out[ok] = num[ok] / den[ok]
    return out


def _infer_utm_epsg_from_lonlat(lon, lat):
    zone = int(math.floor((lon + 180.0) / 6.0)) + 1
    zone = max(1, min(60, zone))
    return f"EPSG:{32600 + zone if lat >= 0 else 32700 + zone}"


def generate_chm_from_las_streaming(las_path, out_chm_path, roi_utm_bounds=None, pad=12.0, res=0.05,
                                    crs='EPSG:32650', progress_callback=None):
    """
    内存安全分条带流式点云 LAS -> CHM (0.05 m) 生成器（无需 LiDAR360，可处理 >8 GB / 2.5 亿点大文件）：
      1) 粗采样剔除飞点/地下噪点
      2) 按 Y 条带分桶流式构建 0.05 m P95 DSM 与 0.50 m P2 裸土 DEM（11×11 形态学腐蚀 + 归一化高斯平滑）
      3) 输出 CHM = clip(DSM - DEM, 0.0, 2.0) 为 LZW 分块 float32 GeoTIFF
    """
    import gc
    import tempfile
    from rasterio.transform import from_origin

    def _prog(pct, msg):
        if progress_callback:
            progress_callback(int(pct), msg)

    off_pts, pt_len, n_pts, sx, sy, sz, ox, oy, oz, las_b = _read_las_header_basic(las_path)
    rx0, ry0, rx1, ry1 = roi_utm_bounds if roi_utm_bounds is not None else las_b
    c_res = 0.50
    x_min = float(np.floor((rx0 - pad) / c_res) * c_res)
    x_max = float(np.ceil((rx1 + pad) / c_res) * c_res)
    y_min = float(np.floor((ry0 - pad) / c_res) * c_res)
    y_max = float(np.ceil((ry1 + pad) / c_res) * c_res)

    c_cols = max(1, int(round((x_max - x_min) / c_res)))
    c_rows = max(1, int(round((y_max - y_min) / c_res)))
    ncols = c_cols * 10
    nrows = c_rows * 10

    ix_min = int(np.floor((x_min - ox) / sx))
    ix_max = int(np.ceil((x_max - ox) / sx))
    iy_min = int(np.floor((y_min - oy) / sy))
    iy_max = int(np.ceil((y_max - oy) / sy))

    dt = np.dtype([('x', '<i4'), ('y', '<i4'), ('z', '<i4'), ('pad', f'V{pt_len - 12}')])
    mm = np.memmap(las_path, dtype=dt, mode='r', offset=off_pts, shape=(n_pts,))

    _prog(5, "正在采样点云高程分布以剔除异常飞点...")
    chunk_pts = 10_000_000
    stride = max(1, min(50, n_pts // 200_000))
    z_samp = []
    for start in range(0, n_pts, chunk_pts):
        end = min(start + chunk_pts, n_pts)
        ch = mm[start:end:stride]
        cx, cy = ch['x'], ch['y']
        m = (cx >= ix_min) & (cx <= ix_max) & (cy >= iy_min) & (cy <= iy_max)
        if np.any(m):
            z_samp.append(ch['z'][m].astype(np.float64) * sz + oz)
    if not z_samp:
        del mm
        raise RuntimeError("点云与 RGB 影像空间范围无重叠，请检查坐标系是否为同一 UTM 带！")
    z_all_s = np.concatenate(z_samp)
    z_lo, z_hi = np.percentile(z_all_s, [0.5, 99.5])
    z_keep_min, z_keep_max = float(z_lo - 0.4), float(z_hi + 1.2)
    del z_samp, z_all_s

    strip_fine_rows = 500
    n_strips = int(np.ceil(nrows / float(strip_fine_rows)))
    tmp_dir = tempfile.mkdtemp(prefix='pp_las_chm_')
    strip_paths = [os.path.join(tmp_dir, f's_{si:03d}.bin') for si in range(n_strips)]
    rec_dt = np.dtype([('r', '<u2'), ('c', '<u2'), ('z', '<f4')])

    try:
        strip_files = [open(sp, 'wb') for sp in strip_paths]
        try:
            for ci, start in enumerate(range(0, n_pts, chunk_pts)):
                end = min(start + chunk_pts, n_pts)
                ch = mm[start:end]
                cx, cy = ch['x'], ch['y']
                m = (cx >= ix_min) & (cx <= ix_max) & (cy >= iy_min) & (cy <= iy_max)
                if not np.any(m):
                    continue
                zs = ch['z'][m].astype(np.float64) * sz + oz
                mz = (zs >= z_keep_min) & (zs <= z_keep_max)
                if not np.any(mz):
                    continue
                xs = cx[m][mz].astype(np.float64) * sx + ox
                ys = cy[m][mz].astype(np.float64) * sy + oy
                zs = zs[mz].astype(np.float32)

                r_fine = np.floor((y_max - ys) / res).astype(np.int64)
                c_fine = np.floor((xs - x_min) / res).astype(np.int64)
                in_g = (r_fine >= 0) & (r_fine < nrows) & (c_fine >= 0) & (c_fine < ncols)
                if not np.any(in_g):
                    continue
                r_fine, c_fine, zs = r_fine[in_g], c_fine[in_g], zs[in_g]
                s_ids = r_fine // strip_fine_rows
                r_loc = (r_fine % strip_fine_rows).astype(np.uint16)
                c_loc = c_fine.astype(np.uint16)
                for si in range(n_strips):
                    ms = (s_ids == si)
                    if np.any(ms):
                        arr = np.empty(int(np.sum(ms)), dtype=rec_dt)
                        arr['r'] = r_loc[ms]
                        arr['c'] = c_loc[ms]
                        arr['z'] = zs[ms]
                        arr.tofile(strip_files[si])
                _prog(10 + int(35 * end / max(1, n_pts)), f"流式读取点云 ({end:,}/{n_pts:,})...")
        finally:
            for sf in strip_files:
                sf.close()
            del mm
            gc.collect()

        dsm = np.full((nrows, ncols), np.nan, dtype=np.float32)
        z_low = np.full((c_rows, c_cols), np.nan, dtype=np.float32)
        for si in range(n_strips):
            sp = strip_paths[si]
            r0 = si * strip_fine_rows
            r1 = min((si + 1) * strip_fine_rows, nrows)
            cr0 = r0 // 10
            cr1 = int(np.ceil(r1 / 10.0))
            if os.path.exists(sp) and os.path.getsize(sp) > 0:
                arr = np.fromfile(sp, dtype=rec_dt)
                rl = arr['r'].astype(np.int64)
                cl = arr['c'].astype(np.int64)
                zv = arr['z']
                dsm[r0:r1, :] = _grid_percentile_rc_fast(rl, cl, zv, r1 - r0, ncols, q=95.0, min_pts=1)
                z_low[cr0:cr1, :] = _grid_percentile_rc_fast(rl // 10, cl // 10, zv, cr1 - cr0, c_cols, q=2.0, min_pts=5)
                del arr, rl, cl, zv
            if os.path.exists(sp):
                os.remove(sp)
            _prog(45 + int(35 * (si + 1) / max(1, n_strips)), f"构建 0.05 m DSM 与裸土 DEM ({si + 1}/{n_strips})...")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    _prog(85, "插值平滑地面 DEM 并计算冠层高度模型 CHM...")
    valid_fp = np.isfinite(dsm)
    fp_closed = cv2.morphologyEx(valid_fp.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    dsm_filled = dsm.copy()
    holes = fp_closed & (~valid_fp)
    if np.any(holes):
        sm1 = _norm_gauss_interp_2d(dsm, valid_fp, sigma_px=1.5)
        ok1 = holes & np.isfinite(sm1)
        dsm_filled[ok1] = sm1[ok1]
        rem = fp_closed & (~np.isfinite(dsm_filled))
        if np.any(rem):
            sm2 = _norm_gauss_interp_2d(dsm_filled, np.isfinite(dsm_filled), sigma_px=4.0)
            dsm_filled[rem] = np.nan_to_num(sm2[rem], nan=float(np.nanmedian(dsm)))

    z_low_pad = np.where(np.isfinite(z_low), z_low, 1e6).astype(np.float32)
    local_min = cv2.erode(z_low_pad, np.ones((11, 11), np.uint8), borderType=cv2.BORDER_REPLICATE)
    is_ground = np.isfinite(z_low) & (z_low <= local_min + 0.06)
    if np.sum(is_ground) > 20:
        g_med = float(np.median(z_low[is_ground]))
        is_ground &= (z_low >= g_med - 0.25) & (z_low <= g_med + 0.40)

    dem_coarse = _norm_gauss_interp_2d(z_low, is_ground, sigma_px=6.0)
    if np.any(~np.isfinite(dem_coarse)):
        dem_wide = _norm_gauss_interp_2d(z_low, is_ground, sigma_px=16.0)
        m_nan = ~np.isfinite(dem_coarse)
        dem_coarse[m_nan] = dem_wide[m_nan]
    if np.any(~np.isfinite(dem_coarse)):
        dem_coarse = np.nan_to_num(dem_coarse, nan=float(np.nanmedian(z_low[is_ground])))

    dem_fine = cv2.resize(dem_coarse.astype(np.float32), (ncols, nrows), interpolation=cv2.INTER_LINEAR)
    chm = np.zeros((nrows, ncols), dtype=np.float32)
    chm[fp_closed] = np.clip((dsm_filled - dem_fine)[fp_closed], 0.0, 2.0)

    os.makedirs(os.path.dirname(os.path.abspath(out_chm_path)), exist_ok=True)
    tmp_p = out_chm_path + '.tmp.tif'
    with rasterio.open(
        tmp_p, 'w', driver='GTiff', height=nrows, width=ncols, count=1, dtype='float32',
        crs=crs, transform=from_origin(x_min, y_max, res, res),
        compress='lzw', tiled=True, blockxsize=256, blockysize=256
    ) as dst:
        dst.write(chm, 1)
    os.replace(tmp_p, out_chm_path)
    _prog(100, f"CHM 生成完成: {os.path.basename(out_chm_path)}")
    return out_chm_path


def build_multiband_stack_streaming(rgb_path, ms_paths=None, chm_or_las_path=None, out_tif_path='',
                                    dst_crs='auto', progress_callback=None):
    """
    替代 ENVI Build Layer Stack (+ 可选内置 LAS -> CHM) 的低内存流式多波段融合引擎：
      - 支持 RGB (3/4波段 RGBA) + 可选 4 波段多光谱 (Green, Red, RedEdge, NIR) + 可选 CHM (.tif 或 .las)
      - 严格输出 PlotPheno 标准波段顺序：RGB_R, RGB_G, RGB_B, [MS_Green, MS_Red, MS_RedEdge, MS_NIR], [CHM]
      - 2048 行分条带重采样写入 LZW 分块 BigTIFF，峰值内存 < 400 MB
    """
    from rasterio.warp import calculate_default_transform, reproject, Resampling, transform_bounds

    def _prog(pct, msg):
        if progress_callback:
            progress_callback(int(pct), msg)

    if not rgb_path or not os.path.exists(rgb_path):
        raise FileNotFoundError(f"RGB 底图不存在: {rgb_path}")
    if not out_tif_path:
        raise ValueError("请指定输出融合 GeoTIFF 路径！")

    # 解析多光谱输入（允许空、4 个单波段路径列表、或单个 4 波段多光谱文件）
    ms_list = []
    if ms_paths:
        valid_ms = [p for p in ms_paths if p and os.path.exists(p)]
        if len(valid_ms) == 1:
            with rasterio.open(valid_ms[0]) as s_m:
                if s_m.count >= 4:
                    ms_list = [(valid_ms[0], 1), (valid_ms[0], 2), (valid_ms[0], 3), (valid_ms[0], 4)]
                else:
                    raise ValueError("多光谱单文件需包含至少 4 个波段（Green/Red/RedEdge/NIR），或分别选择 4 个单波段 TIF！")
        elif len(valid_ms) == 4:
            ms_list = [(p, 1) for p in valid_ms]
        elif len(valid_ms) > 0:
            raise ValueError("多光谱波段请完整提供 4 个单波段（Green, Red, RedEdge, NIR），或全部留空！")

    has_chm_in = bool(chm_or_las_path and os.path.exists(chm_or_las_path))

    with rasterio.open(rgb_path) as s_rgb:
        src_crs = s_rgb.crs
        if not dst_crs or str(dst_crs).strip().lower() == 'auto':
            if src_crs is None:
                target_crs = None
            elif src_crs.is_geographic:
                b = s_rgb.bounds
                target_crs = _infer_utm_epsg_from_lonlat(0.5 * (b.left + b.right), 0.5 * (b.bottom + b.top))
            else:
                target_crs = src_crs
        else:
            target_crs = str(dst_crs).strip()

        need_rgb_reproj = (src_crs is not None and target_crs is not None and str(src_crs).upper() != str(target_crs).upper())
        if need_rgb_reproj:
            dst_transform, dst_w, dst_h = calculate_default_transform(
                src_crs, target_crs, s_rgb.width, s_rgb.height, *s_rgb.bounds
            )
        else:
            dst_transform, dst_w, dst_h = s_rgb.transform, s_rgb.width, s_rgb.height

        rgb_has_alpha = (s_rgb.count >= 4)
        rgb_target_bounds = transform_bounds(src_crs, target_crs, *s_rgb.bounds) if (src_crs and target_crs) else s_rgb.bounds

    # 若 CHM 输入为 .las 点云，自动流式生成同名 CHM GeoTIFF
    generated_chm_path = None
    chm_tif_path = None
    if has_chm_in:
        if chm_or_las_path.lower().endswith('.las'):
            out_dir = os.path.dirname(os.path.abspath(out_tif_path))
            out_stem = os.path.splitext(os.path.basename(out_tif_path))[0]
            generated_chm_path = os.path.join(out_dir, f"CHM_{out_stem}.tif")
            _prog(2, "检测到原始 .las 点云，正在自动生成 0.05 m CHM...")
            chm_tif_path = generate_chm_from_las_streaming(
                chm_or_las_path, generated_chm_path,
                roi_utm_bounds=rgb_target_bounds, pad=12.0, res=0.05,
                crs=str(target_crs) if target_crs else 'EPSG:32650',
                progress_callback=lambda v, m: _prog(int(v * 0.45), f"[LAS→CHM] {m}")
            )
        else:
            chm_tif_path = chm_or_las_path

    band_names = ['RGB_R', 'RGB_G', 'RGB_B']
    if ms_list:
        band_names.extend(['MS_Green', 'MS_Red', 'MS_RedEdge', 'MS_NIR'])
    if chm_tif_path:
        band_names.append('CHM')
    n_out = len(band_names)

    est_bytes = int(dst_h) * int(dst_w) * n_out * 4
    profile = {
        'driver': 'GTiff',
        'height': dst_h,
        'width': dst_w,
        'count': n_out,
        'dtype': 'float32',
        'crs': target_crs,
        'transform': dst_transform,
        'compress': 'lzw',
        'tiled': True,
        'blockxsize': 256,
        'blockysize': 256,
        'BIGTIFF': 'YES' if est_bytes > 3_200_000_000 else 'IF_SAFER',
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_tif_path)), exist_ok=True)
    tmp_p = out_tif_path + '.tmp.tif'
    if os.path.exists(tmp_p):
        os.remove(tmp_p)

    p_start = 48 if generated_chm_path else 5
    win_h = 2048
    n_wins = int(np.ceil(dst_h / float(win_h)))

    opened_ms = {}
    s_chm = None
    try:
        for mp, _ in ms_list:
            if mp not in opened_ms:
                opened_ms[mp] = rasterio.open(mp)
        if chm_tif_path:
            s_chm = rasterio.open(chm_tif_path)

        with rasterio.open(rgb_path) as s_rgb, rasterio.open(tmp_p, 'w', **profile) as dst:
            for bi, bn in enumerate(band_names, start=1):
                dst.set_band_description(bi, bn)

            for wi, r0 in enumerate(range(0, dst_h, win_h), start=1):
                h_cur = min(win_h, dst_h - r0)
                win = Window(0, r0, dst_w, h_cur)
                win_tr = rasterio.windows.transform(win, dst_transform)

                # 1) 提取 RGB 有效区掩膜（若含 Alpha 第 4 波段）
                if rgb_has_alpha:
                    if need_rgb_reproj:
                        a_buf = np.zeros((h_cur, dst_w), dtype=np.uint8)
                        reproject(
                            source=rasterio.band(s_rgb, 4), destination=a_buf,
                            dst_transform=win_tr, dst_crs=target_crs,
                            resampling=Resampling.nearest, dst_nodata=0, num_threads=4
                        )
                        alpha = (a_buf > 127)
                        del a_buf
                    else:
                        alpha = (s_rgb.read(4, window=win) > 0)
                else:
                    alpha = None

                buf = np.zeros((h_cur, dst_w), dtype=np.float32)

                # 2) RGB 3 波段
                rgb_sum_mask = np.zeros((h_cur, dst_w), dtype=np.uint8) if alpha is None else None
                for b_idx in (1, 2, 3):
                    buf.fill(0.0)
                    if alpha is None or bool(np.any(alpha)):
                        if need_rgb_reproj:
                            reproject(
                                source=rasterio.band(s_rgb, b_idx), destination=buf,
                                dst_transform=win_tr, dst_crs=target_crs,
                                resampling=Resampling.bilinear, src_nodata=0, dst_nodata=0.0, num_threads=4
                            )
                            np.clip(buf, 0.0, 255.0, out=buf)
                        else:
                            raw_b = s_rgb.read(b_idx, window=win)
                            np.copyto(buf, raw_b, casting='unsafe')
                            del raw_b
                            np.clip(buf, 0.0, 255.0, out=buf)
                        if alpha is not None:
                            buf[~alpha] = 0.0
                        else:
                            rgb_sum_mask |= (buf > 0.5).astype(np.uint8)
                    dst.write(buf, b_idx, window=win)

                valid_m = alpha if alpha is not None else (rgb_sum_mask > 0)
                has_valid = bool(np.any(valid_m))

                # 3) 多光谱 4 波段
                cur_out_b = 4
                for mp, src_bi in ms_list:
                    buf.fill(0.0)
                    if has_valid:
                        s_ms = opened_ms[mp]
                        s_nd = s_ms.nodata if s_ms.nodata is not None else np.nan
                        reproject(
                            source=rasterio.band(s_ms, src_bi), destination=buf,
                            dst_transform=win_tr, dst_crs=target_crs,
                            resampling=Resampling.bilinear, src_nodata=s_nd, dst_nodata=0.0, num_threads=4
                        )
                        bad = (~np.isfinite(buf)) | (buf < 0.0) | (~valid_m)
                        buf[bad] = 0.0
                        del bad
                    dst.write(buf, cur_out_b, window=win)
                    cur_out_b += 1

                # 4) CHM 波段
                if s_chm is not None:
                    buf.fill(0.0)
                    if has_valid:
                        reproject(
                            source=rasterio.band(s_chm, 1), destination=buf,
                            dst_transform=win_tr, dst_crs=target_crs,
                            resampling=Resampling.bilinear, dst_nodata=0.0, num_threads=4
                        )
                        bad = (~np.isfinite(buf)) | (~valid_m)
                        buf[bad] = 0.0
                        np.clip(buf, 0.0, 2.0, out=buf)
                        del bad
                    dst.write(buf, cur_out_b, window=win)

                del buf, valid_m
                pct = p_start + int((98 - p_start) * wi / max(1, n_wins))
                _prog(pct, f"正在流式融合 {n_out} 波段 GeoTIFF ({wi}/{n_wins})...")
    finally:
        for obj in opened_ms.values():
            obj.close()
        if s_chm is not None:
            s_chm.close()

    os.replace(tmp_p, out_tif_path)
    sz_mb = os.path.getsize(out_tif_path) / (1024.0 * 1024.0)
    info = {
        'width': dst_w, 'height': dst_h, 'count': n_out, 'crs': str(target_crs),
        'band_names': band_names, 'size_mb': round(sz_mb, 2), 'generated_chm': generated_chm_path
    }
    _prog(100, f"波段融合完成: {os.path.basename(out_tif_path)} ({n_out} 波段, {sz_mb:.1f} MB)")
    return out_tif_path, generated_chm_path, info


def crop_geotiff_by_polygon_streaming(src_path, out_tif_path, polygon_pixel_coords=None,
                                      polygon_geo_coords=None, geo_crs=None,
                                      save_roi_json_path=None, progress_callback=None):
    """
    一步式任意/旋转多边形 ROI 流式裁剪（彻底替代 ENVI 两步 Subset from ROI + Save As Mask）：
      - 支持画布交互像素多边形 (polygon_pixel_coords) 或跨期复用地理多边形 (polygon_geo_coords + geo_crs)
      - 同步完成「外接紧致窗口裁剪 + 多边形外周边像元置零」，保留全部波段、波段名与地理坐标系
      - 2048 行分条带流式处理，17 GB BigTIFF 峰值内存 < 200 MB
    """
    import json

    def _prog(pct, msg):
        if progress_callback:
            progress_callback(int(pct), msg)

    if not src_path or not os.path.exists(src_path):
        raise FileNotFoundError(f"待裁剪影像不存在: {src_path}")

    with rasterio.open(src_path) as src:
        inv_tr = ~src.transform
        # 1) 解析为全分辨率像素顶点 [(col, row), ...]
        if polygon_pixel_coords is not None and len(polygon_pixel_coords) >= 3:
            px_pts = [(float(x), float(y)) for x, y in polygon_pixel_coords]
            geo_pts = [tuple(src.transform * (c, r)) for c, r in px_pts]
            out_crs_str = str(src.crs) if src.crs else ""
        elif polygon_geo_coords is not None and len(polygon_geo_coords) >= 3:
            raw_geo = [(float(x), float(y)) for x, y in polygon_geo_coords]
            if geo_crs and src.crs and str(geo_crs).upper() != str(src.crs).upper():
                from pyproj import Transformer
                tf = Transformer.from_crs(str(geo_crs), str(src.crs), always_xy=True)
                geo_pts = [tf.transform(x, y) for x, y in raw_geo]
            else:
                geo_pts = raw_geo
            px_pts = [tuple(inv_tr * (x, y)) for x, y in geo_pts]
            out_crs_str = str(src.crs) if src.crs else (str(geo_crs) if geo_crs else "")
        else:
            raise ValueError("ROI 多边形至少需要 3 个顶点！")

        cols = [p[0] for p in px_pts]
        rows = [p[1] for p in px_pts]
        c0 = max(0, int(math.floor(min(cols))))
        c1 = min(src.width, int(math.ceil(max(cols))))
        r0 = max(0, int(math.floor(min(rows))))
        r1 = min(src.height, int(math.ceil(max(rows))))
        dst_w = c1 - c0
        dst_h = r1 - r0
        if dst_w < 8 or dst_h < 8:
            raise ValueError("所选 ROI 与影像有效区域无重叠或面积过小！")

        if save_roi_json_path:
            os.makedirs(os.path.dirname(os.path.abspath(save_roi_json_path)), exist_ok=True)
            with open(save_roi_json_path, 'w', encoding='utf-8') as jf:
                json.dump({
                    'crs': out_crs_str,
                    'geo_coords': [[round(x, 6), round(y, 6)] for x, y in geo_pts],
                    'pixel_coords': [[round(c, 2), round(r, 2)] for c, r in px_pts],
                    'source_file': os.path.basename(src_path),
                }, jf, indent=2, ensure_ascii=False)

        crop_win = Window(c0, r0, dst_w, dst_h)
        dst_transform = rasterio.windows.transform(crop_win, src.transform)
        dtype = src.dtypes[0]
        n_bands = src.count
        descs = src.descriptions
        est_bytes = int(dst_h) * int(dst_w) * n_bands * np.dtype(dtype).itemsize

        profile = {
            'driver': 'GTiff',
            'height': dst_h,
            'width': dst_w,
            'count': n_bands,
            'dtype': dtype,
            'crs': src.crs,
            'transform': dst_transform,
            'compress': 'lzw',
            'tiled': True,
            'blockxsize': 256,
            'blockysize': 256,
            'BIGTIFF': 'YES' if est_bytes > 3_200_000_000 else 'IF_SAFER',
        }

        os.makedirs(os.path.dirname(os.path.abspath(out_tif_path)), exist_ok=True)
        tmp_p = out_tif_path + '.tmp.tif'
        if os.path.exists(tmp_p):
            os.remove(tmp_p)

        poly_rel_x = np.array([p[0] - c0 for p in px_pts], dtype=np.float64)
        poly_rel_y = np.array([p[1] - r0 for p in px_pts], dtype=np.float64)

        win_h = 2048
        n_wins = int(np.ceil(dst_h / float(win_h)))
        with rasterio.open(tmp_p, 'w', **profile) as dst:
            for bi in range(1, n_bands + 1):
                if descs and bi <= len(descs) and descs[bi - 1]:
                    dst.set_band_description(bi, descs[bi - 1])

            for wi, y_off in enumerate(range(0, dst_h, win_h), start=1):
                h_cur = min(win_h, dst_h - y_off)
                src_win = Window(c0, r0 + y_off, dst_w, h_cur)
                dst_win = Window(0, y_off, dst_w, h_cur)

                # 在当前条带内栅格化任意旋转多边形掩膜（多边形外精确置 0）
                strip_mask = np.zeros((h_cur, dst_w), dtype=np.uint8)
                pts_strip = np.stack([np.round(poly_rel_x), np.round(poly_rel_y - y_off)], axis=-1).astype(np.int32)
                cv2.fillPoly(strip_mask, [pts_strip], 1)
                outside = (strip_mask == 0)

                for bi in range(1, n_bands + 1):
                    band_arr = src.read(bi, window=src_win)
                    band_arr[outside] = 0
                    dst.write(band_arr, bi, window=dst_win)

                del strip_mask, outside
                _prog(int(98 * wi / max(1, n_wins)), f"一步式 ROI 裁剪写入 ({wi}/{n_wins})...")

    os.replace(tmp_p, out_tif_path)
    sz_mb = os.path.getsize(out_tif_path) / (1024.0 * 1024.0)
    info = {
        'width': dst_w, 'height': dst_h, 'count': n_bands, 'crs': out_crs_str,
        'size_mb': round(sz_mb, 2), 'roi_json': save_roi_json_path
    }
    _prog(100, f"ROI 裁剪完成: {os.path.basename(out_tif_path)} ({dst_h}×{dst_w}, {sz_mb:.1f} MB)")
    return out_tif_path, info


# ==============================================================================
# 5. 内置生理参数反演 (LAI / SPAD / CCC) 与 CK 跨年域适应校准管线
# ==============================================================================
def _sort_plot_df(df):
    df = df.copy()
    if 'Plot_ID' in df.columns:
        parts = df['Plot_ID'].astype(str).str.split('-', expand=True)
        if parts.shape[1] >= 2:
            try:
                df['_R'] = parts[0].astype(int)
                df['_C'] = parts[1].astype(int)
                sort_cols = (['Stage', '_R', '_C'] if 'Stage' in df.columns else ['_R', '_C'])
                df = df.sort_values(sort_cols).drop(columns=['_R', '_C'])
            except Exception:
                pass
    return df


def _build_calibration_summary_df(summary):
    rows = [
        ('Model Bundle', os.path.basename(summary.get('model_path', ''))),
        ('Model Version', summary.get('model_version', '1.0')),
        ('Training Dataset', summary.get('trained_on', '')),
        ('Reference Check Cultivar (CK)', summary.get('ck_cultivar', 'Qimin 58 (CK)')),
        ('Feature Suite Used', summary.get('suite_used', '')),
        ('Optical-Only Fallback', str(summary.get('used_optical_fallback', False))),
        ('Adaptation / Calibration Mode', summary.get('mode', 'direct')),
        ('Stage Hint', summary.get('stage_hint', 'Pooled')),
        ('Total Plots Inverted', summary.get('n_plots', 0)),
        ('Matched CK Plots', summary.get('n_ck_matched', 0)),
        ('L2 Alignment Applied', str(summary.get('l2_alignment', {}).get('applied', False))),
        ('L2 Alignment Detail', str(summary.get('l2_alignment', {}))),
        ('Winsorized Feature % (Eq. 6)', str(summary.get('winsorized_feature_pct', {}))),
    ]
    for col, st in summary.get('pred_stats', {}).items():
        rows.append((f'Predicted {col} (Mean ± SD [Min–Max])',
                     f"{st['mean']} ± {st['std']} [{st['min']}–{st['max']}]"))
    for tgt, cr in summary.get('ck_calibration', {}).items():
        rows.append((f'CK Calibration ({tgt})', str(cr)))
    return pd.DataFrame(rows, columns=['Item', 'Value'])


def run_physiological_inversion_pipeline(
    pheno_sources,
    out_dir,
    cache_dir,
    params,
    model_bundle_path=None,
    mode='direct',
    ck_plot_ids=None,
    ck_ground_truth_df=None,
    stage_hint='Pooled',
    render_heatmaps=True,
    progress_callback=None,
):
    """
    Execute LAI / SPAD / CCC physiological inversion (with optional CK L2/L3/L4 calibration)
    on either in-memory PlotPheno records or saved Phenotypes_*.xlsx file(s), writing enriched
    Excel workbook(s) and rendering plot heatmaps for LAI_pred, SPAD_pred, and CCC_pred.

    Parameters
    ----------
    pheno_sources : dict or list[dict]
        Each source entry is `{'name': <stem>, 'df': <DataFrame>, 'stage': <optional stage>}`
        or `{'path': <xlsx_path>, 'stage': <optional stage>}`.
    """
    import physio_inversion as pi

    def _prog(val, msg):
        if progress_callback is not None:
            progress_callback(val, msg)

    if isinstance(pheno_sources, dict):
        pheno_sources = [pheno_sources]
    if not pheno_sources:
        raise ValueError("No phenotype table provided for physiological inversion.")

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    # Load all source tables; if multi-stage batch, concatenate so multi-stage CK affine uses full dynamic range!
    loaded_frames = []
    source_meta = []
    for idx, src in enumerate(pheno_sources):
        if 'df' in src and src['df'] is not None:
            df_i = src['df'].copy()
            stem = src.get('name', f'Stage_{idx + 1}')
        else:
            p_i = src['path']
            df_i = pd.read_excel(p_i)
            stem = os.path.splitext(os.path.basename(p_i))[0]
        st_i = src.get('stage') or (df_i['Stage'].iloc[0] if 'Stage' in df_i.columns and len(df_i) > 0 else None)
        if not st_i and len(pheno_sources) > 1:
            st_i = pi.canonical_stage_name(stem)
        df_i = df_i.copy()
        df_i['_src_idx'] = idx
        if st_i:
            df_i['Stage'] = pi.canonical_stage_name(st_i)
        loaded_frames.append(df_i)
        source_meta.append({'idx': idx, 'stem': stem, 'stage': st_i})

    df_all = pd.concat(loaded_frames, ignore_index=True)

    df_inv_all, summary = pi.invert_physiological_traits(
        df_pheno=df_all,
        model_bundle_path=model_bundle_path,
        mode=mode,
        ck_plot_ids=ck_plot_ids,
        ck_ground_truth_df=ck_ground_truth_df,
        stage_hint=stage_hint if len(pheno_sources) == 1 else 'Pooled',
        progress_callback=lambda v, m: _prog(int(v * 0.72), m),
    )

    out_excels = []
    all_heatmaps = {}
    summary_df = _build_calibration_summary_df(summary)
    n_src = len(source_meta)

    for s_idx, sm in enumerate(source_meta):
        sub = df_inv_all[df_inv_all['_src_idx'] == sm['idx']].drop(columns=['_src_idx']).copy()
        sub = _sort_plot_df(sub)
        stem_clean = sm['stem']
        if stem_clean.endswith('_Physio'):
            out_name = f"{stem_clean}.xlsx"
        else:
            out_name = f"{stem_clean}_Physio.xlsx"
        out_xlsx = os.path.join(out_dir, out_name)
        with pd.ExcelWriter(out_xlsx, engine='openpyxl') as writer:
            sub.to_excel(writer, sheet_name='Physio_Inversion', index=False)
            summary_df.to_excel(writer, sheet_name='Calibration_Summary', index=False)
        out_excels.append(out_xlsx)

        if render_heatmaps:
            ui_rows = sub[['Plot_ID'] + PHYSIO_TASKS].to_dict(orient='records')
            hm = re_render_heatmaps(
                ui_rows,
                PHYSIO_TASKS,
                cache_dir,
                params,
                progress_callback=lambda v, m, k=s_idx: _prog(
                    72 + int((k + v / 100.0) / max(1, n_src) * 26),
                    f"渲染生理参数热力图 ({k + 1}/{n_src})..."
                ),
                base_name=os.path.splitext(out_name)[0],
            )
            all_heatmaps[out_name] = hm

    _prog(100, "LAI / SPAD / CCC 生理反演与热力图渲染全部完成！")
    return out_excels, all_heatmaps, summary, df_inv_all.drop(columns=['_src_idx'])


def train_physiological_model_pipeline(
    pheno_paths, gt_path, out_bundle_path, ck_plot_ids=None, ck_cultivar='CK',
    dataset_note='Custom PlotPheno Training Set', progress_callback=None
):
    import physio_inversion as pi
    return pi.train_custom_physio_model(
        pheno_paths=pheno_paths,
        gt_path=gt_path,
        out_bundle_path=out_bundle_path,
        ck_plot_ids=ck_plot_ids,
        ck_cultivar=ck_cultivar,
        dataset_note=dataset_note,
        progress_callback=progress_callback,
    )
