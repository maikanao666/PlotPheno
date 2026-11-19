import os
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
MS_TASKS = ['NDVI', 'DVI', 'RVI', 'GNDVI', 'SAVI', 'CIRE', 'NDRE', 'LCI', 'OSAVI', 'EVI']
HIGH_PRECISION_METRICS = ['Area', 'Volume', 'EXG', 'MExG', 'ExGR', 'CIVE', 'VDVI', 'NGBDI', 'CARI', 'DVI']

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
    'V_EVI': ('孕穗期', '抽穗期'),
    'V_NDVI': ('抽穗期', '灌浆期'),
    'V_DVI': ('抽穗期', '灌浆期'),
    'V_RVI': ('抽穗期', '灌浆期'),
    'V_GNDVI': ('抽穗期', '灌浆期'),
    'V_CIRE': ('抽穗期', '灌浆期'),
    'V_NDRE': ('抽穗期', '灌浆期'),
    'V_LCI': ('抽穗期', '灌浆期'),
    # 3. 三维结构生长动态 (LiDAR: 拔节期 -> 抽穗期)
    'V_PH': ('拔节期', '抽穗期'),
    'V_Volume': ('拔节期', '抽穗期'),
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
    'AUC_EVI': ('拔节期', '灌浆期'),
    'AUC_PH': ('拔节期', '灌浆期'),
    'AUC_Volume': ('拔节期', '灌浆期'),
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


def _infer_global_band_scale(src_ds, band_idx=1, is_rgb_band=False, scale_cache=None):
    """基于全图降采样缩略图全局推断波段归一化分母，确保全田块所有小区尺度严格一致"""
    cache_key = (id(src_ds), band_idx, is_rgb_band)
    if scale_cache is not None and cache_key in scale_cache:
        return scale_cache[cache_key]

    b_dtype = src_ds.dtypes[band_idx - 1] if len(src_ds.dtypes) >= band_idx else src_ds.dtypes[0]
    dtype_str = str(b_dtype).lower()

    out_h = min(512, src_ds.height)
    out_w = min(512, src_ds.width)
    thumb = src_ds.read(band_idx, out_shape=(out_h, out_w)).astype(np.float64)
    if _is_valid_nodata(src_ds.nodata):
        thumb[thumb == src_ds.nodata] = np.nan
    max_val = float(np.nanmax(thumb)) if np.any(~np.isnan(thumb)) else 1.0

    if is_rgb_band:
        if max_val <= 1.5:
            scale = 1.0
        elif max_val <= 255.0:
            scale = 255.0
        elif max_val <= 10000.0:
            scale = 10000.0
        else:
            scale = 65535.0
    elif 'uint8' in dtype_str:
        scale = 255.0
    elif 'uint16' in dtype_str or 'int16' in dtype_str:
        scale = 65535.0
    else:
        if max_val <= 1.5:
            scale = 1.0
        elif max_val <= 255.0:
            scale = 255.0
        elif max_val <= 10000.0:
            scale = 10000.0
        else:
            scale = 65535.0

    if scale_cache is not None:
        scale_cache[cache_key] = scale
    return scale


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


def _read_rgb_uint8_bgr(src, window=None):
    """从3波段或5/7波段栅格读取前3个RGB波段，自动适配uint8/uint16/float32为uint8 BGR格式"""
    if window is not None:
        img_d = src.read((1, 2, 3), window=window) if src.count >= 3 else src.read(window=window)
    else:
        img_d = src.read((1, 2, 3)) if src.count >= 3 else src.read()

    if img_d.shape[0] >= 3:
        rgb = img_d[:3].transpose(1, 2, 0)
        if rgb.dtype != np.uint8:
            rgb_f = rgb.astype(np.float32)
            if _is_valid_nodata(src.nodata):
                rgb_f[rgb_f == src.nodata] = np.nan
            valid = rgb_f[~np.isnan(rgb_f)]
            max_v = float(np.max(valid)) if valid.size > 0 else 0.0
            if max_v <= 1.5 and max_v > 0:
                rgb_f = rgb_f * 255.0
            elif max_v > 255.0:
                rgb_f = (rgb_f / 65535.0) * 255.0
            rgb = np.clip(np.nan_to_num(rgb_f, nan=0.0), 0, 255).astype(np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    else:
        gray = img_d[0]
        if gray.dtype != np.uint8:
            gray_f = gray.astype(np.float32)
            if _is_valid_nodata(src.nodata):
                gray_f[gray_f == src.nodata] = np.nan
            valid = gray_f[~np.isnan(gray_f)]
            max_v = float(np.max(valid)) if valid.size > 0 else 0.0
            if max_v <= 1.5 and max_v > 0:
                gray_f = gray_f * 255.0
            elif max_v > 255.0:
                gray_f = (gray_f / 65535.0) * 255.0
            gray = np.clip(np.nan_to_num(gray_f, nan=0.0), 0, 255).astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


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
    min_area_thr = 3
    min_solidity_thr = 0.45
    watershed_shrink_ratio = 0.35
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    progress_callback(5, "正在初始化实例分割模型...")
    model = init_detector(CONFIG_PATH, CHECKPOINT_PATH, device=DEVICE)
    raw = []
    with rasterio.open(rgb_path) as src:
        w_img, h_img, src_transform = src.width, src.height, src.transform
        meta_area = abs(src.transform[0]) * abs(src.transform[4])
        pixel_area_m2 = meta_area if (meta_area > 1e-7 and not math.isclose(meta_area, 1.0)) else manual_pixel_area
        wins = [(x, y) for y in range(0, h_img, stride) for x in range(0, w_img, stride)]
        for idx, (x, y) in enumerate(wins):
            w_c, h_c = min(slice_size, w_img - x), min(slice_size, h_img - y)
            img = _read_rgb_uint8_bgr(src, window=Window(x, y, w_c, h_c))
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
                occupied_cols = [str(cur_col + s) for s in range(m_k)]
                disp_id = f"{r_id + 1}-{'&'.join(occupied_cols)}"
                draw_item = item.copy()
                draw_item['display_id'] = disp_id
                overlay_draw_items.append(draw_item)

                for s in range(m_k):
                    sub_item = item.copy()
                    sub_item['plot_id'] = f'{r_id + 1}-{cur_col + s}'
                    sub_item['display_id'] = disp_id
                    sub_item['area_m2'] = (item['area_m2'] / m_k)
                    flattened_plots.append(sub_item)

            cur_col += m_k

    progress_callback(60, "正在生成 Overlay 及 Mask 图像...")
    base_name = os.path.splitext(os.path.basename(rgb_path))[0]
    overlay_path = os.path.join(output_dir, f"{base_name}_overlay.png")
    mask_path = os.path.join(output_dir, f"{base_name}_mask.png")
    with rasterio.open(rgb_path) as src:
        vis = _read_rgb_uint8_bgr(src)
    vis_m = np.zeros((h_img, w_img, 3), np.uint8)
    Image.MAX_IMAGE_PIXELS = None
    vis_pil = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    rotated_pil = vis_pil.rotate(-field_rotate_angle, resample=Image.BILINEAR, expand=True, fillcolor=(0, 0, 0))
    rotated_vis = cv2.cvtColor(np.array(rotated_pil), cv2.COLOR_RGB2BGR)
    del vis_pil, vis

    if overlay_draw_items:
        median_minor_dim = float(np.median([min(it['bw'], it['bh']) for it in overlay_draw_items]))
        contour_thickness = max(2, min(8, int(round(median_minor_dim * 0.025))))
    else:
        contour_thickness = 4

    for item in overlay_draw_items:
        col = (random.randint(50, 255), random.randint(50, 255), random.randint(50, 255))
        cv2.drawContours(vis_m, [item['contour']], -1, col, -1)
        pts = item['contour'].reshape(-1, 2)
        pts_ones = np.hstack([pts, np.ones((len(pts), 1))])
        transformed_pts = M_affine.dot(pts_ones.T).T
        new_cnt = transformed_pts.reshape(-1, 1, 2).astype(np.int32)

        cv2.drawContours(rotated_vis, [new_cnt], -1, col, contour_thickness)

        M_new = cv2.moments(new_cnt)
        cx_rot = int(M_new["m10"] / M_new["m00"]) if M_new["m00"] != 0 else int(item['rx'])
        cy_rot = int(M_new["m01"] / M_new["m00"]) if M_new["m00"] != 0 else int(item['ry'])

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
    cv2.imwrite(overlay_path, rotated_vis)
    cv2.imwrite(mask_path, rotated_vis_m)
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
    area_source_path = bound_tasks.get('Area', rgb_path) if bound_tasks.get('Area') else rgb_path
    with rasterio.open(rgb_path) as src:
        rgb_w, rgb_h, rgb_crs = src.width, src.height, src.crs
    with rasterio.open(area_source_path) as src:
        meta_area = abs(src.transform[0]) * abs(src.transform[4])
        pixel_area_m2 = meta_area if (meta_area > 1e-7 and not math.isclose(meta_area, 1.0)) else manual_pixel_area
    target_rgb_src = rgb_path if exg_rgb_path is None else exg_rgb_path
    with rasterio.open(target_rgb_src) as src:
        full_img = _read_rgb_uint8_bgr(src)
    pure_full_image = np.ones_like(full_img) * 255
    open_srcs = {}
    opened_by_path = {}

    def _get_open_src(fpath):
        if fpath not in opened_by_path:
            opened_by_path[fpath] = rasterio.open(fpath)
        return opened_by_path[fpath]

    for task, t_path in bound_tasks.items():
        if task in RGB_TASKS or task == 'Volume':
            continue
        if isinstance(t_path, dict):
            open_srcs[task] = {}
            for band_name, b_path in t_path.items():
                if b_path and os.path.exists(b_path):
                    open_srcs[task][band_name] = _get_open_src(b_path)
        elif t_path and os.path.exists(t_path):
            open_srcs[task] = _get_open_src(t_path)
    if 'Volume' in bound_tasks and bound_tasks['Volume'] and os.path.exists(bound_tasks['Volume']):
        open_srcs['Volume'] = _get_open_src(bound_tasks['Volume'])

    global_scale_cache = {}

    for idx, plot in enumerate(flattened_plots):
        plot_dict = {"Plot_ID": plot['plot_id']}
        plot_dict['contour'] = plot['contour']
        plot_dict['cx'], plot_dict['cy'] = plot['cx'], plot['cy']
        plot_roi = full_img[plot['by']:plot['by'] + plot['bh'], plot['bx']:plot['bx'] + plot['bw']]
        plot_mask = np.zeros((plot['bh'], plot['bw']), np.uint8)
        cv2.drawContours(plot_mask, [plot['contour']], -1, 255, -1, offset=(-plot['bx'], -plot['by']))
        roi_blur = cv2.medianBlur(plot_roi, 3)

        b_raw, g_raw, r_raw = cv2.split(roi_blur.astype(np.float32))
        exg_raw_matrix = 2 * g_raw - r_raw - b_raw
        valid_exg_values = exg_raw_matrix[plot_mask == 255]
        if len(valid_exg_values) > 0:
            p_min = np.percentile(valid_exg_values, 40)
            p_max = np.percentile(valid_exg_values, 60)
            adaptive_threshold = (p_min + p_max) / 2.0
            if adaptive_threshold < 15.0:
                adaptive_threshold = 15.0
            elif adaptive_threshold > 22.0:
                adaptive_threshold = 22.0
            canopy_binary = ((exg_raw_matrix > adaptive_threshold) & (g_raw > r_raw) & (plot_mask == 255)).astype(np.uint8) * 255
        else:
            canopy_binary = np.zeros_like(plot_mask)

        if np.any(canopy_binary == 255):
            global_roi = full_img[plot['by']:plot['by'] + plot['bh'], plot['bx']:plot['bx'] + plot['bw']]
            white_roi = pure_full_image[plot['by']:plot['by'] + plot['bh'], plot['bx']:plot['bx'] + plot['bw']]
            white_roi[canopy_binary == 255] = global_roi[canopy_binary == 255]
            pure_full_image[plot['by']:plot['by'] + plot['bh'], plot['bx']:plot['bx'] + plot['bw']] = white_roi

        r_01 = r_raw / 255.0
        g_01 = g_raw / 255.0
        b_01 = b_raw / 255.0
        rgb_sum = r_01 + g_01 + b_01
        rgb_sum_safe = np.where(rgb_sum == 0, 1e-6, rgb_sum)
        r_n = r_01 / rgb_sum_safe
        g_n = g_01 / rgb_sum_safe
        b_n = b_01 / rgb_sum_safe
        canopy_mask_bool = (canopy_binary == 255)

        if 'Area' in bound_tasks:
            plot_dict['Area'] = float(round(plot['area_m2'], 4))
        if 'FVC' in bound_tasks:
            fvc = min((np.sum(canopy_mask_bool) * pixel_area_m2 / standard_plot_area) * 100, 100.0)
            plot_dict['FVC'] = fvc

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

        # --- 多光谱植被指数 (MS) 与 株高 (PH) ---
        band_cache_plot = {}

        def _get_stack_layer(src_ds, b_idx, is_rgb_band=False):
            key = (id(src_ds), b_idx, is_rgb_band)
            if key not in band_cache_plot:
                raw_2d = extract_plot_2d_robust(
                    src_ds, plot['contour'], plot['geometry'],
                    rgb_crs, rgb_w, rgb_h, custom_canopy_mask=canopy_binary, band_idx=b_idx
                )
                b_dtype = src_ds.dtypes[b_idx - 1] if len(src_ds.dtypes) >= b_idx else src_ds.dtypes[0]
                g_scale = _infer_global_band_scale(src_ds, band_idx=b_idx, is_rgb_band=is_rgb_band, scale_cache=global_scale_cache)
                band_cache_plot[key] = _normalize_ms_band(raw_2d, b_dtype, is_rgb_band=is_rgb_band, fixed_scale=g_scale)
            return band_cache_plot[key]

        def _get_single_band_layer(src_ds, role='ms'):
            # 若用户在单波段绑定时为 Blue(蓝光) 选了3/5/7波段RGB底图，自动读取Band 3(蓝光)而非Band 1(红光)
            if role == 'blue' and src_ds.count >= 3:
                return _get_stack_layer(src_ds, 3, is_rgb_band=True)
            return _get_stack_layer(src_ds, 1, is_rgb_band=False)

        for task in MS_TASKS + ['PH']:
            if task in bound_tasks and task in open_srcs:
                src_entry = open_srcs[task]
                is_multi_stack = (not isinstance(src_entry, dict)) and (task != 'PH') and (src_entry.count >= 5)

                if isinstance(src_entry, dict) or is_multi_stack:
                    if is_multi_stack:
                        if src_entry.count >= 7:
                            # 7波段融合图: 1=RGB_R, 2=RGB_G, 3=RGB_B, 4=MS_G, 5=MS_R, 6=MS_RE, 7=MS_NIR
                            green_2d = _get_stack_layer(src_entry, 4, is_rgb_band=False)
                            red_2d = _get_stack_layer(src_entry, 5, is_rgb_band=False)
                            re_2d = _get_stack_layer(src_entry, 6, is_rgb_band=False)
                            nir_2d = _get_stack_layer(src_entry, 7, is_rgb_band=False)
                            rgb_red_2d = _get_stack_layer(src_entry, 1, is_rgb_band=True)
                            raw_blue_2d = _get_stack_layer(src_entry, 3, is_rgb_band=True)
                            blue_2d = _calibrate_rgb_blue_to_ms(raw_blue_2d, rgb_red_2d, red_2d)
                        else:
                            # 5波段融合图: 1=R, 2=G, 3=B, 4=RE, 5=NIR
                            red_2d = _get_stack_layer(src_entry, 1, is_rgb_band=True)
                            green_2d = _get_stack_layer(src_entry, 2, is_rgb_band=True)
                            blue_2d = _get_stack_layer(src_entry, 3, is_rgb_band=True)
                            re_2d = _get_stack_layer(src_entry, 4, is_rgb_band=False)
                            nir_2d = _get_stack_layer(src_entry, 5, is_rgb_band=False)
                    else:
                        nir_key = next((k for k in src_entry.keys() if 'NIR' in k or '近红外' in k), None)
                        red_key = next((k for k in src_entry.keys() if ('Red' in k and 'Edge' not in k) or '红光' in k), None)
                        green_key = next((k for k in src_entry.keys() if 'Green' in k or '绿光' in k), None)
                        blue_key = next((k for k in src_entry.keys() if 'Blue' in k or '蓝光' in k), None)
                        re_key = next((k for k in src_entry.keys() if 'RedEdge' in k or 'RE' in k or '红边' in k), None)

                        nir_2d = _get_single_band_layer(src_entry[nir_key], 'ms') if nir_key else None
                        red_2d = _get_single_band_layer(src_entry[red_key], 'ms') if red_key else None
                        green_2d = _get_single_band_layer(src_entry[green_key], 'ms') if green_key else None
                        re_2d = _get_single_band_layer(src_entry[re_key], 'ms') if re_key else None
                        if blue_key:
                            b_ds = src_entry[blue_key]
                            raw_blue_2d = _get_single_band_layer(b_ds, 'blue')
                            if b_ds.count >= 3:
                                rgb_r_2d = _get_stack_layer(b_ds, 1, is_rgb_band=True)
                                blue_2d = _calibrate_rgb_blue_to_ms(raw_blue_2d, rgb_r_2d, red_2d)
                            else:
                                blue_2d = raw_blue_2d
                        else:
                            blue_2d = None

                    if task == 'NDVI':
                        aligned = _align_and_mask_bands(nir_2d, red_2d)
                        if aligned is not None:
                            nir_px, red_px = aligned
                            denom = nir_px + red_px
                            valid_m = denom > 1e-6
                            plot_dict[task] = float(np.mean((nir_px[valid_m] - red_px[valid_m]) / denom[valid_m])) if np.any(valid_m) else 0.0
                        else:
                            plot_dict[task] = 0.0

                    elif task == 'DVI':
                        aligned = _align_and_mask_bands(nir_2d, red_2d)
                        if aligned is not None:
                            nir_px, red_px = aligned
                            plot_dict[task] = float(np.mean(nir_px - red_px))
                        else:
                            plot_dict[task] = 0.0

                    elif task == 'RVI':
                        aligned = _align_and_mask_bands(nir_2d, red_2d)
                        if aligned is not None:
                            nir_px, red_px = aligned
                            valid_m = red_px > 1e-4
                            plot_dict[task] = float(np.mean(nir_px[valid_m] / red_px[valid_m])) if np.any(valid_m) else 0.0
                        else:
                            plot_dict[task] = 0.0

                    elif task == 'GNDVI':
                        aligned = _align_and_mask_bands(nir_2d, green_2d)
                        if aligned is not None:
                            nir_px, green_px = aligned
                            denom = nir_px + green_px
                            valid_m = denom > 1e-6
                            plot_dict[task] = float(np.mean((nir_px[valid_m] - green_px[valid_m]) / denom[valid_m])) if np.any(valid_m) else 0.0
                        else:
                            plot_dict[task] = 0.0

                    elif task == 'SAVI':
                        aligned = _align_and_mask_bands(nir_2d, red_2d)
                        if aligned is not None:
                            nir_px, red_px = aligned
                            L = 0.5
                            denom = nir_px + red_px + L
                            valid_m = denom > 1e-6
                            plot_dict[task] = float(np.mean(((nir_px[valid_m] - red_px[valid_m]) / denom[valid_m]) * (1.0 + L))) if np.any(valid_m) else 0.0
                        else:
                            plot_dict[task] = 0.0

                    elif task == 'CIRE':
                        aligned = _align_and_mask_bands(nir_2d, re_2d)
                        if aligned is not None:
                            nir_px, re_px = aligned
                            valid_m = re_px > 1e-4
                            plot_dict[task] = float(np.mean((nir_px[valid_m] / re_px[valid_m]) - 1.0)) if np.any(valid_m) else 0.0
                        else:
                            plot_dict[task] = 0.0

                    elif task == 'NDRE':
                        aligned = _align_and_mask_bands(nir_2d, re_2d)
                        if aligned is not None:
                            nir_px, re_px = aligned
                            denom = nir_px + re_px
                            valid_m = denom > 1e-6
                            plot_dict[task] = float(np.mean((nir_px[valid_m] - re_px[valid_m]) / denom[valid_m])) if np.any(valid_m) else 0.0
                        else:
                            plot_dict[task] = 0.0

                    elif task == 'LCI':
                        aligned = _align_and_mask_bands(nir_2d, re_2d, red_2d)
                        if aligned is not None:
                            nir_px, re_px, red_px = aligned
                            denom = nir_px + red_px
                            valid_m = denom > 1e-6
                            plot_dict[task] = float(np.mean((nir_px[valid_m] - re_px[valid_m]) / denom[valid_m])) if np.any(valid_m) else 0.0
                        else:
                            plot_dict[task] = 0.0

                    elif task == 'OSAVI':
                        aligned = _align_and_mask_bands(nir_2d, red_2d)
                        if aligned is not None:
                            nir_px, red_px = aligned
                            denom = nir_px + red_px + 0.16
                            valid_m = denom > 1e-6
                            plot_dict[task] = float(np.mean(1.16 * ((nir_px[valid_m] - red_px[valid_m]) / denom[valid_m]))) if np.any(valid_m) else 0.0
                        else:
                            plot_dict[task] = 0.0

                    elif task == 'EVI':
                        aligned = _align_and_mask_bands(nir_2d, red_2d, blue_2d)
                        if aligned is not None:
                            nir_px, red_px, blue_px = aligned
                            denom = nir_px + 6.0 * red_px - 7.5 * blue_px + 1.0
                            valid_m = np.abs(denom) > 0.05
                            if np.any(valid_m):
                                evi_arr = 2.5 * ((nir_px[valid_m] - red_px[valid_m]) / denom[valid_m])
                                plot_dict[task] = float(np.mean(np.clip(evi_arr, -1.0, 2.5)))
                            else:
                                denom2 = nir_px + 2.4 * red_px + 1.0
                                v2 = np.abs(denom2) > 1e-6
                                plot_dict[task] = float(np.mean(2.5 * ((nir_px[v2] - red_px[v2]) / denom2[v2]))) if np.any(v2) else 0.0
                        else:
                            plot_dict[task] = 0.0
                    else:
                        plot_dict[task] = 0.0
                else:
                    b_idx_single = 8 if (task == 'PH' and src_entry.count >= 8) else 1
                    valid_data = extract_plot_data_robust(src_entry, plot['contour'], plot['geometry'], rgb_crs,
                                                          rgb_w, rgb_h, custom_canopy_mask=canopy_binary, band_idx=b_idx_single)
                    if valid_data is not None and len(valid_data) > 0:
                        if task == 'PH':
                            valid_data = valid_data[valid_data > 0]
                            plot_dict[task] = float(np.percentile(valid_data, 95)) if len(valid_data) > 0 else 0.0
                        else:
                            plot_dict[task] = float(np.mean(valid_data))
                    else:
                        plot_dict[task] = 0.0

        if 'Volume' in bound_tasks and 'Volume' in open_srcs:
            vol_src = open_srcs['Volume']
            vol_b_idx = 8 if (not isinstance(vol_src, dict) and vol_src.count >= 8) else 1
            chm_px = extract_plot_data_robust(vol_src, plot['contour'], plot['geometry'], rgb_crs, rgb_w,
                                              rgb_h, custom_canopy_mask=canopy_binary, band_idx=vol_b_idx)
            if chm_px is not None and len(chm_px) > 0:
                chm_px = chm_px[chm_px > 0]
                plot_dict['Volume'] = float(np.sum(chm_px) * pixel_area_m2) if len(chm_px) > 0 else 0.0
            else:
                plot_dict['Volume'] = 0.0

        for key, val in plot_dict.items():
            if isinstance(val, float):
                if key in HIGH_PRECISION_METRICS:
                    plot_dict[key] = round(val, 4)
                else:
                    plot_dict[key] = round(val, 2)
        results_for_ui.append(plot_dict)
        progress_callback(int((idx + 1) / total_plots * 75),
                          f"提取纯净表型: {plot['plot_id']} ({idx + 1}/{total_plots})")

    for src_obj in opened_by_path.values():
        src_obj.close()

    pure_full_path = os.path.join(output_dir, "pure_canopy_full_map.png")
    cv2.imwrite(pure_full_path, pure_full_image)
    cleaned_results = []
    for item in results_for_ui:
        d = {k: v for k, v in item.items() if k not in ['contour', 'cx', 'cy']}
        cleaned_results.append(d)

    all_supported_metrics = [
        'FVC', 'Area',
        'EXG', 'MExG', 'ExGR', 'CIVE', 'VDVI', 'NGBDI', 'CARI',
        'NDVI', 'DVI', 'RVI', 'GNDVI', 'SAVI', 'CIRE', 'NDRE',
        'LCI', 'OSAVI', 'EVI',
        'PH', 'Volume'
    ]
    available_metrics = [m for m in all_supported_metrics if m in bound_tasks]
    target_rgb_src = rgb_path if exg_rgb_path is None else exg_rgb_path
    base_name = os.path.splitext(os.path.basename(target_rgb_src))[0]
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
    UNIT_DICT = {'FVC': '(%)', 'Area': '(m2)', 'PH': '(m)', 'Volume': '(m3)'}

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

    # 匹配目标列（精确匹配或忽略大小写匹配）
    target_col = cols_map.get(base_metric.lower(), None)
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

    # 右上角放置平均值虚线图例与 Mean ± SD 说明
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
      3) 在 output_dir 生成两个独立 Excel（小区级汇总表 + 品种级汇总表）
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

        # 写入各时期原始提取值
        for bm in base_metrics_needed:
            for st in ALL_STAGES_ORDER:
                if st in stage_metric_data[bm] and pid in stage_metric_data[bm][st]:
                    row_d[f"{st}_{bm}"] = round(stage_metric_data[bm][st][pid], 5)

        # 计算勾选的时序指标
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

    plot_df = pd.DataFrame(plot_rows)
    os.makedirs(output_dir, exist_ok=True)
    plot_xlsx_path = os.path.join(output_dir, "TimeSeries_Kinetics_Plot_Summary.xlsx")
    plot_df.to_excel(plot_xlsx_path, index=False)

    _prog(55, "正在汇总品种级均值与标准差..." if lang == 'CN' else "Aggregating variety-level statistics...")
    varieties_sorted = sorted(set(r['Variety'] for r in plot_rows), key=_natural_variety_key)
    variety_rows = []
    for var in varieties_sorted:
        sub_df = plot_df[plot_df['Variety'] == var]
        v_row = {
            'Variety': var,
            'Replicates_n': int(len(sub_df)),
            'Plot_IDs': ", ".join(sub_df['Plot_ID'].astype(str).tolist())
        }
        # 时期均值
        for col in plot_df.columns:
            if col not in ('Plot_ID', 'Variety') and col not in selected_kinetics:
                vals = pd.to_numeric(sub_df[col], errors='coerce').dropna()
                v_row[f"{col}_Mean"] = round(float(vals.mean()), 5) if len(vals) > 0 else np.nan
        # 时序指标 Mean & SD
        for code in selected_kinetics:
            vals = pd.to_numeric(sub_df[code], errors='coerce').dropna()
            if len(vals) > 0:
                v_row[f"{code}_Mean"] = round(float(vals.mean()), 5)
                v_row[f"{code}_SD"] = round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 5)
            else:
                v_row[f"{code}_Mean"] = np.nan
                v_row[f"{code}_SD"] = np.nan
        variety_rows.append(v_row)

    variety_df = pd.DataFrame(variety_rows)
    variety_xlsx_path = os.path.join(output_dir, "TimeSeries_Kinetics_Variety_Summary.xlsx")
    variety_df.to_excel(variety_xlsx_path, index=False)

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
    return plot_xlsx_path, variety_xlsx_path, chart_paths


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