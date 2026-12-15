import os
import sys
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
env_base = os.path.dirname(sys.executable)
conda_bin = os.path.join(env_base, 'Library', 'bin')
if os.path.exists(conda_bin):
    os.environ['PATH'] = conda_bin + os.pathsep + os.environ.get('PATH', '')
    if hasattr(os, 'add_dll_directory'):
        os.add_dll_directory(conda_bin)
conda_qt = os.path.join(env_base, 'Library', 'plugins')
pip_qt = os.path.join(env_base, 'Lib', 'site-packages', 'PyQt5', 'Qt5', 'plugins')
if os.path.exists(conda_qt):
    os.environ['QT_PLUGIN_PATH'] = conda_qt
    os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = os.path.join(conda_qt, 'platforms')
elif os.path.exists(pip_qt):
    os.environ['QT_PLUGIN_PATH'] = pip_qt
    os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = os.path.join(pip_qt, 'platforms')

import json
import shutil
import warnings
import tempfile
import traceback
import rasterio
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore", category=DeprecationWarning)

from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QFileDialog,
                             QDialog, QFormLayout, QLineEdit, QPushButton, QComboBox, QMessageBox,
                             QListWidget, QListWidgetItem, QGraphicsView, QGraphicsScene, QGraphicsPixmapItem,
                             QGraphicsPolygonItem, QGraphicsEllipseItem, QGraphicsLineItem,
                             QLabel, QSplitter, QGroupBox, QTreeWidgetItem, QHBoxLayout, QWidget, QScrollArea)
from PyQt5.QtCore import QThread, pyqtSignal, Qt, QPointF
from PyQt5.QtGui import QPixmap, QImage, QPainter, QFont, QPen, QBrush, QPolygonF, QPainterPath, QColor, QTransform, QDoubleValidator
from ui_main import Ui_MainWindow

from core_engine import (generate_mask_only, extract_selected_phenotypes, re_render_heatmaps,
                         run_batch_kinetics_analysis, export_image_to_format,
                         build_multiband_stack_streaming, crop_geotiff_by_polygon_streaming,
                         ALL_STAGES_ORDER, STAGE_NAME_EN, STAGE_INTERVAL_DEFS, compute_stage_delta_days,
                         RGB_TASKS, MS_TASKS, TEXTURE_RGB_TASKS, TEXTURE_MS_TASKS, TEXTURE_TASKS,
                         LIDAR_TASKS, FUSION_TASKS, PHYSIO_TASKS)
from physio_ui import PhysioInversionDialog, PhysioInversionThread
from lidar3d_ui import LiDAR3DActiveDialog, LiDAR3DThread

CONFIG_FILE = "config.json"
RGB_TASKS_LIST = list(RGB_TASKS)
MS_TASKS_LIST = list(MS_TASKS)
TEXTURE_RGB_LIST = list(TEXTURE_RGB_TASKS)
TEXTURE_MS_LIST = list(TEXTURE_MS_TASKS)
LIDAR_TASKS_LIST = list(LIDAR_TASKS)
FUSION_PH_LIST = ['NDVI_PH', 'NDRE_PH', 'EVI2_PH', 'CIRE_PH']
FUSION_FVC_LIST = ['NDVI_FVC', 'NDRE_FVC']
FUSION_TASKS_LIST = list(FUSION_TASKS)
PHYSIO_TASKS_LIST = list(PHYSIO_TASKS)

# 时序动态表型按生理功能分类定义（已按两年共有4期：拔节-孕穗-抽穗-灌浆对齐优化）
KINETICS_GROUPS = [
    ('kin_grp_expand', '冠层扩展与绿度生长速率', 'Canopy Expansion & Greenness Rates', [
        ('V_FVC', '冠层覆盖扩展速率 (V_FVC)', 'FVC Expansion Rate (V_FVC)', '拔节期', '孕穗期'),
        ('V_EXG', '超绿指数变化速率 (V_EXG)', 'ExG Change Rate (V_EXG)', '拔节期', '孕穗期'),
        ('V_MExG', '修正超绿变化速率 (V_MExG)', 'MExG Change Rate (V_MExG)', '拔节期', '孕穗期'),
        ('V_ExGR', '超绿减超红变化速率 (V_ExGR)', 'ExGR Change Rate (V_ExGR)', '拔节期', '孕穗期'),
        ('V_CIVE', '颜色提取指数变化速率 (V_CIVE)', 'CIVE Change Rate (V_CIVE)', '拔节期', '孕穗期'),
        ('V_VDVI', '可见光差异指数变化速率 (V_VDVI)', 'VDVI Change Rate (V_VDVI)', '拔节期', '孕穗期'),
        ('V_NGBDI', '绿蓝差异指数变化速率 (V_NGBDI)', 'NGBDI Change Rate (V_NGBDI)', '拔节期', '孕穗期'),
        ('V_CARI', '叶绿素吸收指数变化速率 (V_CARI)', 'CARI Change Rate (V_CARI)', '拔节期', '孕穗期'),
    ]),
    ('kin_grp_senescence', '冠层活力与红边衰老速率', 'Canopy Vigor & Red-Edge Senescence', [
        ('V_NDVI', '归一化植被指数变化速率 (V_NDVI)', 'NDVI Change Rate (V_NDVI)', '抽穗期', '灌浆期'),
        ('V_DVI', '差值植被指数变化速率 (V_DVI)', 'DVI Change Rate (V_DVI)', '抽穗期', '灌浆期'),
        ('V_RVI', '比值植被指数变化速率 (V_RVI)', 'RVI Change Rate (V_RVI)', '抽穗期', '灌浆期'),
        ('V_GNDVI', '绿波段归一化变化速率 (V_GNDVI)', 'GNDVI Change Rate (V_GNDVI)', '抽穗期', '灌浆期'),
        ('V_SAVI', '土壤调整指数变化速率 (V_SAVI)', 'SAVI Change Rate (V_SAVI)', '孕穗期', '抽穗期'),
        ('V_CIRE', '红边叶绿素衰老速率 (V_CIRE)', 'CIRE Senescence Rate (V_CIRE)', '抽穗期', '灌浆期'),
        ('V_NDRE', '红边归一化衰老速率 (V_NDRE)', 'NDRE Senescence Rate (V_NDRE)', '抽穗期', '灌浆期'),
        ('V_LCI', '叶绿素指数变化速率 (V_LCI)', 'LCI Change Rate (V_LCI)', '抽穗期', '灌浆期'),
        ('V_OSAVI', '优化土壤调整变化速率 (V_OSAVI)', 'OSAVI Change Rate (V_OSAVI)', '孕穗期', '抽穗期'),
        ('V_EVI2', '双波段增强植被指数速率 (V_EVI2)', 'EVI2 Change Rate (V_EVI2)', '孕穗期', '抽穗期'),
        ('V_MTCI', '陆地叶绿素指数变化速率 (V_MTCI)', 'MTCI Change Rate (V_MTCI)', '抽穗期', '灌浆期'),
        ('V_CIgreen', '绿波段叶绿素变化速率 (V_CIgreen)', 'CIgreen Change Rate (V_CIgreen)', '抽穗期', '灌浆期'),
    ]),
    ('kin_grp_struct', '三维结构与耦合生长速率', '3D Structural & Coupled Growth Rates', [
        ('V_PH', '株高日伸长速率 (V_PH)', 'Plant Height Growth Rate (V_PH)', '拔节期', '抽穗期'),
        ('V_PH_Mean', '平均冠高增长速率 (V_PH_Mean)', 'Mean Canopy Height Rate (V_PH_Mean)', '拔节期', '抽穗期'),
        ('V_Volume', '冠层体积膨胀速率 (V_Volume)', 'Canopy Volume Rate (V_Volume)', '拔节期', '抽穗期'),
        ('V_NDVI_PH', 'NDVI×PH 耦合增长速率 (V_NDVI_PH)', 'NDVI×PH Coupled Rate (V_NDVI_PH)', '拔节期', '抽穗期'),
        ('V_NDRE_PH', 'NDRE×PH 耦合变化速率 (V_NDRE_PH)', 'NDRE×PH Coupled Rate (V_NDRE_PH)', '抽穗期', '灌浆期'),
    ]),
    ('kin_grp_auc', '时序累积积分 (曲线下面积 AUC)', 'Time-Series Cumulative Integral (AUC)', [
        ('AUC_FVC', 'FVC 累积积分 (AUC_FVC)', 'FVC Integral (AUC_FVC)', '拔节期', '灌浆期'),
        ('AUC_EXG', 'EXG 累积积分 (AUC_EXG)', 'EXG Integral (AUC_EXG)', '拔节期', '灌浆期'),
        ('AUC_MExG', 'MExG 累积积分 (AUC_MExG)', 'MExG Integral (AUC_MExG)', '拔节期', '灌浆期'),
        ('AUC_ExGR', 'ExGR 累积积分 (AUC_ExGR)', 'ExGR Integral (AUC_ExGR)', '拔节期', '灌浆期'),
        ('AUC_CIVE', 'CIVE 累积积分 (AUC_CIVE)', 'CIVE Integral (AUC_CIVE)', '拔节期', '灌浆期'),
        ('AUC_VDVI', 'VDVI 累积积分 (AUC_VDVI)', 'VDVI Integral (AUC_VDVI)', '拔节期', '灌浆期'),
        ('AUC_NGBDI', 'NGBDI 累积积分 (AUC_NGBDI)', 'NGBDI Integral (AUC_NGBDI)', '拔节期', '灌浆期'),
        ('AUC_CARI', 'CARI 累积积分 (AUC_CARI)', 'CARI Integral (AUC_CARI)', '拔节期', '灌浆期'),
        ('AUC_NDVI', 'NDVI 累积积分 (AUC_NDVI)', 'NDVI Integral (AUC_NDVI)', '拔节期', '灌浆期'),
        ('AUC_DVI', 'DVI 累积积分 (AUC_DVI)', 'DVI Integral (AUC_DVI)', '拔节期', '灌浆期'),
        ('AUC_RVI', 'RVI 累积积分 (AUC_RVI)', 'RVI Integral (AUC_RVI)', '拔节期', '灌浆期'),
        ('AUC_GNDVI', 'GNDVI 累积积分 (AUC_GNDVI)', 'GNDVI Integral (AUC_GNDVI)', '拔节期', '灌浆期'),
        ('AUC_SAVI', 'SAVI 累积积分 (AUC_SAVI)', 'SAVI Integral (AUC_SAVI)', '拔节期', '灌浆期'),
        ('AUC_CIRE', 'CIRE 累积积分 (AUC_CIRE)', 'CIRE Integral (AUC_CIRE)', '拔节期', '灌浆期'),
        ('AUC_NDRE', 'NDRE 累积积分 (AUC_NDRE)', 'NDRE Integral (AUC_NDRE)', '拔节期', '灌浆期'),
        ('AUC_LCI', 'LCI 累积积分 (AUC_LCI)', 'LCI Integral (AUC_LCI)', '拔节期', '灌浆期'),
        ('AUC_OSAVI', 'OSAVI 累积积分 (AUC_OSAVI)', 'OSAVI Integral (AUC_OSAVI)', '拔节期', '灌浆期'),
        ('AUC_EVI2', 'EVI2 累积积分 (AUC_EVI2)', 'EVI2 Integral (AUC_EVI2)', '拔节期', '灌浆期'),
        ('AUC_MTCI', 'MTCI 累积积分 (AUC_MTCI)', 'MTCI Integral (AUC_MTCI)', '拔节期', '灌浆期'),
        ('AUC_CIgreen', 'CIgreen 累积积分 (AUC_CIgreen)', 'CIgreen Integral (AUC_CIgreen)', '拔节期', '灌浆期'),
        ('AUC_PH', 'PH 累积积分 (AUC_PH)', 'PH Integral (AUC_PH)', '拔节期', '灌浆期'),
        ('AUC_PH_Mean', 'PH_Mean 累积积分 (AUC_PH_Mean)', 'PH_Mean Integral (AUC_PH_Mean)', '拔节期', '灌浆期'),
        ('AUC_Volume', 'Volume 累积积分 (AUC_Volume)', 'Volume Integral (AUC_Volume)', '拔节期', '灌浆期'),
        ('AUC_NDVI_PH', 'NDVI×PH 累积积分 (AUC_NDVI_PH)', 'NDVI×PH Integral (AUC_NDVI_PH)', '拔节期', '灌浆期'),
        ('AUC_NDRE_PH', 'NDRE×PH 累积积分 (AUC_NDRE_PH)', 'NDRE×PH Integral (AUC_NDRE_PH)', '拔节期', '灌浆期'),
    ]),
    ('kin_grp_physio', '反演生理参数速率与积分 (LAI / SPAD / CCC)', 'Inverted Physiological Kinetics (LAI/SPAD/CCC)', [
        ('V_LAI_pred', 'LAI 生长速率 (V_LAI_pred)', 'LAI Growth Rate (V_LAI_pred)', '拔节期', '抽穗期'),
        ('V_SPAD_pred', 'SPAD 持绿速率 (V_SPAD_pred)', 'SPAD Stay-Green Rate (V_SPAD_pred)', '抽穗期', '灌浆期'),
        ('V_CCC_pred', 'CCC 变化速率 (V_CCC_pred)', 'CCC Change Rate (V_CCC_pred)', '拔节期', '灌浆期'),
        ('AUC_LAI_pred', 'LAI 季节累积积分 (AUC_LAI_pred)', 'LAI Seasonal Integral (AUC_LAI_pred)', '拔节期', '灌浆期'),
        ('AUC_SPAD_pred', 'SPAD 季节累积积分 (AUC_SPAD_pred)', 'SPAD Seasonal Integral (AUC_SPAD_pred)', '拔节期', '灌浆期'),
        ('AUC_CCC_pred', 'CCC 季节累积积分 (AUC_CCC_pred)', 'CCC Seasonal Integral (AUC_CCC_pred)', '拔节期', '灌浆期'),
        ('AUC_I_P90', '905 nm 强度 P90 积分 (AUC_I_P90)', '905 nm Intensity P90 Integral (AUC_I_P90)', '拔节期', '灌浆期'),
        ('AUC_I_Mean', '905 nm 均值强度积分 (AUC_I_Mean)', '905 nm Mean Intensity Integral (AUC_I_Mean)', '拔节期', '灌浆期'),
        ('AUC_L_GridVol10', '3D 格网冠层体积积分 (AUC_L_GridVol10)', '3D Gridded Volume Integral (AUC_L_GridVol10)', '拔节期', '灌浆期'),
    ]),
]

DEFAULT_KINETICS_RANGES = {
    code: [s_st, e_st]
    for _, _, _, items in KINETICS_GROUPS
    for code, _, _, s_st, e_st in items
}
ALL_KINETICS_CODES = set(DEFAULT_KINETICS_RANGES.keys())

INTERVAL_KEYS = [k for _, _, k, _ in STAGE_INTERVAL_DEFS]

PLOT_GEOMETRY_PRESETS = {
    'preset_9x1.5': {
        'label_cn': '9.0 × 1.5 m 标准长小区 (13.5 m²，全生育期通用)',
        'label_en': '9.0 × 1.5 m Standard Plot (13.5 m², All-Stage Preset)',
        'params': {
            'STANDARD_PLOT_AREA': '13.5',
            'SLICE_SIZE': '1500',
            'STRIDE': '500',
            'SCORE_THR': '0.6',
            'MERGE_IOU_THR': '0.9',
            'MERGE_IOA_THR': '0.3',
            'ROW_TOLERANCE': '400',
        },
    },
    'preset_4.5x1.5': {
        'label_cn': '4.5 × 1.5 m 紧凑短小区 (6.75 m²，全生育期通用)',
        'label_en': '4.5 × 1.5 m Compact Plot (6.75 m², All-Stage Preset)',
        'params': {
            'STANDARD_PLOT_AREA': '6.75',
            'SLICE_SIZE': '1200',
            'STRIDE': '400',
            'SCORE_THR': '0.6',
            'MERGE_IOU_THR': '0.9',
            'MERGE_IOA_THR': '0.3',
            'ROW_TOLERANCE': '250',
        },
    },
    'custom': {
        'label_cn': '自定义参数 (手动微调)',
        'label_en': 'Custom (Manual Override)',
        'params': {},
    },
}

GLOBAL_PARAMS = {
    'PLOT_PRESET': 'preset_9x1.5',
    'SLICE_SIZE': '1500', 'STRIDE': '500', 'SCORE_THR': '0.6',
    'MERGE_IOU_THR': '0.9', 'MERGE_IOA_THR': '0.3',
    'FIELD_ROTATE_ANGLE': '0', 'ROW_TOLERANCE': '400',
    'PIXEL_AREA': '0.00002601', 'STANDARD_PLOT_AREA': '13.5',
    'PLOT_ORIGIN': 'bottom_left',
    'CANOPY_MASK_MODE': 'dual_modal_chm',
    'CHM_CANOPY_THR': '0.05',
    'CHM_MIN_THR': '0.02',
    'CHM_MAX_THR': '2.0',
    'MS_REFLECTANCE_SCALE': '10000',
    'BOX_WIDTH': '60', 'BOX_HEIGHT': '120', 'BOX_GAP': '10',
    'MARGIN_TOP': '50', 'MARGIN_BOTTOM': '50', 'MARGIN_LEFT': '50',
    'MARGIN_RIGHT': '180', 'TEXT_SCALE_ID': '0.6', 'TEXT_SCALE_VAL': '0.5',
    'VERTICAL_SPACING': '15', 'CB_WIDTH': '30', 'CB_HEIGHT': '400', 'CB_RIGHT_OFFSET': '40',
    'DT_GREENUP_JOINTING': '12',
    'DT_JOINTING_BOOTING': '10',
    'DT_BOOTING_HEADING': '10',
    'DT_HEADING_ANTHESIS': '5',
    'DT_ANTHESIS_FILLING': '5',
}


def load_config():
    global GLOBAL_PARAMS
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
                for k, v in saved.items():
                    if k in GLOBAL_PARAMS:
                        GLOBAL_PARAMS[k] = str(v)
        except Exception:
            pass


def save_config():
    try:
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(GLOBAL_PARAMS, f, indent=4, ensure_ascii=False)
    except Exception:
        pass


CURRENT_LANG = 'EN'
PARAM_TOOLTIPS = {
    'CN': {
        'PLOT_PRESET': '小区规格全生育期预设方案（结合几何粘连自动切分，无需按生育期反复调参）：\n• 9.0 × 1.5 m 标准长小区 (13.5 m²)\n• 4.5 × 1.5 m 紧凑短小区 (6.75 m²)\n• 自定义：手动修改下方任意分割参数时自动切换，保留完全可控性。',
        'SLICE_SIZE': '用于大图切片推理的窗口大小。\n增大可减少切片数量（省时）但增加显存消耗；过小可能把大尺寸小区切碎。',
        'STRIDE': '切片移动步长（需小于切片大小）。\n推荐设为切片大小的1/3到1/2以保证重叠；减小步长会增加检测精度但变慢。',
        'SCORE_THR': 'AI检测置信度阈值 (0~1）。\n增大可过滤杂草假阳性噪点；减小可召回漏检的模糊、稀疏小区。',
        'MERGE_IOU_THR': '相邻重叠切片的交并比合并阈值。\n过小可能导致相邻的两个小区误合并；过大可能导致同一小区断裂成两半。',
        'MERGE_IOA_THR': '交集占最小框面积比例的合并阈值。\n用于处理一个大小区完全包围另一个小小区的异常情况过滤。',
        'FIELD_ROTATE_ANGLE': '田块整体旋转纠偏角度。\n若无人机图像不正则需微调（如输入-4表示逆时针偏转4度），保证行列水平对齐正确。',
        'ROW_TOLERANCE': '同一行内小区Y坐标的判定容差（像素）。\n若同一排的小区在图上高低错落严重，可适当增大此值以防错行。',
        'PIXEL_AREA': '单像素代表的实际面积（平方米）。\n若导入的RGB图像包含地理信息则自动获取；若无地理信息则使用此值计算面积。',
        'STANDARD_PLOT_AREA': '单个小区标准的理论种植面积（平方米）。\n必填！用于辅助计算各小区的植被覆盖度（FVC）。',
        'CANOPY_MASK_MODE': '纯冠层背景过滤模式：\n• exg_otsu：双层自适应局部 Otsu ExG（默认，对齐 COMPAG 论文）；\n• dual_modal_chm：RGB-ExG 与 LiDAR CHM 双模态联合（防衰老黄叶误剔除）；\n• chm_only：纯 CHM 高度阈值掩码；\n• raw_plot：原始小区轮廓不做背景过滤（消融基线）；\n• exg_legacy：旧版 40%-60% 百分位 ExG 过滤。',
        'CHM_CANOPY_THR': '双模态/纯 CHM 掩码判定为冠层的最低高度阈值（米，默认 0.05 m）。',
        'CHM_MIN_THR': 'LiDAR 3D 结构统计的最小有效高度截断（米，默认 0.02 m，滤除地表噪点）。',
        'CHM_MAX_THR': 'LiDAR 3D 结构统计的最大有效高度截断（米，默认 2.0 m，自动剔除异常飞点）。',
        'MS_REFLECTANCE_SCALE': '多光谱反射率统一缩放分母（默认 10000，填 auto 自动推断）。\n固定为 10000 可确保跨年、跨生育期、大疆智图与智慧农业平台导出影像的 DVI/SAVI/OSAVI/EVI2 严格同尺度。'
    },
    'EN': {
        'PLOT_PRESET': 'All-stage plot-geometry segmentation preset (paired with automatic geometric splitting of merged canopies, eliminating stage-by-stage parameter tuning):\n• 9.0 × 1.5 m Standard Plot (13.5 m²)\n• 4.5 × 1.5 m Compact Plot (6.75 m²)\n• Custom: automatically enabled whenever any segmentation parameter below is edited manually.',
        'SLICE_SIZE': 'Window size for image slicing.\nLarger reduces slice count but increases VRAM. Too small may cut large plots.',
        'STRIDE': 'Sliding step size.\nUsually 1/3 to 1/2 of slice size for overlap. Smaller increases accuracy but slower.',
        'SCORE_THR': 'AI confidence threshold (0~1).\nIncrease to filter false positives, decrease to recall missed blurry plots.',
        'MERGE_IOU_THR': 'Intersection-Over-Union merge threshold.\nToo small merges adjacent plots; too large fragments single plots.',
        'MERGE_IOA_THR': 'Intersection-Over-Area threshold.\nUsed to merge overlapping boxes of different sizes.',
        'FIELD_ROTATE_ANGLE': 'Overall field counter-clockwise rotation angle.\nAdjust if drone heading was skewed to fix row/col alignment.',
        'ROW_TOLERANCE': 'Y-coordinate tolerance (pixels) for plots in the same row.\nIncrease if plots in a row are vertically uneven.',
        'PIXEL_AREA': 'Actual area per pixel (m²).\nAuto-computed for both projected (UTM) and geographic (WGS84) GeoTIFFs; fallback for non-geo images.',
        'STANDARD_PLOT_AREA': 'Theoretical standard planting area (m²) for a single plot.\nRequired to calculate Fraction Vegetation Coverage (FVC).',
        'CANOPY_MASK_MODE': 'Canopy background filtering mode:\n• exg_otsu: Dual-level local Otsu ExG (default, COMPAG Sec 3.5);\n• dual_modal_chm: RGB-ExG + LiDAR CHM union (preserves senescing canopy);\n• chm_only: Pure CHM height mask;\n• raw_plot: Raw ST-PRNet plot mask without filtering (ablation baseline);\n• exg_legacy: Legacy 40-60% percentile ExG filter.',
        'CHM_CANOPY_THR': 'Minimum CHM height (m) for canopy inclusion in dual_modal_chm / chm_only mode (default 0.05 m).',
        'CHM_MIN_THR': 'Lower CHM height clamp (m) for 3D structural statistics (default 0.02 m).',
        'CHM_MAX_THR': 'Upper CHM height clamp (m) to reject outlier spikes in 3D structural statistics (default 2.0 m).',
        'MS_REFLECTANCE_SCALE': 'Unified multispectral reflectance divisor (default 10000; set auto for dynamic scaling).\nFixing to 10000 guarantees cross-year and cross-platform consistency for DVI/SAVI/OSAVI/EVI2.'
    }
}

LANG_DICT = {
    'CN': {
        'box_layers': '图层列表', 'box_view': '可视化窗口', 'box_task': '表型提取任务',
        'menu_file': '文件', 'menu_save_proj': '保存项目', 'menu_open_proj': '打开项目',
        'menu_import': '导入图像', 'menu_save_layer': '导出图像',
        'menu_settings': '设置', 'menu_params': '小区分割参数',
        'menu_heatmap_params': '热力图渲染参数', 'menu_stage_intervals': '各时期间隔天数',
        'menu_tools': '工具', 'menu_lang': '语言切换',
        'tool_stack': '多波段融合 (RGB+MS+CHM/LAS)',
        'tool_roi_crop': '一步式旋转 ROI 裁剪 (画布绘制)',
        'tool_batch_roi': '批量复用 ROI 裁剪多期影像',
        'tool_physio': '生理参数反演与 CK 跨年校准 (LAI/SPAD/CCC)',
        'tool_lidar3d': '单机激光雷达 3D 与 905 nm 主动表型反演 (L1)',
        'task_seg': '小区分割', 'task_rgb_root': '可见光表型 (RGB)',
        'task_ms_root': '多光谱表型 (MS)', 'task_tex_root': '冠层纹理表型 (GLCM)',
        'task_lidar_root': '激光雷达 3D 结构表型 (LiDAR)', 'task_fusion_root': '跨模态物理耦合表型 (Fusion)',
        'task_physio_root': '生理反演表型 (LAI/SPAD/CCC)',
        'task_kinetics_root': '时序动态表型 (Time-Series)',
        'task_fvc': '植被覆盖度 (FVC)', 'task_area': '小区面积 (Area)',
        'task_exg': '超绿指数 (ExG)', 'task_mexg': '修正超绿指数 (MExG)',
        'task_exgr': '超绿减超红指数 (ExGR)', 'task_cive': '植被颜色提取指数 (CIVE)',
        'task_vdvi': '可见光差异植被指数 (VDVI)', 'task_ngbdi': '归一化绿蓝差异指数 (NGBDI)',
        'task_cari': '叶绿素吸收反射指数 (CARI)',
        'task_ndvi': '归一化植被指数 (NDVI)', 'task_dvi': '差值植被指数 (DVI)',
        'task_rvi': '比值植被指数 (RVI)', 'task_gndvi': '绿波段归一化植被指数 (GNDVI)',
        'task_savi': '土壤调整植被指数 (SAVI)', 'task_cire': '红边叶绿素指数 (CIRE)',
        'task_ndre': '红边归一化植被指数 (NDRE)', 'task_lci': '叶绿素指数 (LCI)',
        'task_osavi': '优化土壤调整植被指数 (OSAVI)', 'task_evi2': '双波段增强植被指数 (EVI2)',
        'task_mtci': '陆地叶绿素指数 (MTCI)', 'task_cigreen': '绿波段叶绿素指数 (CIgreen)',
        'task_rgb_contrast': 'RGB 对比度 (RGB_Contrast)', 'task_rgb_dissimilarity': 'RGB 相异性 (RGB_Dissimilarity)',
        'task_rgb_homogeneity': 'RGB 同质性 (RGB_Homogeneity)', 'task_rgb_energy': 'RGB 能量 (RGB_Energy)',
        'task_rgb_correlation': 'RGB 相关性 (RGB_Correlation)', 'task_rgb_entropy': 'RGB 信息熵 (RGB_Entropy)',
        'task_nir_contrast': 'NIR 对比度 (NIR_Contrast)', 'task_nir_homogeneity': 'NIR 同质性 (NIR_Homogeneity)',
        'task_nir_entropy': 'NIR 信息熵 (NIR_Entropy)', 'task_re_contrast': '红边对比度 (RE_Contrast)',
        'task_re_homogeneity': '红边同质性 (RE_Homogeneity)', 'task_re_entropy': '红边信息熵 (RE_Entropy)',
        'task_ph': '作物株高 P95 (PH)', 'task_ph_p25': '冠层 25% 分位高 (PH_P25)',
        'task_ph_p50': '冠层中位高度 (PH_P50)', 'task_ph_p75': '冠层 75% 分位高 (PH_P75)',
        'task_ph_p90': '冠层 90% 分位高 (PH_P90)', 'task_ph_mean': '冠层平均高度 (PH_Mean)',
        'task_ph_std': '冠层高度标准差 (PH_Std)', 'task_ph_cv': '冠层高度变异系数 (PH_CV)',
        'task_ph_roughness': '冠层顶部粗糙度 H95-H50 (PH_Roughness)', 'task_crr': '冠层起伏比 (CRR)',
        'task_volume': '冠层体积 (Volume)',
        'task_ndvi_ph': 'NDVI × PH 耦合指数 (NDVI_PH)', 'task_ndre_ph': 'NDRE × PH 耦合指数 (NDRE_PH)',
        'task_evi2_ph': 'EVI2 × PH 耦合指数 (EVI2_PH)', 'task_cire_ph': 'CIRE × PH 耦合指数 (CIRE_PH)',
        'task_ndvi_fvc': 'NDVI × FVC 耦合指数 (NDVI_FVC)', 'task_ndre_fvc': 'NDRE × FVC 耦合指数 (NDRE_FVC)',
        'btn_mask': '1.小区分割', 'btn_pheno': '2.表型提取', 'btn_physio': '3.生理反演', 'btn_ts': '4.时序分析',
        'btn_stop': '终止任务', 'param_title': '小区分割与提取参数', 'param_save': '应用参数',
        'lbl_PLOT_PRESET': '小区规格预设:',
        'lbl_SLICE_SIZE': '切片大小:', 'lbl_STRIDE': '步长:', 'lbl_SCORE_THR': '置信度阈值:',
        'lbl_MERGE_IOU_THR': '重叠交并比:', 'lbl_MERGE_IOA_THR': '重叠交集比:',
        'lbl_FIELD_ROTATE_ANGLE': '纠偏旋转角度:', 'lbl_ROW_TOLERANCE': '行距容差:',
        'lbl_PIXEL_AREA': '单像素面积:', 'lbl_STANDARD_PLOT_AREA': '种植面积:',
        'lbl_CANOPY_MASK_MODE': '冠层过滤模式:', 'lbl_CHM_CANOPY_THR': 'CHM 冠层阈值(m):',
        'lbl_CHM_MIN_THR': 'CHM 最小高度(m):', 'lbl_CHM_MAX_THR': 'CHM 最大高度(m):',
        'lbl_MS_REFLECTANCE_SCALE': '多光谱反射率分母:',
        'lbl_BOX_WIDTH': '小方块宽度:', 'lbl_BOX_HEIGHT': '小方块高度:', 'lbl_BOX_GAP': '小方块间距:',
        'lbl_MARGIN_TOP': '上边缘留白:', 'lbl_MARGIN_BOTTOM': '下边缘留白:',
        'lbl_MARGIN_LEFT': '左边缘留白:', 'lbl_MARGIN_RIGHT': '右留白(含色带):',
        'lbl_TEXT_SCALE_ID': '小区号字号:', 'lbl_TEXT_SCALE_VAL': '表型值字号:',
        'lbl_VERTICAL_SPACING': '文本上下间距:', 'lbl_CB_WIDTH': '色带宽度:',
        'lbl_CB_HEIGHT': '色带最大高度:', 'lbl_CB_RIGHT_OFFSET': '色带右侧偏移:',
        'warn_title': '警告', 'warn_no_photo': '请先导入无人机正射影像底图！',
        'warn_no_mask': '请先执行第1步【小区分割】以获取小区空间几何边界！',
        'warn_no_task': '请在表型提取任务中至少勾选一项需要提取的表型指标！',
        'warn_no_kinetics': '请在右侧【时序动态表型】下至少勾选一项需要计算的 V_VI 或 AUC 指标！',
        'warn_unsaved': '当前项目有未保存的更改。\n是否在退出前保存？',
        'msg_success': '成功',
        'msg_success_mask': '小区分割完成！\n可在左侧图层列表中勾选 Overlay 图查看排号。',
        'msg_success_pheno': '表型参数提取成功！\n汇总表已保存，热力图已加载至左侧图层列表（可通过【文件→导出图像】按需导出）。',
        'status_workspace': '当前项目工作文件夹', 'status_abort': '任务已手动终止。',
        'status_running_mask': '正在进行育种小区分割...',
        'status_running_pheno': '正在执行表型提取与热力图绘制...',
        'status_running_physio': '正在执行 LAI / SPAD / CCC 生理参数反演与 CK 校准...',
        'status_running_ts': '正在执行多指标时序动力学解算与图表渲染...',
        'exg_title': '纯净冠层 EXG 过滤预处理',
        'exg_label': '请选择用于二值分割的可见光(RGB)底图:', 'exg_btn': '开始高通量表型提取'
    },
    'EN': {
        'box_layers': 'Layers', 'box_view': 'View', 'box_task': 'Phenotype',
        'menu_file': 'File', 'menu_save_proj': 'Save Project', 'menu_open_proj': 'Open Project',
        'menu_import': 'Import Image', 'menu_save_layer': 'Output Image',
        'menu_settings': 'Settings', 'menu_params': 'Inference Parameters',
        'menu_heatmap_params': 'Heatmap Rendering Params', 'menu_stage_intervals': 'Stage Interval Days',
        'menu_tools': 'Tools', 'menu_lang': 'Language',
        'tool_stack': 'Multi-Band Layer Stack (RGB+MS+CHM/LAS)',
        'tool_roi_crop': 'One-Step Rotated ROI Crop (Draw)',
        'tool_batch_roi': 'Batch ROI Crop (Reuse Saved ROI)',
        'tool_physio': 'Physiological Inversion & CK Calibration (LAI/SPAD/CCC)',
        'tool_lidar3d': 'Single-Sensor LiDAR 3D & 905 nm Phenotyping (L1)',
        'task_seg': 'Plot Segmentation (Seg)', 'task_rgb_root': 'RGB Phenotypes',
        'task_ms_root': 'Multispectral Phenotypes (MS)', 'task_tex_root': 'Canopy Texture (GLCM)',
        'task_lidar_root': 'LiDAR 3D Structure', 'task_fusion_root': 'Cross-Modal Fusion (VI×Struct)',
        'task_physio_root': 'Physiological Inversion (LAI/SPAD/CCC)',
        'task_kinetics_root': 'Time-Series Dynamics (V_VI / AUC)',
        'task_fvc': 'Fraction Vegetation Coverage (FVC)', 'task_area': 'Plot Area (Area)',
        'task_exg': 'Excess Green Index (ExG)', 'task_mexg': 'Modified Excess Green Index (MExG)',
        'task_exgr': 'Excess Green minus Excess Red (ExGR)', 'task_cive': 'Color Index of Veg Extraction (CIVE)',
        'task_vdvi': 'Visible-band Diff Veg Index (VDVI)', 'task_ngbdi': 'Normalized Green-Blue Diff Index (NGBDI)',
        'task_cari': 'Chlorophyll Absorption Ratio Index (CARI)',
        'task_ndvi': 'Normalized Diff Veg Index (NDVI)', 'task_dvi': 'Difference Vegetation Index (DVI)',
        'task_rvi': 'Ratio Vegetation Index (RVI)', 'task_gndvi': 'Green Normalized Diff Veg Index (GNDVI)',
        'task_savi': 'Soil Adjusted Vegetation Index (SAVI)', 'task_cire': 'Red Edge Chlorophyll Index (CIRE)',
        'task_ndre': 'Normalized Diff Red Edge Index (NDRE)', 'task_lci': 'Leaf Chlorophyll Index (LCI)',
        'task_osavi': 'Optimized Soil Adjusted Veg Index (OSAVI)', 'task_evi2': 'Two-Band Enhanced Veg Index (EVI2)',
        'task_mtci': 'MERIS Terrestrial Chlorophyll Index (MTCI)', 'task_cigreen': 'Green Chlorophyll Index (CIgreen)',
        'task_rgb_contrast': 'RGB Contrast (RGB_Contrast)', 'task_rgb_dissimilarity': 'RGB Dissimilarity (RGB_Dissimilarity)',
        'task_rgb_homogeneity': 'RGB Homogeneity (RGB_Homogeneity)', 'task_rgb_energy': 'RGB Energy (RGB_Energy)',
        'task_rgb_correlation': 'RGB Correlation (RGB_Correlation)', 'task_rgb_entropy': 'RGB Entropy (RGB_Entropy)',
        'task_nir_contrast': 'NIR Contrast (NIR_Contrast)', 'task_nir_homogeneity': 'NIR Homogeneity (NIR_Homogeneity)',
        'task_nir_entropy': 'NIR Entropy (NIR_Entropy)', 'task_re_contrast': 'RedEdge Contrast (RE_Contrast)',
        'task_re_homogeneity': 'RedEdge Homogeneity (RE_Homogeneity)', 'task_re_entropy': 'RedEdge Entropy (RE_Entropy)',
        'task_ph': 'Plant Height P95 (PH)', 'task_ph_p25': 'Canopy Height P25 (PH_P25)',
        'task_ph_p50': 'Canopy Median Height (PH_P50)', 'task_ph_p75': 'Canopy Height P75 (PH_P75)',
        'task_ph_p90': 'Canopy Height P90 (PH_P90)', 'task_ph_mean': 'Mean Canopy Height (PH_Mean)',
        'task_ph_std': 'Canopy Height Std (PH_Std)', 'task_ph_cv': 'Canopy Height CV (PH_CV)',
        'task_ph_roughness': 'Canopy Roughness H95-H50 (PH_Roughness)', 'task_crr': 'Canopy Relief Ratio (CRR)',
        'task_volume': 'Canopy Volume (Volume)',
        'task_ndvi_ph': 'NDVI × PH Coupled Index (NDVI_PH)', 'task_ndre_ph': 'NDRE × PH Coupled Index (NDRE_PH)',
        'task_evi2_ph': 'EVI2 × PH Coupled Index (EVI2_PH)', 'task_cire_ph': 'CIRE × PH Coupled Index (CIRE_PH)',
        'task_ndvi_fvc': 'NDVI × FVC Coupled Index (NDVI_FVC)', 'task_ndre_fvc': 'NDRE × FVC Coupled Index (NDRE_FVC)',
        'btn_mask': '1. Plot Segmentation', 'btn_pheno': '2. Phenotype Extraction', 'btn_physio': '3. Physio Inversion', 'btn_ts': '4. Time-Series Analysis',
        'btn_stop': 'Stop Mission', 'param_title': 'Model & Extraction Parameters', 'param_save': 'Apply Parameters',
        'lbl_PLOT_PRESET': 'Plot Geometry Preset:',
        'lbl_SLICE_SIZE': 'Slice Size:', 'lbl_STRIDE': 'Stride:', 'lbl_SCORE_THR': 'Confidence Threshold:',
        'lbl_MERGE_IOU_THR': 'Merge IOU Threshold:', 'lbl_MERGE_IOA_THR': 'Merge IOA Threshold:',
        'lbl_FIELD_ROTATE_ANGLE': 'Rectification Rotate Angle:', 'lbl_ROW_TOLERANCE': 'Row-Clustering Tolerance:',
        'lbl_PIXEL_AREA': 'Single Pixel Area:', 'lbl_STANDARD_PLOT_AREA': 'Planting Area:',
        'lbl_CANOPY_MASK_MODE': 'Canopy Mask Mode:', 'lbl_CHM_CANOPY_THR': 'CHM Canopy Thr (m):',
        'lbl_CHM_MIN_THR': 'CHM Min Height (m):', 'lbl_CHM_MAX_THR': 'CHM Max Height (m):',
        'lbl_MS_REFLECTANCE_SCALE': 'MS Reflectance Scale:',
        'lbl_BOX_WIDTH': 'Box Width:', 'lbl_BOX_HEIGHT': 'Box Height:', 'lbl_BOX_GAP': 'Box Gap:',
        'lbl_MARGIN_TOP': 'Margin Top:', 'lbl_MARGIN_BOTTOM': 'Margin Bottom:',
        'lbl_MARGIN_LEFT': 'Margin Left:', 'lbl_MARGIN_RIGHT': 'Margin Right(CB):',
        'lbl_TEXT_SCALE_ID': 'ID Font Scale:', 'lbl_TEXT_SCALE_VAL': 'Val Font Scale:',
        'lbl_VERTICAL_SPACING': 'Text Spacing:', 'lbl_CB_WIDTH': 'CB Width:',
        'lbl_CB_HEIGHT': 'CB Max Height:', 'lbl_CB_RIGHT_OFFSET': 'CB Right Offset:',
        'warn_title': 'Warning', 'warn_no_photo': 'Please load satellite/UAV orthophotos first!',
        'warn_no_mask': 'Please run block segmentation first to get plot geometry bounds!',
        'warn_no_task': 'No RGB/MS/LiDAR extraction tasks checked in tree view!',
        'warn_no_kinetics': 'Please check at least one V_VI or AUC metric under [Time-Series Dynamics]!',
        'warn_unsaved': 'You have unsaved changes in the current project.\nDo you want to save before exiting?',
        'msg_success': 'Success',
        'msg_success_mask': 'Plot masks generated successfully!\nYou can check row/column alignments by selecting the Overlay image.',
        'msg_success_pheno': 'Phenotype extraction complete!\nSummary Excel saved. Export heatmaps via [File -> Output Image].',
        'status_workspace': 'Current Workspace', 'status_abort': 'Execution aborted manually.',
        'status_running_mask': 'Running automatic breeding plot segmentation...',
        'status_running_pheno': 'Extracting plot phenotypes and rendering heatmaps...',
        'status_running_physio': 'Running LAI / SPAD / CCC physiological inversion & CK calibration...',
        'status_running_ts': 'Running multi-trait time-series kinetics and rendering figures...',
        'exg_title': 'Pure Canopy EXG Filtration Preprocessing',
        'exg_label': 'Select Base RGB Layer for Binary Segmentation:', 'exg_btn': 'Launch Batch Extraction'
    }
}

TASK_BAND_REQUIREMENTS = {
    'Seg': ['可见光 / 多波段融合图'],
    'NDVI': ['NIR (近红外)', 'Red (红光)'], 'DVI': ['NIR (近红外)', 'Red (红光)'],
    'RVI': ['NIR (近红外)', 'Red (红光)'], 'GNDVI': ['NIR (近红外)', 'Green (绿光)'],
    'SAVI': ['NIR (近红外)', 'Red (红光)'], 'CIRE': ['NIR (近红外)', 'RedEdge (红边)'],
    'NDRE': ['NIR (近红外)', 'RedEdge (红边)'], 'LCI': ['NIR (近红外)', 'RedEdge (红边)', 'Red (红光)'],
    'OSAVI': ['NIR (近红外)', 'Red (红光)'], 'EVI2': ['NIR (近红外)', 'Red (红光)'],
    'MTCI': ['NIR (近红外)', 'RedEdge (红边)', 'Red (红光)'], 'CIgreen': ['NIR (近红外)', 'Green (绿光)'],
    'RGB_Contrast': ['可见光 / 多波段融合图'], 'RGB_Dissimilarity': ['可见光 / 多波段融合图'],
    'RGB_Homogeneity': ['可见光 / 多波段融合图'], 'RGB_Energy': ['可见光 / 多波段融合图'],
    'RGB_Correlation': ['可见光 / 多波段融合图'], 'RGB_Entropy': ['可见光 / 多波段融合图'],
    'NIR_Contrast': ['NIR (近红外)'], 'NIR_Homogeneity': ['NIR (近红外)'], 'NIR_Entropy': ['NIR (近红外)'],
    'RE_Contrast': ['RedEdge (红边)'], 'RE_Homogeneity': ['RedEdge (红边)'], 'RE_Entropy': ['RedEdge (红边)'],
    'PH': ['冠层高度模型 (CHM)'], 'PH_P25': ['冠层高度模型 (CHM)'], 'PH_P50': ['冠层高度模型 (CHM)'],
    'PH_P75': ['冠层高度模型 (CHM)'], 'PH_P90': ['冠层高度模型 (CHM)'], 'PH_Mean': ['冠层高度模型 (CHM)'],
    'PH_Std': ['冠层高度模型 (CHM)'], 'PH_CV': ['冠层高度模型 (CHM)'], 'PH_Roughness': ['冠层高度模型 (CHM)'],
    'CRR': ['冠层高度模型 (CHM)'], 'Volume': ['冠层高度模型 (CHM)'],
    'NDVI_PH': ['NIR (近红外)', 'Red (红光)', '冠层高度模型 (CHM)'],
    'NDRE_PH': ['NIR (近红外)', 'RedEdge (红边)', '冠层高度模型 (CHM)'],
    'EVI2_PH': ['NIR (近红外)', 'Red (红光)', '冠层高度模型 (CHM)'],
    'CIRE_PH': ['NIR (近红外)', 'RedEdge (红边)', '冠层高度模型 (CHM)'],
    'NDVI_FVC': ['NIR (近红外)', 'Red (红光)'],
    'NDRE_FVC': ['NIR (近红外)', 'RedEdge (红边)'],
    'FVC': ['FVC'], 'Area': ['Area'], 'EXG': ['EXG'], 'MExG': ['MExG'],
    'ExGR': ['ExGR'], 'CIVE': ['CIVE'], 'VDVI': ['VDVI'], 'NGBDI': ['NGBDI'], 'CARI': ['CARI']
}


def custom_question_box(parent, title, text):
    msg_box = QMessageBox(parent)
    msg_box.setWindowTitle(title)
    msg_box.setText(text)
    msg_box.setIcon(QMessageBox.Question)
    yes_btn = msg_box.addButton("是" if CURRENT_LANG == 'CN' else "Yes", QMessageBox.YesRole)
    no_btn = msg_box.addButton("否" if CURRENT_LANG == 'CN' else "No", QMessageBox.NoRole)
    msg_box.addButton("取消" if CURRENT_LANG == 'CN' else "Cancel", QMessageBox.RejectRole)
    msg_box.exec_()
    clicked = msg_box.clickedButton()
    return QMessageBox.Yes if clicked == yes_btn else (QMessageBox.No if clicked == no_btn else QMessageBox.Cancel)


class _NorthArrowOverlay(QWidget):
    """固定于画布右上角的透明指北针浮层（挂载在 QGraphicsView 本身，不随 viewport 平移/拖拽移动）"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setFixedSize(44, 68)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        cx, cy = self.width() / 2.0, 46.0
        n_path = QPainterPath()
        n_path.addText(cx - 8.5, cy - 24.0, QFont("Microsoft YaHei", 15, QFont.Bold), "N")
        painter.setPen(QPen(Qt.black, 1, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.setBrush(QBrush(QColor("#FFD54F")))
        painter.drawPath(n_path)
        painter.drawPolygon(QPolygonF([
            QPointF(cx, cy - 18.0),
            QPointF(cx - 10.0, cy + 12.0),
            QPointF(cx, cy + 5.0),
            QPointF(cx + 10.0, cy + 12.0),
        ]))
        painter.end()


class GSCanvas(QGraphicsView):
    roi_finished = pyqtSignal(list)
    roi_cancelled = pyqtSignal()
    roi_status_changed = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.setRenderHint(QPainter.Antialiasing, True)
        self.setRenderHint(QPainter.SmoothPixmapTransform, True)
        self.setDragMode(QGraphicsView.NoDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.pixmap_item = QGraphicsPixmapItem()
        self.scene.addItem(self.pixmap_item)
        self.resolution = 0.05
        self.active_colorbar_range = None

        self.current_image_path = None
        self.orig_width = 0
        self.orig_height = 0
        self.disp_width = 0
        self.disp_height = 0

        self.roi_mode = False
        self._roi_closed = False
        self._roi_points = []
        self._roi_items = []
        self._roi_rubber_line = None
        self._is_panning = False
        self._pan_last_pos = None

        # 挂载在 QGraphicsView（而非 viewport）的固定 HUD 浮层：拖拽平移/缩放时绝对静止、无残影
        self._north_overlay = _NorthArrowOverlay(self)
        self._north_overlay.show()
        self._north_overlay.raise_()

        self._roi_banner = QLabel(self)
        self._roi_banner.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._roi_banner.setWordWrap(True)
        self._roi_banner.setStyleSheet(
            "QLabel {"
            "  background-color: rgba(20, 40, 24, 215);"
            "  color: #FFFFFF;"
            "  border: 1.5px solid #00E676;"
            "  border-radius: 6px;"
            "  padding: 6px 12px;"
            "  font-family: 'Microsoft YaHei', 'Segoe UI', Arial;"
            "  font-size: 13px;"
            "  font-weight: bold;"
            "}"
        )
        self._roi_banner.hide()
        self.refresh_hud_language()
        self._position_overlays()

    def refresh_hud_language(self):
        banner = (
            "ROI 绘制模式：左键逐点连线 | 按住中键拖动 | 滚轮缩放 | Backspace 撤销 | 点击起点或右键闭合生成多边形 | Esc 取消"
            if CURRENT_LANG == 'CN' else
            "ROI Draw Mode: Left-click add vertex | Middle-drag pan | Wheel zoom | Backspace undo | Click start or Right-click to close | Esc cancel"
        )
        self._roi_banner.setText(banner)
        self._position_overlays()

    def _position_overlays(self):
        vp = self.viewport().geometry()
        if vp.width() <= 0 or vp.height() <= 0:
            vp = self.rect()
        # 指北针固定右上角
        nx = max(vp.left() + 8, vp.right() - self._north_overlay.width() - 10)
        ny = vp.top() + 10
        self._north_overlay.move(nx, ny)
        self._north_overlay.raise_()

        # ROI 操作提示固定左上角：优先单行完整自适应宽度，仅当画布过窄时自动折行（绝不溢出边框）
        max_w = max(220, vp.width() - self._north_overlay.width() - 36)
        self._roi_banner.setWordWrap(False)
        self._roi_banner.setMinimumWidth(0)
        self._roi_banner.setMaximumWidth(16777215)
        self._roi_banner.adjustSize()
        if self._roi_banner.width() > max_w:
            self._roi_banner.setWordWrap(True)
            self._roi_banner.setFixedWidth(max_w)
            self._roi_banner.adjustSize()
        self._roi_banner.move(vp.left() + 12, vp.top() + 12)
        if self.roi_mode:
            self._roi_banner.raise_()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position_overlays()

    def showEvent(self, event):
        super().showEvent(event)
        self._position_overlays()

    def load_image(self, img_path):
        self.cancel_roi_mode(emit_signal=False)
        if not img_path or not os.path.exists(img_path):
            self.scene.clear()
            self._roi_items = []
            self._roi_rubber_line = None
            self.pixmap_item = QGraphicsPixmapItem()
            self.scene.addItem(self.pixmap_item)
            self.current_image_path = None
            self.orig_width = self.orig_height = self.disp_width = self.disp_height = 0
            return
        try:
            if img_path.lower().endswith(('.png', '.jpg', '.jpeg')):
                pixmap = QPixmap(img_path)
                orig_w, orig_h = pixmap.width(), pixmap.height()
                disp_w, disp_h = orig_w, orig_h
            else:
                import cv2
                from rasterio.windows import Window
                with rasterio.open(img_path) as src:
                    orig_w, orig_h = src.width, src.height
                    max_dim = max(src.width, src.height)
                    scale = 4096.0 / max_dim if max_dim > 4096 else 1.0
                    out_h = max(1, int(round(src.height * scale)))
                    out_w = max(1, int(round(src.width * scale)))
                    read_bands = [1, 2, 3] if src.count >= 3 else [1]
                    has_ovr = bool(src.overviews(1))

                    if max_dim > 8192 and not has_ovr:
                        # 超大无金字塔 BigTIFF：按 1024 行流式降采样读取，峰值内存 < 180 MB，避免显示截断或 OOM
                        strip_h = 1024
                        img_rgb = np.zeros((out_h, out_w, 3), dtype=np.uint8)
                        # 先快速抽样中心条带判断量纲，避免整图 float32 缓存
                        mid_r = max(0, (src.height // 2) - 128)
                        probe = src.read(read_bands, window=Window(0, mid_r, src.width, min(256, src.height - mid_r))).astype(np.float32)
                        p_max = float(np.nanmax(probe)) if probe.size > 0 and np.any(np.isfinite(probe)) else 255.0
                        p_min = float(np.nanmin(probe)) if probe.size > 0 and np.any(np.isfinite(probe)) else 0.0
                        del probe
                        for r0 in range(0, src.height, strip_h):
                            h_cur = min(strip_h, src.height - r0)
                            y0 = int(round(r0 * out_h / float(src.height)))
                            y1 = int(round((r0 + h_cur) * out_h / float(src.height)))
                            if y1 <= y0:
                                continue
                            raw_s = src.read(read_bands, window=Window(0, r0, src.width, h_cur)).astype(np.float32)
                            if len(read_bands) < 3:
                                g = raw_s[0]
                                denom = (p_max - p_min) if (p_max != p_min) else 1.0
                                g_u8 = np.clip(np.nan_to_num((g - p_min) / denom * 255.0, nan=0.0), 0, 255).astype(np.uint8)
                                s_rgb = cv2.merge([g_u8, g_u8, g_u8])
                            else:
                                s_f = np.moveaxis(raw_s[:3], 0, -1)
                                if p_max > 255.0:
                                    s_f = s_f * (255.0 / p_max)
                                elif 0 < p_max <= 1.5:
                                    s_f = s_f * 255.0
                                s_rgb = np.clip(np.nan_to_num(s_f, nan=0.0), 0, 255).astype(np.uint8)
                            img_rgb[y0:y1, :, :] = cv2.resize(s_rgb, (out_w, y1 - y0), interpolation=cv2.INTER_AREA)
                            del raw_s, s_rgb
                    else:
                        data = src.read(read_bands,
                                        out_shape=(len(read_bands), out_h, out_w),
                                        resampling=rasterio.enums.Resampling.bilinear)
                        if len(read_bands) < 3:
                            gray = data[0].astype(np.float32)
                            min_v, max_v = np.nanmin(gray), np.nanmax(gray)
                            denom = max_v - min_v if max_v != min_v else 1.0
                            gray = np.clip(np.nan_to_num((gray - min_v) / denom * 255.0, nan=0.0), 0, 255).astype(np.uint8)
                            img_rgb = cv2.merge([gray, gray, gray])
                        else:
                            img_rgb = np.moveaxis(data[:3], 0, -1).astype(np.float32)
                            max_v = np.nanmax(img_rgb)
                            if max_v > 255.0: img_rgb = img_rgb / max_v * 255.0
                            elif 0 < max_v <= 1.5: img_rgb = img_rgb * 255.0
                            img_rgb = np.clip(np.nan_to_num(img_rgb, nan=0.0), 0, 255).astype(np.uint8)
                    h, w, c = img_rgb.shape
                    disp_w, disp_h = w, h
                    pixmap = QPixmap.fromImage(QImage(img_rgb.tobytes(), w, h, w * c, QImage.Format_RGB888).copy())
            self.current_image_path = img_path
            self.orig_width, self.orig_height = int(orig_w), int(orig_h)
            self.disp_width, self.disp_height = int(disp_w), int(disp_h)
            self.pixmap_item.setPixmap(pixmap)
            self.scene.setSceneRect(self.pixmap_item.boundingRect())
            self.fitInView(self.pixmap_item.boundingRect(), Qt.KeepAspectRatio)
        except Exception:
            traceback.print_exc()

    def _clear_roi_graphics(self):
        for it in self._roi_items:
            if it.scene() is self.scene:
                self.scene.removeItem(it)
        self._roi_items = []
        if self._roi_rubber_line is not None:
            if self._roi_rubber_line.scene() is self.scene:
                self.scene.removeItem(self._roi_rubber_line)
            self._roi_rubber_line = None

    def start_roi_mode(self):
        self._clear_roi_graphics()
        self._roi_points = []
        self._roi_closed = False
        self.roi_mode = True
        self._is_panning = False
        self.setDragMode(QGraphicsView.NoDrag)
        self.viewport().setCursor(Qt.CrossCursor)
        self.setFocus()
        self.refresh_hud_language()
        self._roi_banner.show()
        self._position_overlays()
        msg = ("ROI 绘制模式：左键逐点连线 | 按住鼠标中键拖动图像 | 滚轮缩放 | Backspace 撤销 | 点击起点重合或右键闭合生成多边形 | Esc 取消"
               if CURRENT_LANG == 'CN' else
               "ROI Draw Mode: Left-click add vertices | Middle-drag to pan | Wheel to zoom | Backspace undo | Click start vertex or Right-click to close polygon | Esc cancel")
        self.roi_status_changed.emit(msg)

    def cancel_roi_mode(self, emit_signal=True):
        was_active = self.roi_mode
        self.roi_mode = False
        self._roi_closed = False
        self._is_panning = False
        self._roi_points = []
        self._clear_roi_graphics()
        self.setDragMode(QGraphicsView.NoDrag)
        self.viewport().unsetCursor()
        self._roi_banner.hide()
        if was_active and emit_signal:
            self.roi_cancelled.emit()

    def _is_near_start_point(self, view_pos, tol_px=12.0):
        if len(self._roi_points) < 3:
            return False
        start_vp = self.mapFromScene(self._roi_points[0])
        dx = float(view_pos.x() - start_vp.x())
        dy = float(view_pos.y() - start_vp.y())
        return (dx * dx + dy * dy) <= (tol_px * tol_px)

    def _finish_roi_polygon(self):
        full_pts = self._map_roi_points_to_full_res()
        self.roi_mode = False
        self._roi_closed = True
        self._is_panning = False
        self.viewport().unsetCursor()
        self._roi_banner.hide()
        # 闭合瞬间正式生成并展示填充多边形（ENVI 风格）
        self._redraw_roi_overlay(cursor_scene_pt=None, snap_start=False)
        self.roi_finished.emit(full_pts)

    def _redraw_roi_overlay(self, cursor_scene_pt=None, snap_start=False):
        self._clear_roi_graphics()
        if not self._roi_points:
            return
        scale_est = max(1e-6, abs(self.transform().m11()))
        inv_s = 1.0 / scale_est
        pen_w = max(1.5, 2.2 * inv_s)
        rad = max(2.5, 4.5 * inv_s)

        if self._roi_closed and len(self._roi_points) >= 3:
            # 仅在右键闭合或与起点重合后才生成闭合多边形
            poly = QPolygonF(self._roi_points)
            poly_item = QGraphicsPolygonItem(poly)
            poly_item.setPen(QPen(QColor("#00E676"), pen_w, Qt.SolidLine))
            poly_item.setBrush(QBrush(QColor(0, 230, 118, 60)))
            poly_item.setZValue(10)
            self.scene.addItem(poly_item)
            self._roi_items.append(poly_item)
        elif len(self._roi_points) >= 2:
            # 绘制过程中只显示逐点折线，不提前闭合填充多边形
            for i in range(len(self._roi_points) - 1):
                p0, p1 = self._roi_points[i], self._roi_points[i + 1]
                line_item = QGraphicsLineItem(p0.x(), p0.y(), p1.x(), p1.y())
                line_item.setPen(QPen(QColor("#00E676"), pen_w, Qt.SolidLine))
                line_item.setZValue(10)
                self.scene.addItem(line_item)
                self._roi_items.append(line_item)

        for idx, pt in enumerate(self._roi_points):
            r_cur = rad * 1.45 if (idx == 0 and snap_start and not self._roi_closed) else rad
            dot = QGraphicsEllipseItem(pt.x() - r_cur, pt.y() - r_cur, r_cur * 2.0, r_cur * 2.0)
            if idx == 0 and snap_start and not self._roi_closed:
                dot.setPen(QPen(QColor("#FFFFFF"), max(1.5, 2.0 * inv_s)))
                dot.setBrush(QBrush(QColor("#FFAB00")))
            else:
                dot.setPen(QPen(QColor("#1B5E20"), max(1.0, 1.2 * inv_s)))
                dot.setBrush(QBrush(QColor("#FFEA00") if idx == 0 else QColor("#76FF03")))
            dot.setZValue(12)
            self.scene.addItem(dot)
            self._roi_items.append(dot)

        if (not self._roi_closed) and cursor_scene_pt is not None and len(self._roi_points) >= 1:
            last_pt = self._roi_points[-1]
            target_pt = self._roi_points[0] if snap_start else cursor_scene_pt
            rline = QGraphicsLineItem(last_pt.x(), last_pt.y(), target_pt.x(), target_pt.y())
            rpen = QPen(QColor("#00E676") if snap_start else QColor("#FFD54F"), max(1.2, 1.8 * inv_s), Qt.DashLine)
            rline.setPen(rpen)
            rline.setZValue(11)
            self.scene.addItem(rline)
            self._roi_rubber_line = rline

    def _map_roi_points_to_full_res(self):
        sx = (self.orig_width / float(self.disp_width)) if self.disp_width > 0 else 1.0
        sy = (self.orig_height / float(self.disp_height)) if self.disp_height > 0 else 1.0
        return [(pt.x() * sx, pt.y() * sy) for pt in self._roi_points]

    def mousePressEvent(self, event):
        # 全局改为鼠标中键按住拖动图像（无论普通浏览还是 ROI 绘制模式）
        if event.button() == Qt.MiddleButton:
            self._is_panning = True
            self._pan_last_pos = event.pos()
            self.viewport().setCursor(Qt.ClosedHandCursor)
            event.accept()
            return

        if self.roi_mode:
            if event.button() == Qt.LeftButton:
                # 顶点数 >= 3 且点击位置与起点重合（屏幕容差 <= 12 px）-> 闭合生成多边形
                if self._is_near_start_point(event.pos()):
                    self._finish_roi_polygon()
                    event.accept()
                    return
                sc_pt = self.mapToScene(event.pos())
                x = min(max(0.0, sc_pt.x()), float(max(1, self.disp_width)))
                y = min(max(0.0, sc_pt.y()), float(max(1, self.disp_height)))
                self._roi_points.append(QPointF(x, y))
                self._redraw_roi_overlay(QPointF(x, y), snap_start=False)
                n = len(self._roi_points)
                msg = (f"已标注 {n} 个顶点" + ("（点击起点重合或鼠标右键闭合生成多边形）" if n >= 3 else "（至少标注 3 个顶点）")
                       if CURRENT_LANG == 'CN' else
                       f"{n} vertex/vertices placed" + (" (Click start point or Right-click to close polygon)" if n >= 3 else " (need at least 3)"))
                self.roi_status_changed.emit(msg)
                event.accept()
                return
            if event.button() == Qt.RightButton:
                if len(self._roi_points) >= 3:
                    self._finish_roi_polygon()
                else:
                    msg = ("顶点数不足 3 个，请继续左键点击添加顶点（按 Esc 可取消）"
                           if CURRENT_LANG == 'CN' else
                           "Need at least 3 vertices before closing (press Esc to cancel)")
                    self.roi_status_changed.emit(msg)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._is_panning and self._pan_last_pos is not None:
            delta = event.pos() - self._pan_last_pos
            self._pan_last_pos = event.pos()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            event.accept()
            return
        if self.roi_mode:
            if self._roi_points:
                sc_pt = self.mapToScene(event.pos())
                snap = self._is_near_start_point(event.pos())
                self._redraw_roi_overlay(sc_pt, snap_start=snap)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MiddleButton and self._is_panning:
            self._is_panning = False
            self._pan_last_pos = None
            if self.roi_mode:
                self.viewport().setCursor(Qt.CrossCursor)
            else:
                self.viewport().unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if self.roi_mode:
            if event.key() == Qt.Key_Escape:
                self.cancel_roi_mode(emit_signal=True)
                event.accept()
                return
            if event.key() == Qt.Key_Backspace or (event.key() == Qt.Key_Z and (event.modifiers() & Qt.ControlModifier)):
                if self._roi_points:
                    self._roi_points.pop()
                    self._redraw_roi_overlay()
                    n = len(self._roi_points)
                    msg = (f"已撤销上一顶点，当前剩余 {n} 个顶点" if CURRENT_LANG == 'CN'
                           else f"Undid last vertex ({n} remaining)")
                    self.roi_status_changed.emit(msg)
                event.accept()
                return
        super().keyPressEvent(event)

    def wheelEvent(self, event):
        mouse_pos = self.mapToScene(event.pos())
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(factor, factor)
        delta = self.mapToScene(event.pos()) - mouse_pos
        self.translate(delta.x(), delta.y())
        if self.roi_mode and self._roi_points:
            self._redraw_roi_overlay()


class SegParameterDialog(QDialog):
    MASK_MODE_OPTIONS = [
        ('dual_modal_chm', 'RGB-ExG + LiDAR CHM 双模态 (dual_modal_chm，推荐)', 'Dual-Modal RGB-ExG + CHM (dual_modal_chm, Recommended)'),
        ('exg_otsu', '局部 Otsu ExG 纯冠层 (exg_otsu)', 'Local Otsu ExG Pure Canopy (exg_otsu)'),
        ('chm_only', '纯 LiDAR CHM 高度掩码 (chm_only)', 'Pure LiDAR CHM Height Mask (chm_only)'),
        ('raw_plot', '原始小区掩码无过滤 (raw_plot)', 'Raw Plot Mask - No Filtering (raw_plot)'),
        ('exg_legacy', '旧版 40-60% 百分位 ExG (exg_legacy)', 'Legacy Percentile ExG (exg_legacy)'),
    ]
    PRESET_CONTROLLED_KEYS = ('STANDARD_PLOT_AREA', 'SLICE_SIZE', 'STRIDE', 'SCORE_THR', 'MERGE_IOU_THR', 'MERGE_IOA_THR', 'ROW_TOLERANCE')

    def __init__(self, parent=None):
        super().__init__(parent)
        cn = (CURRENT_LANG == 'CN')
        t = LANG_DICT[CURRENT_LANG]
        self.tooltips = PARAM_TOOLTIPS[CURRENT_LANG]
        self.setWindowTitle(t['param_title'])
        self.setMinimumWidth(560)
        self._applying_preset = False
        self.inputs = {}

        root_layout = QVBoxLayout(self)

        def _make_row(key, ctrl):
            btn_help = QPushButton("?")
            btn_help.setFixedWidth(24)
            btn_help.setCursor(Qt.PointingHandCursor)
            btn_help.setStyleSheet("QPushButton{background:transparent;color:#1976D2;font-weight:bold;font-size:15px;border:none;} QPushButton:hover{color:#0D47A1;}")
            btn_help.clicked.connect(lambda _, k=key: QMessageBox.information(self, "参数说明" if cn else "Parameter Info", self.tooltips.get(k, "")))
            hbox = QHBoxLayout()
            hbox.setContentsMargins(0, 0, 0, 0)
            hbox.addWidget(ctrl, 1)
            hbox.addWidget(btn_help)
            w = QWidget()
            w.setLayout(hbox)
            return w

        # Group 1: Plot Geometry Preset & Field Layout (Primary User Controls)
        gb_geom = QGroupBox("1. 小区规格全生育期预设与田块几何" if cn else "1. All-Stage Plot Geometry Preset && Field Layout")
        f_geom = QFormLayout(gb_geom)
        self.combo_preset = QComboBox()
        for pcode, pinfo in PLOT_GEOMETRY_PRESETS.items():
            self.combo_preset.addItem(pinfo['label_cn'] if cn else pinfo['label_en'], pcode)
        cur_preset = str(GLOBAL_PARAMS.get('PLOT_PRESET', 'preset_9x1.5')).strip()
        p_idx = self.combo_preset.findData(cur_preset)
        self.combo_preset.setCurrentIndex(p_idx if p_idx >= 0 else 0)
        self.combo_preset.currentIndexChanged.connect(self._on_preset_changed)
        self.inputs['PLOT_PRESET'] = self.combo_preset
        f_geom.addRow(t.get('lbl_PLOT_PRESET', 'PLOT_PRESET:'), _make_row('PLOT_PRESET', self.combo_preset))

        for k in ('FIELD_ROTATE_ANGLE', 'STANDARD_PLOT_AREA', 'PIXEL_AREA'):
            le = QLineEdit(str(GLOBAL_PARAMS.get(k, '')))
            if k in self.PRESET_CONTROLLED_KEYS:
                le.textEdited.connect(self._on_manual_seg_edit)
            self.inputs[k] = le
            f_geom.addRow(t.get(f'lbl_{k}', f"{k}:"), _make_row(k, le))
        root_layout.addWidget(gb_geom)

        # Group 2: Model Inference & Splitting Parameters (Auto-Filled by Preset, Manually Overridable)
        gb_seg = QGroupBox(
            "2. 模型分割参数（预设自动填充，支持手动微调）" if cn else
            "2. Model Segmentation Parameters (Preset Auto-Filled; Manual Override)"
        )
        f_seg = QFormLayout(gb_seg)
        for k in ('SLICE_SIZE', 'STRIDE', 'SCORE_THR', 'MERGE_IOU_THR', 'MERGE_IOA_THR', 'ROW_TOLERANCE'):
            le = QLineEdit(str(GLOBAL_PARAMS.get(k, '')))
            le.textEdited.connect(self._on_manual_seg_edit)
            self.inputs[k] = le
            f_seg.addRow(t.get(f'lbl_{k}', f"{k}:"), _make_row(k, le))
        root_layout.addWidget(gb_seg)

        # Group 3: Canopy Background Masking & Radiometric Scaling
        gb_mask = QGroupBox("3. 冠层背景过滤与辐射定标" if cn else "3. Canopy Background Filtering && Radiometric Scaling")
        f_mask = QFormLayout(gb_mask)
        cb_mask = QComboBox()
        for code, cn_lbl, en_lbl in self.MASK_MODE_OPTIONS:
            cb_mask.addItem(cn_lbl if cn else en_lbl, code)
        m_idx = cb_mask.findData(str(GLOBAL_PARAMS.get('CANOPY_MASK_MODE', 'dual_modal_chm')).strip().lower())
        if m_idx >= 0:
            cb_mask.setCurrentIndex(m_idx)
        self.inputs['CANOPY_MASK_MODE'] = cb_mask
        f_mask.addRow(t.get('lbl_CANOPY_MASK_MODE', 'CANOPY_MASK_MODE:'), _make_row('CANOPY_MASK_MODE', cb_mask))
        for k in ('CHM_CANOPY_THR', 'CHM_MIN_THR', 'CHM_MAX_THR', 'MS_REFLECTANCE_SCALE'):
            le = QLineEdit(str(GLOBAL_PARAMS.get(k, '')))
            self.inputs[k] = le
            f_mask.addRow(t.get(f'lbl_{k}', f"{k}:"), _make_row(k, le))
        root_layout.addWidget(gb_mask)

        btn_save = QPushButton(t['param_save'])
        btn_save.clicked.connect(self.save_params)
        btn_save.setStyleSheet("background-color:#2E7D32;color:white;padding:8px;font-weight:bold;border-radius:4px;")
        root_layout.addWidget(btn_save)

    def _on_preset_changed(self):
        pcode = str(self.combo_preset.currentData())
        pvals = PLOT_GEOMETRY_PRESETS.get(pcode, {}).get('params', {})
        if not pvals:
            return
        self._applying_preset = True
        try:
            for k, val in pvals.items():
                if k in self.inputs and isinstance(self.inputs[k], QLineEdit):
                    self.inputs[k].setText(str(val))
        finally:
            self._applying_preset = False

    def _on_manual_seg_edit(self):
        if self._applying_preset:
            return
        c_idx = self.combo_preset.findData('custom')
        if c_idx >= 0 and self.combo_preset.currentIndex() != c_idx:
            self.combo_preset.blockSignals(True)
            self.combo_preset.setCurrentIndex(c_idx)
            self.combo_preset.blockSignals(False)

    def save_params(self):
        for k, ctrl in self.inputs.items():
            if isinstance(ctrl, QComboBox):
                GLOBAL_PARAMS[k] = str(ctrl.currentData())
            else:
                GLOBAL_PARAMS[k] = ctrl.text().strip()
        save_config()
        self.accept()


class HeatmapParameterDialog(QDialog):
    params_saved = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        t = LANG_DICT[CURRENT_LANG]
        self.tooltips = PARAM_TOOLTIPS[CURRENT_LANG]
        self.setWindowTitle(t['menu_heatmap_params'])
        self.setMinimumWidth(350)
        layout = QFormLayout(self)
        self.inputs = {}
        skip_keys = set(self.tooltips.keys()) | {'PLOT_ORIGIN', 'PLOT_PRESET'} | set(INTERVAL_KEYS)
        for k, v in GLOBAL_PARAMS.items():
            if k not in skip_keys:
                le = QLineEdit(str(v))
                self.inputs[k] = le
                layout.addRow(t.get(f'lbl_{k}', f"{k}:"), le)
        btn_save = QPushButton(t['param_save'])
        btn_save.clicked.connect(self.save_params)
        btn_save.setStyleSheet("background-color:#0288D1;color:white;padding:8px;font-weight:bold;border-radius:4px;")
        layout.addRow("", btn_save)

    def save_params(self):
        for k, le in self.inputs.items():
            GLOBAL_PARAMS[k] = le.text()
        save_config()
        self.accept()
        self.params_saved.emit()


class StageIntervalDialog(QDialog):
    """左上角【设置】→【各时期间隔天数】配置弹窗（含速率 V_VI 与 AUC_VI 分别批量指定起止生育期）"""
    batch_span_applied = pyqtSignal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("各时期间隔天数 (Δt)" if CURRENT_LANG == 'CN' else "Stage Interval Days (Δt)")
        self.setMinimumWidth(450)
        layout = QFormLayout(self)
        tip = QLabel("设置相邻生育期之间的实际间隔天数，跨生育期指标将自动累加：" if CURRENT_LANG == 'CN'
                     else "Set interval days between adjacent growth stages (auto-summed across spans):")
        tip.setWordWrap(True)
        tip.setStyleSheet("color:#555;font-size:12px;margin-bottom:6px;")
        layout.addRow(tip)

        self.inputs = {}
        for s1, s2, key, default_val in STAGE_INTERVAL_DEFS:
            le = QLineEdit(str(GLOBAL_PARAMS.get(key, default_val)))
            le.setValidator(QDoubleValidator(0.0, 365.0, 2, self))
            self.inputs[key] = le
            lbl = f"{s1} → {s2}:" if CURRENT_LANG == 'CN' else f"{STAGE_NAME_EN[s1]} → {STAGE_NAME_EN[s2]}:"
            unit = QLabel("天" if CURRENT_LANG == 'CN' else "Days")
            hbox = QHBoxLayout(); hbox.setContentsMargins(0, 0, 0, 0); hbox.addWidget(le); hbox.addWidget(unit)
            w = QWidget(); w.setLayout(hbox)
            layout.addRow(lbl, w)

        # 放在间隔天数下面的批量设置时序生育期区间模块（速率与 AUC 分开，自由指定起止生育期）
        batch_tip = QLabel("整体设置时序生育期区间（速率与 AUC 分开指定起止期；选“不修改”则保持各指标当前区间）：" if CURRENT_LANG == 'CN'
                           else "Batch set time-series stage spans separately for Rate & AUC (select 'Keep' to leave unchanged):")
        batch_tip.setWordWrap(True)
        batch_tip.setStyleSheet("color:#2E7D32;font-weight:bold;font-size:12px;margin-top:10px;margin-bottom:4px;")
        layout.addRow(batch_tip)

        def _make_stage_combo():
            cb = QComboBox()
            cb.addItem("-- 不修改 --" if CURRENT_LANG == 'CN' else "-- Keep --", None)
            for st in ALL_STAGES_ORDER:
                cb.addItem(st if CURRENT_LANG == 'CN' else STAGE_NAME_EN[st], st)
            return cb

        # 1) 速率类 (V_VI) 起止生育期
        self.cb_v_start = _make_stage_combo()
        self.cb_v_end = _make_stage_combo()
        v_row = QHBoxLayout(); v_row.setContentsMargins(0, 0, 0, 0)
        v_row.addWidget(QLabel("起始:" if CURRENT_LANG == 'CN' else "Start:"))
        v_row.addWidget(self.cb_v_start, 1)
        v_row.addWidget(QLabel("终止:" if CURRENT_LANG == 'CN' else "End:"))
        v_row.addWidget(self.cb_v_end, 1)
        v_widget = QWidget(); v_widget.setLayout(v_row)
        layout.addRow("速率区间 (V_VI):" if CURRENT_LANG == 'CN' else "Rate Span (V_VI):", v_widget)

        # 2) AUC 类 (AUC_VI) 起止生育期
        self.cb_auc_start = _make_stage_combo()
        self.cb_auc_end = _make_stage_combo()
        auc_row = QHBoxLayout(); auc_row.setContentsMargins(0, 0, 0, 0)
        auc_row.addWidget(QLabel("起始:" if CURRENT_LANG == 'CN' else "Start:"))
        auc_row.addWidget(self.cb_auc_start, 1)
        auc_row.addWidget(QLabel("终止:" if CURRENT_LANG == 'CN' else "End:"))
        auc_row.addWidget(self.cb_auc_end, 1)
        auc_widget = QWidget(); auc_widget.setLayout(auc_row)
        layout.addRow("AUC区间 (AUC_VI):" if CURRENT_LANG == 'CN' else "AUC Span (AUC_VI):", auc_widget)

        # 若当前全部速率或全部 AUC 已统一为同一区间，则自动回显该起止生育期
        if parent and hasattr(parent, 'kinetics_stage_ranges') and parent.kinetics_stage_ranges:
            v_spans = {tuple(v) for k, v in parent.kinetics_stage_ranges.items() if k.startswith('V_') and len(v) == 2}
            if len(v_spans) == 1:
                vs, ve = next(iter(v_spans))
                self.cb_v_start.setCurrentIndex(max(0, self.cb_v_start.findData(vs)))
                self.cb_v_end.setCurrentIndex(max(0, self.cb_v_end.findData(ve)))
            auc_spans = {tuple(v) for k, v in parent.kinetics_stage_ranges.items() if k.startswith('AUC_') and len(v) == 2}
            if len(auc_spans) == 1:
                as_, ae = next(iter(auc_spans))
                self.cb_auc_start.setCurrentIndex(max(0, self.cb_auc_start.findData(as_)))
                self.cb_auc_end.setCurrentIndex(max(0, self.cb_auc_end.findData(ae)))

        btn_save = QPushButton(LANG_DICT[CURRENT_LANG]['param_save'])
        btn_save.setStyleSheet("background-color:#F57C00;color:white;padding:8px;font-weight:bold;border-radius:4px;")
        btn_save.clicked.connect(self.save_intervals)
        layout.addRow("", btn_save)

    def _validate_pair(self, start_val, end_val, label_cn, label_en):
        if start_val is None and end_val is None:
            return None, True
        if start_val is None or end_val is None:
            QMessageBox.warning(
                self,
                "警告" if CURRENT_LANG == 'CN' else "Warning",
                f"请同时选择【{label_cn}】的起始生育期和终止生育期（或均设为“不修改”）！" if CURRENT_LANG == 'CN'
                else f"Please select both Start and End stages for [{label_en}] (or set both to 'Keep')!"
            )
            return None, False
        if ALL_STAGES_ORDER.index(end_val) <= ALL_STAGES_ORDER.index(start_val):
            QMessageBox.warning(
                self,
                "警告" if CURRENT_LANG == 'CN' else "Warning",
                f"【{label_cn}】的终止生育期必须晚于起始生育期！" if CURRENT_LANG == 'CN'
                else f"End stage must be later than start stage for [{label_en}]!"
            )
            return None, False
        return (start_val, end_val), True

    def save_intervals(self):
        v_pair, ok_v = self._validate_pair(
            self.cb_v_start.currentData(), self.cb_v_end.currentData(), "速率区间 (V_VI)", "Rate Span (V_VI)"
        )
        if not ok_v:
            return
        auc_pair, ok_auc = self._validate_pair(
            self.cb_auc_start.currentData(), self.cb_auc_end.currentData(), "AUC区间 (AUC_VI)", "AUC Span (AUC_VI)"
        )
        if not ok_auc:
            return

        for k, le in self.inputs.items():
            txt = le.text().strip()
            GLOBAL_PARAMS[k] = txt if txt else "0"
        save_config()
        if self.parent() and hasattr(self.parent(), 'is_project_dirty'):
            self.parent().is_project_dirty = True
        self.accept()
        self.batch_span_applied.emit({'V': v_pair, 'AUC': auc_pair})


class KineticsStageConfigDialog(QDialog):
    """双击右侧某个 V_VI / AUC_VI 弹窗：修改该指标默认的起止生育期"""
    def __init__(self, code, current_start, current_end, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"设置时序生育期区间 -> {code}" if CURRENT_LANG == 'CN' else f"Configure Stage Span -> {code}")
        self.setMinimumWidth(380)
        layout = QFormLayout(self)
        self.cb_start = QComboBox()
        self.cb_end = QComboBox()
        for st in ALL_STAGES_ORDER:
            disp = st if CURRENT_LANG == 'CN' else STAGE_NAME_EN[st]
            self.cb_start.addItem(disp, st)
            self.cb_end.addItem(disp, st)
        self.cb_start.setCurrentIndex(max(0, self.cb_start.findData(current_start)))
        self.cb_end.setCurrentIndex(max(0, self.cb_end.findData(current_end)))

        layout.addRow("起始生育期:" if CURRENT_LANG == 'CN' else "Start Stage:", self.cb_start)
        layout.addRow("终止生育期:" if CURRENT_LANG == 'CN' else "End Stage:", self.cb_end)

        btn = QPushButton("确定" if CURRENT_LANG == 'CN' else "Confirm")
        btn.setStyleSheet("background-color:#2E7D32;color:white;padding:6px;font-weight:bold;border-radius:4px;")
        btn.clicked.connect(self.verify_and_accept)
        layout.addRow("", btn)
        self.selected_start, self.selected_end = current_start, current_end

    def verify_and_accept(self):
        s_st, e_st = self.cb_start.currentData(), self.cb_end.currentData()
        if ALL_STAGES_ORDER.index(e_st) <= ALL_STAGES_ORDER.index(s_st):
            QMessageBox.warning(self, "警告" if CURRENT_LANG == 'CN' else "Warning",
                                "终止生育期必须晚于起始生育期！" if CURRENT_LANG == 'CN' else "End stage must be later than start stage!")
            return
        self.selected_start, self.selected_end = s_st, e_st
        self.accept()


class TimeSeriesImportDialog(QDialog):
    """点击【3.时序分析】弹窗：专用于导入种植图与各涉及生育期的单时期表型结果汇总表"""
    def __init__(self, selected_kinetics, stage_ranges, saved_config, default_dir="", parent=None):
        super().__init__(parent)
        self.default_dir = default_dir
        self.setWindowTitle("导入单时期表型结果汇总表与种植图" if CURRENT_LANG == 'CN' else "Import Single-Stage Phenotype Summaries & Planting Map")
        self.setMinimumWidth(580)
        main_layout = QVBoxLayout(self)

        # 摘要：显示当前已选的时序指标及其生育期跨度与自动计算的 Δt
        summary_lines = []
        req_stages = set()
        min_idx, max_idx = len(ALL_STAGES_ORDER), -1
        for code in selected_kinetics:
            s_st, e_st = stage_ranges.get(code, ['拔节期', '灌浆期'])
            dt_d = compute_stage_delta_days(s_st, e_st, GLOBAL_PARAMS)
            s_disp = s_st if CURRENT_LANG == 'CN' else STAGE_NAME_EN[s_st]
            e_disp = e_st if CURRENT_LANG == 'CN' else STAGE_NAME_EN[e_st]
            summary_lines.append(f"• {code}: {s_disp} → {e_disp} (Δt = {dt_d:g} d)")
            req_stages.add(s_st)
            req_stages.add(e_st)
            min_idx = min(min_idx, ALL_STAGES_ORDER.index(s_st))
            max_idx = max(max_idx, ALL_STAGES_ORDER.index(e_st))

        involved_stages = ALL_STAGES_ORDER[min_idx:max_idx + 1] if min_idx <= max_idx else []
        self.required_stages = req_stages

        grp_info = QGroupBox("已勾选的时序计算指标（双击右侧指标可修改起止期）" if CURRENT_LANG == 'CN' else "Selected Kinetics Metrics")
        info_l = QVBoxLayout(grp_info)
        lbl_info = QLabel("\n".join(summary_lines))
        lbl_info.setStyleSheet("color:#1B5E20;font-size:13px;")
        info_l.addWidget(lbl_info)
        main_layout.addWidget(grp_info)

        # 1. 导入种植图
        grp_map = QGroupBox("1. 导入田间种植图" if CURRENT_LANG == 'CN' else "1. Import Planting Map")
        map_l = QHBoxLayout(grp_map)
        self.edit_map = QLineEdit(saved_config.get('planting_map', ''))
        self.edit_map.setReadOnly(True)
        self.edit_map.setPlaceholderText("请选择包含品种排布的种植图 Excel/CSV..." if CURRENT_LANG == 'CN' else "Select planting map Excel/CSV...")
        btn_map = QPushButton("...")
        btn_map.setFixedWidth(36)
        btn_map.clicked.connect(self.browse_map)
        map_l.addWidget(self.edit_map); map_l.addWidget(btn_map)
        main_layout.addWidget(grp_map)

        # 2. 导入单时期表型结果汇总表（动态按涉及生育期变动）
        grp_sheets = QGroupBox("2. 导入单时期表型结果汇总表" if CURRENT_LANG == 'CN' else "2. Import Single-Stage Phenotype Summary Sheets")
        sheets_outer = QVBoxLayout(grp_sheets)
        saved_paths = saved_config.get('stage_paths', {})
        self.stage_edits = {}

        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setFrameShape(QScrollArea.NoFrame)
        w_scroll = QWidget(); form_s = QFormLayout(w_scroll)
        for st in involved_stages:
            is_req = st in req_stages
            st_disp = st if CURRENT_LANG == 'CN' else STAGE_NAME_EN[st]
            tag = " *" if is_req else (" (可选，用于补全生长曲线)" if CURRENT_LANG == 'CN' else " (Opt, for curve)")
            le = QLineEdit(saved_paths.get(st, ''))
            le.setReadOnly(True)
            le.setPlaceholderText("导入该时期的 Phenotypes_*.xlsx..." if CURRENT_LANG == 'CN' else "Select Phenotypes_*.xlsx...")
            btn = QPushButton("..."); btn.setFixedWidth(36)
            btn.clicked.connect(lambda _, s=st, e=le: self.browse_stage(s, e))
            btn_clr = QPushButton("×"); btn_clr.setFixedWidth(28)
            btn_clr.clicked.connect(lambda _, e=le: e.clear())
            row_h = QHBoxLayout(); row_h.setContentsMargins(0, 0, 0, 0)
            row_h.addWidget(le); row_h.addWidget(btn); row_h.addWidget(btn_clr)
            row_w = QWidget(); row_w.setLayout(row_h)
            lbl_s = QLabel(f"{st_disp}{tag}:")
            if is_req:
                lbl_s.setStyleSheet("font-weight:bold;color:#D84315;")
            form_s.addRow(lbl_s, row_w)
            self.stage_edits[st] = le
        scroll.setWidget(w_scroll)
        sheets_outer.addWidget(scroll)
        main_layout.addWidget(grp_sheets)

        btn_run = QPushButton("开始时序动力学解算" if CURRENT_LANG == 'CN' else "Launch Kinetics Analysis")
        btn_run.setStyleSheet("background-color:#F57C00;color:white;padding:10px;font-weight:bold;font-size:15px;border-radius:5px;")
        btn_run.clicked.connect(self.verify_and_accept)
        main_layout.addWidget(btn_run)

        self.map_path = ""
        self.stage_paths = {}

    def browse_map(self):
        p, _ = QFileDialog.getOpenFileName(self, "选择种植图", self.default_dir, "Excel/CSV Files (*.xlsx *.csv)")
        if p:
            self.edit_map.setText(p)

    def browse_stage(self, stage_name, line_edit):
        p, _ = QFileDialog.getOpenFileName(self, f"选择 {stage_name} 表型汇总表", self.default_dir, "Excel/CSV Files (*.xlsx *.csv)")
        if p:
            line_edit.setText(p)

    def verify_and_accept(self):
        mp = self.edit_map.text().strip()
        if not mp or not os.path.exists(mp):
            QMessageBox.warning(self, "警告" if CURRENT_LANG == 'CN' else "Warning",
                                "请先导入有效的种植图文件！" if CURRENT_LANG == 'CN' else "Please import a valid planting map!")
            return
        sp = {}
        for st, le in self.stage_edits.items():
            p = le.text().strip()
            if st in self.required_stages and (not p or not os.path.exists(p)):
                st_disp = st if CURRENT_LANG == 'CN' else STAGE_NAME_EN[st]
                QMessageBox.warning(self, "警告" if CURRENT_LANG == 'CN' else "Warning",
                                    f"请补充导入必填生育期【{st_disp}】的单时期表型结果汇总表！" if CURRENT_LANG == 'CN'
                                    else f"Please import required summary sheet for [{st_disp}]!")
                return
            if p and os.path.exists(p):
                sp[st] = p
        self.map_path = mp
        self.stage_paths = sp
        self.accept()


class TaskBindDialog(QDialog):
    def __init__(self, task_code, available_files, parent=None, current_origin='bottom_left'):
        super().__init__(parent)
        self.task_code = task_code
        self.setWindowTitle(f"Link Layers -> {task_code}" if CURRENT_LANG == 'EN' else f"关联输入图层 -> {task_code}")
        self.setMinimumWidth(460)
        layout = QFormLayout(self)
        if task_code == 'Seg':
            self.required_bands = ['可见光 / 多波段融合图:' if CURRENT_LANG == 'CN' else 'RGB / Multi-Band Image:']
        else:
            self.required_bands = TASK_BAND_REQUIREMENTS.get(task_code, [task_code])

        self.combos = {}
        for band_desc in self.required_bands:
            cb = QComboBox()
            cb.addItem("-- 请选择图层 --" if CURRENT_LANG == 'CN' else "-- Select Layer --")
            cb.addItems(available_files)
            self.combos[band_desc] = cb
            layout.addRow(f"{band_desc}", cb)

        self.origin_combo = None
        self.plot_origin = current_origin
        if task_code == 'Seg':
            self.origin_combo = QComboBox()
            if CURRENT_LANG == 'CN':
                self.origin_combo.addItem("左下角 (从左到右, 从下到上)", "bottom_left")
                self.origin_combo.addItem("左上角 (从左到右, 从上到下)", "top_left")
                origin_lbl = "1-1 小区位置:"
            else:
                self.origin_combo.addItem("Bottom-Left (Left→Right, Bottom→Top)", "bottom_left")
                self.origin_combo.addItem("Top-Left (Left→Right, Top→Bottom)", "top_left")
                origin_lbl = "Plot 1-1 Position:"
            idx = self.origin_combo.findData(current_origin)
            if idx >= 0: self.origin_combo.setCurrentIndex(idx)
            layout.addRow(origin_lbl, self.origin_combo)

        btn = QPushButton("确定" if CURRENT_LANG == 'CN' else "Confirm")
        btn.clicked.connect(self.accept)
        btn.setStyleSheet("background-color:#2E7D32;color:white;padding:5px;font-weight:bold;")
        layout.addRow("", btn)
        self.selected_files = {}

    def accept(self):
        self.selected_files = {}
        for band, cb in self.combos.items():
            if cb.currentIndex() == 0:
                QMessageBox.warning(self, "警告" if CURRENT_LANG == 'CN' else "Warning",
                                    f"请为 '{band}' 选择一个有效的图层！" if CURRENT_LANG == 'CN' else f"Please select a valid layer for '{band}'!")
                return
            self.selected_files[band] = cb.currentText()
        if self.origin_combo is not None:
            self.plot_origin = self.origin_combo.currentData()
        super().accept()


class EXGPreprocessDialog(QDialog):
    def __init__(self, available_files, parent=None, default_file=None):
        super().__init__(parent)
        t = LANG_DICT[CURRENT_LANG]
        self.setWindowTitle(t['exg_title'])
        self.setMinimumWidth(450)
        layout = QFormLayout(self)
        self.combo = QComboBox()
        self.combo.addItem("-- 请选择可见光(RGB)图层 --" if CURRENT_LANG == 'CN' else "-- Select RGB Base Layer --")
        self.combo.addItems(available_files)
        if default_file and default_file in available_files:
            self.combo.setCurrentText(default_file)
        layout.addRow(t['exg_label'], self.combo)
        btn = QPushButton(t['exg_btn'])
        btn.clicked.connect(self.verify_and_accept)
        btn.setStyleSheet("background-color:#1565C0;color:white;padding:8px;font-weight:bold;font-size:13px;")
        layout.addRow("", btn)
        self.selected_rgb_file = None

    def verify_and_accept(self):
        if self.combo.currentIndex() == 0:
            QMessageBox.warning(self, LANG_DICT[CURRENT_LANG]['warn_title'],
                                "请指定一个有效的可见光(RGB)数据源！" if CURRENT_LANG == 'CN' else "Please select a valid RGB base map!")
            return
        self.selected_rgb_file = self.combo.currentText()
        self.accept()


class ExportImageDialog(QDialog):
    """支持多格式导出：PNG / TIFF (300 DPI) / EMF (矢量图元) / SVG (纯矢量) / PDF (纯矢量)"""
    def __init__(self, file_pool, parent=None):
        super().__init__(parent)
        self.setWindowTitle("导出图像 (支持矢量格式)" if CURRENT_LANG == 'CN' else "Export Images (Vector Supported)")
        self.setMinimumWidth(430)
        self.file_pool = file_pool
        self.selected_files = []
        self.selected_format = 'png'

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("1. 请勾选需要导出的结果图像：" if CURRENT_LANG == 'CN' else "1. Select images to export:"))
        self.list_widget = QListWidget()
        for fname in self.file_pool.keys():
            if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                item = QListWidgetItem(fname)
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Unchecked)
                self.list_widget.addItem(item)
        layout.addWidget(self.list_widget)

        fmt_row = QHBoxLayout()
        fmt_row.addWidget(QLabel("2. 导出格式:" if CURRENT_LANG == 'CN' else "2. Format:"))
        self.combo_fmt = QComboBox()
        if CURRENT_LANG == 'CN':
            self.combo_fmt.addItem("PNG 高清位图 (.png)", "png")
            self.combo_fmt.addItem("EMF 矢量图元 (.emf，Word/PPT 直接插入)", "emf")
            self.combo_fmt.addItem("SVG 纯矢量图 (.svg，Word/WPS/AI 无损编辑)", "svg")
            self.combo_fmt.addItem("PDF 纯矢量图 (.pdf，期刊投稿标准)", "pdf")
            self.combo_fmt.addItem("TIFF 出版级无损图 (.tif，300 DPI LZW)", "tif")
        else:
            self.combo_fmt.addItem("PNG High-Res (.png)", "png")
            self.combo_fmt.addItem("EMF Enhanced Metafile (.emf)", "emf")
            self.combo_fmt.addItem("SVG Pure Vector (.svg)", "svg")
            self.combo_fmt.addItem("PDF Pure Vector (.pdf)", "pdf")
            self.combo_fmt.addItem("TIFF Publication Lossless (.tif, 300 DPI)", "tif")
        fmt_row.addWidget(self.combo_fmt)
        layout.addLayout(fmt_row)

        btn_export = QPushButton("批量导出至..." if CURRENT_LANG == 'CN' else "Export to...")
        btn_export.setStyleSheet("background-color:#0288D1;color:white;padding:8px;font-weight:bold;")
        btn_export.clicked.connect(self.on_export)
        layout.addWidget(btn_export)

    def on_export(self):
        self.selected_files = [self.list_widget.item(i).text() for i in range(self.list_widget.count())
                               if self.list_widget.item(i).checkState() == Qt.Checked]
        self.selected_format = self.combo_fmt.currentData()
        self.accept()


class MaskThread(QThread):
    progress_update = pyqtSignal(int, str)
    result_ready = pyqtSignal(list, str, str)
    error_occurred = pyqtSignal(str)

    def __init__(self, rgb_path, output_dir, params):
        super().__init__()
        self.rgb_path, self.output_dir, self.params = rgb_path, output_dir, params

    def run(self):
        try:
            plots, over, mask = generate_mask_only(self.rgb_path, self.output_dir, self.params,
                                                   lambda v, t: self.progress_update.emit(v, t))
            self.result_ready.emit(plots, over, mask)
        except Exception:
            self.error_occurred.emit(traceback.format_exc())


class PhenoThread(QThread):
    progress_update = pyqtSignal(int, str)
    result_ready = pyqtSignal(list, dict, list)
    error_occurred = pyqtSignal(str)

    def __init__(self, plots, rgb, tasks, output_dir, params, exg_rgb_path):
        super().__init__()
        self.plots, self.rgb, self.tasks, self.output_dir, self.params, self.exg_rgb_path = plots, rgb, tasks, output_dir, params, exg_rgb_path

    def run(self):
        try:
            res, heatmaps, raw_data = extract_selected_phenotypes(self.plots, self.rgb, self.tasks, self.output_dir,
                                                                  self.params, lambda v, t: self.progress_update.emit(v, t),
                                                                  exg_rgb_path=self.exg_rgb_path)
            self.result_ready.emit(res, heatmaps, raw_data)
        except Exception:
            self.error_occurred.emit(traceback.format_exc())


class KineticsThread(QThread):
    progress_update = pyqtSignal(int, str)
    result_ready = pyqtSignal(list, list, list)
    error_occurred = pyqtSignal(str)

    def __init__(self, selected_kinetics, stage_ranges, stage_paths, map_path, params, output_dir, cache_dir, lang):
        super().__init__()
        self.args = (selected_kinetics, stage_ranges, stage_paths, map_path, params, output_dir, cache_dir, lang)

    def run(self):
        try:
            p_xlsx_list, v_xlsx_list, charts = run_batch_kinetics_analysis(
                *self.args, progress_callback=lambda v, t: self.progress_update.emit(v, t)
            )
            self.result_ready.emit(p_xlsx_list, v_xlsx_list, charts)
        except Exception:
            self.error_occurred.emit(traceback.format_exc())


class RenderThread(QThread):
    progress_update = pyqtSignal(int, str)
    result_ready = pyqtSignal(dict)

    def __init__(self, raw_data, metrics, output_dir, params, base_name=""):
        super().__init__()
        self.raw_data, self.metrics, self.output_dir, self.params, self.base_name = raw_data, metrics, output_dir, params, base_name

    def run(self):
        try:
            heatmaps = re_render_heatmaps(self.raw_data, self.metrics, self.output_dir, self.params,
                                          lambda v, t: self.progress_update.emit(v, t), base_name=self.base_name)
            self.result_ready.emit(heatmaps)
        except Exception:
            pass


class LayerStackDialog(QDialog):
    """多源传感器波段融合对话框（RGB + 可选 4 波段 MS + 可选 CHM .tif 或 .las 点云）"""
    def __init__(self, default_dir="", parent=None):
        super().__init__(parent)
        self.default_dir = default_dir or ""
        is_cn = (CURRENT_LANG == 'CN')
        self.setWindowTitle("多波段融合 (RGB + MS + CHM / LAS)" if is_cn else "Multi-Band Layer Stack (RGB + MS + CHM/LAS)")
        self.resize(680, 420)
        layout = QVBoxLayout(self)

        tip = QLabel(
            "说明：以 RGB 影像空间网格为基准，自动将多光谱 4 波段（绿/红/红边/近红外）与 CHM 冠层高度\n"
            "重采样对齐并打包为 PlotPheno 标准 8 波段 GeoTIFF（直接选择 .las 点云时将自动内置生成 0.05 m CHM）。"
            if is_cn else
            "Aligns optional 4 MS bands (Green/Red/RedEdge/NIR) & CHM (.tif or raw .las) onto the RGB grid\n"
            "and exports a PlotPheno-standard 8-band LZW BigTIFF (raw .las automatically builds 0.05 m CHM)."
        )
        tip.setStyleSheet("color: #2E7D32; background: #E8F5E9; padding: 8px; border-radius: 4px;")
        layout.addWidget(tip)

        form = QFormLayout()
        self.edits = {}

        def _make_row(key, placeholder, filt, auto_ms=False, is_save=False):
            row = QHBoxLayout()
            le = QLineEdit()
            le.setPlaceholderText(placeholder)
            btn = QPushButton("浏览..." if is_cn else "Browse...")
            btn.setMinimumWidth(98)
            btn.clicked.connect(lambda: self._browse(key, filt, auto_ms=auto_ms, is_save=is_save))
            row.addWidget(le)
            row.addWidget(btn)
            self.edits[key] = le
            return row

        form.addRow(
            "RGB 底图 (必选):" if is_cn else "RGB Ortho (Required):",
            _make_row('rgb', "选择 3/4 波段 RGB 正射影像 (.tif)" if is_cn else "Select 3/4-band RGB GeoTIFF (.tif)",
                      "GeoTIFF (*.tif *.TIF *.tiff)")
        )
        form.addRow(
            "MS Green (可选/或选4波段MS):" if is_cn else "MS Green (Optional / 4-band MS):",
            _make_row('ms_g', "选择绿波段 TIF（选后自动匹配同目录 Red/RedEdge/NIR）" if is_cn else "Green band TIF (auto-fills sibling Red/RedEdge/NIR)",
                      "GeoTIFF (*.tif *.TIF *.tiff)", auto_ms=True)
        )
        form.addRow(
            "MS Red (可选):" if is_cn else "MS Red (Optional):",
            _make_row('ms_r', "红波段 TIF（若上方为 4 波段单文件请留空）" if is_cn else "Red band TIF (leave blank if Green is 4-band)",
                      "GeoTIFF (*.tif *.TIF *.tiff)")
        )
        form.addRow(
            "MS RedEdge (可选):" if is_cn else "MS RedEdge (Optional):",
            _make_row('ms_re', "红边波段 TIF" if is_cn else "RedEdge band TIF",
                      "GeoTIFF (*.tif *.TIF *.tiff)")
        )
        form.addRow(
            "MS NIR (可选):" if is_cn else "MS NIR (Optional):",
            _make_row('ms_nir', "近红外波段 TIF" if is_cn else "NIR band TIF",
                      "GeoTIFF (*.tif *.TIF *.tiff)")
        )
        form.addRow(
            "CHM 或点云 (可选):" if is_cn else "CHM or LiDAR (Optional):",
            _make_row('chm', "选择 CHM (.tif) 或原始 LiDAR 点云 (.las)" if is_cn else "Select CHM (.tif) or raw LiDAR point cloud (.las)",
                      "CHM / LiDAR (*.tif *.TIF *.tiff *.las *.LAS)")
        )

        self.edit_crs = QLineEdit("auto")
        self.edit_crs.setToolTip(
            "默认 auto：若 RGB 为经纬度(EPSG:4326)则自动投影至对应 UTM 分带，否则保持原投影坐标系；也可手动填写如 EPSG:32650。"
            if is_cn else
            "Default 'auto': converts geographic WGS84 to matching UTM zone, otherwise keeps RGB projected CRS; or specify e.g. EPSG:32650."
        )
        form.addRow("目标坐标系 (CRS):" if is_cn else "Target CRS:", self.edit_crs)

        form.addRow(
            "输出融合影像 (必选):" if is_cn else "Output Stacked GeoTIFF:",
            _make_row('out', "选择融合后输出路径 (.tif)" if is_cn else "Choose output stacked GeoTIFF path (.tif)",
                      "GeoTIFF (*.tif)", is_save=True)
        )
        layout.addLayout(form)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_cancel = QPushButton("取消" if is_cn else "Cancel")
        btn_ok = QPushButton("开始流式融合" if is_cn else "Start Layer Stacking")
        btn_ok.setStyleSheet("background-color:#2E7D32;color:white;padding:7px 18px;")
        btn_cancel.clicked.connect(self.reject)
        btn_ok.clicked.connect(self._validate_and_accept)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_ok)
        layout.addLayout(btn_row)

    def _auto_detect_ms_siblings(self, green_path):
        folder = os.path.dirname(green_path)
        if not os.path.isdir(folder):
            return
        try:
            with rasterio.open(green_path) as s_m:
                if s_m.count >= 4:
                    return
        except Exception:
            pass
        cands = [os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(('.tif', '.tiff'))]
        g_base = os.path.basename(green_path)
        for key, patterns in (
            ('ms_r', ('red',)),
            ('ms_re', ('rededge', 'red_edge', '_re.', '-re.', '_re_', 'reg')),
            ('ms_nir', ('nir',)),
        ):
            if self.edits[key].text().strip():
                continue
            for cand in cands:
                bn = os.path.basename(cand)
                if bn == g_base:
                    continue
                low = bn.lower()
                if key == 'ms_r':
                    if ('red' in low) and ('rededge' not in low) and ('red_edge' not in low):
                        self.edits[key].setText(cand)
                        break
                else:
                    if any(p in low for p in patterns):
                        self.edits[key].setText(cand)
                        break

    def _suggest_output_path(self):
        rgb_p = self.edits['rgb'].text().strip()
        if not rgb_p or self.edits['out'].text().strip():
            return
        stem = os.path.splitext(os.path.basename(rgb_p))[0]
        has_ms = bool(self.edits['ms_g'].text().strip())
        has_chm = bool(self.edits['chm'].text().strip())
        suffix = "_8band.tif" if (has_ms and has_chm) else ("_7band.tif" if has_ms else ("_4band.tif" if has_chm else "_stack.tif"))
        self.edits['out'].setText(os.path.join(os.path.dirname(rgb_p), stem + suffix))

    def _browse(self, key, filt, auto_ms=False, is_save=False):
        cur = self.edits[key].text().strip()
        start_dir = os.path.dirname(cur) if cur else self.default_dir
        if is_save:
            path, _ = QFileDialog.getSaveFileName(self, "保存融合影像" if CURRENT_LANG == 'CN' else "Save Stacked GeoTIFF", start_dir, filt)
        else:
            path, _ = QFileDialog.getOpenFileName(self, "选择文件" if CURRENT_LANG == 'CN' else "Select File", start_dir, filt)
        if not path:
            return
        self.default_dir = os.path.dirname(path)
        self.edits[key].setText(path)
        if auto_ms:
            self._auto_detect_ms_siblings(path)
        if key in ('rgb', 'ms_g', 'chm'):
            self._suggest_output_path()

    def _validate_and_accept(self):
        is_cn = (CURRENT_LANG == 'CN')
        rgb_p = self.edits['rgb'].text().strip()
        out_p = self.edits['out'].text().strip()
        if not rgb_p or not os.path.exists(rgb_p):
            QMessageBox.warning(self, "提示" if is_cn else "Warning", "请选择有效的 RGB 底图文件！" if is_cn else "Please select a valid RGB GeoTIFF!")
            return
        if not out_p:
            QMessageBox.warning(self, "提示" if is_cn else "Warning", "请指定输出融合 GeoTIFF 路径！" if is_cn else "Please specify an output GeoTIFF path!")
            return
        ms_vals = [self.edits[k].text().strip() for k in ('ms_g', 'ms_r', 'ms_re', 'ms_nir') if self.edits[k].text().strip()]
        if len(ms_vals) not in (0, 1, 4):
            QMessageBox.warning(self, "提示" if is_cn else "Warning",
                                "多光谱请输入完整的 4 个单波段，或仅在 MS Green 填入单个 4 波段文件，或全部留空！"
                                if is_cn else "Provide all 4 single-band MS files, or 1 four-band MS file in Green, or leave blank!")
            return
        self.result_cfg = {
            'rgb_path': rgb_p,
            'ms_paths': ms_vals,
            'chm_or_las_path': self.edits['chm'].text().strip() or None,
            'out_tif_path': out_p,
            'dst_crs': self.edit_crs.text().strip() or 'auto',
        }
        self.accept()


class BatchRoiCropDialog(QDialog):
    """复用已保存 *_roi.json 地理多边形，一键批量裁剪多期影像"""
    def __init__(self, default_dir="", parent=None):
        super().__init__(parent)
        self.default_dir = default_dir or ""
        self.roi_data = None
        is_cn = (CURRENT_LANG == 'CN')
        self.setWindowTitle("批量复用 ROI 裁剪多期影像" if is_cn else "Batch ROI Crop (Reuse Saved ROI)")
        self.resize(660, 440)
        layout = QVBoxLayout(self)

        tip = QLabel(
            "说明：加载一步式画布 ROI 裁剪自动保存的 *_roi.json（含精确地理坐标与 CRS），\n"
            "可一键对不同生育期（拔节/孕穗/抽穗/灌浆等）多张 GeoTIFF 批量执行完全一致的一步式旋转裁剪与外围置零。"
            if is_cn else
            "Load a saved *_roi.json (with exact georeferenced polygon & CRS) to batch-crop multiple multi-stage\n"
            "GeoTIFFs with identical study-area boundaries and outside zero-masking in one step."
        )
        tip.setStyleSheet("color: #2E7D32; background: #E8F5E9; padding: 8px; border-radius: 4px;")
        layout.addWidget(tip)

        form = QFormLayout()
        roi_row = QHBoxLayout()
        self.edit_roi = QLineEdit()
        self.edit_roi.setPlaceholderText("选择已保存的 *_roi.json 文件" if is_cn else "Select saved *_roi.json file")
        btn_roi = QPushButton("选择 ROI..." if is_cn else "Load ROI...")
        btn_roi.clicked.connect(self._browse_roi)
        roi_row.addWidget(self.edit_roi)
        roi_row.addWidget(btn_roi)
        form.addRow("ROI 配置文件:" if is_cn else "ROI JSON File:", roi_row)

        self.lbl_roi_info = QLabel("尚未加载 ROI 文件" if is_cn else "No ROI file loaded")
        self.lbl_roi_info.setStyleSheet("color: #616161; font-size: 12px;")
        form.addRow("ROI 摘要:" if is_cn else "ROI Summary:", self.lbl_roi_info)

        out_row = QHBoxLayout()
        self.edit_out_dir = QLineEdit()
        self.edit_out_dir.setPlaceholderText("选择裁剪后影像保存文件夹" if is_cn else "Select output directory")
        btn_out = QPushButton("浏览..." if is_cn else "Browse...")
        btn_out.clicked.connect(self._browse_out_dir)
        out_row.addWidget(self.edit_out_dir)
        out_row.addWidget(btn_out)
        form.addRow("输出文件夹:" if is_cn else "Output Folder:", out_row)

        self.edit_suffix = QLineEdit("_ROI")
        form.addRow("输出文件名后缀:" if is_cn else "Output Suffix:", self.edit_suffix)
        layout.addLayout(form)

        lbl_files = QLabel("待批量裁剪的 GeoTIFF 影像列表:" if is_cn else "GeoTIFF Images to Batch-Crop:")
        layout.addWidget(lbl_files)
        self.list_files = QListWidget()
        layout.addWidget(self.list_files)

        fbtn_row = QHBoxLayout()
        btn_add = QPushButton("添加影像..." if is_cn else "Add GeoTIFFs...")
        btn_rem = QPushButton("移除选中" if is_cn else "Remove Selected")
        btn_clr = QPushButton("清空列表" if is_cn else "Clear")
        btn_add.clicked.connect(self._add_files)
        btn_rem.clicked.connect(self._remove_selected)
        btn_clr.clicked.connect(self.list_files.clear)
        fbtn_row.addWidget(btn_add)
        fbtn_row.addWidget(btn_rem)
        fbtn_row.addWidget(btn_clr)
        fbtn_row.addStretch()
        layout.addLayout(fbtn_row)

        act_row = QHBoxLayout()
        act_row.addStretch()
        btn_cancel = QPushButton("取消" if is_cn else "Cancel")
        btn_ok = QPushButton("开始批量一步裁剪" if is_cn else "Start Batch Crop")
        btn_ok.setStyleSheet("background-color:#2E7D32;color:white;padding:7px 18px;")
        btn_cancel.clicked.connect(self.reject)
        btn_ok.clicked.connect(self._validate_and_accept)
        act_row.addWidget(btn_cancel)
        act_row.addWidget(btn_ok)
        layout.addLayout(act_row)

    def _browse_roi(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择 ROI JSON" if CURRENT_LANG == 'CN' else "Select ROI JSON",
            self.default_dir, "ROI JSON (*.json)"
        )
        if not path:
            return
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            coords = data.get('geo_coords', [])
            if len(coords) < 3:
                raise ValueError("geo_coords 顶点数少于 3")
            self.roi_data = data
            self.edit_roi.setText(path)
            self.default_dir = os.path.dirname(path)
            crs_str = data.get('crs', 'Unknown')
            self.lbl_roi_info.setText(
                f"已加载 {len(coords)} 个地理顶点 | CRS: {crs_str}" if CURRENT_LANG == 'CN'
                else f"Loaded {len(coords)} georeferenced vertices | CRS: {crs_str}"
            )
            self.lbl_roi_info.setStyleSheet("color: #1B5E20; font-weight: bold; font-size: 12px;")
        except Exception as e:
            QMessageBox.warning(self, "错误" if CURRENT_LANG == 'CN' else "Error", f"无法解析 ROI 文件:\n{e}")

    def _browse_out_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择输出文件夹" if CURRENT_LANG == 'CN' else "Select Output Folder", self.default_dir)
        if d:
            self.edit_out_dir.setText(d)
            self.default_dir = d

    def _add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "选择待裁剪影像" if CURRENT_LANG == 'CN' else "Select GeoTIFFs",
            self.default_dir, "GeoTIFF (*.tif *.TIF *.tiff)"
        )
        existing = {self.list_files.item(i).text() for i in range(self.list_files.count())}
        for p in paths:
            if p not in existing:
                self.list_files.addItem(p)
                existing.add(p)
        if paths:
            self.default_dir = os.path.dirname(paths[-1])
            if not self.edit_out_dir.text().strip():
                self.edit_out_dir.setText(self.default_dir)

    def _remove_selected(self):
        for it in self.list_files.selectedItems():
            self.list_files.takeItem(self.list_files.row(it))

    def _validate_and_accept(self):
        is_cn = (CURRENT_LANG == 'CN')
        if not self.roi_data or len(self.roi_data.get('geo_coords', [])) < 3:
            QMessageBox.warning(self, "提示" if is_cn else "Warning", "请先加载有效的 *_roi.json 文件！" if is_cn else "Please load a valid *_roi.json file!")
            return
        files = [self.list_files.item(i).text() for i in range(self.list_files.count())]
        if not files:
            QMessageBox.warning(self, "提示" if is_cn else "Warning", "请至少添加一张待裁剪的 GeoTIFF 影像！" if is_cn else "Please add at least one GeoTIFF!")
            return
        out_dir = self.edit_out_dir.text().strip()
        if not out_dir:
            QMessageBox.warning(self, "提示" if is_cn else "Warning", "请选择输出文件夹！" if is_cn else "Please select an output folder!")
            return
        self.result_cfg = {
            'geo_coords': self.roi_data['geo_coords'],
            'geo_crs': self.roi_data.get('crs', ''),
            'src_paths': files,
            'out_dir': out_dir,
            'suffix': self.edit_suffix.text().strip() or '_ROI',
        }
        self.accept()


class LayerStackThread(QThread):
    progress_update = pyqtSignal(int, str)
    result_ready = pyqtSignal(str, str, dict)
    error_occurred = pyqtSignal(str)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def run(self):
        try:
            out_p, gen_chm, info = build_multiband_stack_streaming(
                rgb_path=self.cfg['rgb_path'],
                ms_paths=self.cfg['ms_paths'],
                chm_or_las_path=self.cfg['chm_or_las_path'],
                out_tif_path=self.cfg['out_tif_path'],
                dst_crs=self.cfg['dst_crs'],
                progress_callback=lambda v, m: self.progress_update.emit(v, m)
            )
            self.result_ready.emit(out_p, gen_chm or '', info)
        except Exception:
            self.error_occurred.emit(traceback.format_exc())


class RoiCropThread(QThread):
    progress_update = pyqtSignal(int, str)
    result_ready = pyqtSignal(str, dict)
    error_occurred = pyqtSignal(str)

    def __init__(self, src_path, out_tif_path, pixel_coords, save_roi_json_path):
        super().__init__()
        self.src_path = src_path
        self.out_tif_path = out_tif_path
        self.pixel_coords = pixel_coords
        self.save_roi_json_path = save_roi_json_path

    def run(self):
        try:
            out_p, info = crop_geotiff_by_polygon_streaming(
                src_path=self.src_path,
                out_tif_path=self.out_tif_path,
                polygon_pixel_coords=self.pixel_coords,
                save_roi_json_path=self.save_roi_json_path,
                progress_callback=lambda v, m: self.progress_update.emit(v, m)
            )
            self.result_ready.emit(out_p, info)
        except Exception:
            self.error_occurred.emit(traceback.format_exc())


class BatchRoiCropThread(QThread):
    progress_update = pyqtSignal(int, str)
    result_ready = pyqtSignal(list, list)
    error_occurred = pyqtSignal(str)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def run(self):
        try:
            os.makedirs(self.cfg['out_dir'], exist_ok=True)
            srcs = self.cfg['src_paths']
            total = len(srcs)
            outputs, errors = [], []
            for idx, sp in enumerate(srcs, start=1):
                stem = os.path.splitext(os.path.basename(sp))[0]
                out_p = os.path.join(self.cfg['out_dir'], f"{stem}{self.cfg['suffix']}.tif")
                try:
                    crop_geotiff_by_polygon_streaming(
                        src_path=sp,
                        out_tif_path=out_p,
                        polygon_geo_coords=self.cfg['geo_coords'],
                        geo_crs=self.cfg['geo_crs'],
                        progress_callback=lambda v, m, i=idx, s=stem: self.progress_update.emit(
                            int(((i - 1) + v / 100.0) / max(1, total) * 100),
                            f"[{i}/{total}] {s}: {m}"
                        )
                    )
                    outputs.append(out_p)
                except Exception as e:
                    errors.append(f"{os.path.basename(sp)}: {e}")
            self.result_ready.emit(outputs, errors)
        except Exception:
            self.error_occurred.emit(traceback.format_exc())


class MainWindow(QMainWindow, Ui_MainWindow):
    def __init__(self):
        super().__init__()
        self.current_project_file = None
        self.is_project_dirty = False
        load_config()
        self.setupUi(self)
        self.file_pool = {}
        self.layer_groups = {}
        self.last_pheno_base_name = ""
        self.task_bindings = {}
        self.output_dir = ""
        self.raw_pheno_data = None
        self.active_metrics = []
        self.cache_dir = os.path.join(tempfile.gettempdir(), 'PlotPheno_Cache')
        os.makedirs(self.cache_dir, exist_ok=True)
        self.current_plot_data = None
        self.heatmap_ranges = {}
        self.kinetics_stage_ranges = {k: list(v) for k, v in DEFAULT_KINETICS_RANGES.items()}
        self.time_series_config = {'planting_map': '', 'stage_paths': {}}
        self.physio_config = {}
        self.lidar3d_config = {}
        self.lidar3d_thread = None

        self._setup_menu_bar()
        for attr in ['group_top', 'widget_params', 'btn_import_rgb', 'btn_import_pheno', 'btn_set_output', 'btn_settings']:
            if hasattr(self, attr): getattr(self, attr).hide()

        canvas_layout = QVBoxLayout(self.canvas_container)
        canvas_layout.setContentsMargins(0, 0, 0, 0)
        self.canvas_view = GSCanvas(self.canvas_container)
        self.canvas_view.roi_finished.connect(self.on_roi_polygon_finished)
        self.canvas_view.roi_cancelled.connect(self.on_roi_draw_cancelled)
        self.canvas_view.roi_status_changed.connect(lambda m: self.statusBar().showMessage(m))
        canvas_layout.addWidget(self.canvas_view)
        self._preproc_thread = None

        if hasattr(self, 'btn_generate_mask'):
            self.btn_generate_mask.clicked.connect(self.start_mask_generation)
        if hasattr(self, 'btn_extract_pheno'):
            self.btn_extract_pheno.clicked.connect(self.start_pheno_extraction)
        if hasattr(self, 'group_right') and self.group_right.layout():
            self.btn_physio = QPushButton()
            self.btn_physio.setObjectName("btn_physio")
            self.btn_physio.clicked.connect(self.start_physio_inversion)
            self.group_right.layout().addWidget(self.btn_physio)
            self.btn_time_series = QPushButton()
            self.btn_time_series.setObjectName("btn_time_series")
            self.btn_time_series.clicked.connect(self.start_time_series_analysis)
            self.group_right.layout().addWidget(self.btn_time_series)

        self.list_layers.setHeaderHidden(True)
        self.list_layers.setIndentation(16)
        self.list_layers.itemChanged.connect(self.on_layer_checked)
        self.tree_tasks.itemDoubleClicked.connect(self.on_task_double_clicked)
        self.tree_tasks.itemChanged.connect(self.on_task_item_changed)
        self.tree_tasks.setHeaderHidden(True)
        self._apply_agriculture_theme()
        self._inject_native_logo()
        self.switch_lang('EN')

    def _get_image_band_count(self, fname_or_path):
        fpath = self.file_pool.get(fname_or_path, fname_or_path)
        if not fpath or not os.path.exists(fpath): return 0
        try:
            with rasterio.open(fpath) as src:
                return src.count
        except Exception:
            return 0

    def _apply_seg_binding(self, selected_files, plot_origin):
        self.task_bindings['Seg'] = selected_files
        GLOBAL_PARAMS['PLOT_ORIGIN'] = plot_origin
        save_config()
        fname = list(selected_files.values())[0]
        band_count = self._get_image_band_count(fname)
        for rgb_task in RGB_TASKS_LIST + TEXTURE_RGB_LIST:
            self.task_bindings[rgb_task] = {'Base Image': fname}
        if band_count >= 5:
            for ms_task in MS_TASKS_LIST + TEXTURE_MS_LIST + FUSION_FVC_LIST:
                self.task_bindings[ms_task] = {'Base Image': fname}
            if band_count >= 8:
                for lidar_task in LIDAR_TASKS_LIST + FUSION_PH_LIST:
                    self.task_bindings[lidar_task] = {'Base Image': fname}
                self.statusBar().showMessage(
                    f"检测到 {band_count} 波段融合影像（含 Band 8 CHM），已自动绑定 RGB、多光谱、纹理、LiDAR 3D 与跨模态耦合全部 50 项指标！" if CURRENT_LANG == 'CN'
                    else f"Detected {band_count}-band image (with Band 8 CHM): all 50 RGB, MS, Texture, LiDAR 3D & Fusion metrics auto-linked!", 6000)
            else:
                self.statusBar().showMessage(
                    f"检测到 {band_count} 波段影像，已自动绑定 RGB、多光谱、纹理与 VI×FVC 指标！" if CURRENT_LANG == 'CN'
                    else f"Detected {band_count}-band image: RGB, MS, Texture & VI×FVC metrics auto-linked!", 6000)
        self.is_project_dirty = True
        self._update_tree_bindings_visual()

    def showEvent(self, event):
        super().showEvent(event)
        for sp in self.findChildren(QSplitter):
            if sp.orientation() == Qt.Horizontal:
                sp.setSizes([260, 840, 340])

    def trigger_heatmap_rerender(self):
        if not self.raw_pheno_data or not self.active_metrics: return
        if hasattr(self, 'render_thread') and self.render_thread.isRunning(): return
        if self.last_pheno_base_name:
            current_base = self.last_pheno_base_name
        else:
            seg_val = self.task_bindings.get('Seg', {})
            seg_fname = list(seg_val.values())[0] if isinstance(seg_val, dict) and seg_val else ""
            seg_stem = os.path.splitext(os.path.basename(seg_fname))[0] if seg_fname else "Result"
            mask_mode = str(GLOBAL_PARAMS.get('CANOPY_MASK_MODE', 'exg_otsu')).strip().lower()
            current_base = f"{seg_stem}_{mask_mode}"
        self.render_thread = RenderThread(self.raw_pheno_data, self.active_metrics, self.cache_dir, GLOBAL_PARAMS, base_name=current_base)
        self.render_thread.progress_update.connect(lambda v, t: self.statusBar().showMessage(t))
        self.render_thread.result_ready.connect(self.on_render_finished)
        self.render_thread.start()

    def on_render_finished(self, heatmap_paths):
        group_name = None
        if self.last_pheno_base_name:
            group_name = f"Phenotypes_{self.last_pheno_base_name}.xlsx"
        elif heatmap_paths:
            first_metric = list(heatmap_paths.keys())[0]
            first_png = os.path.basename(list(heatmap_paths.values())[0][0])
            suffix = f"_{first_metric}.png"
            if first_png.endswith(suffix):
                group_name = f"Phenotypes_{first_png[:-len(suffix)]}.xlsx"
        for metric, (img_path, min_v, max_v) in heatmap_paths.items():
            self.heatmap_ranges[metric] = (img_path, min_v, max_v)
            self.add_to_layer_list(img_path, group_name=group_name, metric_code=metric, select=False)
        for item in self._iter_layer_leaf_items():
            if item.checkState(0) == Qt.Checked:
                meta = item.data(0, Qt.UserRole)
                self.canvas_view.load_image(self.file_pool[meta['fname']])
                break
        self.statusBar().showMessage("✅ 热力图参数应用成功！", 3000)

    def closeEvent(self, event):
        if self.is_project_dirty and len(self.file_pool) > 0:
            t = LANG_DICT[CURRENT_LANG]
            reply = custom_question_box(self, t['warn_title'], t['warn_unsaved'])
            if reply == QMessageBox.Yes:
                event.accept() if self.save_project_file(force_dialog=False) else event.ignore()
            elif reply == QMessageBox.Cancel:
                event.ignore()
            else:
                event.accept()
        else:
            event.accept()

    def switch_lang(self, lang_code):
        global CURRENT_LANG
        CURRENT_LANG = lang_code
        t = LANG_DICT[lang_code]
        self.setWindowTitle("PlotPheno")
        if hasattr(self, 'group_left'): self.group_left.setTitle(t['box_layers'])
        if hasattr(self, 'group_center'): self.group_center.setTitle(t['box_view'])
        if hasattr(self, 'group_right'): self.group_right.setTitle(t['box_task'])
        self.menu_file.setTitle(t['menu_file'])
        self.action_import.setText(t['menu_import'])
        self.action_save_proj.setText(t['menu_save_proj'])
        self.action_open_proj.setText(t['menu_open_proj'])
        self.action_save_layer.setText(t['menu_save_layer'])
        self.menu_settings.setTitle(t['menu_settings'])
        self.action_params.setText(t['menu_params'])
        self.action_heatmap_params.setText(t['menu_heatmap_params'])
        self.action_stage_intervals.setText(t['menu_stage_intervals'])
        self.menu_tools.setTitle(t['menu_tools'])
        self.menu_lang.setTitle(t['menu_lang'])
        self.action_tool_stack.setText(t['tool_stack'])
        self.action_tool_roi_crop.setText(t['tool_roi_crop'])
        self.action_tool_batch_roi.setText(t['tool_batch_roi'])
        self.action_tool_physio.setText(t['tool_physio'])
        self.action_tool_lidar3d.setText(t['tool_lidar3d'])
        if hasattr(self, 'btn_generate_mask'): self.btn_generate_mask.setText(t['btn_mask'])
        if hasattr(self, 'btn_extract_pheno'): self.btn_extract_pheno.setText(t['btn_pheno'])
        if hasattr(self, 'btn_physio'):
            self.btn_physio.setText(t['btn_physio'])
            self._update_button_progress(self.btn_physio, 0, "#E1BEE7")
        if hasattr(self, 'btn_time_series'):
            self.btn_time_series.setText(t['btn_ts'])
            self._update_button_progress(self.btn_time_series, 0, "#FFE082")
        self._rebuild_task_tree()
        self._update_tree_bindings_visual()
        self._refresh_layer_tree_labels()
        if hasattr(self, 'canvas_view'):
            self.canvas_view.refresh_hud_language()

    def _setup_menu_bar(self):
        menubar = self.menuBar()
        self.menu_file = menubar.addMenu("File")
        self.action_import = self.menu_file.addAction("Import Image")
        self.action_import.triggered.connect(self.load_image_via_menu)
        self.action_save_layer = self.menu_file.addAction("Output Image")
        self.action_save_layer.triggered.connect(self.save_current_layer)
        self.action_save_proj = self.menu_file.addAction("Save Project")
        self.action_save_proj.triggered.connect(self.save_project_file)
        self.action_open_proj = self.menu_file.addAction("Open Project")
        self.action_open_proj.triggered.connect(self.open_project_file)

        self.menu_settings = menubar.addMenu("Settings")
        self.action_params = self.menu_settings.addAction("Inference Parameters")
        self.action_params.triggered.connect(lambda: SegParameterDialog(self).exec_())
        self.action_heatmap_params = self.menu_settings.addAction("Heatmap Rendering Params")
        self.action_heatmap_params.triggered.connect(self.open_heatmap_settings_dialog)
        self.action_stage_intervals = self.menu_settings.addAction("Stage Interval Days")
        self.action_stage_intervals.triggered.connect(self.open_stage_intervals_dialog)

        self.menu_tools = menubar.addMenu("Tools")
        self.action_tool_stack = self.menu_tools.addAction("Multi-Band Layer Stack")
        self.action_tool_stack.triggered.connect(self.open_layer_stack_dialog)
        self.action_tool_roi_crop = self.menu_tools.addAction("One-Step Rotated ROI Crop")
        self.action_tool_roi_crop.triggered.connect(self.start_interactive_roi_crop)
        self.action_tool_batch_roi = self.menu_tools.addAction("Batch ROI Crop")
        self.action_tool_batch_roi.triggered.connect(self.open_batch_roi_crop_dialog)
        self.menu_tools.addSeparator()
        self.action_tool_physio = self.menu_tools.addAction("Physiological Inversion & CK Calibration")
        self.action_tool_physio.triggered.connect(self.start_physio_inversion)
        self.action_tool_lidar3d = self.menu_tools.addAction("Single-Sensor LiDAR 3D & 905 nm Phenotyping")
        self.action_tool_lidar3d.triggered.connect(self.start_lidar3d_phenotyping)
        self.menu_lang = menubar.addMenu("Language")
        self.menu_lang.addAction("中文").triggered.connect(lambda: self.switch_lang('CN'))
        self.menu_lang.addAction("English").triggered.connect(lambda: self.switch_lang('EN'))

    def open_stage_intervals_dialog(self):
        dialog = StageIntervalDialog(self)
        dialog.batch_span_applied.connect(self.apply_batch_kinetics_span)
        dialog.exec_()

    def apply_batch_kinetics_span(self, span_updates):
        if not isinstance(span_updates, dict):
            return
        updated_parts = []
        v_span = span_updates.get('V')
        if isinstance(v_span, (tuple, list)) and len(v_span) == 2:
            s_st, e_st = v_span
            for code in ALL_KINETICS_CODES:
                if code.startswith('V_'):
                    self.kinetics_stage_ranges[code] = [s_st, e_st]
            s_d = s_st if CURRENT_LANG == 'CN' else STAGE_NAME_EN[s_st]
            e_d = e_st if CURRENT_LANG == 'CN' else STAGE_NAME_EN[e_st]
            updated_parts.append(f"速率(V_VI): {s_d}→{e_d}" if CURRENT_LANG == 'CN' else f"Rate(V_VI): {s_d}→{e_d}")

        auc_span = span_updates.get('AUC')
        if isinstance(auc_span, (tuple, list)) and len(auc_span) == 2:
            s_st, e_st = auc_span
            for code in ALL_KINETICS_CODES:
                if code.startswith('AUC_'):
                    self.kinetics_stage_ranges[code] = [s_st, e_st]
            s_d = s_st if CURRENT_LANG == 'CN' else STAGE_NAME_EN[s_st]
            e_d = e_st if CURRENT_LANG == 'CN' else STAGE_NAME_EN[e_st]
            updated_parts.append(f"AUC: {s_d}→{e_d}")

        if updated_parts:
            self.is_project_dirty = True
            self._update_tree_bindings_visual()
            joined = " | ".join(updated_parts)
            self.statusBar().showMessage(
                f"✅ 已同步更新时序生育期区间：{joined}" if CURRENT_LANG == 'CN'
                else f"✅ Synced time-series stage spans: {joined}", 4000
            )

    def _is_preproc_running(self):
        return self._preproc_thread is not None and self._preproc_thread.isRunning()

    def _set_preproc_actions_enabled(self, enabled):
        for act in (self.action_tool_stack, self.action_tool_roi_crop, self.action_tool_batch_roi):
            act.setEnabled(enabled)

    def _default_preproc_dir(self):
        if self.canvas_view.current_image_path and os.path.exists(self.canvas_view.current_image_path):
            return os.path.dirname(self.canvas_view.current_image_path)
        if self.output_dir and os.path.isdir(self.output_dir):
            return self.output_dir
        if self.file_pool:
            return os.path.dirname(list(self.file_pool.values())[-1])
        return ""

    def open_layer_stack_dialog(self):
        is_cn = (CURRENT_LANG == 'CN')
        if self._is_preproc_running():
            QMessageBox.information(self, "提示" if is_cn else "Info", "当前有预处理任务正在执行，请等待完成！" if is_cn else "A preprocessing task is already running.")
            return
        dlg = LayerStackDialog(default_dir=self._default_preproc_dir(), parent=self)
        if dlg.exec_() != QDialog.Accepted:
            return
        self._set_preproc_actions_enabled(False)
        self.statusBar().showMessage("正在启动流式多波段融合..." if is_cn else "Starting streaming multi-band layer stacking...")
        self._preproc_thread = LayerStackThread(dlg.result_cfg)
        self._preproc_thread.progress_update.connect(lambda v, m: self.statusBar().showMessage(f"[{v}%] {m}"))
        self._preproc_thread.result_ready.connect(self.on_layer_stack_finished)
        self._preproc_thread.error_occurred.connect(self.on_preproc_error)
        self._preproc_thread.start()

    def on_layer_stack_finished(self, out_tif_path, gen_chm_path, info):
        self._set_preproc_actions_enabled(True)
        is_cn = (CURRENT_LANG == 'CN')
        self.add_to_layer_list(out_tif_path, select=True)
        self.canvas_view.load_image(out_tif_path)
        self.is_project_dirty = True
        bands_str = ", ".join(info.get('band_names', []))
        extra_chm = (f"\n同步由点云生成的 CHM: {gen_chm_path}" if is_cn else f"\nGenerated CHM from LAS: {gen_chm_path}") if gen_chm_path else ""
        msg = (
            f"多波段融合完成并已自动加载到图层列表！\n"
            f"输出文件: {out_tif_path}\n"
            f"尺寸: {info.get('height')}×{info.get('width')} | 波段数: {info.get('count')} ({bands_str})\n"
            f"坐标系: {info.get('crs')} | 大小: {info.get('size_mb')} MB{extra_chm}"
            if is_cn else
            f"Multi-band layer stack complete and loaded into Layers!\n"
            f"Output: {out_tif_path}\n"
            f"Size: {info.get('height')}x{info.get('width')} | Bands: {info.get('count')} ({bands_str})\n"
            f"CRS: {info.get('crs')} | File size: {info.get('size_mb')} MB{extra_chm}"
        )
        self.statusBar().showMessage(f"✅ {os.path.basename(out_tif_path)} 融合完成" if is_cn else f"✅ Layer stack ready: {os.path.basename(out_tif_path)}", 6000)
        QMessageBox.information(self, LANG_DICT[CURRENT_LANG]['msg_success'], msg)

    def start_interactive_roi_crop(self):
        is_cn = (CURRENT_LANG == 'CN')
        if self._is_preproc_running():
            QMessageBox.information(self, "提示" if is_cn else "Info", "当前有预处理任务正在执行，请等待完成！" if is_cn else "A preprocessing task is already running.")
            return
        cur_img = self.canvas_view.current_image_path
        if not cur_img or not os.path.exists(cur_img) or not cur_img.lower().endswith(('.tif', '.tiff')):
            QMessageBox.warning(
                self, LANG_DICT[CURRENT_LANG]['warn_title'],
                "请先导入并在画布中选中一张待裁剪的 GeoTIFF 影像（.tif），再启动一步式旋转 ROI 裁剪！"
                if is_cn else
                "Please import and display a GeoTIFF (.tif) image in the canvas before starting ROI crop!"
            )
            return
        self.canvas_view.start_roi_mode()

    def on_roi_draw_cancelled(self):
        self.statusBar().showMessage("已退出 ROI 裁剪绘制模式。" if CURRENT_LANG == 'CN' else "Exited ROI draw mode.", 3000)

    def on_roi_polygon_finished(self, full_pixel_pts):
        is_cn = (CURRENT_LANG == 'CN')
        src_path = self.canvas_view.current_image_path
        if not src_path or not os.path.exists(src_path):
            return
        src_dir = os.path.dirname(src_path)
        src_stem = os.path.splitext(os.path.basename(src_path))[0]
        default_out = os.path.join(src_dir, f"{src_stem}_ROI.tif")
        out_path, _ = QFileDialog.getSaveFileName(
            self, "保存一步式 ROI 裁剪影像" if is_cn else "Save One-Step ROI Cropped GeoTIFF",
            default_out, "GeoTIFF (*.tif)"
        )
        if not out_path:
            self.canvas_view.cancel_roi_mode(emit_signal=False)
            self.statusBar().showMessage("已取消 ROI 裁剪保存。" if is_cn else "ROI crop cancelled.", 3000)
            return
        out_stem = os.path.splitext(out_path)[0]
        roi_json_path = out_stem + "_roi.json"

        self._set_preproc_actions_enabled(False)
        self.statusBar().showMessage("正在执行一步式旋转多边形 ROI 流式裁剪..." if is_cn else "Running one-step streaming polygon ROI crop...")
        self._preproc_thread = RoiCropThread(src_path, out_path, full_pixel_pts, roi_json_path)
        self._preproc_thread.progress_update.connect(lambda v, m: self.statusBar().showMessage(f"[{v}%] {m}"))
        self._preproc_thread.result_ready.connect(self.on_roi_crop_finished)
        self._preproc_thread.error_occurred.connect(self.on_preproc_error)
        self._preproc_thread.start()

    def on_roi_crop_finished(self, out_tif_path, info):
        self._set_preproc_actions_enabled(True)
        is_cn = (CURRENT_LANG == 'CN')
        self.add_to_layer_list(out_tif_path, select=True)
        self.canvas_view.load_image(out_tif_path)
        self.is_project_dirty = True
        roi_json = info.get('roi_json', '')
        msg = (
            f"一步式旋转 ROI 裁剪完成（已同步去除外围干扰区并置零）！\n"
            f"纯研究区影像: {out_tif_path}\n"
            f"尺寸: {info.get('height')}×{info.get('width')} | 波段数: {info.get('count')} | 大小: {info.get('size_mb')} MB\n"
            f"已保存可复用的地理 ROI 文件: {roi_json}\n"
            f"（后续可通过【工具 → 批量复用 ROI 裁剪多期影像】一键裁剪其他生育期影像）"
            if is_cn else
            f"One-step rotated ROI crop complete (outside region zero-masked)!\n"
            f"Output: {out_tif_path}\n"
            f"Size: {info.get('height')}x{info.get('width')} | Bands: {info.get('count')} | Size: {info.get('size_mb')} MB\n"
            f"Reusable georeferenced ROI saved: {roi_json}\n"
            f"(Use Tools -> Batch ROI Crop to apply this exact polygon to other stages.)"
        )
        self.statusBar().showMessage(f"✅ ROI 裁剪完成: {os.path.basename(out_tif_path)}" if is_cn else f"✅ ROI crop ready: {os.path.basename(out_tif_path)}", 6000)
        QMessageBox.information(self, LANG_DICT[CURRENT_LANG]['msg_success'], msg)

    def open_batch_roi_crop_dialog(self):
        is_cn = (CURRENT_LANG == 'CN')
        if self._is_preproc_running():
            QMessageBox.information(self, "提示" if is_cn else "Info", "当前有预处理任务正在执行，请等待完成！" if is_cn else "A preprocessing task is already running.")
            return
        dlg = BatchRoiCropDialog(default_dir=self._default_preproc_dir(), parent=self)
        if dlg.exec_() != QDialog.Accepted:
            return
        self._set_preproc_actions_enabled(False)
        self.statusBar().showMessage("正在批量执行一步式 ROI 裁剪..." if is_cn else "Running batch one-step ROI crop...")
        self._preproc_thread = BatchRoiCropThread(dlg.result_cfg)
        self._preproc_thread.progress_update.connect(lambda v, m: self.statusBar().showMessage(f"[{v}%] {m}"))
        self._preproc_thread.result_ready.connect(self.on_batch_roi_finished)
        self._preproc_thread.error_occurred.connect(self.on_preproc_error)
        self._preproc_thread.start()

    def on_batch_roi_finished(self, outputs, errors):
        self._set_preproc_actions_enabled(True)
        is_cn = (CURRENT_LANG == 'CN')
        for p in outputs:
            self.add_to_layer_list(p, select=(p == outputs[-1]))
        if outputs:
            self.canvas_view.load_image(outputs[-1])
            self.is_project_dirty = True
        if errors:
            err_txt = "\n".join(errors)
            QMessageBox.warning(
                self, LANG_DICT[CURRENT_LANG]['warn_title'],
                f"批量裁剪完成：成功 {len(outputs)} 张，失败 {len(errors)} 张：\n{err_txt}"
                if is_cn else
                f"Batch ROI crop finished: {len(outputs)} succeeded, {len(errors)} failed:\n{err_txt}"
            )
        else:
            QMessageBox.information(
                self, LANG_DICT[CURRENT_LANG]['msg_success'],
                f"批量 ROI 裁剪全部完成！共输出 {len(outputs)} 张纯研究区影像并已自动加载至图层列表。"
                if is_cn else
                f"Batch ROI crop complete! {len(outputs)} pure-ROI GeoTIFF(s) exported and loaded into Layers."
            )
        self.statusBar().showMessage(
            f"✅ 批量 ROI 裁剪完成（成功 {len(outputs)} 张）" if is_cn else f"✅ Batch ROI crop done ({len(outputs)} files)", 6000
        )

    def on_preproc_error(self, err_tb):
        self._set_preproc_actions_enabled(True)
        self.statusBar().showMessage("❌ 预处理任务失败" if CURRENT_LANG == 'CN' else "❌ Preprocessing task failed", 5000)
        QMessageBox.critical(self, "Error", f"Preprocessing Failed:\n{err_tb}")

    def save_project_file(self, force_dialog=False):
        t = LANG_DICT[CURRENT_LANG]
        if self.current_project_file and not force_dialog:
            save_path = self.current_project_file
        else:
            default_dir = os.path.dirname(self.current_project_file) if self.current_project_file else (
                self.output_dir if self.output_dir else (os.path.dirname(list(self.file_pool.values())[0]) if self.file_pool else ""))
            save_path, _ = QFileDialog.getSaveFileName(self, t['menu_save_proj'], default_dir, "PlotPheno Project (*.pproj)")
            if not save_path: return False
            self.current_project_file = save_path
            self.output_dir = os.path.dirname(save_path)
            self.statusBar().showMessage(f"【{t['status_workspace']}】: {self.output_dir}")
        try:
            serialized_plots = []
            if self.current_plot_data:
                for plot in self.current_plot_data:
                    serialized_plots.append({
                        'contour': plot['contour'].tolist(), 'cx': plot['cx'], 'cy': plot['cy'],
                        'geometry': plot['geometry'].wkt, 'bx': plot['bx'], 'by': plot['by'],
                        'bw': plot['bw'], 'bh': plot['bh'], 'area_m2': plot['area_m2'], 'plot_id': plot.get('plot_id', '')
                    })
            proj_data = {
                'file_pool': self.file_pool, 'layer_groups': self.layer_groups,
                'last_pheno_base_name': self.last_pheno_base_name,
                'task_bindings': self.task_bindings,
                'output_dir': self.output_dir, 'current_project_file': self.current_project_file,
                'current_plot_data': serialized_plots, 'heatmap_ranges': self.heatmap_ranges,
                'time_series_config': self.time_series_config,
                'kinetics_stage_ranges': self.kinetics_stage_ranges,
                'stage_intervals': {k: GLOBAL_PARAMS.get(k, '10') for k in INTERVAL_KEYS},
                'plot_origin': GLOBAL_PARAMS.get('PLOT_ORIGIN', 'bottom_left'),
                'extraction_params': {
                    k: GLOBAL_PARAMS.get(k) for k in (
                        'PLOT_PRESET', 'CANOPY_MASK_MODE', 'CHM_CANOPY_THR', 'CHM_MIN_THR', 'CHM_MAX_THR', 'MS_REFLECTANCE_SCALE'
                    )
                }
            }
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(proj_data, f, indent=4, ensure_ascii=False)
            self.is_project_dirty = False
            self.statusBar().showMessage(f"【{t['menu_save_proj']}成功】: {save_path}", 5000)
            return True
        except Exception:
            QMessageBox.critical(self, "Error", f"Save Project Failed:\n{traceback.format_exc()}")
            return False

    def open_project_file(self):
        t = LANG_DICT[CURRENT_LANG]
        default_dir = os.path.dirname(self.current_project_file) if self.current_project_file else self.output_dir
        open_path, _ = QFileDialog.getOpenFileName(self, t['menu_open_proj'], default_dir, "PlotPheno Project (*.pproj)")
        if not open_path: return
        try:
            with open(open_path, "r", encoding="utf-8") as f:
                proj_data = json.load(f)
            self.current_project_file = open_path
            self.output_dir = proj_data.get('output_dir', '')
            if 'plot_origin' in proj_data:
                GLOBAL_PARAMS['PLOT_ORIGIN'] = proj_data['plot_origin']
            for k, v in proj_data.get('extraction_params', {}).items():
                if k in GLOBAL_PARAMS and v is not None:
                    GLOBAL_PARAMS[k] = str(v)
            for k, v in proj_data.get('stage_intervals', {}).items():
                if k in GLOBAL_PARAMS: GLOBAL_PARAMS[k] = str(v)
            if 'kinetics_stage_ranges' in proj_data:
                self.kinetics_stage_ranges.update(proj_data['kinetics_stage_ranges'])
            self.time_series_config = proj_data.get('time_series_config', {'planting_map': '', 'stage_paths': {}})
            if self.output_dir:
                self.statusBar().showMessage(f"【{t['status_workspace']}】: {self.output_dir}")
            self.list_layers.clear()
            self.file_pool = {}
            self.layer_groups = {}
            self.last_pheno_base_name = proj_data.get('last_pheno_base_name', '')
            saved_groups = proj_data.get('layer_groups', {})
            for fname, fpath in proj_data.get('file_pool', {}).items():
                if os.path.exists(fpath):
                    ginfo = saved_groups.get(fname)
                    if isinstance(ginfo, dict) and ginfo.get('group') and ginfo.get('metric'):
                        self.add_to_layer_list(fpath, group_name=ginfo['group'], metric_code=ginfo['metric'], select=False)
                    else:
                        self.add_to_layer_list(fpath, select=False)
            self.task_bindings = proj_data.get('task_bindings', {})
            self._update_tree_bindings_visual()
            serialized_plots = proj_data.get('current_plot_data', [])
            if serialized_plots:
                from shapely.wkt import loads
                self.current_plot_data = [{
                    'contour': np.array(p['contour'], dtype=np.int32), 'cx': p['cx'], 'cy': p['cy'],
                    'geometry': loads(p['geometry']), 'bx': p['bx'], 'by': p['by'],
                    'bw': p['bw'], 'bh': p['bh'], 'area_m2': p['area_m2'], 'plot_id': p.get('plot_id', '')
                } for p in serialized_plots]
            else:
                self.current_plot_data = None
            self.heatmap_ranges = proj_data.get('heatmap_ranges', {})
            first_leaf = None
            for i in range(self.list_layers.topLevelItemCount()):
                top = self.list_layers.topLevelItem(i)
                meta = top.data(0, Qt.UserRole)
                if isinstance(meta, dict) and meta.get('kind') == 'layer':
                    first_leaf = top
                    break
            if first_leaf is None:
                leaves = list(self._iter_layer_leaf_items())
                if leaves:
                    first_leaf = leaves[0]
            if first_leaf is not None:
                self.list_layers.blockSignals(True)
                first_leaf.setCheckState(0, Qt.Checked)
                self.list_layers.blockSignals(False)
                meta = first_leaf.data(0, Qt.UserRole)
                self.canvas_view.load_image(self.file_pool[meta['fname']])
            self.is_project_dirty = False
            self.statusBar().showMessage(f"✅ {t['menu_open_proj']}{t['msg_success']}: {open_path}", 5000)
        except Exception:
            QMessageBox.critical(self, "Error", f"Open Project Failed:\n{traceback.format_exc()}")

    def _update_tree_bindings_visual(self):
        self.tree_tasks.blockSignals(True)

        def recurse_tree(item):
            if item.childCount() == 0:
                task_code = item.toolTip(0)
                raw_name = item.text(0).split(' [')[0]
                if task_code in ALL_KINETICS_CODES:
                    s_st, e_st = self.kinetics_stage_ranges.get(task_code, ['拔节期', '灌浆期'])
                    s_d = s_st if CURRENT_LANG == 'CN' else STAGE_NAME_EN[s_st]
                    e_d = e_st if CURRENT_LANG == 'CN' else STAGE_NAME_EN[e_st]
                    item.setText(0, f"{raw_name} [{s_d}→{e_d}]")
                elif task_code in self.task_bindings:
                    bound_val = self.task_bindings[task_code]
                    show_name = list(bound_val.values())[0] if isinstance(bound_val, dict) else str(bound_val)
                    item.setText(0, f"{raw_name} [{os.path.basename(show_name)}]")
                else:
                    item.setText(0, raw_name)
            else:
                for idx in range(item.childCount()):
                    recurse_tree(item.child(idx))

        for i in range(self.tree_tasks.topLevelItemCount()):
            recurse_tree(self.tree_tasks.topLevelItem(i))
        self.tree_tasks.blockSignals(False)

    def _rebuild_task_tree(self):
        self.tree_tasks.blockSignals(True)
        self.tree_tasks.clear()
        t = LANG_DICT[CURRENT_LANG]

        item_mask = QTreeWidgetItem(self.tree_tasks, [t['task_seg']])
        item_mask.setToolTip(0, 'Seg')

        def _add_group(title_text, items_spec):
            grp = QTreeWidgetItem(self.tree_tasks, [title_text])
            grp.setFlags(grp.flags() | Qt.ItemIsUserCheckable)
            grp.setCheckState(0, Qt.Unchecked)
            for key, code in items_spec:
                c = QTreeWidgetItem(grp, [t[key]])
                c.setToolTip(0, code)
                c.setFlags(c.flags() | Qt.ItemIsUserCheckable)
                c.setCheckState(0, Qt.Unchecked)
            return grp

        _add_group(t['task_rgb_root'], [
            ('task_fvc', 'FVC'), ('task_area', 'Area'), ('task_exg', 'EXG'), ('task_mexg', 'MExG'),
            ('task_exgr', 'ExGR'), ('task_cive', 'CIVE'), ('task_vdvi', 'VDVI'), ('task_ngbdi', 'NGBDI'), ('task_cari', 'CARI')
        ])

        _add_group(t['task_ms_root'], [
            ('task_ndvi', 'NDVI'), ('task_dvi', 'DVI'), ('task_rvi', 'RVI'), ('task_gndvi', 'GNDVI'),
            ('task_savi', 'SAVI'), ('task_cire', 'CIRE'), ('task_ndre', 'NDRE'), ('task_lci', 'LCI'),
            ('task_osavi', 'OSAVI'), ('task_evi2', 'EVI2'), ('task_mtci', 'MTCI'), ('task_cigreen', 'CIgreen')
        ])

        _add_group(t['task_tex_root'], [
            ('task_rgb_contrast', 'RGB_Contrast'), ('task_rgb_dissimilarity', 'RGB_Dissimilarity'),
            ('task_rgb_homogeneity', 'RGB_Homogeneity'), ('task_rgb_energy', 'RGB_Energy'),
            ('task_rgb_correlation', 'RGB_Correlation'), ('task_rgb_entropy', 'RGB_Entropy'),
            ('task_nir_contrast', 'NIR_Contrast'), ('task_nir_homogeneity', 'NIR_Homogeneity'),
            ('task_nir_entropy', 'NIR_Entropy'), ('task_re_contrast', 'RE_Contrast'),
            ('task_re_homogeneity', 'RE_Homogeneity'), ('task_re_entropy', 'RE_Entropy')
        ])

        _add_group(t['task_lidar_root'], [
            ('task_ph', 'PH'), ('task_ph_p25', 'PH_P25'), ('task_ph_p50', 'PH_P50'),
            ('task_ph_p75', 'PH_P75'), ('task_ph_p90', 'PH_P90'), ('task_ph_mean', 'PH_Mean'),
            ('task_ph_std', 'PH_Std'), ('task_ph_cv', 'PH_CV'), ('task_ph_roughness', 'PH_Roughness'),
            ('task_crr', 'CRR'), ('task_volume', 'Volume')
        ])

        _add_group(t['task_fusion_root'], [
            ('task_ndvi_ph', 'NDVI_PH'), ('task_ndre_ph', 'NDRE_PH'),
            ('task_evi2_ph', 'EVI2_PH'), ('task_cire_ph', 'CIRE_PH'),
            ('task_ndvi_fvc', 'NDVI_FVC'), ('task_ndre_fvc', 'NDRE_FVC')
        ])

        # 按生理功能分类的【时序动态表型】树形分支（V_VI 与 AUC）
        top_kin = QTreeWidgetItem(self.tree_tasks, [t['task_kinetics_root']])
        top_kin.setFlags(top_kin.flags() | Qt.ItemIsUserCheckable)
        top_kin.setCheckState(0, Qt.Unchecked)
        for _, grp_cn, grp_en, items in KINETICS_GROUPS:
            grp_node = QTreeWidgetItem(top_kin, [grp_cn if CURRENT_LANG == 'CN' else grp_en])
            grp_node.setFlags(grp_node.flags() | Qt.ItemIsUserCheckable)
            grp_node.setCheckState(0, Qt.Unchecked)
            for code, cn_name, en_name, _, _ in items:
                c = QTreeWidgetItem(grp_node, [cn_name if CURRENT_LANG == 'CN' else en_name])
                c.setToolTip(0, code)
                c.setFlags(c.flags() | Qt.ItemIsUserCheckable)
                c.setCheckState(0, Qt.Unchecked)

        self.tree_tasks.collapseAll()
        self.tree_tasks.blockSignals(False)

    def _create_logo_pixmap(self):
        pixmap = QPixmap(230, 60); pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap); painter.setRenderHint(QPainter.Antialiasing)
        painter.setPen(QPen(QColor("#FFCA28"), 2)); painter.drawLine(20, 50, 20, 15)
        painter.setBrush(QBrush(QColor("#FFC107")))
        for rect in [(12, 30, 7, 12), (8, 20, 7, 12), (21, 30, 7, 12), (25, 20, 7, 12), (16, 10, 8, 12)]:
            painter.drawEllipse(*rect)
        painter.setPen(QPen(QColor("#2E7D32"))); painter.setFont(QFont("Segoe UI", 20, QFont.Bold))
        painter.drawText(45, 42, "PlotPheno"); painter.end()
        return pixmap

    def _inject_native_logo(self):
        left_col = self.list_layers.parentWidget().parentWidget()
        if left_col and left_col.layout():
            lbl = QLabel(); lbl.setPixmap(self._create_logo_pixmap())
            lbl.setAlignment(Qt.AlignLeft | Qt.AlignVCenter); lbl.setContentsMargins(10, 5, 0, 5)
            left_col.layout().insertWidget(0, lbl)

    def _apply_agriculture_theme(self):
        self.setStyleSheet("""
            QWidget { font-family: 'Microsoft YaHei', 'Segoe UI', Arial, sans-serif; }
            QMainWindow { background-color: #F4F6F4; }
            QListView, QTreeView { border: 1px solid #E0E0E0; border-radius: 5px; background-color: #FFFFFF; }
            QTreeView::item:hover, QListView::item:hover { background-color: #E8F5E9; }
            QTreeView::item:selected, QListView::item:selected { background-color: #C8E6C9; color: #1B5E20; }
            QPushButton { background-color: #E0E0E0; border: 1px solid #BDBDBD; border-radius: 4px; padding: 6px 12px; font-weight: bold; }
            QPushButton:hover { background-color: #EEEEEE; }
            QGroupBox { font-weight: bold; color: #2E7D32; border: 2px solid #C8E6C9; border-radius: 6px; margin-top: 10px; padding-top: 25px; background-color: #FFFFFF; }
            QGroupBox::title { subcontrol-origin: padding; subcontrol-position: top left; top: 4px; left: 12px; padding: 0 5px; background-color: transparent; }
        """)
        self._update_button_progress(self.btn_generate_mask, 0, "#C8E6C9")
        self._update_button_progress(self.btn_extract_pheno, 0, "#B3E5FC")
        if hasattr(self, 'btn_physio'):
            self._update_button_progress(self.btn_physio, 0, "#E1BEE7")
        if hasattr(self, 'btn_time_series'):
            self._update_button_progress(self.btn_time_series, 0, "#FFE082")

    def _update_button_progress(self, button, val, base_color):
        if button == self.btn_generate_mask:
            idle_c, txt_c, act_c = "#C8E6C9", "#1B5E20", "#2E7D32"
        elif button == self.btn_extract_pheno:
            idle_c, txt_c, act_c = "#B3E5FC", "#01579B", "#0288D1"
        elif hasattr(self, 'btn_physio') and button == self.btn_physio:
            idle_c, txt_c, act_c = "#E1BEE7", "#4A148C", "#8E24AA"
        else:
            idle_c, txt_c, act_c = "#FFE082", "#E65100", "#F57C00"
        if val <= 0:
            button.setStyleSheet(f"background-color:{idle_c};color:{txt_c};border:1px solid #BDBDBD;min-height:35px;border-radius:5px;font-weight:bold;font-size:20px;font-family:'Microsoft YaHei',Arial;")
            return
        p = min(0.999, val / 100.0)
        button.setStyleSheet(f"QPushButton{{background-color:qlineargradient(x1:0,y1:0,x2:1,y2:0,stop:0 {act_c},stop:{p} {act_c},stop:{p + 0.001} #E0E0E0,stop:1 #E0E0E0);color:{'white' if p > 0.4 else 'black'};border:1px solid #BDBDBD;min-height:35px;border-radius:5px;font-weight:bold;font-size:20px;font-family:'Microsoft YaHei',Arial;}}")

    def open_heatmap_settings_dialog(self):
        dialog = HeatmapParameterDialog(self)
        dialog.params_saved.connect(self.trigger_heatmap_rerender)
        dialog.exec_()

    def load_image_via_menu(self):
        paths, _ = QFileDialog.getOpenFileNames(self, LANG_DICT[CURRENT_LANG]['menu_import'], "", "TIF Images (*.tif *.TIF)")
        for path in paths: self.add_to_layer_list(path)
        if paths:
            self.canvas_view.load_image(paths[-1])
            self.is_project_dirty = True

    def save_current_layer(self):
        t = LANG_DICT[CURRENT_LANG]
        if not self.file_pool: return
        dialog = ExportImageDialog(self.file_pool, self)
        if dialog.exec_() == QDialog.Accepted and dialog.selected_files:
            save_dir = QFileDialog.getExistingDirectory(self, "选择导出文件夹" if CURRENT_LANG == 'CN' else "Select Export Folder", self.output_dir)
            if save_dir:
                fmt = dialog.selected_format
                ok_cnt, errs = 0, []
                for fname in dialog.selected_files:
                    try:
                        export_image_to_format(self.file_pool[fname], save_dir, fmt)
                        ok_cnt += 1
                    except Exception as e:
                        errs.append(f"{fname}: {e}")
                if errs:
                    QMessageBox.warning(self, t['warn_title'], f"成功导出 {ok_cnt} 张，失败 {len(errs)} 张：\n" + "\n".join(errs))
                else:
                    QMessageBox.information(self, t['msg_success'],
                                            f"成功以 .{fmt.upper()} 格式导出 {ok_cnt} 张图像至:\n{save_dir}" if CURRENT_LANG == 'CN'
                                            else f"Successfully exported {ok_cnt} image(s) as .{fmt.upper()} to:\n{save_dir}")

    def _get_metric_category_key(self, metric_code):
        if metric_code in RGB_TASKS_LIST:
            return 'task_rgb_root'
        if metric_code in MS_TASKS_LIST or metric_code == 'EVI':
            return 'task_ms_root'
        if metric_code in TEXTURE_RGB_LIST or metric_code in TEXTURE_MS_LIST:
            return 'task_tex_root'
        if metric_code in LIDAR_TASKS_LIST:
            return 'task_lidar_root'
        if metric_code in FUSION_TASKS_LIST:
            return 'task_fusion_root'
        if metric_code in PHYSIO_TASKS_LIST:
            return 'task_physio_root'
        return 'other'

    def _get_category_label(self, cat_key):
        return LANG_DICT[CURRENT_LANG].get(cat_key, '其他表型' if CURRENT_LANG == 'CN' else 'Other Phenotypes')

    def _iter_layer_leaf_items(self):
        def _walk(node):
            meta = node.data(0, Qt.UserRole)
            if isinstance(meta, dict) and meta.get('kind') == 'layer':
                yield node
            for idx in range(node.childCount()):
                yield from _walk(node.child(idx))

        for i in range(self.list_layers.topLevelItemCount()):
            yield from _walk(self.list_layers.topLevelItem(i))

    def _find_layer_item(self, filename):
        for item in self._iter_layer_leaf_items():
            meta = item.data(0, Qt.UserRole)
            if isinstance(meta, dict) and meta.get('fname') == filename:
                return item
        return None

    def _find_pheno_group_item(self, group_name):
        for i in range(self.list_layers.topLevelItemCount()):
            top = self.list_layers.topLevelItem(i)
            meta = top.data(0, Qt.UserRole)
            if isinstance(meta, dict) and meta.get('kind') == 'pheno_group' and meta.get('group_key') == group_name:
                return top
        return None

    def _get_or_create_pheno_category_node(self, group_name, cat_key):
        grp_item = self._find_pheno_group_item(group_name)
        if grp_item is None:
            grp_item = QTreeWidgetItem(self.list_layers, [group_name])
            grp_item.setData(0, Qt.UserRole, {'kind': 'pheno_group', 'group_key': group_name})
            grp_item.setToolTip(0, group_name)
            grp_item.setExpanded(False)

        for idx in range(grp_item.childCount()):
            ch = grp_item.child(idx)
            cmeta = ch.data(0, Qt.UserRole)
            if isinstance(cmeta, dict) and cmeta.get('kind') == 'pheno_cat' and cmeta.get('cat_key') == cat_key:
                return ch

        cat_order = ('task_rgb_root', 'task_ms_root', 'task_tex_root', 'task_lidar_root', 'task_fusion_root', 'task_physio_root', 'other')
        target_rank = cat_order.index(cat_key) if cat_key in cat_order else len(cat_order)
        insert_idx = grp_item.childCount()
        for idx in range(grp_item.childCount()):
            cmeta = grp_item.child(idx).data(0, Qt.UserRole)
            ck = cmeta.get('cat_key', 'other') if isinstance(cmeta, dict) else 'other'
            crank = cat_order.index(ck) if ck in cat_order else len(cat_order)
            if crank > target_rank:
                insert_idx = idx
                break

        cat_item = QTreeWidgetItem([self._get_category_label(cat_key)])
        cat_item.setData(0, Qt.UserRole, {'kind': 'pheno_cat', 'cat_key': cat_key})
        grp_item.insertChild(insert_idx, cat_item)
        cat_item.setExpanded(False)
        return cat_item

    def _refresh_layer_tree_labels(self):
        for i in range(self.list_layers.topLevelItemCount()):
            top = self.list_layers.topLevelItem(i)
            meta = top.data(0, Qt.UserRole)
            if isinstance(meta, dict) and meta.get('kind') == 'pheno_group':
                for idx in range(top.childCount()):
                    ch = top.child(idx)
                    cmeta = ch.data(0, Qt.UserRole)
                    if isinstance(cmeta, dict) and cmeta.get('kind') == 'pheno_cat':
                        ch.setText(0, self._get_category_label(cmeta.get('cat_key', 'other')))

    def add_to_layer_list(self, file_path, group_name=None, metric_code=None, select=True):
        filename = os.path.basename(file_path)
        self.file_pool[filename] = file_path
        is_grouped = bool(group_name and metric_code)
        if is_grouped:
            self.layer_groups[filename] = {'group': group_name, 'metric': metric_code}
            cat_key = self._get_metric_category_key(metric_code)
            target_parent = self._get_or_create_pheno_category_node(group_name, cat_key)
        else:
            target_parent = None

        existing = self._find_layer_item(filename)
        self.list_layers.blockSignals(True)
        was_checked = False
        if existing is not None and existing.parent() is target_parent:
            item = existing
            item.setToolTip(0, file_path)
        else:
            if existing is not None:
                was_checked = (existing.checkState(0) == Qt.Checked)
                old_parent = existing.parent()
                if old_parent is not None:
                    old_parent.removeChild(existing)
                else:
                    idx = self.list_layers.indexOfTopLevelItem(existing)
                    if idx >= 0:
                        self.list_layers.takeTopLevelItem(idx)
            if target_parent is not None:
                item = QTreeWidgetItem(target_parent, [filename])
            else:
                item = QTreeWidgetItem(self.list_layers, [filename])
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setData(0, Qt.UserRole, {'kind': 'layer', 'fname': filename})
            item.setToolTip(0, file_path)
            if not select:
                item.setCheckState(0, Qt.Checked if was_checked else Qt.Unchecked)

        if select:
            item.setCheckState(0, Qt.Checked)
            for other in self._iter_layer_leaf_items():
                if other is not item:
                    other.setCheckState(0, Qt.Unchecked)
        self.list_layers.blockSignals(False)
        return filename

    def on_layer_checked(self, item, column):
        meta = item.data(0, Qt.UserRole)
        if not isinstance(meta, dict) or meta.get('kind') != 'layer':
            return
        filename = meta['fname']
        if item.checkState(0) == Qt.Checked:
            self.list_layers.blockSignals(True)
            for other in self._iter_layer_leaf_items():
                if other is not item:
                    other.setCheckState(0, Qt.Unchecked)
            self.list_layers.blockSignals(False)
            self.canvas_view.load_image(self.file_pool[filename])
        else:
            if not any(it.checkState(0) == Qt.Checked for it in self._iter_layer_leaf_items()):
                self.canvas_view.load_image(None)

    def on_task_double_clicked(self, item, column):
        task_code = item.toolTip(0)
        if not task_code: return
        if task_code in ALL_KINETICS_CODES:
            cur_s, cur_e = self.kinetics_stage_ranges.get(task_code, ['拔节期', '灌浆期'])
            dlg = KineticsStageConfigDialog(task_code, cur_s, cur_e, self)
            if dlg.exec_() == QDialog.Accepted:
                self.kinetics_stage_ranges[task_code] = [dlg.selected_start, dlg.selected_end]
                self.is_project_dirty = True
                self._update_tree_bindings_visual()
            return

        t = LANG_DICT[CURRENT_LANG]
        if not self.file_pool:
            return QMessageBox.warning(self, t['warn_title'], t['warn_no_photo'])
        dialog = TaskBindDialog(task_code, list(self.file_pool.keys()), self,
                                current_origin=GLOBAL_PARAMS.get('PLOT_ORIGIN', 'bottom_left'))
        if dialog.exec_() == QDialog.Accepted:
            if task_code == 'Seg':
                self._apply_seg_binding(dialog.selected_files, dialog.plot_origin)
            else:
                self.task_bindings[task_code] = dialog.selected_files
                self.is_project_dirty = True
                self._update_tree_bindings_visual()

    def on_task_item_changed(self, item, column):
        # 勾选/取消勾选分类父节点时，递归一键全选/取消该组全部子指标并自动关联多波段底图
        if item.childCount() > 0:
            state = item.checkState(0)
            seg_bindings = self.task_bindings.get('Seg', None)
            seg_fname = list(seg_bindings.values())[0] if isinstance(seg_bindings, dict) and seg_bindings else None
            seg_bands = self._get_image_band_count(seg_fname) if seg_fname else 0
            self.tree_tasks.blockSignals(True)

            def _propagate(node):
                for idx in range(node.childCount()):
                    child = node.child(idx)
                    if child.flags() & Qt.ItemIsUserCheckable:
                        child.setCheckState(0, state)
                    if child.childCount() > 0:
                        _propagate(child)
                    elif state == Qt.Checked and seg_fname:
                        cc = child.toolTip(0)
                        if cc and cc not in self.task_bindings and cc not in ALL_KINETICS_CODES:
                            if cc in RGB_TASKS_LIST + TEXTURE_RGB_LIST:
                                self.task_bindings[cc] = {'Base Image': seg_fname}
                            elif seg_bands >= 5 and cc in MS_TASKS_LIST + TEXTURE_MS_LIST + FUSION_FVC_LIST:
                                self.task_bindings[cc] = {'Base Image': seg_fname}
                            elif seg_bands >= 8 and cc in LIDAR_TASKS_LIST + FUSION_PH_LIST:
                                self.task_bindings[cc] = {'Base Image': seg_fname}

            _propagate(item)
            self.tree_tasks.blockSignals(False)
            self._update_tree_bindings_visual()
            return

        task_code = item.toolTip(0)
        if not task_code or task_code == 'Seg' or task_code in ALL_KINETICS_CODES:
            return
        if item.checkState(0) == Qt.Checked:
            if task_code not in self.task_bindings:
                seg_bindings = self.task_bindings.get('Seg', None)
                if seg_bindings and isinstance(seg_bindings, dict):
                    seg_fname = list(seg_bindings.values())[0]
                    seg_bands = self._get_image_band_count(seg_fname)
                    auto_ok = (
                        (task_code in RGB_TASKS_LIST + TEXTURE_RGB_LIST)
                        or (seg_bands >= 5 and task_code in MS_TASKS_LIST + TEXTURE_MS_LIST + FUSION_FVC_LIST)
                        or (seg_bands >= 8 and task_code in LIDAR_TASKS_LIST + FUSION_PH_LIST)
                    )
                    if auto_ok:
                        self.task_bindings[task_code] = {'Base Image': seg_fname}
                        self.is_project_dirty = True
                        self._update_tree_bindings_visual()
                        return
            if task_code not in self.task_bindings:
                if not self.file_pool:
                    self.tree_tasks.blockSignals(True); item.setCheckState(0, Qt.Unchecked); self.tree_tasks.blockSignals(False)
                    QMessageBox.warning(self, LANG_DICT[CURRENT_LANG]['warn_title'], LANG_DICT[CURRENT_LANG]['warn_no_photo'])
                    return
                dialog = TaskBindDialog(task_code, list(self.file_pool.keys()), self)
                if dialog.exec_() == QDialog.Accepted:
                    self.task_bindings[task_code] = dialog.selected_files
                    self.is_project_dirty = True
                    self._update_tree_bindings_visual()
                else:
                    self.tree_tasks.blockSignals(True); item.setCheckState(0, Qt.Unchecked); self.tree_tasks.blockSignals(False)

    def start_mask_generation(self):
        t = LANG_DICT[CURRENT_LANG]
        if hasattr(self, 'mask_thread') and self.mask_thread.isRunning():
            self.mask_thread.terminate()
            self._update_button_progress(self.btn_generate_mask, 0, "#C8E6C9")
            self.btn_generate_mask.setText(t['btn_mask'])
            self.statusBar().showMessage(t['status_abort'])
            return
        if not self.file_pool:
            return QMessageBox.warning(self, t['warn_title'], t['warn_no_photo'])
        if not self.output_dir:
            msg = "请先【保存项目】以设定结果文件的输出文件夹！" if CURRENT_LANG == 'CN' else "Please Save Project to set the output directory first!"
            if QMessageBox.information(self, t['warn_title'], msg, QMessageBox.Ok | QMessageBox.Cancel) == QMessageBox.Ok:
                if not self.save_project_file(force_dialog=True): return
            else: return
        if not self.task_bindings.get('Seg'):
            dialog = TaskBindDialog('Seg', list(self.file_pool.keys()), self,
                                    current_origin=GLOBAL_PARAMS.get('PLOT_ORIGIN', 'bottom_left'))
            if dialog.exec_() == QDialog.Accepted:
                self._apply_seg_binding(dialog.selected_files, dialog.plot_origin)
            else: return
        fname = list(self.task_bindings['Seg'].values())[0]
        rgb_path = self.file_pool.get(fname, fname)
        self.btn_generate_mask.setText(t['btn_stop'])
        self.btn_generate_mask.setStyleSheet("background-color:#D32F2F;color:white;border:none;min-height:35px;border-radius:5px;font-weight:bold;font-size:20px;")
        self.mask_thread = MaskThread(rgb_path, self.cache_dir, GLOBAL_PARAMS)
        self.mask_thread.progress_update.connect(lambda v, text: (self._update_button_progress(self.btn_generate_mask, v, "#2E7D32"), self.statusBar().showMessage(text)))
        self.mask_thread.result_ready.connect(self.on_mask_finished)
        self.mask_thread.error_occurred.connect(self.show_error)
        self.statusBar().showMessage(t['status_running_mask'])
        self.mask_thread.start()

    def on_mask_finished(self, plots_data, overlay_path, mask_path):
        t = LANG_DICT[CURRENT_LANG]
        self.current_plot_data = plots_data
        self.is_project_dirty = True
        self.btn_generate_mask.setText(t['btn_mask'])
        self._update_button_progress(self.btn_generate_mask, 0, "#C8E6C9")
        self.add_to_layer_list(overlay_path)
        self.add_to_layer_list(mask_path)
        self.canvas_view.load_image(overlay_path)
        QMessageBox.information(self, t['msg_success'], t['msg_success_mask'])

    def start_pheno_extraction(self):
        t = LANG_DICT[CURRENT_LANG]
        if hasattr(self, 'pheno_thread') and self.pheno_thread.isRunning():
            self.pheno_thread.terminate()
            self._update_button_progress(self.btn_extract_pheno, 0, "#B3E5FC")
            self.btn_extract_pheno.setText(t['btn_pheno'])
            self.statusBar().showMessage(t['status_abort'])
            return
        if not self.current_plot_data:
            return QMessageBox.warning(self, t['warn_title'], t['warn_no_mask'])

        seg_bindings = self.task_bindings.get('Seg', None)
        seg_fname = list(seg_bindings.values())[0] if isinstance(seg_bindings, dict) and seg_bindings else None
        seg_band_count = self._get_image_band_count(seg_fname) if seg_fname is not None else 0
        seg_is_five_band = (seg_band_count >= 5)
        seg_is_eight_band = (seg_band_count >= 8)
        selected_tasks = {}

        def collect_checked(item):
            if item.childCount() == 0 and item.checkState(0) == Qt.Checked:
                code = item.toolTip(0)
                if not code or code == 'Seg' or code in ALL_KINETICS_CODES:
                    return None
                bound_val = self.task_bindings.get(code, None)
                if not bound_val and (
                    code in RGB_TASKS_LIST + TEXTURE_RGB_LIST
                    or (seg_is_five_band and code in MS_TASKS_LIST + TEXTURE_MS_LIST + FUSION_FVC_LIST)
                    or (seg_is_eight_band and code in LIDAR_TASKS_LIST + FUSION_PH_LIST)
                ):
                    bound_val = seg_fname if seg_fname else (list(self.file_pool.values())[0] if self.file_pool else None)
                if not bound_val:
                    return "error", item.text(0).split(' [')[0]
                if isinstance(bound_val, dict):
                    if len(bound_val) == 1:
                        fn = list(bound_val.values())[0]
                        selected_tasks[code] = self.file_pool.get(fn, fn)
                    else:
                        selected_tasks[code] = {k: self.file_pool.get(v, v) for k, v in bound_val.items()}
                else:
                    selected_tasks[code] = self.file_pool.get(bound_val, bound_val)
            else:
                for idx in range(item.childCount()):
                    ret = collect_checked(item.child(idx))
                    if ret and ret[0] == "error": return ret
            return None

        for i in range(self.tree_tasks.topLevelItemCount()):
            err = collect_checked(self.tree_tasks.topLevelItem(i))
            if err and err[0] == "error":
                return QMessageBox.warning(self, t['warn_title'], f"任务 '{err[1]}' 未绑定分析影像，请双击关联后再提取。")
        if not selected_tasks:
            return QMessageBox.warning(self, t['warn_title'], t['warn_no_task'])

        if seg_is_five_band:
            exg_rgb_path = self.file_pool.get(seg_fname, seg_fname)
        else:
            exg_dialog = EXGPreprocessDialog(list(self.file_pool.keys()), self, default_file=seg_fname)
            if exg_dialog.exec_() != QDialog.Accepted: return
            exg_rgb_path = self.file_pool[exg_dialog.selected_rgb_file]

        for rgb_task in RGB_TASKS_LIST:
            if rgb_task != 'Area' and rgb_task in selected_tasks:
                selected_tasks[rgb_task] = exg_rgb_path
        rgb_path = self.file_pool.get(seg_fname, seg_fname) if seg_fname else list(self.file_pool.values())[0]

        self.btn_extract_pheno.setText(t['btn_stop'])
        self.btn_extract_pheno.setStyleSheet("background-color:#D32F2F;color:white;border:none;min-height:35px;border-radius:5px;font-weight:bold;font-size:20px;")
        self.pheno_thread = PhenoThread(self.current_plot_data, rgb_path, selected_tasks, self.cache_dir, GLOBAL_PARAMS, exg_rgb_path)
        self.pheno_thread.progress_update.connect(lambda v, text: (self._update_button_progress(self.btn_extract_pheno, v, "#0288D1"), self.statusBar().showMessage(text)))
        self.pheno_thread.result_ready.connect(self.on_pheno_finished)
        self.pheno_thread.error_occurred.connect(self.show_error)
        self.statusBar().showMessage(t['status_running_pheno'])
        self.pheno_thread.start()

    def on_pheno_finished(self, results_list, heatmap_paths, raw_pheno_data):
        t = LANG_DICT[CURRENT_LANG]
        self.btn_extract_pheno.setText(t['btn_pheno'])
        self._update_button_progress(self.btn_extract_pheno, 0, "#B3E5FC")
        self.is_project_dirty = True
        self.raw_pheno_data = raw_pheno_data
        self.active_metrics = list(heatmap_paths.keys())
        if not results_list: return

        seg_val = self.task_bindings.get('Seg', {})
        seg_fname = list(seg_val.values())[0] if isinstance(seg_val, dict) and seg_val else ""
        seg_stem = os.path.splitext(os.path.basename(seg_fname))[0] if seg_fname else "Result"
        mask_mode = str(GLOBAL_PARAMS.get('CANOPY_MASK_MODE', 'exg_otsu')).strip().lower()
        if heatmap_paths:
            first_metric = list(heatmap_paths.keys())[0]
            first_png = os.path.basename(list(heatmap_paths.values())[0][0])
            suffix = f"_{first_metric}.png"
            layer_name = first_png[:-len(suffix)] if first_png.endswith(suffix) else f"{seg_stem}_{mask_mode}"
        else:
            layer_name = f"{seg_stem}_{mask_mode}"
        self.last_pheno_base_name = layer_name
        excel_name = f"Phenotypes_{layer_name}.xlsx"

        hm_items = list(heatmap_paths.items())
        for idx, (metric, (img_path, min_v, max_v)) in enumerate(hm_items):
            self.heatmap_ranges[metric] = (img_path, min_v, max_v)
            self.add_to_layer_list(img_path, group_name=excel_name, metric_code=metric, select=(idx == len(hm_items) - 1))

        grp_item = self._find_pheno_group_item(excel_name)
        if grp_item is not None:
            grp_item.setExpanded(False)

        df = pd.DataFrame(results_list)
        save_base_dir = self.output_dir if self.output_dir else os.path.dirname(list(self.file_pool.values())[0])
        metric_cols = [m for m in heatmap_paths.keys() if m in df.columns]
        if metric_cols:
            summary_df = df[['Plot_ID'] + metric_cols].copy()
            summary_df[['_Row', '_Col']] = summary_df['Plot_ID'].str.split('-', expand=True).astype(int)
            summary_df = summary_df.sort_values(by=['_Row', '_Col']).drop(columns=['_Row', '_Col'])
            summary_df.to_excel(os.path.join(save_base_dir, excel_name), index=False)

        if heatmap_paths:
            last_path, _, _ = list(heatmap_paths.values())[-1]
            self.canvas_view.load_image(last_path)
        QMessageBox.information(self, t['msg_success'], t['msg_success_pheno'])

    def start_physio_inversion(self):
        """第3步：启动 LAI / SPAD / CCC 多模态生理反演与 CK 跨年域适应校准"""
        t = LANG_DICT[CURRENT_LANG]
        if hasattr(self, 'physio_thread') and self.physio_thread.isRunning():
            self.physio_thread.terminate()
            self._update_button_progress(self.btn_physio, 0, "#E1BEE7")
            self.btn_physio.setText(t['btn_physio'])
            self.statusBar().showMessage(t['status_abort'])
            return

        cur_df = None
        cur_name = self.last_pheno_base_name or "Current_Phenotypes"
        if self.raw_pheno_data:
            rows_clean = [{k: v for k, v in item.items() if k not in ('contour', 'cx', 'cy')} for item in self.raw_pheno_data]
            cur_df = pd.DataFrame(rows_clean)
            if not cur_name.startswith("Phenotypes_"):
                cur_name = f"Phenotypes_{cur_name}"

        default_dir = self.output_dir if self.output_dir else (
            os.path.dirname(list(self.file_pool.values())[0]) if self.file_pool else ""
        )
        dlg = PhysioInversionDialog(
            lang=CURRENT_LANG,
            current_pheno_df=cur_df,
            current_pheno_name=cur_name,
            default_dir=default_dir,
            saved_config=self.physio_config,
            parent=self,
        )
        if dlg.exec_() != QDialog.Accepted or not dlg.result_cfg:
            return

        cfg = dlg.result_cfg
        self.physio_config = {'model_path': cfg['model_path'], 'ck_ids_str': cfg.get('ck_ids_str', '')}
        self.btn_physio.setText(t['btn_stop'])
        self.btn_physio.setStyleSheet("background-color:#D32F2F;color:white;border:none;min-height:35px;border-radius:5px;font-weight:bold;font-size:20px;")
        self.physio_thread = PhysioInversionThread(cfg, GLOBAL_PARAMS, self.cache_dir)
        self.physio_thread.progress_update.connect(lambda v, text: (self._update_button_progress(self.btn_physio, v, "#8E24AA"), self.statusBar().showMessage(text)))
        self.physio_thread.result_ready.connect(self.on_physio_finished)
        self.physio_thread.error_occurred.connect(self.show_error)
        self.statusBar().showMessage(t['status_running_physio'])
        self.physio_thread.start()

    def on_physio_finished(self, out_excels, all_heatmaps, summary, df_all):
        t = LANG_DICT[CURRENT_LANG]
        self.btn_physio.setText(t['btn_physio'])
        self._update_button_progress(self.btn_physio, 0, "#E1BEE7")
        self.is_project_dirty = True

        last_img = None
        for grp_name, hm_dict in all_heatmaps.items():
            hm_items = list(hm_dict.items())
            for idx, (metric, (img_path, min_v, max_v)) in enumerate(hm_items):
                self.heatmap_ranges[metric] = (img_path, min_v, max_v)
                is_last = (idx == len(hm_items) - 1)
                self.add_to_layer_list(img_path, group_name=grp_name, metric_code=metric, select=is_last)
                if is_last:
                    last_img = img_path
        if last_img and os.path.exists(last_img):
            self.canvas_view.load_image(last_img)

        ps = summary.get('pred_stats', {})
        mode_lbl = summary.get('mode', 'direct')
        suite_lbl = summary.get('suite_used', 'M7_All50')
        fb_note = ("\n（未检测到有效 LiDAR CHM，已自动降级为 33 特征光学+纹理模型）" if CURRENT_LANG == 'CN'
                   else "\n(No valid LiDAR CHM detected; auto-switched to 33-feature Optical+Texture model)") if summary.get('used_optical_fallback') else ""
        cal_lines = []
        for tgt in ('LAI', 'SPAD', 'CCC'):
            cr = summary.get('ck_calibration', {}).get(tgt, {})
            if cr.get('calibrated') and 'alpha_hat' in cr:
                cal_lines.append(
                    f"  • {tgt}: n_CK={cr['n_ck_anchors']}, α={cr['alpha_hat']}, β={cr['beta_hat']} "
                    f"(CK RMSE: {cr['ck_pre'].get('RMSE')} → {cr['ck_post'].get('RMSE')})"
                )
        cal_block = ("\nCK 仿射校准参数:\n" + "\n".join(cal_lines)) if (cal_lines and CURRENT_LANG == 'CN') else (
            ("\nCK Affine Calibration:\n" + "\n".join(cal_lines)) if cal_lines else ""
        )
        file_list_txt = "\n".join(f"  • {p}" for p in out_excels)
        msg = (
            f"生理参数反演完成！模式: {mode_lbl} | 特征套件: {suite_lbl} | 总小区数: {summary.get('n_plots')}{fb_note}\n"
            f"反演统计（均值 ± 标准差）:\n"
            f"  • LAI_pred:  {ps['LAI_pred']['mean']} ± {ps['LAI_pred']['std']} m² m⁻² [{ps['LAI_pred']['min']}–{ps['LAI_pred']['max']}]\n"
            f"  • SPAD_pred: {ps['SPAD_pred']['mean']} ± {ps['SPAD_pred']['std']} [{ps['SPAD_pred']['min']}–{ps['SPAD_pred']['max']}]\n"
            f"  • CCC_pred:  {ps['CCC_pred']['mean']} ± {ps['CCC_pred']['std']} [{ps['CCC_pred']['min']}–{ps['CCC_pred']['max']}]{cal_block}\n\n"
            f"结果 Excel（含 Calibration_Summary 工作表）已保存:\n{file_list_txt}\n"
            f"热力图已加载至左侧【图层列表】，并可直接用于第 4 步【时序分析】计算 V_LAI / AUC_CCC！"
            if CURRENT_LANG == 'CN' else
            f"Physiological inversion complete! Mode: {mode_lbl} | Suite: {suite_lbl} | Plots: {summary.get('n_plots')}{fb_note}\n"
            f"Predicted summary (Mean ± SD):\n"
            f"  • LAI_pred:  {ps['LAI_pred']['mean']} ± {ps['LAI_pred']['std']} m² m⁻² [{ps['LAI_pred']['min']}–{ps['LAI_pred']['max']}]\n"
            f"  • SPAD_pred: {ps['SPAD_pred']['mean']} ± {ps['SPAD_pred']['std']} [{ps['SPAD_pred']['min']}–{ps['SPAD_pred']['max']}]\n"
            f"  • CCC_pred:  {ps['CCC_pred']['mean']} ± {ps['CCC_pred']['std']} [{ps['CCC_pred']['min']}–{ps['CCC_pred']['max']}]{cal_block}\n\n"
            f"Output Excel(s) saved:\n{file_list_txt}\n"
            f"Heatmaps added to [Layers] and ready for Step 4 [Time-Series Analysis]!"
        )
        self.statusBar().showMessage("✅ LAI / SPAD / CCC 生理反演完成！" if CURRENT_LANG == 'CN' else "✅ Physiological inversion complete!", 6000)
        QMessageBox.information(self, t['msg_success'], msg)

    def start_lidar3d_phenotyping(self):
        t = LANG_DICT[CURRENT_LANG]
        if self.lidar3d_thread is not None and self.lidar3d_thread.isRunning():
            QMessageBox.information(
                self, "Info" if CURRENT_LANG == 'EN' else "提示",
                "Single-sensor LiDAR 3D processing is currently running." if CURRENT_LANG == 'EN' else "当前单机激光雷达 3D 处理任务正在运行！"
            )
            return
        default_dir = self.output_dir if self.output_dir else (
            os.path.dirname(list(self.file_pool.values())[0]) if self.file_pool else ""
        )
        dlg = LiDAR3DActiveDialog(
            lang=CURRENT_LANG,
            current_plots=self.current_plot_data,
            default_dir=default_dir,
            saved_config=self.lidar3d_config,
            parent=self,
        )
        if dlg.exec_() != QDialog.Accepted or not dlg.result_cfg:
            return
        cfg = dlg.result_cfg
        self.lidar3d_config = {
            'model_path': cfg['model_path'],
            'plot_path': cfg.get('plot_path', ''),
            'out_dir': cfg.get('out_dir', ''),
            'ck_ids_str': cfg.get('ck_ids_str', ''),
        }
        self.lidar3d_thread = LiDAR3DThread(cfg, GLOBAL_PARAMS, self.cache_dir)
        self.lidar3d_thread.progress_update.connect(lambda v, msg: self.statusBar().showMessage(f"[L1 3D {v}%] {msg}"))
        self.lidar3d_thread.result_ready.connect(self.on_lidar3d_finished)
        self.lidar3d_thread.error_occurred.connect(self.show_error)
        self.statusBar().showMessage(
            "正在执行单机 L1 3D 点云 2.5 m DTM 与 905 nm 辐射自校正反演..."
            if CURRENT_LANG == 'CN' else
            "Running single-sensor L1 3D DTM, 905 nm calibration & physiological inversion..."
        )
        self.lidar3d_thread.start()

    def on_lidar3d_finished(self, out_excels, all_heatmaps, angle_charts, metas, inv_summaries):
        t = LANG_DICT[CURRENT_LANG]
        self.is_project_dirty = True
        last_img = None
        for grp_name, hm_dict in all_heatmaps.items():
            hm_items = list(hm_dict.items())
            for idx, (metric, (img_path, min_v, max_v)) in enumerate(hm_items):
                self.heatmap_ranges[metric] = (img_path, min_v, max_v)
                is_last = (idx == len(hm_items) - 1)
                self.add_to_layer_list(img_path, group_name=grp_name, metric_code=metric, select=is_last)
                if is_last:
                    last_img = img_path
        for cp in angle_charts:
            if os.path.exists(cp):
                self.add_to_layer_list(cp, select=False)
        if last_img and os.path.exists(last_img):
            self.canvas_view.load_image(last_img)

        m0 = metas[0] if metas else {}
        s0 = inv_summaries[0] if inv_summaries else {}
        files_txt = "\n".join(f"  • {p}" for p in out_excels)
        msg = (
            f"单机 L1 3D 点云与 905 nm 主动表型反演完成！\n"
            f"航次: {m0.get('LAS_File')} | 小区数: {m0.get('Extracted_Plots')}/{m0.get('Total_Plots')} | 耗时: {m0.get('Elapsed_sec')} s\n"
            f"DTM: {m0.get('DTM_Mode')} | 905 nm 校正: {m0.get('Calib_Mode')} | 密度标准: {m0.get('Target_Dens_pts_m2')} pts/m²\n"
            f"角度残差 r: {m0.get('r_Raw_vs_Angle')} → {m0.get('r_Calib_vs_Angle')} | γ_can={m0.get('Gamma_Canopy')}, γ_soil={m0.get('Gamma_Soil')}\n"
            f"反演套件: {s0.get('suite_used', 'Features Only')}\n\n"
            f"结果工作簿已保存:\n{files_txt}"
            if CURRENT_LANG == 'CN' else
            f"Single-sensor L1 3D & 905 nm phenotyping complete!\n"
            f"Flight: {m0.get('LAS_File')} | Plots: {m0.get('Extracted_Plots')}/{m0.get('Total_Plots')} | Runtime: {m0.get('Elapsed_sec')} s\n"
            f"DTM: {m0.get('DTM_Mode')} | 905 nm Calib: {m0.get('Calib_Mode')} | Density: {m0.get('Target_Dens_pts_m2')} pts/m²\n"
            f"Angle residual r: {m0.get('r_Raw_vs_Angle')} -> {m0.get('r_Calib_vs_Angle')} | gamma_can={m0.get('Gamma_Canopy')}, gamma_soil={m0.get('Gamma_Soil')}\n"
            f"Inversion suite: {s0.get('suite_used', 'Features Only')}\n\n"
            f"Output workbook(s):\n{files_txt}"
        )
        self.statusBar().showMessage("✅ 单机 L1 3D & 905 nm 表型反演完成！" if CURRENT_LANG == 'CN' else "✅ Single-sensor L1 3D & 905 nm phenotyping complete!", 6000)
        QMessageBox.information(self, t['msg_success'], msg)

    def start_time_series_analysis(self):
        """第3步：扫描右侧树中勾选的 V_VI / AUC 指标 -> 弹出数据导入窗口 -> 异步计算并自动导出独立Excel"""
        t = LANG_DICT[CURRENT_LANG]
        if hasattr(self, 'kinetics_thread') and self.kinetics_thread.isRunning():
            self.kinetics_thread.terminate()
            self._update_button_progress(self.btn_time_series, 0, "#FFE082")
            self.btn_time_series.setText(t['btn_ts'])
            self.statusBar().showMessage(t['status_abort'])
            return

        selected_kinetics = []

        def collect_kinetics(item):
            if item.childCount() == 0 and item.checkState(0) == Qt.Checked:
                code = item.toolTip(0)
                if code in ALL_KINETICS_CODES:
                    selected_kinetics.append(code)
            else:
                for idx in range(item.childCount()):
                    collect_kinetics(item.child(idx))

        for i in range(self.tree_tasks.topLevelItemCount()):
            collect_kinetics(self.tree_tasks.topLevelItem(i))

        if not selected_kinetics:
            return QMessageBox.warning(self, t['warn_title'], t['warn_no_kinetics'])

        default_dir = self.output_dir if self.output_dir else (os.path.dirname(list(self.file_pool.values())[0]) if self.file_pool else "")
        dlg = TimeSeriesImportDialog(selected_kinetics, self.kinetics_stage_ranges, self.time_series_config, default_dir=default_dir, parent=self)
        if dlg.exec_() != QDialog.Accepted:
            return

        self.time_series_config['planting_map'] = dlg.map_path
        self.time_series_config.setdefault('stage_paths', {}).update(dlg.stage_paths)
        self.is_project_dirty = True

        out_dir = self.output_dir if self.output_dir else os.path.dirname(list(dlg.stage_paths.values())[0])
        self.btn_time_series.setText(t['btn_stop'])
        self.btn_time_series.setStyleSheet("background-color:#D32F2F;color:white;border:none;min-height:35px;border-radius:5px;font-weight:bold;font-size:20px;")

        self.kinetics_thread = KineticsThread(
            selected_kinetics, self.kinetics_stage_ranges, dlg.stage_paths,
            dlg.map_path, GLOBAL_PARAMS, out_dir, self.cache_dir, CURRENT_LANG
        )
        self.kinetics_thread.progress_update.connect(lambda v, text: (self._update_button_progress(self.btn_time_series, v, "#F57C00"), self.statusBar().showMessage(text)))
        self.kinetics_thread.result_ready.connect(self.on_kinetics_finished)
        self.kinetics_thread.error_occurred.connect(self.show_error)
        self.statusBar().showMessage(t['status_running_ts'])
        self.kinetics_thread.start()

    def on_kinetics_finished(self, plot_xlsx_list, variety_xlsx_list, chart_paths):
        t = LANG_DICT[CURRENT_LANG]
        self.btn_time_series.setText(t['btn_ts'])
        self._update_button_progress(self.btn_time_series, 0, "#FFE082")
        self.is_project_dirty = True

        for cp in chart_paths:
            if os.path.exists(cp):
                self.add_to_layer_list(cp)
        if chart_paths and os.path.exists(chart_paths[-1]):
            self.canvas_view.load_image(chart_paths[-1])

        plot_names = "\n".join(f"  • {os.path.basename(p)}" for p in plot_xlsx_list)
        var_names = "\n".join(f"  • {os.path.basename(p)}" for p in variety_xlsx_list)

        msg = (
            f"时序动力学分析完成！已默认保存以下汇总表：\n"
            f"1. 小区级汇总表：\n{plot_names}\n"
            f"2. 品种级汇总表：\n{var_names}\n\n"
            f"生长曲线与误差棒柱状图（共 {len(chart_paths)} 张）已加载至左侧【图层列表】，"
            f"如需保存可通过左上角【文件 → 导出图像】按需导出（支持 PNG/EMF/SVG/PDF/TIFF）。"
            if CURRENT_LANG == 'CN' else
            f"Time-series analysis complete! Summary Excel file(s) saved:\n"
            f"1. Plot-level:\n{plot_names}\n"
            f"2. Variety-level:\n{var_names}\n\n"
            f"{len(chart_paths)} figure(s) added to [Layers] for preview; export via [File -> Output Image] (PNG/EMF/SVG/PDF/TIFF)."
        )
        QMessageBox.information(self, t['msg_success'], msg)

    def show_error(self, err_msg):
        t = LANG_DICT[CURRENT_LANG]
        if hasattr(self, 'btn_generate_mask'):
            self.btn_generate_mask.setText(t['btn_mask'])
            self._update_button_progress(self.btn_generate_mask, 0, "#C8E6C9")
        if hasattr(self, 'btn_extract_pheno'):
            self.btn_extract_pheno.setText(t['btn_pheno'])
            self._update_button_progress(self.btn_extract_pheno, 0, "#B3E5FC")
        if hasattr(self, 'btn_physio'):
            self.btn_physio.setText(t['btn_physio'])
            self._update_button_progress(self.btn_physio, 0, "#E1BEE7")
        if hasattr(self, 'btn_time_series'):
            self.btn_time_series.setText(t['btn_ts'])
            self._update_button_progress(self.btn_time_series, 0, "#FFE082")
        QMessageBox.critical(self, "Error" if CURRENT_LANG == 'EN' else "运行错误", err_msg)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())