import os
import sys
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
env_base = os.path.dirname(sys.executable)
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
                             QLabel, QSplitter, QGroupBox, QTreeWidgetItem, QHBoxLayout, QWidget, QScrollArea)
from PyQt5.QtCore import QThread, pyqtSignal, Qt, QPointF
from PyQt5.QtGui import QPixmap, QImage, QPainter, QFont, QPen, QBrush, QPolygonF, QPainterPath, QColor, QTransform, QDoubleValidator
from ui_main import Ui_MainWindow

from core_engine import (generate_mask_only, extract_selected_phenotypes, re_render_heatmaps,
                         run_batch_kinetics_analysis, export_image_to_format,
                         ALL_STAGES_ORDER, STAGE_NAME_EN, STAGE_INTERVAL_DEFS, compute_stage_delta_days)

CONFIG_FILE = "config.json"
RGB_TASKS_LIST = ['FVC', 'Area', 'EXG', 'MExG', 'ExGR', 'CIVE', 'VDVI', 'NGBDI', 'CARI']
MS_TASKS_LIST = ['NDVI', 'DVI', 'RVI', 'GNDVI', 'SAVI', 'CIRE', 'NDRE', 'LCI', 'OSAVI', 'EVI']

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
        ('V_EVI', '增强植被指数变化速率 (V_EVI)', 'EVI Change Rate (V_EVI)', '孕穗期', '抽穗期'),
    ]),
    ('kin_grp_struct', '三维结构生长速率', '3D Structural Growth Rates', [
        ('V_PH', '株高日伸长速率 (V_PH)', 'Plant Height Growth Rate (V_PH)', '拔节期', '抽穗期'),
        ('V_Volume', '冠层体积膨胀速率 (V_Volume)', 'Canopy Volume Rate (V_Volume)', '拔节期', '抽穗期'),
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
        ('AUC_EVI', 'EVI 累积积分 (AUC_EVI)', 'EVI Integral (AUC_EVI)', '拔节期', '灌浆期'),
        ('AUC_PH', 'PH 累积积分 (AUC_PH)', 'PH Integral (AUC_PH)', '拔节期', '灌浆期'),
        ('AUC_Volume', 'Volume 累积积分 (AUC_Volume)', 'Volume Integral (AUC_Volume)', '拔节期', '灌浆期'),
    ]),
]

DEFAULT_KINETICS_RANGES = {
    code: [s_st, e_st]
    for _, _, _, items in KINETICS_GROUPS
    for code, _, _, s_st, e_st in items
}
ALL_KINETICS_CODES = set(DEFAULT_KINETICS_RANGES.keys())

INTERVAL_KEYS = [k for _, _, k, _ in STAGE_INTERVAL_DEFS]

GLOBAL_PARAMS = {
    'SLICE_SIZE': '1500', 'STRIDE': '500', 'SCORE_THR': '0.65',
    'MERGE_IOU_THR': '0.05', 'MERGE_IOA_THR': '0.65',
    'FIELD_ROTATE_ANGLE': '0', 'ROW_TOLERANCE': '400',
    'PIXEL_AREA': '0.00002601', 'STANDARD_PLOT_AREA': '13.5',
    'PLOT_ORIGIN': 'bottom_left',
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
        'SLICE_SIZE': '用于大图切片推理的窗口大小。\n增大可减少切片数量（省时）但增加显存消耗；过小可能把大尺寸小区切碎。',
        'STRIDE': '切片移动步长（需小于切片大小）。\n推荐设为切片大小的1/3到1/2以保证重叠；减小步长会增加检测精度但变慢。',
        'SCORE_THR': 'AI检测置信度阈值 (0~1）。\n增大可过滤杂草假阳性噪点；减小可召回漏检的模糊、稀疏小区。',
        'MERGE_IOU_THR': '相邻重叠切片的交并比合并阈值。\n过小可能导致相邻的两个小区误合并；过大可能导致同一小区断裂成两半。',
        'MERGE_IOA_THR': '交集占最小框面积比例的合并阈值。\n用于处理一个大小区完全包围另一个小小区的异常情况过滤。',
        'FIELD_ROTATE_ANGLE': '田块整体旋转纠偏角度。\n若无人机图像不正则需微调（如输入-4表示逆时针偏转4度），保证行列水平对齐正确。',
        'ROW_TOLERANCE': '同一行内小区Y坐标的判定容差（像素）。\n若同一排的小区在图上高低错落严重，可适当增大此值以防错行。',
        'PIXEL_AREA': '单像素代表的实际面积（平方米）。\n若导入的RGB图像包含地理信息则自动获取；若无地理信息则使用此值计算面积。',
        'STANDARD_PLOT_AREA': '单个小区标准的理论种植面积（平方米）。\n必填！用于辅助计算各小区的植被覆盖度（FVC）。'
    },
    'EN': {
        'SLICE_SIZE': 'Window size for image slicing.\nLarger reduces slice count but increases VRAM. Too small may cut large plots.',
        'STRIDE': 'Sliding step size.\nUsually 1/3 to 1/2 of slice size for overlap. Smaller increases accuracy but slower.',
        'SCORE_THR': 'AI confidence threshold (0~1).\nIncrease to filter false positives, decrease to recall missed blurry plots.',
        'MERGE_IOU_THR': 'Intersection-Over-Union merge threshold.\nToo small merges adjacent plots; too large fragments single plots.',
        'MERGE_IOA_THR': 'Intersection-Over-Area threshold.\nUsed to merge overlapping boxes of different sizes.',
        'FIELD_ROTATE_ANGLE': 'Overall field counter-clockwise rotation angle.\nAdjust if drone heading was skewed to fix row/col alignment.',
        'ROW_TOLERANCE': 'Y-coordinate tolerance (pixels) for plots in the same row.\nIncrease if plots in a row are vertically uneven.',
        'PIXEL_AREA': 'Actual area per pixel (m²).\nAuto-read for geo-TIFs. Used as fallback for normal JPG/PNG images.',
        'STANDARD_PLOT_AREA': 'Theoretical standard planting area (m²) for a single plot.\nRequired to calculate Fraction Vegetation Coverage (FVC).'
    }
}

LANG_DICT = {
    'CN': {
        'box_layers': '图层列表', 'box_view': '可视化窗口', 'box_task': '表型提取任务',
        'menu_file': '文件', 'menu_save_proj': '保存项目', 'menu_open_proj': '打开项目',
        'menu_import': '导入图像', 'menu_save_layer': '导出图像',
        'menu_settings': '设置', 'menu_params': '小区分割参数',
        'menu_heatmap_params': '热力图渲染参数', 'menu_stage_intervals': '各时期间隔天数',
        'menu_tools': '工具', 'menu_lang': '语言切换', 'tool_edit': '小区边界交互修正',
        'task_seg': '小区分割', 'task_rgb_root': '可见光表型 (RGB)',
        'task_ms_root': '多光谱表型 (MS)', 'task_lidar_root': '激光雷达表型 (LiDAR)',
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
        'task_osavi': '优化土壤调整植被指数 (OSAVI)', 'task_evi': '增强型植被指数 (EVI)',
        'task_ph': '作物株高 (PH)', 'task_volume': '冠层体积 (Volume)',
        'btn_mask': '1.小区分割', 'btn_pheno': '2.表型提取', 'btn_ts': '3.时序分析',
        'btn_stop': '终止任务', 'param_title': '小区分割参数', 'param_save': '应用参数',
        'lbl_SLICE_SIZE': '切片大小:', 'lbl_STRIDE': '步长:', 'lbl_SCORE_THR': '置信度阈值:',
        'lbl_MERGE_IOU_THR': '重叠交并比:', 'lbl_MERGE_IOA_THR': '重叠交集比:',
        'lbl_FIELD_ROTATE_ANGLE': '纠偏旋转角度:', 'lbl_ROW_TOLERANCE': '行距容差:',
        'lbl_PIXEL_AREA': '单像素面积:', 'lbl_STANDARD_PLOT_AREA': '种植面积:',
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
        'menu_tools': 'Tools', 'menu_lang': 'Language', 'tool_edit': 'Manual Plot Boundary Edit',
        'task_seg': 'Plot Segmentation (Seg)', 'task_rgb_root': 'RGB Phenotypes',
        'task_ms_root': 'Multispectral Phenotypes (MS)', 'task_lidar_root': 'LiDAR Phenotypes',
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
        'task_osavi': 'Optimized Soil Adjusted Veg Index (OSAVI)', 'task_evi': 'Enhanced Vegetation Index (EVI)',
        'task_ph': 'Plant Height (PH)', 'task_volume': 'Canopy Volume (Volume)',
        'btn_mask': '1. Plot Segmentation', 'btn_pheno': '2. Phenotype Extraction', 'btn_ts': '3. Time-Series Analysis',
        'btn_stop': 'Stop Mission', 'param_title': 'Model Parameters Configuration', 'param_save': 'Apply Parameters',
        'lbl_SLICE_SIZE': 'Slice Size:', 'lbl_STRIDE': 'Stride:', 'lbl_SCORE_THR': 'Confidence Threshold:',
        'lbl_MERGE_IOU_THR': 'Merge IOU Threshold:', 'lbl_MERGE_IOA_THR': 'Merge IOA Threshold:',
        'lbl_FIELD_ROTATE_ANGLE': 'Rectification Rotate Angle:', 'lbl_ROW_TOLERANCE': 'Row-Clustering Tolerance:',
        'lbl_PIXEL_AREA': 'Single Pixel Area:', 'lbl_STANDARD_PLOT_AREA': 'Planting Area:',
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
    'OSAVI': ['NIR (近红外)', 'Red (红光)'], 'EVI': ['NIR (近红外)', 'Red (红光)', 'Blue (蓝光)'],
    'PH': ['株高 (PH)'], 'Volume': ['冠层高度模型 (CHM)'],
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


class GSCanvas(QGraphicsView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.setRenderHint(QPainter.Antialiasing, True)
        self.setRenderHint(QPainter.SmoothPixmapTransform, True)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.pixmap_item = QGraphicsPixmapItem()
        self.scene.addItem(self.pixmap_item)
        self.resolution = 0.05
        self.active_colorbar_range = None

    def load_image(self, img_path):
        if not img_path or not os.path.exists(img_path):
            self.scene.clear()
            self.pixmap_item = QGraphicsPixmapItem()
            self.scene.addItem(self.pixmap_item)
            return
        try:
            if img_path.lower().endswith(('.png', '.jpg', '.jpeg')):
                pixmap = QPixmap(img_path)
            else:
                with rasterio.open(img_path) as src:
                    max_dim = max(src.width, src.height)
                    scale = 4096.0 / max_dim if max_dim > 4096 else 1.0
                    read_bands = [1, 2, 3] if src.count >= 3 else [1]
                    data = src.read(read_bands,
                                    out_shape=(len(read_bands), int(src.height * scale), int(src.width * scale)),
                                    resampling=rasterio.enums.Resampling.bilinear)
                    if len(read_bands) < 3:
                        gray = data[0].astype(np.float32)
                        min_v, max_v = np.nanmin(gray), np.nanmax(gray)
                        denom = max_v - min_v if max_v != min_v else 1.0
                        gray = np.clip((gray - min_v) / denom * 255, 0, 255).astype(np.uint8)
                        import cv2
                        img_rgb = cv2.merge([gray, gray, gray])
                    else:
                        img_rgb = np.moveaxis(data[:3], 0, -1).astype(np.float32)
                        max_v = np.nanmax(img_rgb)
                        if max_v > 255.0: img_rgb = img_rgb / max_v * 255.0
                        elif 0 < max_v <= 1.5: img_rgb = img_rgb * 255.0
                        img_rgb = np.clip(np.nan_to_num(img_rgb, nan=0.0), 0, 255).astype(np.uint8)
                    h, w, c = img_rgb.shape
                    pixmap = QPixmap.fromImage(QImage(img_rgb.tobytes(), w, h, w * c, QImage.Format_RGB888).copy())
            self.pixmap_item.setPixmap(pixmap)
            self.scene.setSceneRect(self.pixmap_item.boundingRect())
            self.fitInView(self.pixmap_item.boundingRect(), Qt.KeepAspectRatio)
        except Exception:
            pass

    def wheelEvent(self, event):
        mouse_pos = self.mapToScene(event.pos())
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        self.scale(factor, factor)
        delta = self.mapToScene(event.pos()) - mouse_pos
        self.translate(delta.x(), delta.y())

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setTransform(QTransform())
        cx, cy = self.viewport().width() - 40, 60
        n_path = QPainterPath()
        n_path.addText(cx - 10, cy - 25, QFont("Microsoft YaHei", 15, QFont.Bold), "N")
        painter.setPen(QPen(Qt.black, 1, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        painter.setBrush(QBrush(QColor("#FFD54F")))
        painter.drawPath(n_path)
        painter.drawPolygon(QPolygonF([QPointF(cx, cy - 20), QPointF(cx - 10, cy + 10), QPointF(cx, cy + 3), QPointF(cx + 10, cy + 10)]))
        painter.restore()


class SegParameterDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        t = LANG_DICT[CURRENT_LANG]
        self.tooltips = PARAM_TOOLTIPS[CURRENT_LANG]
        self.setWindowTitle(t['param_title'])
        self.setMinimumWidth(400)
        layout = QFormLayout(self)
        self.inputs = {}
        for k, v in GLOBAL_PARAMS.items():
            if k in self.tooltips:
                le = QLineEdit(str(v))
                self.inputs[k] = le
                btn_help = QPushButton("?")
                btn_help.setCursor(Qt.PointingHandCursor)
                btn_help.setStyleSheet("QPushButton{background:transparent;color:#1976D2;font-weight:bold;font-size:16px;border:none;} QPushButton:hover{color:#0D47A1;}")
                btn_help.clicked.connect(lambda _, key=k: QMessageBox.information(self, "参数说明" if CURRENT_LANG == 'CN' else "Info", self.tooltips.get(key, "")))
                hbox = QHBoxLayout(); hbox.setContentsMargins(0, 0, 0, 0); hbox.addWidget(le); hbox.addWidget(btn_help)
                w = QWidget(); w.setLayout(hbox)
                layout.addRow(t.get(f'lbl_{k}', f"{k}:"), w)
        btn_save = QPushButton(t['param_save'])
        btn_save.clicked.connect(self.save_params)
        btn_save.setStyleSheet("background-color:#2E7D32;color:white;padding:8px;font-weight:bold;border-radius:4px;")
        layout.addRow("", btn_save)

    def save_params(self):
        for k, le in self.inputs.items():
            GLOBAL_PARAMS[k] = le.text()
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
        skip_keys = set(self.tooltips.keys()) | {'PLOT_ORIGIN'} | set(INTERVAL_KEYS)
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
    """左上角【设置】→【各时期间隔天数】配置弹窗"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("各时期间隔天数 (Δt)" if CURRENT_LANG == 'CN' else "Stage Interval Days (Δt)")
        self.setMinimumWidth(380)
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

        btn_save = QPushButton(LANG_DICT[CURRENT_LANG]['param_save'])
        btn_save.setStyleSheet("background-color:#F57C00;color:white;padding:8px;font-weight:bold;border-radius:4px;")
        btn_save.clicked.connect(self.save_intervals)
        layout.addRow("", btn_save)

    def save_intervals(self):
        for k, le in self.inputs.items():
            txt = le.text().strip()
            GLOBAL_PARAMS[k] = txt if txt else "0"
        save_config()
        if self.parent() and hasattr(self.parent(), 'is_project_dirty'):
            self.parent().is_project_dirty = True
        self.accept()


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
            le.setPlaceholderText("导入该时期的 *_Phenotypes_Summary.xlsx..." if CURRENT_LANG == 'CN' else "Select *_Phenotypes_Summary.xlsx...")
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
    result_ready = pyqtSignal(str, str, list)
    error_occurred = pyqtSignal(str)

    def __init__(self, selected_kinetics, stage_ranges, stage_paths, map_path, params, output_dir, cache_dir, lang):
        super().__init__()
        self.args = (selected_kinetics, stage_ranges, stage_paths, map_path, params, output_dir, cache_dir, lang)

    def run(self):
        try:
            p_xlsx, v_xlsx, charts = run_batch_kinetics_analysis(*self.args, progress_callback=lambda v, t: self.progress_update.emit(v, t))
            self.result_ready.emit(p_xlsx, v_xlsx, charts)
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


class MainWindow(QMainWindow, Ui_MainWindow):
    def __init__(self):
        super().__init__()
        self.current_project_file = None
        self.is_project_dirty = False
        load_config()
        self.setupUi(self)
        self.file_pool = {}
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

        self._setup_menu_bar()
        for attr in ['group_top', 'widget_params', 'btn_import_rgb', 'btn_import_pheno', 'btn_set_output', 'btn_settings']:
            if hasattr(self, attr): getattr(self, attr).hide()

        canvas_layout = QVBoxLayout(self.canvas_container)
        canvas_layout.setContentsMargins(0, 0, 0, 0)
        self.canvas_view = GSCanvas(self.canvas_container)
        canvas_layout.addWidget(self.canvas_view)

        if hasattr(self, 'btn_generate_mask'):
            self.btn_generate_mask.clicked.connect(self.start_mask_generation)
        if hasattr(self, 'btn_extract_pheno'):
            self.btn_extract_pheno.clicked.connect(self.start_pheno_extraction)
        if hasattr(self, 'group_right') and self.group_right.layout():
            self.btn_time_series = QPushButton()
            self.btn_time_series.setObjectName("btn_time_series")
            self.btn_time_series.clicked.connect(self.start_time_series_analysis)
            self.group_right.layout().addWidget(self.btn_time_series)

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
        for rgb_task in RGB_TASKS_LIST:
            self.task_bindings[rgb_task] = {'Base Image': fname}
        if band_count >= 5:
            for ms_task in MS_TASKS_LIST:
                self.task_bindings[ms_task] = {'Base Image': fname}
            if band_count >= 8:
                for lidar_task in ['PH', 'Volume']:
                    self.task_bindings[lidar_task] = {'Base Image': fname}
                self.statusBar().showMessage(
                    f"检测到 {band_count} 波段融合影像（含 Band 8 CHM），已自动绑定 RGB、多光谱与 LiDAR 指标！" if CURRENT_LANG == 'CN'
                    else f"Detected {band_count}-band image (with Band 8 CHM): RGB, MS & LiDAR indices auto-linked!", 6000)
            else:
                self.statusBar().showMessage(
                    f"检测到 {band_count} 波段影像，已自动绑定所有 RGB 与多光谱指标！" if CURRENT_LANG == 'CN'
                    else f"Detected {band_count}-band image: all RGB & MS indices auto-linked!", 6000)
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
        seg_val = self.task_bindings.get('Seg', {})
        seg_fname = list(seg_val.values())[0] if isinstance(seg_val, dict) and seg_val else ""
        current_base = os.path.splitext(os.path.basename(self.file_pool.get(seg_fname, "")))[0] if seg_fname else "Result"
        self.render_thread = RenderThread(self.raw_pheno_data, self.active_metrics, self.cache_dir, GLOBAL_PARAMS, base_name=current_base)
        self.render_thread.progress_update.connect(lambda v, t: self.statusBar().showMessage(t))
        self.render_thread.result_ready.connect(self.on_render_finished)
        self.render_thread.start()

    def on_render_finished(self, heatmap_paths):
        for metric, (img_path, min_v, max_v) in heatmap_paths.items():
            self.heatmap_ranges[metric] = (img_path, min_v, max_v)
            self.add_to_layer_list(img_path)
        for i in range(self.list_layers.count()):
            item = self.list_layers.item(i)
            if item.checkState() == Qt.Checked:
                self.canvas_view.load_image(self.file_pool[item.text()])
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
        self.action_tool_edit.setText(t['tool_edit'])
        if hasattr(self, 'btn_generate_mask'): self.btn_generate_mask.setText(t['btn_mask'])
        if hasattr(self, 'btn_extract_pheno'): self.btn_extract_pheno.setText(t['btn_pheno'])
        if hasattr(self, 'btn_time_series'):
            self.btn_time_series.setText(t['btn_ts'])
            self._update_button_progress(self.btn_time_series, 0, "#FFE082")
        self._rebuild_task_tree()
        self._update_tree_bindings_visual()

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
        self.action_stage_intervals.triggered.connect(lambda: StageIntervalDialog(self).exec_())

        self.menu_tools = menubar.addMenu("Tools")
        self.action_tool_edit = self.menu_tools.addAction("Manual Plot Edit")
        self.action_tool_edit.triggered.connect(self.on_tool_edit_clicked)
        self.menu_lang = menubar.addMenu("Language")
        self.menu_lang.addAction("中文").triggered.connect(lambda: self.switch_lang('CN'))
        self.menu_lang.addAction("English").triggered.connect(lambda: self.switch_lang('EN'))

    def on_tool_edit_clicked(self):
        title = "功能研发中" if CURRENT_LANG == 'CN' else "Under Development"
        msg = "交互式边缘修正模块正在研发中，敬请期待 V2.0 更新！" if CURRENT_LANG == 'CN' else "Interactive Edge Modification module is under development (V2.0)."
        QMessageBox.information(self, title, msg)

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
                'file_pool': self.file_pool, 'task_bindings': self.task_bindings,
                'output_dir': self.output_dir, 'current_project_file': self.current_project_file,
                'current_plot_data': serialized_plots, 'heatmap_ranges': self.heatmap_ranges,
                'time_series_config': self.time_series_config,
                'kinetics_stage_ranges': self.kinetics_stage_ranges,
                'stage_intervals': {k: GLOBAL_PARAMS.get(k, '10') for k in INTERVAL_KEYS},
                'plot_origin': GLOBAL_PARAMS.get('PLOT_ORIGIN', 'bottom_left')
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
            for k, v in proj_data.get('stage_intervals', {}).items():
                if k in GLOBAL_PARAMS: GLOBAL_PARAMS[k] = str(v)
            if 'kinetics_stage_ranges' in proj_data:
                self.kinetics_stage_ranges.update(proj_data['kinetics_stage_ranges'])
            self.time_series_config = proj_data.get('time_series_config', {'planting_map': '', 'stage_paths': {}})
            if self.output_dir:
                self.statusBar().showMessage(f"【{t['status_workspace']}】: {self.output_dir}")
            self.list_layers.clear()
            self.file_pool = {}
            for _, fpath in proj_data.get('file_pool', {}).items():
                if os.path.exists(fpath): self.add_to_layer_list(fpath)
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
            if self.list_layers.count() > 0:
                first_item = self.list_layers.item(0)
                first_item.setCheckState(Qt.Checked)
                self.canvas_view.load_image(self.file_pool[first_item.text()])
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

        top_rgb = QTreeWidgetItem(self.tree_tasks, [t['task_rgb_root']])
        for key, code in [('task_fvc', 'FVC'), ('task_area', 'Area'), ('task_exg', 'EXG'), ('task_mexg', 'MExG'),
                          ('task_exgr', 'ExGR'), ('task_cive', 'CIVE'), ('task_vdvi', 'VDVI'), ('task_ngbdi', 'NGBDI'), ('task_cari', 'CARI')]:
            c = QTreeWidgetItem(top_rgb, [t[key]])
            c.setToolTip(0, code); c.setFlags(c.flags() | Qt.ItemIsUserCheckable); c.setCheckState(0, Qt.Unchecked)

        top_ms = QTreeWidgetItem(self.tree_tasks, [t['task_ms_root']])
        for key, code in [('task_ndvi', 'NDVI'), ('task_dvi', 'DVI'), ('task_rvi', 'RVI'), ('task_gndvi', 'GNDVI'),
                          ('task_savi', 'SAVI'), ('task_cire', 'CIRE'), ('task_ndre', 'NDRE'), ('task_lci', 'LCI'),
                          ('task_osavi', 'OSAVI'), ('task_evi', 'EVI')]:
            c = QTreeWidgetItem(top_ms, [t[key]])
            c.setToolTip(0, code); c.setFlags(c.flags() | Qt.ItemIsUserCheckable); c.setCheckState(0, Qt.Unchecked)

        top_lidar = QTreeWidgetItem(self.tree_tasks, [t['task_lidar_root']])
        for key, code in [('task_ph', 'PH'), ('task_volume', 'Volume')]:
            c = QTreeWidgetItem(top_lidar, [t[key]])
            c.setToolTip(0, code); c.setFlags(c.flags() | Qt.ItemIsUserCheckable); c.setCheckState(0, Qt.Unchecked)

        # 按生理功能分类的【时序动态表型】树形分支（V_VI 与 AUC）
        top_kin = QTreeWidgetItem(self.tree_tasks, [t['task_kinetics_root']])
        for _, grp_cn, grp_en, items in KINETICS_GROUPS:
            grp_node = QTreeWidgetItem(top_kin, [grp_cn if CURRENT_LANG == 'CN' else grp_en])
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
        if hasattr(self, 'btn_time_series'):
            self._update_button_progress(self.btn_time_series, 0, "#FFE082")

    def _update_button_progress(self, button, val, base_color):
        if button == self.btn_generate_mask:
            idle_c, txt_c, act_c = "#C8E6C9", "#1B5E20", "#2E7D32"
        elif button == self.btn_extract_pheno:
            idle_c, txt_c, act_c = "#B3E5FC", "#01579B", "#0288D1"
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

    def add_to_layer_list(self, file_path):
        filename = os.path.basename(file_path)
        self.file_pool[filename] = file_path
        existing = [self.list_layers.item(i) for i in range(self.list_layers.count()) if self.list_layers.item(i).text() == filename]
        self.list_layers.blockSignals(True)
        if existing:
            item = existing[0]
        else:
            item = QListWidgetItem(filename)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            self.list_layers.addItem(item)
        item.setCheckState(Qt.Checked)
        for i in range(self.list_layers.count()):
            if self.list_layers.item(i) != item:
                self.list_layers.item(i).setCheckState(Qt.Unchecked)
        self.list_layers.blockSignals(False)
        return filename

    def on_layer_checked(self, item):
        filename = item.text()
        if item.checkState() == Qt.Checked:
            self.list_layers.blockSignals(True)
            for i in range(self.list_layers.count()):
                if self.list_layers.item(i) != item: self.list_layers.item(i).setCheckState(Qt.Unchecked)
            self.list_layers.blockSignals(False)
            self.canvas_view.load_image(self.file_pool[filename])
        else:
            if not any(self.list_layers.item(i).checkState() == Qt.Checked for i in range(self.list_layers.count())):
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
        task_code = item.toolTip(0)
        if not task_code or task_code == 'Seg' or task_code in ALL_KINETICS_CODES:
            return
        if item.checkState(0) == Qt.Checked:
            if task_code not in self.task_bindings and (task_code in MS_TASKS_LIST or task_code in ('PH', 'Volume')):
                seg_bindings = self.task_bindings.get('Seg', None)
                if seg_bindings and isinstance(seg_bindings, dict):
                    seg_fname = list(seg_bindings.values())[0]
                    min_bands = 8 if task_code in ('PH', 'Volume') else 5
                    if self._get_image_band_count(seg_fname) >= min_bands:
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
        seg_is_five_band = (seg_fname is not None and self._get_image_band_count(seg_fname) >= 5)
        selected_tasks = {}

        def collect_checked(item):
            if item.childCount() == 0 and item.checkState(0) == Qt.Checked:
                code = item.toolTip(0)
                if not code or code == 'Seg' or code in ALL_KINETICS_CODES:
                    return None
                bound_val = self.task_bindings.get(code, None)
                if not bound_val and (code in RGB_TASKS_LIST or code == 'Volume' or (seg_is_five_band and code in MS_TASKS_LIST)):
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
        for metric, (img_path, min_v, max_v) in heatmap_paths.items():
            self.heatmap_ranges[metric] = (img_path, min_v, max_v)
            self.add_to_layer_list(img_path)

        df = pd.DataFrame(results_list)
        save_base_dir = self.output_dir if self.output_dir else os.path.dirname(list(self.file_pool.values())[0])
        metric_cols = [m for m in heatmap_paths.keys() if m in df.columns]
        if metric_cols:
            summary_df = df[['Plot_ID'] + metric_cols].copy()
            summary_df[['_Row', '_Col']] = summary_df['Plot_ID'].str.split('-', expand=True).astype(int)
            summary_df = summary_df.sort_values(by=['_Row', '_Col']).drop(columns=['_Row', '_Col'])
            first_png = os.path.basename(list(heatmap_paths.values())[0][0])
            prefix = first_png.replace(f"{list(heatmap_paths.keys())[0]}.png", '')
            summary_df.to_excel(os.path.join(save_base_dir, f'{prefix}Phenotypes_Summary.xlsx'), index=False)

        if heatmap_paths:
            last_path, _, _ = list(heatmap_paths.values())[-1]
            self.canvas_view.load_image(last_path)
        QMessageBox.information(self, t['msg_success'], t['msg_success_pheno'])

    def start_time_series_analysis(self):
        """第3步：扫描右侧树中勾选的 V_VI / AUC 指标 -> 弹出数据导入窗口 -> 异步计算并自动导出两份独立Excel"""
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

    def on_kinetics_finished(self, plot_xlsx, variety_xlsx, chart_paths):
        t = LANG_DICT[CURRENT_LANG]
        self.btn_time_series.setText(t['btn_ts'])
        self._update_button_progress(self.btn_time_series, 0, "#FFE082")
        self.is_project_dirty = True

        for cp in chart_paths:
            if os.path.exists(cp):
                self.add_to_layer_list(cp)
        if chart_paths and os.path.exists(chart_paths[-1]):
            self.canvas_view.load_image(chart_paths[-1])

        msg = (
            f"时序动力学分析完成！已默认保存两份独立汇总表：\n"
            f"1. 小区级汇总表: {os.path.basename(plot_xlsx)}\n"
            f"2. 品种级汇总表: {os.path.basename(variety_xlsx)}\n\n"
            f"生长曲线与误差棒柱状图（共 {len(chart_paths)} 张）已加载至左侧【图层列表】，"
            f"如需保存可通过左上角【文件 → 导出图像】按需导出（支持 PNG/EMF/SVG/PDF/TIFF）。"
            if CURRENT_LANG == 'CN' else
            f"Time-series analysis complete! Two summary Excel files saved:\n"
            f"1. Plot-level: {os.path.basename(plot_xlsx)}\n"
            f"2. Variety-level: {os.path.basename(variety_xlsx)}\n\n"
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
        if hasattr(self, 'btn_time_series'):
            self.btn_time_series.setText(t['btn_ts'])
            self._update_button_progress(self.btn_time_series, 0, "#FFE082")
        QMessageBox.critical(self, "Error" if CURRENT_LANG == 'EN' else "运行错误", err_msg)


if __name__ == '__main__':
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())