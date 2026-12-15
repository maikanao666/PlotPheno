# -*- coding: utf-8 -*-
"""
PyQt5 Bilingual Dialog & Async QThread Workers for PlotPheno Single-Sensor UAV LiDAR 3D
and Active 905 nm Phenotyping (Paper 4 Operational Module).
"""

import os
import traceback
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QTabWidget, QWidget,
    QGroupBox, QRadioButton, QButtonGroup, QLineEdit, QPushButton, QComboBox,
    QCheckBox, QListWidget, QLabel, QFileDialog, QMessageBox, QProgressBar,
    QScrollArea, QFrame
)
from PyQt5.QtCore import QThread, pyqtSignal

import lidar3d_engine as l3d
import physio_inversion as pi


class LiDAR3DThread(QThread):
    progress_update = pyqtSignal(int, str)
    result_ready = pyqtSignal(list, dict, list, list, list)
    error_occurred = pyqtSignal(str)

    def __init__(self, cfg, params, cache_dir):
        super().__init__()
        self.cfg = cfg
        self.params = dict(params)
        self.cache_dir = cache_dir

    def run(self):
        try:
            out_excels, heatmaps, angle_charts, metas, inv_summaries = l3d.run_single_lidar3d_pipeline(
                las_paths=self.cfg['las_paths'],
                plot_source=self.cfg['plot_source'],
                out_dir=self.cfg['out_dir'],
                cache_dir=self.cache_dir,
                params=self.params,
                dtm_mode=self.cfg['dtm_mode'],
                calib_mode=self.cfg['calib_mode'],
                target_dens=self.cfg['target_dens'],
                run_inversion=self.cfg['run_inversion'],
                model_bundle_path=self.cfg['model_path'],
                suite_key=self.cfg['suite_key'],
                ck_align_ids=self.cfg.get('ck_align_ids'),
                render_heatmaps=self.cfg['render_heatmaps'],
                render_angle_chart=self.cfg['render_angle_chart'],
                progress_callback=lambda v, m: self.progress_update.emit(v, m),
            )
            self.result_ready.emit(out_excels, heatmaps, angle_charts, metas, inv_summaries)
        except Exception:
            self.error_occurred.emit(traceback.format_exc())


class LiDAR3DTrainThread(QThread):
    progress_update = pyqtSignal(int, str)
    result_ready = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def run(self):
        try:
            info = l3d.train_custom_lidar3d_bundle(
                feature_excel_paths=self.cfg['feat_paths'],
                gt_excel_path=self.cfg['gt_path'],
                out_bundle_path=self.cfg['out_path'],
                ck_cultivar=self.cfg['ck_cultivar'],
                dataset_note=self.cfg['dataset_note'],
                progress_callback=lambda v, m: self.progress_update.emit(v, m),
            )
            self.result_ready.emit(info)
        except Exception:
            self.error_occurred.emit(traceback.format_exc())


class LiDAR3DActiveDialog(QDialog):
    """Bilingual (EN/CN) dialog for single-sensor L1 3D & 905 nm active phenotyping."""

    def __init__(
        self,
        lang='EN',
        current_plots=None,
        default_dir='',
        saved_config=None,
        parent=None,
    ):
        super().__init__(parent)
        self.is_cn = (lang == 'CN')
        self.current_plots = current_plots if (current_plots and len(current_plots) > 0) else None
        self.default_dir = default_dir or l3d.BASE_DIR
        self.saved_config = saved_config or {}
        self.result_cfg = None
        self._train_thread = None

        self.setWindowTitle(
            "单机激光雷达 3D 点云与 905 nm 主动表型反演 (L1)"
            if self.is_cn else
            "Single-Sensor LiDAR 3D & Active 905 nm Phenotyping (L1)"
        )
        self.setMinimumWidth(780)
        self.setMinimumHeight(650)
        self._build_ui()
        self._refresh_model_meta()
        self._sync_preset_ui()

    def _build_ui(self):
        cn = self.is_cn
        root = QVBoxLayout(self)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs)

        # ======================================================================
        # Tab 1: Single-Sensor LAS Processing, 905 nm Calibration & Inversion
        # ======================================================================
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        tab1 = QWidget()
        lay1 = QVBoxLayout(tab1)
        lay1.setSpacing(6)
        scroll.setWidget(tab1)

        # 1. Raw LAS Point Cloud Input
        gb_las = QGroupBox(
            "1. 输入原始激光雷达点云 (.las，支持单期或多期批量流式处理)"
            if cn else
            "1. Raw LiDAR Point Cloud Input (.las, streaming single or batch flights)"
        )
        l_las = QHBoxLayout(gb_las)
        self.list_las = QListWidget()
        self.list_las.setMaximumHeight(82)
        l_las.addWidget(self.list_las, 1)
        l_las_b = QVBoxLayout()
        btn_add_las = QPushButton("添加 .las..." if cn else "Add .las...")
        btn_rem_las = QPushButton("移除" if cn else "Remove")
        btn_clr_las = QPushButton("清空" if cn else "Clear")
        btn_add_las.clicked.connect(self._add_las_files)
        btn_rem_las.clicked.connect(self._remove_las_file)
        btn_clr_las.clicked.connect(self.list_las.clear)
        for b in (btn_add_las, btn_rem_las, btn_clr_las):
            l_las_b.addWidget(b)
        l_las.addLayout(l_las_b)
        lay1.addWidget(gb_las)

        # 2. Plot Boundary Source
        gb_poly = QGroupBox(
            "2. 育种小区地理边界（UTM 坐标系，与 .las 一致）"
            if cn else
            "2. Breeding Plot Polygons (UTM CRS matching .las)"
        )
        l_poly = QVBoxLayout(gb_poly)
        has_mem = self.current_plots is not None
        self.rb_poly_mem = QRadioButton(
            f"使用当前项目已分割小区（共 {len(self.current_plots)} 个小区）"
            if (cn and has_mem) else (
                f"Use segmented plots in current project ({len(self.current_plots)} plots)"
                if has_mem else (
                    "使用当前项目已分割小区（当前无内存小区，请导入文件）" if cn else "Use current project plots (none loaded; browse below)"
                )
            )
        )
        self.rb_poly_file = QRadioButton(
            "导入小区边界文件（PlotPheno .pproj / _seg_cache .pkl / .geojson）"
            if cn else
            "Load saved plot boundary file (PlotPheno .pproj / _seg_cache .pkl / .geojson)"
        )
        self.rb_poly_mem.setEnabled(has_mem)
        self.rb_poly_mem.setChecked(has_mem)
        self.rb_poly_file.setChecked(not has_mem)
        self.bg_poly = QButtonGroup(self)
        self.bg_poly.addButton(self.rb_poly_mem)
        self.bg_poly.addButton(self.rb_poly_file)
        l_poly.addWidget(self.rb_poly_mem)
        l_poly.addWidget(self.rb_poly_file)

        self.poly_row_w = QWidget()
        r_pf = QHBoxLayout(self.poly_row_w)
        r_pf.setContentsMargins(18, 0, 0, 0)
        self.edit_poly_path = QLineEdit(self.saved_config.get('plot_path', ''))
        self.edit_poly_path.setPlaceholderText(
            "选择 .pproj / .pkl / .geojson..." if cn else "Select .pproj / .pkl / .geojson..."
        )
        btn_poly_browse = QPushButton("浏览..." if cn else "Browse...")
        btn_poly_browse.clicked.connect(self._browse_poly_file)
        r_pf.addWidget(self.edit_poly_path, 1)
        r_pf.addWidget(btn_poly_browse)
        l_poly.addWidget(self.poly_row_w)
        self.rb_poly_mem.toggled.connect(lambda: self.poly_row_w.setVisible(self.rb_poly_file.isChecked()))
        self.poly_row_w.setVisible(self.rb_poly_file.isChecked())
        lay1.addWidget(gb_poly)

        # 3. Physical Preprocessing & Radiometric Calibration
        gb_phys = QGroupBox(
            "3. 闭冠 DTM 修复、905 nm 主动辐射自校正与点密度标准化"
            if cn else
            "3. Closed-Canopy DTM, 905 nm Self-Calibration && Point-Density Standardization"
        )
        f_phys = QFormLayout(gb_phys)

        self.combo_preset = QComboBox()
        self.combo_preset.addItems([
            "年内单机育种推荐 (2.5 m DTM + C5 LUT + 500 pts/m² + S4 全息)"
            if cn else
            "Within-Season Breeding Default (2.5 m DTM + C5 LUT + 500 pts/m² + S4 Full)",
            "跨年无定标板迁移推荐 (2.5 m DTM + C4 裸土锚定 + 500 pts/m² + S3 纯主动)"
            if cn else
            "Cross-Year Tarp-Free Transfer (2.5 m DTM + C4 Soil-Anchored + 500 pts/m² + S3 Pure-Active)",
            "自定义物理与采样参数" if cn else "Custom Physical & Sampling Configuration",
        ])
        self.combo_preset.currentIndexChanged.connect(self._apply_preset)
        f_phys.addRow("运行场景预设:" if cn else "Operational Preset:", self.combo_preset)

        self.combo_dtm = QComboBox()
        self.combo_dtm.addItem("跨过道 2.5 m 形态学双线性 DTM（消除单回波闭冠塌陷，推荐）" if cn else "Alley-Spanning 2.5 m Morphological DTM (Recommended)", 'alley_2.5m')
        self.combo_dtm.addItem("传统 0.50 m 局部格网 DEM（仅作诊断对比）" if cn else "Naive 0.50 m Local Grid DEM (Diagnostic)", 'local_0.5m')
        f_phys.addRow("地面高程模型:" if cn else "Ground DTM Mode:", self.combo_dtm)

        self.combo_calib = QComboBox()
        self.combo_calib.addItem("C5_EmpLUT：无监督 1° 经验角度查表（消除 31–35° 直立上翘）" if cn else "C5_EmpLUT: Unsupervised 1-deg Empirical LUT (Within-Season)", 'C5_EmpLUT')
        self.combo_calib.addItem("C4_SelfCos_Soil：冠层余弦 + 过道裸土锚定（跨年抗漂移）" if cn else "C4_SelfCos_Soil: Self-Cosine + Bare-Alley Soil Anchor (Cross-Year)", 'C4_SelfCos_Soil')
        self.combo_calib.addItem("C3_SelfCos：单航次冠层自适应余弦校正" if cn else "C3_SelfCos: Unsupervised Per-Flight Cosine Fit", 'C3_SelfCos')
        self.combo_calib.addItem("C0_Raw：未校正原始 905 nm 强度" if cn else "C0_Raw: Uncalibrated Raw 905 nm Intensity", 'C0_Raw')
        f_phys.addRow("905 nm 角度校正:" if cn else "905 nm Calibration:", self.combo_calib)

        self.combo_dens = QComboBox()
        self.combo_dens.addItem("500 pts/m²（推荐：-96.8% 存储，消除多期密度混淆）" if cn else "500 pts/m² (Recommended: density-standardized, -96.8% storage)", 500.0)
        self.combo_dens.addItem("200 pts/m²（极简轻量模式）" if cn else "200 pts/m² (Ultra-lightweight operational mode)", 200.0)
        self.combo_dens.addItem("100 pts/m²（最低保真下限）" if cn else "100 pts/m² (Minimum lossless floor)", 100.0)
        self.combo_dens.addItem("1000 pts/m²（高密标准化）" if cn else "1000 pts/m² (High-density standardized)", 1000.0)
        self.combo_dens.addItem("Raw（保留原始全部点云，不抽稀）" if cn else "Raw (Full native point density, no thinning)", 0.0)
        f_phys.addRow("点云密度标准:" if cn else "Point Density:", self.combo_dens)
        lay1.addWidget(gb_phys)

        # 4. Embedded Single-L1 Physiological Inversion
        gb_inv = QGroupBox(
            "4. 内置单机 L1 生理参数反演与高遗传力直接表型输出"
            if cn else
            "4. Embedded Single-Sensor L1 Physiological Inversion && Output"
        )
        l_inv = QVBoxLayout(gb_inv)
        self.chk_run_inv = QCheckBox(
            "启用单机 L1 生理反演（自动预测 LAI_pred、SPAD_pred、CCC_pred）"
            if cn else
            "Run single-sensor L1 physiological inversion (LAI_pred, SPAD_pred, CCC_pred)"
        )
        self.chk_run_inv.setChecked(True)
        l_inv.addWidget(self.chk_run_inv)

        row_m = QHBoxLayout()
        self.edit_model_path = QLineEdit(self.saved_config.get('model_path') or l3d.DEFAULT_L1_MODEL_PATH)
        btn_mb = QPushButton("选择模型 (.joblib)..." if cn else "Browse (.joblib)...")
        btn_md = QPushButton("默认模型" if cn else "Built-in")
        btn_mb.clicked.connect(self._browse_model)
        btn_md.clicked.connect(self._reset_model)
        row_m.addWidget(self.edit_model_path, 1)
        row_m.addWidget(btn_mb)
        row_m.addWidget(btn_md)
        l_inv.addLayout(row_m)

        self.lbl_model_meta = QLabel("")
        self.lbl_model_meta.setWordWrap(True)
        self.lbl_model_meta.setStyleSheet("color:#1F4E79; font-size:11px; padding:2px 4px;")
        l_inv.addWidget(self.lbl_model_meta)

        row_suite = QHBoxLayout()
        row_suite.addWidget(QLabel("反演特征套件:" if cn else "Inversion Suite:"))
        self.combo_suite = QComboBox()
        self.combo_suite.addItem("S4_SingleL1_Dens500（36 特征：3D + 905 nm + L1 RGB，年内推荐）" if cn else "S4_SingleL1_Dens500 (36 feats: 3D + 905 nm + L1 RGB, Within-Season)", 'S4_SingleL1_Dens500')
        self.combo_suite.addItem("S3_PureActive_C4Soil（31 特征：纯主动激光，无 RGB，跨年推荐）" if cn else "S3_PureActive_C4Soil (31 feats: Pure Active Laser, Cross-Year)", 'S3_PureActive_C4Soil')
        row_suite.addWidget(self.combo_suite, 1)
        l_inv.addLayout(row_suite)

        row_ck = QHBoxLayout()
        row_ck.addWidget(QLabel("可选 CK 小区号（跨年无监督 L2 对齐）:" if cn else "Optional CK Plot_IDs (L2 cross-year alignment):"))
        self.edit_ck_ids = QLineEdit(self.saved_config.get('ck_ids_str', ''))
        self.edit_ck_ids.setPlaceholderText("留空跳过，例如 4-1, 5-6, 6-11" if cn else "Optional, e.g., 4-1, 5-6, 6-11")
        row_ck.addWidget(self.edit_ck_ids, 1)
        l_inv.addLayout(row_ck)

        row_out = QHBoxLayout()
        row_out.addWidget(QLabel("结果保存目录:" if cn else "Output Directory:"))
        self.edit_out_dir = QLineEdit(self.saved_config.get('out_dir') or self.default_dir)
        btn_out = QPushButton("浏览..." if cn else "Browse...")
        btn_out.clicked.connect(self._browse_out_dir)
        row_out.addWidget(self.edit_out_dir, 1)
        row_out.addWidget(btn_out)
        l_inv.addLayout(row_out)

        row_chk = QHBoxLayout()
        self.chk_heatmaps = QCheckBox("渲染 300 DPI 热力图（I_P90 / L_P95 / V_grid / LAI / SPAD / CCC）" if cn else "Render 300-DPI heatmaps (I_P90, L_P95, V_grid, LAI, SPAD, CCC)")
        self.chk_heatmaps.setChecked(True)
        self.chk_angle = QCheckBox("导出 2° 扫描角自校正诊断图" if cn else "Export 2-deg scan-angle calibration plot")
        self.chk_angle.setChecked(True)
        row_chk.addWidget(self.chk_heatmaps)
        row_chk.addWidget(self.chk_angle)
        l_inv.addLayout(row_chk)
        lay1.addWidget(gb_inv)

        lay1.addStretch(1)
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_cancel = QPushButton("取消" if cn else "Cancel")
        btn_run = QPushButton("开始单机 L1 3D 提取与反演" if cn else "Launch Single-L1 3D Phenotyping")
        btn_run.setStyleSheet("background-color:#1F4E79; color:white; font-weight:bold; padding:8px 20px; border-radius:4px;")
        btn_cancel.clicked.connect(self.reject)
        btn_run.clicked.connect(self._validate_and_accept)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_run)
        lay1.addLayout(btn_row)

        self.tabs.addTab(scroll, "单机 L1 3D 与 905 nm 反演" if cn else "Single-L1 3D && 905 nm Inversion")

        # ======================================================================
        # Tab 2: Custom Single-L1 Local Model Training
        # ======================================================================
        tab2 = QWidget()
        lay2 = QVBoxLayout(tab2)
        gb_tr = QGroupBox("自定义本地单机 L1 生理反演模型训练 (.joblib)" if cn else "Custom Local Single-Sensor L1 Model Training (.joblib)")
        f_tr = QFormLayout(gb_tr)

        w_f = QWidget()
        h_f = QHBoxLayout(w_f); h_f.setContentsMargins(0, 0, 0, 0)
        self.list_tr_feat = QListWidget(); self.list_tr_feat.setMaximumHeight(85)
        h_f.addWidget(self.list_tr_feat, 1)
        v_fb = QVBoxLayout()
        b_add_f = QPushButton("添加 L1 表型..." if cn else "Add L1 Excel...")
        b_clr_f = QPushButton("清空" if cn else "Clear")
        b_add_f.clicked.connect(self._add_tr_feats)
        b_clr_f.clicked.connect(self.list_tr_feat.clear)
        v_fb.addWidget(b_add_f); v_fb.addWidget(b_clr_f)
        h_f.addLayout(v_fb)
        f_tr.addRow("L1 3D 特征 Excel:" if cn else "L1 3D Feature Excel(s):", w_f)

        w_gt = QWidget()
        h_gt = QHBoxLayout(w_gt); h_gt.setContentsMargins(0, 0, 0, 0)
        self.edit_tr_gt = QLineEdit()
        b_gt = QPushButton("选择真值..." if cn else "Browse GT...")
        b_gt.clicked.connect(self._browse_tr_gt)
        h_gt.addWidget(self.edit_tr_gt, 1); h_gt.addWidget(b_gt)
        f_tr.addRow("地面实测 LAI/SPAD:" if cn else "Ground-Truth Excel:", w_gt)

        w_out = QWidget()
        h_out = QHBoxLayout(w_out); h_out.setContentsMargins(0, 0, 0, 0)
        self.edit_tr_out = QLineEdit(os.path.join(l3d.BASE_DIR, 'models', 'custom_lidar3d_l1.joblib'))
        b_out = QPushButton("保存为..." if cn else "Save As...")
        b_out.clicked.connect(self._browse_tr_out)
        h_out.addWidget(self.edit_tr_out, 1); h_out.addWidget(b_out)
        f_tr.addRow("输出模型路径:" if cn else "Output Bundle Path:", w_out)

        self.edit_tr_ck = QLineEdit("Qimin 58 (CK)")
        f_tr.addRow("对照品种名称:" if cn else "Check Cultivar:", self.edit_tr_ck)
        lay2.addWidget(gb_tr)

        self.pb_train = QProgressBar()
        self.pb_train.setRange(0, 100); self.pb_train.setValue(0)
        self.lbl_tr_status = QLabel("就绪。" if cn else "Ready.")
        lay2.addWidget(self.pb_train)
        lay2.addWidget(self.lbl_tr_status)

        btn_tr = QPushButton("开始训练单机 L1 模型包" if cn else "Train Custom Single-L1 Model Bundle")
        btn_tr.setStyleSheet("background-color:#2B7A69; color:white; font-weight:bold; padding:8px 18px; border-radius:4px;")
        btn_tr.clicked.connect(self._start_training)
        lay2.addWidget(btn_tr)
        lay2.addStretch(1)

        self.tabs.addTab(tab2, "自定义单机 L1 模型训练" if cn else "Custom Single-L1 Training")

    def _apply_preset(self, idx):
        if idx == 0:
            self.combo_dtm.setCurrentIndex(0)
            self.combo_calib.setCurrentIndex(0)  # C5_EmpLUT
            self.combo_dens.setCurrentIndex(0)   # 500 pts/m2
            self.combo_suite.setCurrentIndex(0)  # S4_SingleL1_Dens500
        elif idx == 1:
            self.combo_dtm.setCurrentIndex(0)
            self.combo_calib.setCurrentIndex(1)  # C4_SelfCos_Soil
            self.combo_dens.setCurrentIndex(0)   # 500 pts/m2
            self.combo_suite.setCurrentIndex(1)  # S3_PureActive_C4Soil
        self._sync_preset_ui()

    def _sync_preset_ui(self):
        custom = (self.combo_preset.currentIndex() == 2)
        for w in (self.combo_dtm, self.combo_calib, self.combo_dens):
            w.setEnabled(custom)

    def _add_las_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "选择原始 LiDAR 点云 (.las)" if self.is_cn else "Select Raw LiDAR Point Cloud (.las)",
            self.default_dir, "LiDAR Point Cloud (*.las *.LAS)"
        )
        for fp in files:
            if fp and all(self.list_las.item(i).text() != fp for i in range(self.list_las.count())):
                self.list_las.addItem(fp)
                self.default_dir = os.path.dirname(fp)

    def _remove_las_file(self):
        for item in self.list_las.selectedItems():
            self.list_las.takeItem(self.list_las.row(item))

    def _browse_poly_file(self):
        fp, _ = QFileDialog.getOpenFileName(
            self, "选择小区边界文件" if self.is_cn else "Select Plot Boundary File",
            self.default_dir, "PlotPolygons (*.pproj *.pkl *.geojson *.json)"
        )
        if fp:
            self.edit_poly_path.setText(fp)

    def _browse_model(self):
        fp, _ = QFileDialog.getOpenFileName(
            self, "选择单机 L1 模型包" if self.is_cn else "Select Single-L1 Model Bundle",
            os.path.join(l3d.BASE_DIR, 'models'), "Model Bundle (*.joblib)"
        )
        if fp:
            self.edit_model_path.setText(fp)
            self._refresh_model_meta()

    def _reset_model(self):
        self.edit_model_path.setText(l3d.DEFAULT_L1_MODEL_PATH)
        self._refresh_model_meta()

    def _browse_out_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择保存目录" if self.is_cn else "Select Output Directory", self.edit_out_dir.text() or self.default_dir)
        if d:
            self.edit_out_dir.setText(d)

    def _refresh_model_meta(self):
        p = self.edit_model_path.text().strip()
        try:
            info = l3d.inspect_l1_bundle(p)
            cv = info.get('primary_cv', {})
            cv_str = " | ".join(f"{k}: R²={v.get('R2')} (RMSE={v.get('RMSE')})" for k, v in cv.items())
            self.lbl_model_meta.setText(
                f"已加载内置 L1 模型 v{info['version']}（{info['trained_on']}）\nS4 @500 五折 CV: {cv_str}"
                if self.is_cn else
                f"Loaded built-in L1 bundle v{info['version']} ({info['trained_on']})\nS4 @500 5-Fold CV: {cv_str}"
            )
            self.lbl_model_meta.setStyleSheet("color:#1F4E79; font-size:11px; padding:2px 4px;")
        except Exception as e:
            self.lbl_model_meta.setText(f"模型未加载: {e}" if self.is_cn else f"Bundle unavailable: {e}")
            self.lbl_model_meta.setStyleSheet("color:#B71C1C; font-size:11px; padding:2px 4px;")

    def _validate_and_accept(self):
        las_paths = [self.list_las.item(i).text().strip() for i in range(self.list_las.count()) if self.list_las.item(i).text().strip()]
        if not las_paths:
            QMessageBox.warning(self, "提示" if self.is_cn else "Warning", "请先添加至少一个 .las 点云文件！" if self.is_cn else "Please add at least one .las file.")
            return
        if self.rb_poly_mem.isChecked() and self.current_plots is not None:
            plot_src = self.current_plots
            plot_path = ''
        else:
            plot_path = self.edit_poly_path.text().strip()
            if not plot_path or not os.path.exists(plot_path):
                QMessageBox.warning(self, "提示" if self.is_cn else "Warning", "请选择有效的小区地理边界文件（.pproj / .pkl / .geojson）！" if self.is_cn else "Please select a valid plot boundary file (.pproj / .pkl / .geojson).")
                return
            plot_src = plot_path

        out_dir = self.edit_out_dir.text().strip() or os.path.dirname(las_paths[0])
        td = float(self.combo_dens.currentData())
        self.result_cfg = {
            'las_paths': las_paths,
            'plot_source': plot_src,
            'plot_path': plot_path,
            'out_dir': out_dir,
            'dtm_mode': self.combo_dtm.currentData(),
            'calib_mode': self.combo_calib.currentData(),
            'target_dens': None if td <= 0 else td,
            'run_inversion': self.chk_run_inv.isChecked(),
            'model_path': self.edit_model_path.text().strip() or l3d.DEFAULT_L1_MODEL_PATH,
            'suite_key': self.combo_suite.currentData(),
            'ck_ids_str': self.edit_ck_ids.text().strip(),
            'ck_align_ids': pi.parse_ck_id_string(self.edit_ck_ids.text().strip()),
            'render_heatmaps': self.chk_heatmaps.isChecked(),
            'render_angle_chart': self.chk_angle.isChecked(),
        }
        self.accept()

    def _add_tr_feats(self):
        files, _ = QFileDialog.getOpenFileNames(self, "选择 L1 特征 Excel" if self.is_cn else "Select L1 Feature Excel", self.default_dir, "Excel (*.xlsx *.xls)")
        for fp in files:
            if fp:
                self.list_tr_feat.addItem(fp)

    def _browse_tr_gt(self):
        fp, _ = QFileDialog.getOpenFileName(self, "选择地面真值 Excel" if self.is_cn else "Select Ground Truth Excel", self.default_dir, "Excel (*.xlsx *.xls)")
        if fp:
            self.edit_tr_gt.setText(fp)

    def _browse_tr_out(self):
        fp, _ = QFileDialog.getSaveFileName(self, "保存单机 L1 模型包" if self.is_cn else "Save L1 Model Bundle", self.edit_tr_out.text(), "Joblib (*.joblib)")
        if fp:
            self.edit_tr_out.setText(fp)

    def _start_training(self):
        fps = [self.list_tr_feat.item(i).text().strip() for i in range(self.list_tr_feat.count())]
        gt = self.edit_tr_gt.text().strip()
        outp = self.edit_tr_out.text().strip()
        if not fps or not gt or not outp:
            QMessageBox.warning(self, "提示" if self.is_cn else "Warning", "请完整填写特征文件、真值文件和输出路径！" if self.is_cn else "Please specify feature Excel(s), ground truth, and output path.")
            return
        self._train_thread = LiDAR3DTrainThread({
            'feat_paths': fps, 'gt_path': gt, 'out_path': outp,
            'ck_cultivar': self.edit_tr_ck.text().strip() or 'Qimin 58 (CK)',
            'dataset_note': f'Custom Single-L1 ({len(fps)} file(s))',
        })
        self._train_thread.progress_update.connect(lambda v, m: (self.pb_train.setValue(v), self.lbl_tr_status.setText(m)))
        self._train_thread.result_ready.connect(self._on_train_done)
        self._train_thread.error_occurred.connect(lambda e: QMessageBox.critical(self, "Error", e))
        self._train_thread.start()

    def _on_train_done(self, info):
        self.edit_model_path.setText(info['path'])
        self._refresh_model_meta()
        QMessageBox.information(self, "完成" if self.is_cn else "Done", f"模型包训练完成并已加载：\n{info['path']}" if self.is_cn else f"Custom single-L1 bundle trained and loaded:\n{info['path']}")
