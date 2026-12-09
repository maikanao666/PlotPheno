# -*- coding: utf-8 -*-
"""
PyQt5 Dialog & Async Worker Threads for PlotPheno Physiological Inversion (LAI / SPAD / CCC)
and CK-Anchored Cross-Year Domain Adaptation (L2 / L3 / L4 + Custom Model Training).
"""

import os
import traceback
import pandas as pd

from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QTabWidget, QWidget,
    QGroupBox, QRadioButton, QButtonGroup, QLineEdit, QPushButton, QComboBox,
    QCheckBox, QListWidget, QLabel, QTableWidget, QTableWidgetItem,
    QHeaderView, QFileDialog, QMessageBox, QProgressBar, QScrollArea, QFrame
)
from PyQt5.QtCore import QThread, pyqtSignal, Qt

import physio_inversion as pi
from core_engine import run_physiological_inversion_pipeline, train_physiological_model_pipeline


class PhysioInversionThread(QThread):
    progress_update = pyqtSignal(int, str)
    result_ready = pyqtSignal(list, dict, dict, object)
    error_occurred = pyqtSignal(str)

    def __init__(self, cfg, params, cache_dir):
        super().__init__()
        self.cfg = cfg
        self.params = dict(params)
        self.cache_dir = cache_dir

    def run(self):
        try:
            out_excels, heatmaps, summary, df_all = run_physiological_inversion_pipeline(
                pheno_sources=self.cfg['pheno_sources'],
                out_dir=self.cfg['out_dir'],
                cache_dir=self.cache_dir,
                params=self.params,
                model_bundle_path=self.cfg['model_path'],
                mode=self.cfg['mode'],
                ck_plot_ids=self.cfg['ck_plot_ids'],
                ck_ground_truth_df=self.cfg['ck_gt_df'],
                stage_hint=self.cfg['stage_hint'],
                render_heatmaps=self.cfg['render_heatmaps'],
                progress_callback=lambda v, m: self.progress_update.emit(v, m),
            )
            self.result_ready.emit(out_excels, heatmaps, summary, df_all)
        except Exception:
            self.error_occurred.emit(traceback.format_exc())


class PhysioTrainThread(QThread):
    progress_update = pyqtSignal(int, str)
    result_ready = pyqtSignal(dict)
    error_occurred = pyqtSignal(str)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

    def run(self):
        try:
            info = train_physiological_model_pipeline(
                pheno_paths=self.cfg['pheno_paths'],
                gt_path=self.cfg['gt_path'],
                out_bundle_path=self.cfg['out_bundle_path'],
                ck_plot_ids=self.cfg['ck_plot_ids'],
                ck_cultivar=self.cfg['ck_cultivar'],
                dataset_note=self.cfg['dataset_note'],
                progress_callback=lambda v, m: self.progress_update.emit(v, m),
            )
            self.result_ready.emit(info)
        except Exception:
            self.error_occurred.emit(traceback.format_exc())


class PhysioInversionDialog(QDialog):
    """Bilingual (CN/EN) dialog for LAI/SPAD/CCC inversion, CK cross-year calibration, and custom model training."""

    def __init__(
        self,
        lang='CN',
        current_pheno_df=None,
        current_pheno_name='',
        default_dir='',
        saved_config=None,
        parent=None,
    ):
        super().__init__(parent)
        self.is_cn = (lang == 'CN')
        self.current_pheno_df = current_pheno_df
        self.current_pheno_name = current_pheno_name or 'Current_Phenotypes'
        self.default_dir = default_dir or pi.BASE_DIR
        self.saved_config = saved_config or {}
        self.result_cfg = None
        self._train_thread = None
        self._ck_gt_excel_df = None

        self.setWindowTitle(
            "生理参数反演与 CK 跨年域适应校准 (LAI / SPAD / CCC)"
            if self.is_cn else
            "Physiological Inversion & CK Cross-Year Calibration (LAI / SPAD / CCC)"
        )
        self.setMinimumWidth(780)
        self.setMinimumHeight(640)
        self._build_ui()
        self._refresh_model_meta()
        self._update_mode_visibility()

    def _build_ui(self):
        cn = self.is_cn
        root = QVBoxLayout(self)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs)

        # ======================================================================
        # Tab 1: Inversion & CK Cross-Year Calibration (scrollable on high-DPI laptops)
        # ======================================================================
        tab1_scroll = QScrollArea()
        tab1_scroll.setWidgetResizable(True)
        tab1_scroll.setFrameShape(QFrame.NoFrame)
        tab1 = QWidget()
        lay1 = QVBoxLayout(tab1)
        lay1.setSpacing(6)
        tab1_scroll.setWidget(tab1)

        # 1. Input Phenotype Source
        gb_src = QGroupBox("1. 输入表型数据源（50 项全模态表型或 33 项光学+纹理表型）" if cn else "1. Input Phenotype Data Source")
        l_src = QVBoxLayout(gb_src)
        self.rb_src_mem = QRadioButton(
            f"使用当前内存已提取表型（{self.current_pheno_name}，共 {len(self.current_pheno_df)} 个小区）"
            if (cn and self.current_pheno_df is not None and len(self.current_pheno_df) > 0) else (
                f"Use currently extracted phenotypes ({self.current_pheno_name}, {len(self.current_pheno_df)} plots)"
                if (self.current_pheno_df is not None and len(self.current_pheno_df) > 0) else (
                    "使用当前内存已提取表型（请先执行第 2 步表型提取）" if cn else "Use currently extracted phenotypes (run Step 2 first)"
                )
            )
        )
        self.rb_src_file = QRadioButton(
            "导入已保存的表型 Excel 文件（支持单期或多期批量反演）" if cn else "Import saved Phenotype Excel file(s) (single or multi-stage batch)"
        )
        has_mem = (self.current_pheno_df is not None and len(self.current_pheno_df) > 0)
        self.rb_src_mem.setEnabled(has_mem)
        self.rb_src_mem.setChecked(has_mem)
        self.rb_src_file.setChecked(not has_mem)
        self.bg_src = QButtonGroup(self)
        self.bg_src.addButton(self.rb_src_mem)
        self.bg_src.addButton(self.rb_src_file)
        l_src.addWidget(self.rb_src_mem)
        l_src.addWidget(self.rb_src_file)

        self.file_box = QWidget()
        l_fb = QHBoxLayout(self.file_box)
        l_fb.setContentsMargins(18, 0, 0, 0)
        self.list_pheno_files = QListWidget()
        self.list_pheno_files.setMaximumHeight(76)
        l_fb.addWidget(self.list_pheno_files, 1)
        l_fb_btns = QVBoxLayout()
        btn_add_pf = QPushButton("添加 Excel..." if cn else "Add Excel...")
        btn_rem_pf = QPushButton("移除" if cn else "Remove")
        btn_clr_pf = QPushButton("清空" if cn else "Clear")
        btn_add_pf.clicked.connect(self._add_pheno_files)
        btn_rem_pf.clicked.connect(self._remove_pheno_file)
        btn_clr_pf.clicked.connect(self.list_pheno_files.clear)
        l_fb_btns.addWidget(btn_add_pf)
        l_fb_btns.addWidget(btn_rem_pf)
        l_fb_btns.addWidget(btn_clr_pf)
        l_fb.addLayout(l_fb_btns)
        l_src.addWidget(self.file_box)

        row_st = QHBoxLayout()
        row_st.addWidget(QLabel("单期影像对应生育期（用于匹配 CK 基准）:" if cn else "Growth stage (for single-stage CK reference):"))
        self.combo_stage = QComboBox()
        stage_opts = (
            ["全生育期/自动", "拔节期", "孕穗期", "抽穗期", "开花期", "灌浆期"]
            if cn else
            ["Pooled/Auto", "Jointing", "Booting", "Heading", "Flowering", "Filling"]
        )
        self.combo_stage.addItems(stage_opts)
        row_st.addWidget(self.combo_stage)
        row_st.addStretch(1)
        l_src.addLayout(row_st)

        self.rb_src_mem.toggled.connect(lambda: self.file_box.setVisible(self.rb_src_file.isChecked()))
        self.file_box.setVisible(self.rb_src_file.isChecked())
        lay1.addWidget(gb_src)

        # 2. Model Bundle Selection
        gb_mod = QGroupBox("2. 生理反演模型包（默认内置 2025–2026 联合模型 + Eq. 6 防溢出保护）" if cn else "2. Physiological Inversion Model Bundle")
        l_mod = QVBoxLayout(gb_mod)
        row_m = QHBoxLayout()
        self.edit_model_path = QLineEdit(self.saved_config.get('model_path') or pi.DEFAULT_MODEL_PATH)
        btn_m_browse = QPushButton("选择模型 (.joblib)..." if cn else "Browse (.joblib)...")
        btn_m_default = QPushButton("恢复内置模型" if cn else "Built-in Default")
        btn_m_browse.clicked.connect(self._browse_model)
        btn_m_default.clicked.connect(self._reset_builtin_model)
        row_m.addWidget(self.edit_model_path, 1)
        row_m.addWidget(btn_m_browse)
        row_m.addWidget(btn_m_default)
        l_mod.addLayout(row_m)
        self.lbl_model_meta = QLabel("")
        self.lbl_model_meta.setWordWrap(True)
        self.lbl_model_meta.setStyleSheet("color:#2E7D32; font-size:11px; padding:2px 4px;")
        l_mod.addWidget(self.lbl_model_meta)
        lay1.addWidget(gb_mod)

        # 3. Domain Adaptation / CK Calibration Mode
        gb_mode = QGroupBox("3. 跨年域适应与 CK 锚定校准模式" if cn else "3. Cross-Year Domain Adaptation && CK Calibration Mode")
        l_mode = QVBoxLayout(gb_mode)
        self.rb_mode_direct = QRadioButton(
            "直接反演（0 地面实测）：内置多模态模型直接预测（无 LiDAR 时自动降级光学模型）"
            if cn else
            "Direct Inversion (0% ground sampling): Built-in model + automatic 33-trait optical fallback"
        )
        self.rb_mode_l2 = QRadioButton(
            "CK 无监督特征对齐（L2，Eq. 7，0 地面实测）：仅提供 CK 小区号消除跨年特征偏移"
            if cn else
            "Unsupervised CK Alignment (L2, Eq. 7, 0% ground truth): Align UAV features via CK Plot_IDs"
        )
        self.rb_mode_affine = QRadioButton(
            "CK 锚定跨年校准（L3/L4 推荐，Eq. 7–8）：提供 1–3+ 个 CK 实测 LAI/SPAD 校正偏移"
            if cn else
            "CK-Anchored Cross-Year Calibration (L3/L4 Recommended, Eq. 7–8): 1–3+ target CK readings"
        )
        self.rb_mode_direct.setChecked(True)
        self.bg_mode = QButtonGroup(self)
        for rb in (self.rb_mode_direct, self.rb_mode_l2, self.rb_mode_affine):
            self.bg_mode.addButton(rb)
            l_mode.addWidget(rb)
            rb.toggled.connect(self._update_mode_visibility)

        # CK Anchor sub-panel
        self.ck_panel = QWidget()
        l_ck = QVBoxLayout(self.ck_panel)
        l_ck.setContentsMargins(16, 4, 4, 4)

        lbl_tip = QLabel(
            "农学要求提示：跨年 CK 校准须保持多年使用【同一稳定对照品种】（如齐民 58 / Qimin 58，抗倒伏、低 G×E）；"
            "L3/L4 仿射重校准可准确追踪目标年真实气候长势差异，推荐每期至少 3 个重复 CK 小区。"
            if cn else
            "Agronomic requirement: Cross-year CK calibration requires the SAME genetically uniform, stable check cultivar "
            "(e.g., Qimin 58) across seasons. L3/L4 affine calibration tracks true seasonal growth shifts; 3 replicated CK plots per stage are recommended."
        )
        lbl_tip.setWordWrap(True)
        lbl_tip.setStyleSheet("background:#FFF8E1; border:1px solid #FFE082; border-radius:4px; padding:6px; color:#5D4037; font-size:11px;")
        l_ck.addWidget(lbl_tip)

        row_ckid = QHBoxLayout()
        row_ckid.addWidget(QLabel("CK 小区号:" if cn else "CK Plot_IDs:"))
        self.edit_ck_ids = QLineEdit(self.saved_config.get('ck_ids_str', ''))
        self.edit_ck_ids.setPlaceholderText("例如: 4-1, 5-1, 6-1（或点击右侧从种植图自动识别）" if cn else "e.g., 4-1, 5-1, 6-1 (or auto-detect from planting map)")
        btn_ck_map = QPushButton("从种植图识别 CK..." if cn else "Detect from Map...")
        btn_ck_map.clicked.connect(self._detect_ck_from_map)
        row_ckid.addWidget(self.edit_ck_ids, 1)
        row_ckid.addWidget(btn_ck_map)
        l_ck.addLayout(row_ckid)

        # Supervised CK ground truth sub-panel (only for L3/L4)
        self.ck_gt_panel = QWidget()
        l_gt = QVBoxLayout(self.ck_gt_panel)
        l_gt.setContentsMargins(0, 4, 0, 0)
        row_gt_hdr = QHBoxLayout()
        row_gt_hdr.addWidget(QLabel("CK 地面实测值（可直接填写，或导入含 Plot_ID / [Stage] / LAI / SPAD 的 Excel）:" if cn else "CK Ground Readings (edit directly or import Excel with Plot_ID / [Stage] / LAI / SPAD):"))
        btn_import_gt = QPushButton("导入 CK 实测表..." if cn else "Import CK Excel...")
        btn_add_row = QPushButton("+ 添加行" if cn else "+ Row")
        btn_del_row = QPushButton("- 删行" if cn else "- Row")
        btn_import_gt.clicked.connect(self._import_ck_gt_excel)
        btn_add_row.clicked.connect(self._add_ck_row)
        btn_del_row.clicked.connect(self._del_ck_row)
        row_gt_hdr.addWidget(btn_import_gt)
        row_gt_hdr.addWidget(btn_add_row)
        row_gt_hdr.addWidget(btn_del_row)
        l_gt.addLayout(row_gt_hdr)

        self.tbl_ck_gt = QTableWidget(3, 4)
        self.tbl_ck_gt.setHorizontalHeaderLabels(
            ["Plot_ID (小区号)", "Stage (可选/生育期)", "LAI (m² m⁻²)", "SPAD"]
            if cn else
            ["Plot_ID", "Stage (Optional)", "LAI (m² m⁻²)", "SPAD"]
        )
        self.tbl_ck_gt.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_ck_gt.setMinimumHeight(112)
        self.tbl_ck_gt.setMaximumHeight(130)
        l_gt.addWidget(self.tbl_ck_gt)
        self.lbl_gt_status = QLabel("")
        self.lbl_gt_status.setStyleSheet("color:#1565C0; font-size:11px;")
        l_gt.addWidget(self.lbl_gt_status)
        l_ck.addWidget(self.ck_gt_panel)
        l_mode.addWidget(self.ck_panel)
        lay1.addWidget(gb_mode)

        # 4. Output Settings
        gb_out = QGroupBox("4. 输出设置" if cn else "4. Output Settings")
        l_out = QVBoxLayout(gb_out)
        row_od = QHBoxLayout()
        row_od.addWidget(QLabel("输出文件夹:" if cn else "Output Dir:"))
        self.edit_out_dir = QLineEdit(self.default_dir)
        btn_od = QPushButton("浏览..." if cn else "Browse...")
        btn_od.clicked.connect(self._browse_out_dir)
        row_od.addWidget(self.edit_out_dir, 1)
        row_od.addWidget(btn_od)
        l_out.addLayout(row_od)
        self.chk_heatmaps = QCheckBox(
            "同步生成 LAI_pred / SPAD_pred / CCC_pred 高清热力图并加载至图层列表"
            if cn else
            "Render LAI_pred / SPAD_pred / CCC_pred heatmaps and load into Layers"
        )
        self.chk_heatmaps.setChecked(True)
        l_out.addWidget(self.chk_heatmaps)
        lay1.addWidget(gb_out)

        # Bottom run buttons
        row_act = QHBoxLayout()
        row_act.addStretch(1)
        btn_cancel = QPushButton("取消" if cn else "Cancel")
        btn_run = QPushButton("开始生理参数反演" if cn else "Run Physiological Inversion")
        btn_run.setStyleSheet("background-color:#7B1FA2; color:white; padding:8px 20px; font-weight:bold; border-radius:4px;")
        btn_cancel.clicked.connect(self.reject)
        btn_run.clicked.connect(self._validate_and_accept)
        row_act.addWidget(btn_cancel)
        row_act.addWidget(btn_run)
        lay1.addLayout(row_act)

        self.tabs.addTab(tab1_scroll, "生理反演与 CK 校准" if cn else "Inversion && CK Calibration")
        self._tab1_content = tab1

        # ======================================================================
        # Tab 2: Custom Local Model Training
        # ======================================================================
        tab2 = QWidget()
        lay2 = QVBoxLayout(tab2)
        lbl_t2_intro = QLabel(
            "导入您自己的 PlotPheno 表型 Excel（单期或多期）与对应地面实测表（含 Plot_ID、[Stage]、LAI、SPAD 列），"
            "自动训练 50 特征全模态（M7）与 33 特征光学备选（M4）双套集成模型，并保存为可复用的 .joblib 模型包。"
            if cn else
            "Train a custom reusable .joblib physiological model bundle (M7_All50 + M4_OpticalTex fallback + CK reference stats) "
            "from your own PlotPheno phenotype Excel table(s) and paired ground-truth LAI/SPAD measurements."
        )
        lbl_t2_intro.setWordWrap(True)
        lbl_t2_intro.setStyleSheet("color:#37474F; padding:4px;")
        lay2.addWidget(lbl_t2_intro)

        form2 = QFormLayout()
        # Training Phenotype Excels
        w_tp = QWidget()
        l_tp = QHBoxLayout(w_tp)
        l_tp.setContentsMargins(0, 0, 0, 0)
        self.list_tr_pheno = QListWidget()
        self.list_tr_pheno.setMaximumHeight(90)
        l_tp.addWidget(self.list_tr_pheno, 1)
        l_tp_b = QVBoxLayout()
        b_tp_add = QPushButton("添加表型表..." if cn else "Add Excel...")
        b_tp_clr = QPushButton("清空" if cn else "Clear")
        b_tp_add.clicked.connect(self._add_train_pheno_files)
        b_tp_clr.clicked.connect(self.list_tr_pheno.clear)
        l_tp_b.addWidget(b_tp_add)
        l_tp_b.addWidget(b_tp_clr)
        l_tp.addLayout(l_tp_b)
        form2.addRow("表型 Excel 列表:" if cn else "Phenotype Excel(s):", w_tp)

        # Ground Truth Excel
        w_gt = QWidget()
        l_tg = QHBoxLayout(w_gt)
        l_tg.setContentsMargins(0, 0, 0, 0)
        self.edit_tr_gt = QLineEdit()
        b_tg = QPushButton("浏览..." if cn else "Browse...")
        b_tg.clicked.connect(self._browse_train_gt)
        l_tg.addWidget(self.edit_tr_gt, 1)
        l_tg.addWidget(b_tg)
        form2.addRow("地面实测 Excel:" if cn else "Ground-Truth Excel:", w_gt)

        self.edit_tr_ck_cultivar = QLineEdit("Qimin 58 (CK)")
        form2.addRow("对照品种名称:" if cn else "CK Cultivar Name:", self.edit_tr_ck_cultivar)

        w_tck = QWidget()
        l_tck = QHBoxLayout(w_tck)
        l_tck.setContentsMargins(0, 0, 0, 0)
        self.edit_tr_ck_ids = QLineEdit()
        self.edit_tr_ck_ids.setPlaceholderText("留空则自动按地面表 Variety=='CK' 识别" if cn else "Leave blank to auto-detect Variety=='CK' in GT table")
        b_tck = QPushButton("从种植图识别..." if cn else "From Map...")
        b_tck.clicked.connect(self._detect_train_ck_from_map)
        l_tck.addWidget(self.edit_tr_ck_ids, 1)
        l_tck.addWidget(b_tck)
        form2.addRow("CK 小区号 (可选):" if cn else "CK Plot_IDs (Opt):", w_tck)

        self.edit_tr_note = QLineEdit("Custom Wheat Multi-Modal Calibration")
        form2.addRow("模型备注说明:" if cn else "Dataset Note:", self.edit_tr_note)

        w_tout = QWidget()
        l_to = QHBoxLayout(w_tout)
        l_to.setContentsMargins(0, 0, 0, 0)
        self.edit_tr_out = QLineEdit(os.path.join(pi.BASE_DIR, 'models', 'physio_custom_model.joblib'))
        b_to = QPushButton("另存为..." if cn else "Save As...")
        b_to.clicked.connect(self._browse_train_out)
        l_to.addWidget(self.edit_tr_out, 1)
        l_to.addWidget(b_to)
        form2.addRow("输出模型路径:" if cn else "Save Bundle Path:", w_tout)

        lay2.addLayout(form2)

        self.pb_train = QProgressBar()
        self.pb_train.setRange(0, 100)
        self.pb_train.setValue(0)
        lay2.addWidget(self.pb_train)
        self.lbl_train_status = QLabel("")
        self.lbl_train_status.setWordWrap(True)
        lay2.addWidget(self.lbl_train_status)

        row_tr_btn = QHBoxLayout()
        row_tr_btn.addStretch(1)
        self.btn_start_train = QPushButton("开始训练并保存模型包" if cn else "Train && Save Model Bundle")
        self.btn_start_train.setStyleSheet("background-color:#2E7D32; color:white; padding:8px 20px; font-weight:bold; border-radius:4px;")
        self.btn_start_train.clicked.connect(self._start_custom_training)
        row_tr_btn.addWidget(self.btn_start_train)
        lay2.addLayout(row_tr_btn)
        lay2.addStretch(1)

        self.tabs.addTab(tab2, "自定义模型训练" if cn else "Train Custom Model")

    # ------------------------------------------------------------------
    # Tab 1 Slots
    # ------------------------------------------------------------------
    def _update_mode_visibility(self):
        is_l2 = self.rb_mode_l2.isChecked()
        is_aff = self.rb_mode_affine.isChecked()
        self.ck_panel.setVisible(is_l2 or is_aff)
        self.ck_gt_panel.setVisible(is_aff)

    def _refresh_model_meta(self):
        p = self.edit_model_path.text().strip()
        try:
            info = pi.inspect_physio_bundle(p)
            cv = info['primary_cv']
            lai_r2 = cv.get('LAI', {}).get('R2', '-')
            spad_r2 = cv.get('SPAD', {}).get('R2', '-')
            ccc_r2 = cv.get('CCC', {}).get('R2', '-')
            suites = ", ".join(info['suites'])
            if self.is_cn:
                txt = (
                    f"✅ 已加载模型 v{info['version']} | {info['trained_on']} | 对照品种: {info['ck_cultivar']} | "
                    f"特征套件: {suites} | 5折CV R²: LAI={lai_r2}, SPAD={spad_r2}, CCC={ccc_r2}"
                )
            else:
                txt = (
                    f"✅ Loaded v{info['version']} | {info['trained_on']} | CK: {info['ck_cultivar']} | "
                    f"Suites: {suites} | 5-Fold CV R²: LAI={lai_r2}, SPAD={spad_r2}, CCC={ccc_r2}"
                )
            self.lbl_model_meta.setStyleSheet("color:#2E7D32; font-size:11px; padding:2px 4px;")
            self.lbl_model_meta.setText(txt)
        except Exception as e:
            self.lbl_model_meta.setStyleSheet("color:#C62828; font-size:11px; padding:2px 4px;")
            self.lbl_model_meta.setText(f"⚠️ {e}")

    def _browse_model(self):
        p, _ = QFileDialog.getOpenFileName(self, "选择生理反演模型包" if self.is_cn else "Select Model Bundle", os.path.join(pi.BASE_DIR, 'models'), "Joblib Model (*.joblib *.pkl)")
        if p:
            self.edit_model_path.setText(p)
            self._refresh_model_meta()

    def _reset_builtin_model(self):
        self.edit_model_path.setText(pi.DEFAULT_MODEL_PATH)
        self._refresh_model_meta()

    def _add_pheno_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "选择 PlotPheno 表型 Excel" if self.is_cn else "Select Phenotype Excel(s)", self.default_dir, "Excel Files (*.xlsx *.xls)")
        existing = {self.list_pheno_files.item(i).text() for i in range(self.list_pheno_files.count())}
        for p in paths:
            if p not in existing:
                self.list_pheno_files.addItem(p)
        if paths and not self.edit_out_dir.text().strip():
            self.edit_out_dir.setText(os.path.dirname(paths[0]))

    def _remove_pheno_file(self):
        for it in self.list_pheno_files.selectedItems():
            self.list_pheno_files.takeItem(self.list_pheno_files.row(it))

    def _detect_ck_from_map(self):
        p, _ = QFileDialog.getOpenFileName(self, "选择试验种植图 Excel" if self.is_cn else "Select Planting Map Excel", self.default_dir, "Excel Files (*.xlsx *.xls)")
        if not p:
            return
        try:
            ck_ids = pi.parse_ck_ids_from_planting_map(p)
            if not ck_ids:
                QMessageBox.warning(self, "提示" if self.is_cn else "Notice", "未在种植图中找到标记为 CK 的小区。" if self.is_cn else "No plots labeled 'CK' found in planting map.")
                return
            self.edit_ck_ids.setText(", ".join(ck_ids))
            QMessageBox.information(
                self, "成功" if self.is_cn else "Detected",
                f"已自动识别 {len(ck_ids)} 个 CK 小区：{', '.join(ck_ids[:10])}{'...' if len(ck_ids) > 10 else ''}"
                if self.is_cn else
                f"Detected {len(ck_ids)} CK plot(s): {', '.join(ck_ids[:10])}{'...' if len(ck_ids) > 10 else ''}"
            )
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

    def _add_ck_row(self):
        self.tbl_ck_gt.insertRow(self.tbl_ck_gt.rowCount())

    def _del_ck_row(self):
        r = self.tbl_ck_gt.currentRow()
        if r >= 0:
            self.tbl_ck_gt.removeRow(r)
        elif self.tbl_ck_gt.rowCount() > 0:
            self.tbl_ck_gt.removeRow(self.tbl_ck_gt.rowCount() - 1)

    def _import_ck_gt_excel(self):
        p, _ = QFileDialog.getOpenFileName(self, "导入 CK 地面实测表" if self.is_cn else "Import CK Ground-Truth Excel", self.default_dir, "Table Files (*.xlsx *.xls *.csv)")
        if not p:
            return
        try:
            df = pi._read_table(p)
            df.columns = [str(c).strip() for c in df.columns]
            # Filter to CK rows automatically if Variety column exists and contains CK
            var_col = next((c for c in df.columns if c.lower() in ('variety', '品种', 'genotype')), None)
            if var_col is not None:
                m_ck = df[var_col].astype(str).str.strip().str.upper() == 'CK'
                if m_ck.any():
                    df = df[m_ck].copy()
            pid_col = next((c for c in df.columns if c.lower() in ('plot_id', 'plotid', '小区号', '小区编号', 'id')), None)
            st_col = next((c for c in df.columns if c.lower() in ('stage', '生育期', '时期')), None)
            lai_col = next((c for c in df.columns if c.lower() in ('lai', '叶面积指数')), None)
            spad_col = next((c for c in df.columns if c.lower() in ('spad', '叶绿素')), None)
            if pid_col is None or (lai_col is None and spad_col is None):
                raise ValueError("Excel 必须包含 Plot_ID 以及 LAI 或 SPAD 列。" if self.is_cn else "Excel must contain Plot_ID and LAI/SPAD columns.")

            self.tbl_ck_gt.setRowCount(len(df))
            pids = []
            for ri, (_, row) in enumerate(df.iterrows()):
                pid = str(row[pid_col]).strip()
                pids.append(pid)
                self.tbl_ck_gt.setItem(ri, 0, QTableWidgetItem(pid))
                self.tbl_ck_gt.setItem(ri, 1, QTableWidgetItem("" if st_col is None or pd.isna(row[st_col]) else str(row[st_col]).strip()))
                self.tbl_ck_gt.setItem(ri, 2, QTableWidgetItem("" if lai_col is None or pd.isna(row[lai_col]) else f"{float(row[lai_col]):.3f}"))
                self.tbl_ck_gt.setItem(ri, 3, QTableWidgetItem("" if spad_col is None or pd.isna(row[spad_col]) else f"{float(row[spad_col]):.2f}"))
            if not self.edit_ck_ids.text().strip():
                self.edit_ck_ids.setText(", ".join(dict.fromkeys(pids)))
            self.lbl_gt_status.setText(
                f"已从 {os.path.basename(p)} 导入 {len(df)} 条 CK 地面实测记录。"
                if self.is_cn else f"Imported {len(df)} CK ground-truth row(s) from {os.path.basename(p)}."
            )
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

    def _collect_ck_gt_table(self):
        rows = []
        for ri in range(self.tbl_ck_gt.rowCount()):
            pid_it = self.tbl_ck_gt.item(ri, 0)
            st_it = self.tbl_ck_gt.item(ri, 1)
            lai_it = self.tbl_ck_gt.item(ri, 2)
            spad_it = self.tbl_ck_gt.item(ri, 3)
            pid = pid_it.text().strip() if pid_it else ""
            if not pid:
                continue
            st = st_it.text().strip() if st_it else ""
            lai_s = lai_it.text().strip() if lai_it else ""
            spad_s = spad_it.text().strip() if spad_it else ""
            rec = {'Plot_ID': pid}
            if st:
                rec['Stage'] = st
            if lai_s:
                rec['LAI'] = float(lai_s)
            if spad_s:
                rec['SPAD'] = float(spad_s)
            if 'LAI' in rec or 'SPAD' in rec:
                rows.append(rec)
        return pd.DataFrame(rows) if rows else None

    def _browse_out_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择输出文件夹" if self.is_cn else "Select Output Folder", self.edit_out_dir.text().strip() or self.default_dir)
        if d:
            self.edit_out_dir.setText(d)

    def _validate_and_accept(self):
        cn = self.is_cn
        model_path = self.edit_model_path.text().strip()
        if not model_path or not os.path.exists(model_path):
            QMessageBox.warning(self, "警告" if cn else "Warning", "生理反演模型文件不存在！" if cn else "Selected model bundle does not exist!")
            return

        if self.rb_src_mem.isChecked():
            if self.current_pheno_df is None or len(self.current_pheno_df) == 0:
                QMessageBox.warning(self, "警告" if cn else "Warning", "当前没有已提取的表型数据。" if cn else "No extracted phenotype data in memory.")
                return
            pheno_sources = [{'name': self.current_pheno_name, 'df': self.current_pheno_df}]
        else:
            files = [self.list_pheno_files.item(i).text() for i in range(self.list_pheno_files.count())]
            if not files:
                QMessageBox.warning(self, "警告" if cn else "Warning", "请至少添加 1 个表型 Excel 文件！" if cn else "Please add at least one phenotype Excel file!")
                return
            pheno_sources = [{'path': f} for f in files]

        mode = 'direct'
        if self.rb_mode_l2.isChecked():
            mode = 'ck_l2'
        elif self.rb_mode_affine.isChecked():
            mode = 'ck_affine'

        ck_ids = pi.parse_ck_id_string(self.edit_ck_ids.text())
        ck_gt_df = None
        if mode == 'ck_l2' and not ck_ids:
            QMessageBox.warning(self, "警告" if cn else "Warning", "L2 无监督对齐模式需要提供至少 1 个 CK 小区号！" if cn else "L2 alignment requires at least one CK Plot_ID!")
            return
        if mode == 'ck_affine':
            try:
                ck_gt_df = self._collect_ck_gt_table()
            except ValueError as e:
                QMessageBox.warning(self, "格式错误" if cn else "Invalid Number", f"CK 实测表格数值格式有误：{e}" if cn else f"Invalid numeric entry in CK table: {e}")
                return
            if ck_gt_df is None or len(ck_gt_df) == 0:
                QMessageBox.warning(self, "警告" if cn else "Warning", "L3/L4 校准模式请至少填写或导入 1 条 CK 实测 LAI/SPAD 数据！" if cn else "Please enter or import at least one CK ground-truth LAI/SPAD reading!")
                return

        out_dir = self.edit_out_dir.text().strip() or self.default_dir
        self.result_cfg = {
            'pheno_sources': pheno_sources,
            'model_path': model_path,
            'mode': mode,
            'ck_plot_ids': ck_ids,
            'ck_ids_str': self.edit_ck_ids.text().strip(),
            'ck_gt_df': ck_gt_df,
            'stage_hint': self.combo_stage.currentText(),
            'out_dir': out_dir,
            'render_heatmaps': self.chk_heatmaps.isChecked(),
        }
        self.accept()

    # ------------------------------------------------------------------
    # Tab 2 Slots (Custom Training)
    # ------------------------------------------------------------------
    def _add_train_pheno_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "选择训练用表型 Excel" if self.is_cn else "Select Training Phenotype Excel(s)", self.default_dir, "Excel Files (*.xlsx *.xls)")
        existing = {self.list_tr_pheno.item(i).text() for i in range(self.list_tr_pheno.count())}
        for p in paths:
            if p not in existing:
                self.list_tr_pheno.addItem(p)

    def _browse_train_gt(self):
        p, _ = QFileDialog.getOpenFileName(self, "选择地面实测 Excel" if self.is_cn else "Select Ground-Truth Excel", self.default_dir, "Table Files (*.xlsx *.xls *.csv)")
        if p:
            self.edit_tr_gt.setText(p)

    def _detect_train_ck_from_map(self):
        p, _ = QFileDialog.getOpenFileName(self, "选择种植图 Excel" if self.is_cn else "Select Planting Map", self.default_dir, "Excel Files (*.xlsx *.xls)")
        if p:
            try:
                ids = pi.parse_ck_ids_from_planting_map(p)
                if ids:
                    self.edit_tr_ck_ids.setText(", ".join(ids))
            except Exception as e:
                QMessageBox.critical(self, "Error", str(e))

    def _browse_train_out(self):
        p, _ = QFileDialog.getSaveFileName(self, "保存自定义模型包" if self.is_cn else "Save Custom Model Bundle", self.edit_tr_out.text().strip(), "Joblib Model (*.joblib)")
        if p:
            self.edit_tr_out.setText(p)

    def _start_custom_training(self):
        cn = self.is_cn
        p_files = [self.list_tr_pheno.item(i).text() for i in range(self.list_tr_pheno.count())]
        gt_p = self.edit_tr_gt.text().strip()
        out_p = self.edit_tr_out.text().strip()
        if not p_files or not gt_p or not os.path.exists(gt_p) or not out_p:
            QMessageBox.warning(self, "警告" if cn else "Warning", "请完整选择表型 Excel、地面实测表和模型保存路径！" if cn else "Please specify phenotype Excel(s), ground-truth table, and output path!")
            return
        self.btn_start_train.setEnabled(False)
        self.pb_train.setValue(5)
        self.lbl_train_status.setText("正在训练集成反演模型并执行交叉验证..." if cn else "Training ensemble models and running cross-validation...")
        cfg = {
            'pheno_paths': p_files,
            'gt_path': gt_p,
            'out_bundle_path': out_p,
            'ck_plot_ids': pi.parse_ck_id_string(self.edit_tr_ck_ids.text()),
            'ck_cultivar': self.edit_tr_ck_cultivar.text().strip() or 'CK',
            'dataset_note': self.edit_tr_note.text().strip() or 'Custom PlotPheno Training Set',
        }
        self._train_thread = PhysioTrainThread(cfg)
        self._train_thread.progress_update.connect(lambda v, m: (self.pb_train.setValue(v), self.lbl_train_status.setText(m)))
        self._train_thread.result_ready.connect(self._on_train_finished)
        self._train_thread.error_occurred.connect(self._on_train_error)
        self._train_thread.start()

    def _on_train_finished(self, info):
        self.btn_start_train.setEnabled(True)
        self.pb_train.setValue(100)
        cv = info['primary_cv']
        summary = (
            f"模型训练完成并已保存至:\n{info['path']}\n"
            f"样本数 N={info['n_samples']} | 套件: {', '.join(info['suites'])}\n"
            f"5折 CV 精度:\n"
            f"  • LAI:  R² = {cv['LAI']['R2']}, RMSE = {cv['LAI']['RMSE']} ({cv['LAI']['RRMSE_%']}%)\n"
            f"  • SPAD: R² = {cv['SPAD']['R2']}, RMSE = {cv['SPAD']['RMSE']} ({cv['SPAD']['RRMSE_%']}%)\n"
            f"  • CCC:  R² = {cv['CCC']['R2']}, RMSE = {cv['CCC']['RMSE']} ({cv['CCC']['RRMSE_%']}%)"
        )
        self.lbl_train_status.setText(summary)
        self.edit_model_path.setText(info['path'])
        self._refresh_model_meta()
        QMessageBox.information(self, "训练成功" if self.is_cn else "Training Complete", summary)

    def _on_train_error(self, tb):
        self.btn_start_train.setEnabled(True)
        self.pb_train.setValue(0)
        self.lbl_train_status.setText("❌ 训练失败" if self.is_cn else "❌ Training failed")
        QMessageBox.critical(self, "Error", tb)
