# PlotPheno

**A GIS-free desktop platform for UAV wheat breeding plot segmentation, 50-trait multi-modal phenotyping, single-sensor LiDAR 3D & 905 nm active phenotyping, check-anchored physiological inversion (LAI / SPAD / CCC), and time-series growth kinetics.**

PlotPheno is an end-to-end desktop application built around the **ST-PRNet** instance segmentation engine (Liang et al., 2026) for wheat breeders and remote sensing researchers. Without external GIS software (ArcGIS, QGIS, or LiDAR360) or offline scripts, it connects raw multi-sensor UAV data (RGB orthomosaics, 4-band multispectral reflectance layers, and raw LiDAR `.las` point clouds)—as well as single-flight UAV LiDAR 3D & 905 nm active intensity point clouds—directly to calibrated plot-level leaf area index (LAI), leaf chlorophyll (SPAD), canopy chlorophyll content (CCC), seasonal cumulative integrals (`AUC`), and publication-ready figures.

---

## What's New

- **GIS-Free Multi-Sensor Preprocessing**:
  - **Streaming LiDAR-to-CHM & 8-Band Fusion**: Converts raw `.las` point clouds in memory-bounded chunks into ground-normalized CHM (`DSM_P95, 0.05m − DEM_P2, 0.50m`) and stacks RGB + 4 MS bands + CHM into tiled 8-band BigTIFF mosaics.
  - **One-Step Rotated-Polygon ROI Cropping**: Middle-mouse pan with fixed screen-space HUD and north arrow, polyline-to-polygon drawing (right-click or start-vertex closure), one-pass field azimuth rectification, and JSON geographic footprint export for zero-realignment batch cropping across growth stages.
- **All-Stage Plot-Geometry Presets & Automated Merged-Plot Splitting**:
  - Built-in all-stage presets for standard `9.0 × 1.5 m` (`13.5 m²`) and small `4.5 × 1.5 m` (`6.75 m²`) wheat breeding plots (retaining full manual parameter override).
  - Automatic orthogonal splitting of canopy-merged contours (`m_k ≥ 2`), eliminating residual merged plots across dense booting, heading, and grain-filling stages.
- **Dual-Modal RGB + CHM Canopy Masking & 50-Trait Multi-Modal Extraction**:
  - Replaces closed-canopy-prone ExG-Otsu thresholding with `Dual-Modal CHM` (`(ExG > 0.05) OR (CHM > 0.05 m)`), preserving shaded lower foliage and ripening spikes.
  - Extracts **50 plot-level traits** spanning RGB color/coverage (9), multispectral VIs (12), GLCM texture (12), LiDAR 3D structure (11), and cross-modal spectral-structural interactions (6).
- **Embedded Physiological Inversion, CK Cross-Year Calibration & Custom Training (Step 3)**:
  - Ships a versioned pre-trained 2025–2026 wheat model package (`models/physio_wheat_v1.joblib`, 9.9 MB) bundling both the **50-trait multi-modal ensemble** (ExtraTrees + GBR for LAI, Ridge + PLSR for SPAD, ExtraTrees + GBR + Ridge + PLSR for CCC) and an automatic **33-trait optical + texture fallback** when LiDAR CHM is unavailable.
  - Built-in **Check-Cultivar (CK) Cross-Year Domain Adaptation**: direct inference, unsupervised CK feature alignment (`L2`), and supervised CK affine recalibration (`L3/L4`, 1–3+ target-year CK readings) with calibration-domain Winsorization outlier protection.
  - Built-in **Custom Local Model Trainer** with automated 5-fold cross-validation diagnostics and `.joblib` bundle export.
- **Single-Sensor UAV LiDAR 3D & 905 nm Active Phenotyping (`lidar3d_engine.py`, `lidar3d_ui.py`)**:
  - Zero-copy `numpy.memmap` streaming reader for raw single-flight `.las` 1.2/1.4 point clouds (e.g., DJI Zenmuse L1) matched directly to UTM plot polygons (`.pproj`, `_seg_cache.pkl`, or `.geojson`).
  - **Alley-Spanning 2.5 m Morphological Bilinear DTM (`alley_2.5m`)** to eliminate single-return ground-occlusion canopy height collapse under dense closed wheat canopies.
  - **Unsupervised Single-Flight 905 nm Scan-Angle Radiometric Self-Calibration**: supports 1° empirical canopy LUT (`C5_EmpLUT`, correcting both 0–29° cosine decay and 31–35° erectophile backscatter upturn) and tarp-free bare-alley soil-anchored cross-year normalization (`C4_SelfCos_Soil`), with automatic 2° scan-angle diagnostic plots.
  - **Point-Density Standardization (`500 pts/m²`) & 36 Density-Invariant Features**: extracts 17 3D vertical structural traits, 14+3 calibrated 905 nm intensity traits, and 5 L1 RGB/active-passive hybrid indices.
  - Ships a pre-trained single-sensor L1 model package (`models/lidar3d_l1_wheat_v1.joblib`, 9.3 MB) bundling both `S4_SingleL1_Dens500` (36 features, within-season) and `S3_PureActive_C4Soil` (31 pure-active features, tarp-free cross-year transfer), plus a built-in local 5-fold & LOVO CV trainer.
- **Expanded Physiological & Active-LiDAR Time-Series Kinetics (Step 4)**:
  - Computes growth/senescence rates (`V_LAI`, `V_SPAD`, `V_CCC`, `V_CIRE`, `V_PH`, etc.) and trapezoidal seasonal integrals (`AUC_LAI`, `AUC_SPAD`, `AUC_CCC`, `AUC_I_P90`, `AUC_I_Mean`, `AUC_L_GridVol10`, etc.) across 6 growth stages.

---

## Four-Step Workflow

### Step 1. Plot Segmentation & 2D Grid Indexing
- Powered by **ST-PRNet** (Swin Transformer + PAFPN + Soft-NMS + PointRend) with windowed BigTIFF streaming (`< 180 MB` preview RAM, `< 2.2 GB` peak extraction RAM on 15–18 GB full-field mosaics).
- Select `9.0 × 1.5 m` or `4.5 × 1.5 m` plot preset, set field rotation angle, and automatically index plots (`1-1`, `1-2`, ...) with geometric splitting of merged canopies.

### Step 2. Multi-Modal Phenotype Extraction (50 Traits)
- **RGB (9)**: `FVC`, `Area`, `ExG`, `MExG`, `ExGR`, `CIVE`, `VDVI`, `NGBDI`, `CARI`
- **Multispectral (12)**: `NDVI`, `DVI`, `RVI`, `GNDVI`, `SAVI`, `CIRE`, `NDRE`, `LCI`, `OSAVI`, `EVI2`, `MTCI`, `CIgreen`
- **GLCM Texture (12)**: RGB (`Con`, `Dis`, `Hom`, `Eng`, `Cor`, `Ent`); NIR & Red Edge (`Con`, `Hom`, `Ent`)
- **LiDAR 3D Structure (11)**: `PH` (`PH95`), `PH25`, `PH50`, `PH75`, `PH90`, `PH_mean`, `PH_SD`, `PH_CV`, `PH_rough`, `CRR`, `Volume`
- **Cross-Modal Interaction (6)**: `NDVI×PH`, `NDRE×PH`, `EVI2×PH`, `CIRE×PH`, `NDVI×FVC`, `NDRE×FVC`

### Step 3. Physiological Inversion & CK Cross-Year Calibration (`physio_inversion.py`, `physio_ui.py`)
- **Tab 1 — Inversion & CK Calibration**: Load single-stage or multi-stage trait spreadsheets, auto-detect CK plots from the planting grid, select calibration mode (`Direct`, `L2 Unsupervised CK Alignment`, or `L3/L4 Supervised CK Anchoring`), export calibrated Excel summaries, and render 300-DPI `LAI`, `SPAD`, and `CCC` heatmaps directly inside the canvas.
- **Tab 2 — Train Custom Model**: Fit site- or crop-specific ensemble packages from local trait and ground-truth tables with nested 5-fold CV reporting.

### Step 4. Time-Series Kinetics & Export
- Computes plot-level and genotype-level rates (`V_*`) and seasonal cumulative integrals (`AUC_*`, including `AUC_I_P90`, `AUC_I_Mean`, and `AUC_L_GridVol10`) with customizable stage spans and interval days.
- Exports heatmaps and charts in **`.emf`**, **`.svg`**, **`.pdf`**, **`.tif`** (300 DPI LZW), and **`.png`**.

### Optional Tool — Single-Sensor LiDAR 3D & 905 nm Active Phenotyping (`Tools → Single-Sensor LiDAR 3D & 905 nm Phenotyping (L1)`)
- **Tab 1 — Single-L1 3D & 905 nm Inversion**: Batch-load raw `.las` flights and UTM plot boundaries, choose between `Within-Season` (`2.5 m DTM + C5_EmpLUT + 500 pts/m² + S4`) and `Tarp-Free Cross-Year` (`2.5 m DTM + C4_SelfCos_Soil + 500 pts/m² + S3`) presets, optionally enable L2 CK feature alignment, and export 3-sheet Excel workbooks (`LiDAR3D_Physio`, `Calibration_Meta`, `ScanAngle_Curve_2deg`), 2° scan-angle diagnostic charts, and 300-DPI heatmaps (`I_P90`, `L_P95`, `L_GridVol10`, `LAI_pred`, `SPAD_pred`, `CCC_pred`).
- **Tab 2 — Train Custom Single-L1 Model**: Fit site- or crop-specific `S4` & `S3` single-sensor L1 `.joblib` bundles with automated 5-fold and leave-one-variety-out (LOVO) CV reporting.

---

## Requirements & Quick Start

- **OS**: Windows 10 / 11 (64-bit)
- **Hardware**: NVIDIA GPU (≥ 8 GB VRAM, CUDA) recommended for ST-PRNet segmentation; RAM ≥ 16 GB
- **Dependencies**: Python 3.8+, PyTorch, MMDetection 3.3.0, PyQt5, Rasterio, OpenCV, Shapely, scikit-learn, joblib, Pandas, Matplotlib, Pillow

```bash
# Ensure the repository path contains only ASCII characters (no spaces or CJK characters)
pip install -r requirements.txt
python run_app.py
```

> **Note on model weights**: Due to GitHub's 100 MB file-size limit, the ST-PRNet segmentation checkpoint (`models/weight.pth`, ~607 MB) is distributed separately upon request or via release assets, whereas both pre-trained wheat physiological inversion bundles (`models/physio_wheat_v1.joblib`, 9.9 MB; `models/lidar3d_l1_wheat_v1.joblib`, 9.3 MB) are included directly in this repository.

---

## Repository Structure

```text
PlotPheno/
├── core_engine.py                         # Streaming LAS-to-CHM stacking, rotated ROI, ST-PRNet inference, merged-plot splitting, 50-trait extraction & kinetics
├── physio_inversion.py                    # Pre-trained LAI/SPAD/CCC inversion engine, 33-trait fallback, Winsorization guard, CK L2/L3/L4 calibration & custom trainer
├── physio_ui.py                           # PyQt5 Step 3 dialog (Inversion & CK Calibration / Train Custom Model)
├── lidar3d_engine.py                      # Zero-copy LAS 1.2/1.4 reader, 2.5 m alley-spanning DTM, 905 nm angle self-calibration, 500 pts/m² 36-trait extraction & L1 inversion
├── lidar3d_ui.py                          # PyQt5 Single-Sensor L1 3D & 905 nm phenotyping dialog & custom trainer
├── run_app.py                             # Main PyQt5 desktop application, asynchronous QThread workers & *.pproj project manager
├── ui_main.py                             # Main window layout
├── config.json                            # Default plot presets, Dual-Modal CHM thresholds & rendering configuration
├── models/
│   ├── st_prnet.py                        # ST-PRNet architecture config (Swin-T + PAFPN + Soft-NMS + PointRend)
│   ├── params.py                          # Model helper parameters
│   ├── physio_wheat_v1.joblib             # Bundled 2025–2026 multi-modal physiological inversion package (50-trait + 33-trait fallback)
│   └── lidar3d_l1_wheat_v1.joblib         # Bundled single-sensor L1 3D & 905 nm physiological inversion package (S4 within-season + S3 pure-active cross-year)
├── scripts/
│   ├── train_builtin_physio_model.py      # Reproducible training script for physio_wheat_v1.joblib
│   └── train_builtin_lidar3d_model.py     # Reproducible training script for lidar3d_l1_wheat_v1.joblib
├── requirements.txt                       # Python dependency list
├── start_plotpheno.bat                    # Windows launcher script
├── README.md                              # English documentation
└── readme_zh.md                           # Chinese documentation
```

---

## Citation

If you use PlotPheno or ST-PRNet in your research, please cite:

- Liang, Y., Zhu, J., Tang, Z., Guo, K., Yang, N., Lan, Y., 2026. High-precision segmentation of wheat breeding plots using ST-PRNet network. *Transactions of the Chinese Society of Agricultural Engineering (Transactions of the CSAE)*, 42(18), 75–83. https://doi.org/10.11975/j.issn.1002-6819.202603108
