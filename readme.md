# 🌱 PlotPheno

**An integrated UAV-based software system for automated wheat breeding plot segmentation and multi-temporal dynamic phenotyping.**

[English](README.md) | [简体中文](README_zh.md)

PlotPheno is a lightweight, desktop-level, GIS-free end-to-end software designed for agricultural breeders and remote sensing researchers. Powered by the **ST-PRNet** deep learning instance segmentation engine, it streamlines the entire workflow from raw UAV orthomosaics (RGB, multispectral, and LiDAR CHM) to plot-level and variety-level growth kinetics (`V_VI`), cumulative integrals (`AUC`), and publication-ready vector figures.

---

## Key Features

### 1. Automated Plot Segmentation & 2D Grid Indexing (Stage 1)
- **ST-PRNet Instance Segmentation**: Built on Swin Transformer + PAFPN + PointRend for sub-pixel boundary delineation across dense, overlapping wheat canopies.
- **2D Planting Grid Synchronization**: Automatic heading rectification and row-column indexing (`1-1`, `1-2`, ...) with selectable origin (`bottom_left` or `top_left`) and automatic multi-column plot detection (e.g., `1-2&3`).
- **Auto-Binding for Multi-Band Stacks**:
  - **5-band / 7-band fused orthomosaics**: Automatically links all RGB and multispectral traits.
  - **8-band fused orthomosaics (Band 8 = CHM)**: Automatically links RGB, multispectral, and LiDAR (`PH`, `Volume`) traits, while preserving double-click manual layer binding for standalone CHM files.

### 2. Multi-Source Phenotype Extraction (Stage 2)
- **Dual-Level Adaptive ExG Filtration**: Local 3×3 median smoothing and adaptive percentile thresholding isolate pure wheat canopy pixels from soil and weed noise.
- **21 Single-Stage Phenotypes**:
  - **RGB (9)**: `FVC`, `Area`, `EXG`, `MExG`, `ExGR`, `CIVE`, `VDVI`, `NGBDI`, `CARI`
  - **Multispectral (10)**: `NDVI`, `DVI`, `RVI`, `GNDVI`, `SAVI`, `CIRE`, `NDRE`, `LCI`, `OSAVI`, `EVI` (supports Band 3 blue-band reading and `MS_Red / RGB_Red` cross-band calibration on 7/8-band stacks)
  - **LiDAR (2)**: `PH` (95th percentile plant height) and `Volume` (canopy volume)
- **Outputs**: Automatically saves `*_Phenotypes_Summary.xlsx`; 4× HD spatial heatmaps are loaded into the **Layers** panel for preview and on-demand export.

### 3. Time-Series Kinetics & AUC Analysis (Stage 3)
- **40 Physiological Time-Series Metrics** (20 `V_VI` rates + 20 `AUC_VI` trapezoidal integrals), pre-configured for aligned growth stages (`Jointing → Booting → Heading → Filling`):
  - **Canopy Expansion & Greenness (`Jointing → Booting`)**: `V_FVC`, `V_EXG`, `V_MExG`, `V_ExGR`, `V_CIVE`, `V_VDVI`, `V_NGBDI`, `V_CARI`
  - **Canopy Vigor & Red-Edge Senescence**: `V_SAVI`, `V_OSAVI`, `V_EVI` (`Booting → Heading`); `V_NDVI`, `V_DVI`, `V_RVI`, `V_GNDVI`, `V_CIRE`, `V_NDRE`, `V_LCI` (`Heading → Filling`)
  - **3D Structural Growth (`Jointing → Heading`)**: `V_PH`, `V_Volume`
  - **Cumulative Integral (`Jointing → Filling`)**: `AUC_FVC` through `AUC_Volume` (20 traits)
- **Customizable Stage Spans & Intervals**:
  - **Double-click** any `V_VI` or `AUC_VI` item in the right task tree to customize its start and end growth stages.
  - Configure 5 adjacent stage intervals (`Settings → Stage Interval Days`), automatically summed across spans and saved independently per `*.pproj` project.
- **Dual Independent Excel Summaries & Publication Figures**:
  - Saves two separate Excel workbooks: `TimeSeries_Kinetics_Plot_Summary.xlsx` (plot-level) and `TimeSeries_Kinetics_Variety_Summary.xlsx` (variety-level with replicates, Mean, and SD).
  - Generates 300 DPI multi-variety growth curves, error-bar + scatter bar charts (with overall Mean reference line and CK highlighted in red), and combined multi-panel bar charts (for 2–4 selected traits) in the **Layers** panel.

### 4. Vector & High-Res Image Export
Export any heatmap or time-series figure via **File → Output Image** in:
- **`.emf`** (Windows Enhanced Metafile for direct insertion into Word / PowerPoint / WPS)
- **`.svg`** (Pure editable vector)
- **`.pdf`** (Pure vector)
- **`.tif`** (300 DPI LZW lossless TIFF)
- **`.png`** (300 DPI high-res bitmap)

---

## Requirements & Quick Start

- **OS**: Windows 10 / 11 (64-bit)
- **Hardware**: NVIDIA GPU (≥ 8 GB VRAM, CUDA), RAM ≥ 16 GB
- **Dependencies**: Python 3.8+, PyTorch, MMDetection 3.3.0, PyQt5, Rasterio, OpenCV, Shapely, Pandas, Matplotlib, Pillow

```bash
# Ensure the repository path contains only ASCII characters (no spaces or CJK characters)
python run_app.py
```

---

## Repository Structure

```text
PlotPheno/
├── core_engine.py          # Core segmentation, phenotype extraction, time-series kinetics & vector export engine
├── run_app.py              # PyQt5 GUI, multi-threaded task orchestration & *.pproj project management
├── ui_main.py              # Qt Designer main window layout
├── models/                 # ST-PRNet config and pretrained weights (st_prnet.py, weight.pth)
├── README.md               # English documentation
└── README_zh.md            # Chinese documentation
```