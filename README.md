# 🌱 PlotPheno

**An integrated UAV-based software system for automated wheat breeding plot segmentation and multi-temporal dynamic phenotyping.**

[English](README.md) | [简体中文](readme_zh.md)

[![License](https://img.shields.io/badge/V1.0%20Code-Apache%202.0-blue.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11%20(64--bit)-lightgrey.svg)]()
[![Release](https://img.shields.io/badge/V1.0%20Weights-GitHub%20Release-green.svg)](https://github.com/maikanao666/PlotPheno/releases/tag/V1.0)

PlotPheno is a lightweight, desktop-level, GIS-free end-to-end software designed for agricultural breeders and remote sensing researchers. Powered by the **ST-PRNet** deep learning instance segmentation engine, it streamlines the entire workflow from raw UAV orthomosaics (RGB, multispectral, and LiDAR CHM) to plot-level and variety-level growth kinetics (`V_VI`), cumulative integrals (`AUC`), and publication-ready vector figures.

---

> ### 🚀 Looking for **PlotPheno 2.0** (Latest Compiled Offline Windows Installer — Permanently Free for Academic Use)?
>
> **PlotPheno 2.0** extends the V1.0 open-source framework with major engineering and phenotyping upgrades:
> - **One-Click Offline Windows Installer (`PlotPheno_V2.0_Setup.exe`)**: Bundles Python 3.10 + PyTorch 2.7.1 (CUDA 12.8, supporting NVIDIA GTX 10 through RTX 50 GPUs) with automatic CPU fallback — no Python, Conda, or CUDA installation required.
> - **GIS-Free Multi-Source Preprocessing**: Built-in streaming LAS-to-CHM generation, multi-band orthomosaic alignment/stacking, and rotated ROI batch cropping.
> - **51-Trait Canopy Phenotyping & 59-Index Multi-Stage Kinetics**: Expanded RGB, multispectral, GLCM canopy texture, LiDAR CHM 3D structure, and spectral–structural fusion traits across 6 wheat growth stages.
> - **Built-in Physiological Inversion (`LAI` / `SPAD` / `CCC`)**: Pre-trained multi-modal wheat models with check-cultivar (`CK`) cross-year calibration and custom model training.
> - **Standalone UAV LiDAR 3D & 905 nm Active Phenotyping**: Direct raw `.las` point-cloud trait extraction, scan-angle self-calibration diagnostics, and active physiological inversion.
> - **Permanently Free Academic License**: No trial period or feature limits; supports full offline operation after one-time free academic registration.
>
> **Source Code & Installer Availability**: Because the companion PlotPheno 2.0 methodological manuscripts are currently under submission/review, **this GitHub repository hosts the complete open-source V1.0 codebase** (companion to our manuscript under review at *Computers and Electronics in Agriculture*), while PlotPheno 2.0 is currently distributed as a compiled offline Windows installer. V2.0 source code will be released upon publication of the companion papers.  
> To request the free **PlotPheno 2.0** Windows offline installer (`PlotPheno_V2.0_Setup.exe`), please contact **Yijing Liang** at **`maikanao@163.com`**.

---

## PlotPheno V1.0 Open-Source Key Features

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

### 4. Vector & High-Resolution Image Export
Export any heatmap or time-series figure via **File → Output Image** in:
- **`.emf`** (Windows Enhanced Metafile for direct insertion into Word / PowerPoint / WPS)
- **`.svg`** (Pure editable vector)
- **`.pdf`** (Publication-ready vector)
- **`.tif`** (300 DPI LZW lossless TIFF)
- **`.png`** (300 DPI high-resolution bitmap)

---

## 🛠️ Installation & Quick Start (V1.0 Source)

### 1. Environment Requirements
- **OS**: Windows 10 / 11 (64-bit)
- **Hardware**: Intel Core i7 or higher, RAM ≥ 16 GB; NVIDIA GPU (≥ 8 GB VRAM, CUDA) is strongly recommended for fast ST-PRNet inference.
- **Dependencies**: Python 3.8+, PyTorch (CUDA 11.7), MMDetection 3.3.0, PyQt5, Rasterio, OpenCV, Shapely, Pandas, Matplotlib, Pillow.

### 2. Clone Repository & Install Packages
```bash
# Ensure the repository path contains only ASCII characters (no spaces or CJK characters)
git clone https://github.com/maikanao666/PlotPheno.git
cd PlotPheno
pip install -r requirements.txt
```

### 3. Download Pre-Trained Model Weights
Due to GitHub's file size limits, the pre-trained ST-PRNet weights (`weight.pth`) are hosted via GitHub Releases. Please download `weight.pth` and place it inside the `models/` directory:

- **Official Link (For Global Reviewers):** https://github.com/maikanao666/PlotPheno/releases/tag/V1.0

### 4. Launch GUI
```bash
python run_app.py
```
> **Tip**: You can switch the interface language between English and Chinese via the **Language** menu at any time.

---

## 📂 Repository Structure (V1.0)

```text
PlotPheno/
├── core_engine.py          # Core ST-PRNet segmentation, 21-trait extraction, kinetics solver & vector export
├── run_app.py              # PyQt5 GUI, multi-threaded task orchestration & *.pproj project management
├── ui_main.py              # Qt Designer main window layout
├── config.json             # Default processing parameters
├── requirements.txt        # Python dependencies for V1.0 source execution
├── start_plotpheno.bat     # Windows launch script
├── models/
│   ├── st_prnet.py         # ST-PRNet detector configuration
│   └── weight.pth          # Pre-trained weights (download from V1.0 Release)
├── LICENSE                 # Apache License 2.0 (for V1.0 open-source code)
├── README.md               # English documentation
└── readme_zh.md            # Chinese documentation
```

---

## 📜 Citation & Intellectual Property

If you use PlotPheno in your research, please cite our companion manuscript (currently under review at *Computers and Electronics in Agriculture*):

```bibtex
@article{PlotPheno2026,
  title={PlotPheno: An integrated system for wheat breeding plot segmentation and phenotyping from UAV imagery},
  author={Liang, Yijing and others},
  journal={Computers and Electronics in Agriculture},
  year={2026},
  note={Under Review}
}
```

- **China National Software Copyright (V1.0)**: Registration No. `2026SR1316123`
- **License**: The V1.0 source code in this repository is released under the [Apache License 2.0](LICENSE). Compiled PlotPheno 2.0 desktop installers are distributed under an Academic Non-Commercial Free-Use License.

---

## 📧 Contact

For questions, bug reports, academic collaborations, or to obtain the free **PlotPheno 2.0** offline Windows installer:
- **Yijing Liang** — `maikanao@163.com` (Shandong University of Technology)
