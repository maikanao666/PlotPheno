# 🌱 PlotPheno：小麦小区自动分割与多时序表型提取系统

[English](README.md) | [简体中文](README_zh.md)

**PlotPheno** 是一套面向田间小麦育种试验的轻量化、GIS-Free 端到端桌面级无人机遥感表型分析系统。系统以 **ST-PRNet** 深度学习实例分割模型为核心，打通了从无人机原始正射影像（可见光、多光谱、激光雷达 CHM）到小区级/品种级时序动力学速率（`V_VI`）、曲线下面积（`AUC`）及出版级矢量图表的全流程闭环。

---

## 核心功能特性

### 1. 智能小区分割与 2D 行列编排（阶段一）
- **ST-PRNet 高精度实例分割**：基于 Swin Transformer + PAFPN + PointRend 架构，配合滑窗切片推理、IoU/IoA 重叠合并与分水岭精细分离，有效解决密集冠层粘连。
- **2D 种植矩阵同步编排**：支持航向纠偏旋转与自定义 `1-1` 小区起始基准（左下角 `bottom_left` / 左上角 `top_left`），自动识别多列合并小区（如 `1-2&3`）并生成 `Overlay` 轮廓图与 `Mask` 掩膜图。
- **多波段融合自动识别**：绑定 **5 波段**或 **7 波段**融合图时自动关联全部 RGB 与多光谱指标；绑定 **8 波段融合图**（Band 8 为 CHM）时一并自动关联 LiDAR 株高与冠层体积指标，同时保留双击指标单独改绑独立图层的入口。

### 2. 多源遥感表型高通量提取（阶段二）
- **双重自适应 ExG 冠层过滤**：基于局部 3×3 中值滤波与小区内部百分位动态阈值，自动剔除裸土背景与杂草噪点。
- **21 项单时期表型指标**：
  - **可见光表型 (RGB, 9项)**：`FVC`、`Area`、`EXG`、`MExG`、`ExGR`、`CIVE`、`VDVI`、`NGBDI`、`CARI`
  - **多光谱表型 (MS, 10项)**：`NDVI`、`DVI`、`RVI`、`GNDVI`、`SAVI`、`CIRE`、`NDRE`、`LCI`、`OSAVI`、`EVI`（支持 7/8 波段中 Band 3 蓝波段读取及 `MS_Red / RGB_Red` 跨波段标定）
  - **激光雷达表型 (LiDAR, 2项)**：`PH`（第 95 百分位株高）与 `Volume`（冠层体积），支持 8 波段 Band 8 直接读取或双击手动关联单波段 CHM。
- **默认输出**：自动保存单时期汇总表 `*_Phenotypes_Summary.xlsx`，4 倍高清空间热力图加载至左侧【图层列表】供缩放预览与按需导出。

### 3. 多时序动力学与 AUC 积分分析（阶段三）
- **40 项生理功能分组指标**：涵盖 **20 项生长/衰老速率（`V_VI`）** 与 **20 项梯形累积积分（`AUC_VI`）**，已按两年共有 4 期（拔节–孕穗–抽穗–灌浆）预设默认区间：
  - **冠层扩展与绿度速率（`拔节期 → 孕穗期`）**：`V_FVC`、`V_EXG`、`V_MExG`、`V_ExGR`、`V_CIVE`、`V_VDVI`、`V_NGBDI`、`V_CARI`
  - **株型定型与衰老持绿速率**：`V_SAVI`、`V_OSAVI`、`V_EVI`（`孕穗期 → 抽穗期`）；`V_NDVI`、`V_DVI`、`V_RVI`、`V_GNDVI`、`V_CIRE`、`V_NDRE`、`V_LCI`（`抽穗期 → 灌浆期`）
  - **三维结构生长速率（`拔节期 → 抽穗期`）**：`V_PH`、`V_Volume`
  - **时序累积积分（`拔节期 → 灌浆期`）**：`AUC_FVC` ~ `AUC_Volume` 共 20 项
- **灵活自定义生育期与间隔天数**：
  - **双击**右侧任务树中任意 `V_VI` / `AUC_VI` 指标即可弹窗修改起止生育期；
  - 在【设置 → 各时期间隔天数】中配置 5 段相邻生育期天数（自动跨期累加 $\Delta t$，并随 `*.pproj` 项目文件独立保存）。
- **双独立汇总表与出版级图表**：
  - 默认输出两份独立 Excel：`TimeSeries_Kinetics_Plot_Summary.xlsx`（小区级）与 `TimeSeries_Kinetics_Variety_Summary.xlsx`（品种级，含重复数、Mean、SD）。
  - 自动生成 300 DPI **多品种生长曲线图**、**误差棒+散点柱状图**（含全品种均值蓝色虚线与 CK 红字高亮）及 **多子图组合柱状图**（勾选 2~4 项时自动拼接），加载至左侧【图层列表】预览。

### 4. 多格式矢量图像导出
通过【文件 → 导出图像】，支持将热力图与时序图表批量导出为：
- **`.emf`**：Windows 矢量图元（可直接插入 Word / PPT / WPS）
- **`.svg`**：纯矢量图（可无损二次编辑）
- **`.pdf`**：期刊投稿标准纯矢量图
- **`.tif`**：300 DPI LZW 出版级无损图
- **`.png`**：300 DPI 高清位图

---

## 环境要求与快速启动

- **操作系统**：Windows 10 / 11 (64位)
- **硬件建议**：NVIDIA GPU（≥ 8 GB 显存，支持 CUDA），内存 ≥ 16 GB
- **核心依赖**：Python 3.8+、PyTorch、MMDetection 3.3.0、PyQt5、Rasterio、OpenCV、Shapely、Pandas、Matplotlib、Pillow

```bash
# 请确保项目路径为纯英文，勿包含中文或空格
python run_app.py
```

---

## 目录结构

```text
PlotPheno/
├── core_engine.py          # 核心分割、多源表型提取、时序动力学解算与矢量导出引擎
├── run_app.py              # PyQt5 主界面交互、多线程调度与项目工程管理 (*.pproj)
├── ui_main.py              # Qt Designer 生成的主窗口布局模块
├── models/                 # ST-PRNet 配置文件与预训练权重 (st_prnet.py, weight.pth)
├── README.md               # 英文项目说明文档
└── README_zh.md            # 中文项目说明文档
```
