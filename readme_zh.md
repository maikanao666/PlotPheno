# 🌱 PlotPheno（小麦小区自动分割与多时序动态表型提取系统）

[English](README.md) | [简体中文](readme_zh.md)

**面向无人机多源遥感影像的小麦育种小区自动分割与多时序动态表型分析桌面软件系统。**

PlotPheno 是一款轻量级、无需外部商业 GIS 软件介入的端到端桌面表型分析工具，面向农业育种科研人员与农情遥感研究者。系统基于 **ST-PRNet** 深度学习实例分割引擎，实现从无人机原始正射影像（可见光、多光谱、激光雷达 CHM）到小区级/品种级时序动力学速率（`V_VI`）、曲线下面积（`AUC`）及出版级矢量图表的全流程闭环。

---

> ### 🚀 获取最新版 **PlotPheno 2.0 离线单包安装程序**（面向高校/科研院所/育种单位永久免费）
>
> **PlotPheno 2.0** 在 V1.0 开源框架基础上完成了全面升级，更适合日常田间育种与科研团队即装即用：
> - **一键离线安装包（`PlotPheno_V2.0_Setup.exe`）**：内置 Python 3.10 + PyTorch 2.7.1（CUDA 12.8，兼容 NVIDIA GTX 10 至 RTX 50 全系显卡）及无独显自动 CPU 回退，无需手动安装 Python、Conda 或配置 CUDA 环境。
> - **免 GIS 多源流式预处理**：内置超大型 `.las` 点云直出 CHM、多波段融合配准堆叠及旋转多边形批量裁剪工具。
> - **51 项多模态表型与 59 项跨生育期动力学分析**：覆盖可见光、多光谱、冠层纹理（GLCM）、LiDAR 三维结构及光谱–结构耦合特征，支持 6 个小麦生育期自定义分析。
> - **内置小麦生理参数反演（`LAI` / `SPAD` / `CCC`）**：内置多模态反演模型包，支持对照品种（`CK`）跨年校准与本地自定义训练。
> - **单机激光雷达 3D 与 905 nm 主动表型模块**：支持单架次原始 `.las` 点云直接提取三维结构与 905 nm 主动特征，并输出扫描角自校正诊断图与生理反演结果。
> - **永久免费科研授权**：无试用期、无核心功能限制；默认中文界面（支持中英文切换），完成一次性免费登记后支持永久离线运行。
>
> **源码与安装包说明**：鉴于 V2.0 新增方法对应的学术论文尚在投稿/审稿阶段，**本 GitHub 仓库当前提供 V1.0 完整开源源码**（对应 *Computers and Electronics in Agriculture* 在审论文复现版本），PlotPheno 2.0 现阶段以**原生编译离线安装包**形式面向科研与育种单位永久免费发放，待相关论文正式发表后再行开源 V2.0 代码。  
> 如需获取 **PlotPheno 2.0** 离线安装包（`PlotPheno_V2.0_Setup.exe`），请联系研发团队：**梁毅竞（`maikanao@163.com`）**。

---

## PlotPheno V1.0 开源版核心功能特性

### 1. 智能小区分割与 2D 行列编排（阶段一）
- **ST-PRNet 高精度实例分割**：基于 Swin Transformer + PAFPN + PointRend 架构，配合滑窗切片推理、IoU/IoA 重叠合并与分水岭精细分离，有效解决密集冠层粘连。
- **2D 种植矩阵同步编排**：支持航向纠偏旋转与自定义 `1-1` 小区起始基准（左下角 `bottom_left` / 左上角 `top_left`），自动识别多列合并小区（如 `1-2&3`）并生成 `Overlay` 轮廓图与 `Mask` 掩膜图。
- **多波段融合自动识别**：绑定 **5 波段**或 **7 波段**融合图时自动关联全部 RGB 与多光谱指标；绑定 **8 波段融合图**（Band 8 为 CHM）时一并自动关联 LiDAR 株高与冠层体积指标，同时保留双击指标单独改绑独立图层的入口。

### 2. 多源遥感表型高通量提取（阶段二）
- **双重自适应 ExG 冠层过滤**：基于局部 3×3 中值滤波与小区内部百分位动态阈值，自动剔除裸土背景与杂草噪点。
- **21 项单时期表型指标**：
  - **可见光表型（RGB，9 项）**：`FVC`、`Area`、`EXG`、`MExG`、`ExGR`、`CIVE`、`VDVI`、`NGBDI`、`CARI`
  - **多光谱表型（MS，10 项）**：`NDVI`、`DVI`、`RVI`、`GNDVI`、`SAVI`、`CIRE`、`NDRE`、`LCI`、`OSAVI`、`EVI`（支持 7/8 波段中 Band 3 蓝波段读取及 `MS_Red / RGB_Red` 跨波段标定）
  - **激光雷达表型（LiDAR，2 项）**：`PH`（第 95 百分位株高）与 `Volume`（冠层体积），支持 8 波段 Band 8 直接读取或双击手动关联单波段 CHM。
- **默认输出**：自动保存单时期汇总表 `*_Phenotypes_Summary.xlsx`，4 倍高清空间热力图加载至左侧【图层列表】供缩放预览与按需导出。

### 3. 多时序动力学与 AUC 积分分析（阶段三）
- **40 项生理功能分组指标**：涵盖 **20 项生长/衰老速率（`V_VI`）** 与 **20 项梯形累积积分（`AUC_VI`）**，已按 4 个生育期（拔节–孕穗–抽穗–灌浆）预设默认区间：
  - **冠层扩展与绿度速率（`拔节期 → 孕穗期`）**：`V_FVC`、`V_EXG`、`V_MExG`、`V_ExGR`、`V_CIVE`、`V_VDVI`、`V_NGBDI`、`V_CARI`
  - **株型定型与衰老持绿速率**：`V_SAVI`、`V_OSAVI`、`V_EVI`（`孕穗期 → 抽穗期`）；`V_NDVI`、`V_DVI`、`V_RVI`、`V_GNDVI`、`V_CIRE`、`V_NDRE`、`V_LCI`（`抽穗期 → 灌浆期`）
  - **三维结构生长速率（`拔节期 → 抽穗期`）**：`V_PH`、`V_Volume`
  - **时序累积积分（`拔节期 → 灌浆期`）**：`AUC_FVC` ~ `AUC_Volume` 共 20 项
- **灵活自定义生育期与间隔天数**：
  - **双击**右侧任务树中任意 `V_VI` / `AUC_VI` 指标即可弹窗修改起止生育期；
  - 在【设置 → 各时期间隔天数】中配置 5 段相邻生育期天数（自动跨期累加 Δt，并随 `*.pproj` 项目文件独立保存）。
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

## 🛠️ 环境要求与快速启动（V1.0 源码版）

- **操作系统**：Windows 10 / 11（64 位）
- **硬件建议**：NVIDIA GPU（≥ 8 GB 显存，支持 CUDA），内存 ≥ 16 GB
- **核心依赖**：Python 3.8+、PyTorch、MMDetection 3.3.0、PyQt5、Rasterio、OpenCV、Shapely、Pandas、Matplotlib、Pillow
- **预训练权重下载**：请前往 [GitHub Release (V1.0)](https://github.com/maikanao666/PlotPheno/releases/tag/V1.0) 下载 `weight.pth` 并放入 `models/` 目录。

```bash
# 请确保项目路径为纯英文，勿包含中文或空格
pip install -r requirements.txt
python run_app.py
```

---

## 📂 目录结构（V1.0）

```text
PlotPheno/
├── core_engine.py          # 核心分割、多源表型提取、时序动力学解算与矢量导出引擎
├── run_app.py              # PyQt5 主界面交互、多线程调度与项目工程管理 (*.pproj)
├── ui_main.py              # Qt Designer 生成的主窗口布局模块
├── config.json             # 默认运行参数配置
├── requirements.txt        # V1.0 Python 依赖清单
├── start_plotpheno.bat     # Windows 快速启动脚本
├── models/                 # ST-PRNet 配置文件与预训练权重 (st_prnet.py, weight.pth)
├── LICENSE                 # Apache 2.0 开源许可（适用于本仓库 V1.0 源码）
├── README.md               # 英文项目说明文档
└── readme_zh.md            # 中文项目说明文档
```

---

## 📜 学术引用与联系方式

- **计算机软件著作权（V1.0）**：登记号 `2026SR1316123`
- **学术论文**：PlotPheno 相关论文正在 *Computers and Electronics in Agriculture* 同行评审中，使用本软件发表成果时请规范引用 PlotPheno。
- **联系作者 / 获取 PlotPheno 2.0 免费离线安装包**：梁毅竞（山东理工大学）— `maikanao@163.com`
