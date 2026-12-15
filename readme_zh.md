# PlotPheno：面向小麦育种的 GIS-Free 多模态无人机表型提取与生理反演系统

**PlotPheno** 是一套面向田间小麦育种、无需第三方 GIS 软件（ArcGIS / QGIS / LiDAR360）的桌面级无人机多模态表型分析与生理反演平台。系统基于已发表的 **ST-PRNet** 小区实例分割引擎（Liang et al., 2026），覆盖从原始无人机多传感器数据（RGB 正射影像、4 波段多光谱反射率与原始 LiDAR `.las` 点云）及单机激光雷达 3D 与 905 nm 主动点云，到 50 项多模态表型提取、内置 LAI / SPAD / CCC 生理反演与 CK 跨年校准，以及 6 生育期生长动力学（`V` / `AUC`）分析的完整工作流程。

---

## 核心升级亮点

- **GIS-Free 多源遥感预处理**：
  - **流式 LiDAR 点云转 CHM 与 8 波段融合**：内置分块流式解算引擎，直接将 `.las` 点云转为归一化冠层高度模型（`DSM_P95, 0.05m − DEM_P2, 0.50m`），并与 RGB 及 4 波段多光谱重采样堆叠为分块 8 波段 BigTIFF。
  - **一步式旋转多边形 ROI 裁剪**：支持鼠标中键拖图（左上角操作提示 HUD 与右上角指北针屏幕固定）、ENVI 风格折线绘制（右键或首尾重合闭合）、单步航向纠偏旋转裁剪，并导出地理坐标 JSON 文件，后续生育期批量一键复用完全一致的地理范围。
- **全生育期小区尺寸预设与粘连小区自动几何切分**：
  - 内置标准 `9.0 × 1.5 m`（`13.5 m²`）与小小区 `4.5 × 1.5 m`（`6.75 m²`）两套全阶段分割预设方案，同时完整保留用户手动调参入口。
  - 当密集孕穗/抽穗期发生冠层粘连（倍数 `m_k ≥ 2`）时，自动沿田间旋转角纠偏至正交坐标系并沿列方向等分为互不重叠的独立子小区再反投影回原图，消除粘连小区并省去人工逐期调参与交互改边。
- **双模态 RGB+CHM 冠层过滤与 50 项多模态表型提取**：
  - 提出 `Dual-Modal CHM` 双模态掩膜（`(ExG > 0.05) OR (CHM > 0.05 m)`），避免郁闭后 `ExG-Otsu` 覆盖度塌缩问题，同时保留冠层内部阴蔽绿叶与灌浆成熟期泛黄麦穗。
  - 扩展至 **50 项小区级多模态表型**：RGB 颜色与覆盖度（9）、多光谱植被指数（12）、GLCM 纹理（12）、LiDAR 三维结构（11）与跨模态光谱–结构交互项（6）。
- **内置 LAI / SPAD / CCC 生理反演、CK 跨年校准与自定义模型训练（步骤 3）**：
  - 内置基于 2025–2026 两年实测小麦数据集训练的版本化预训练模型包（`models/physio_wheat_v1.joblib`，9.9 MB），同时包含 **50 特征完整多模态集成套件**与无 LiDAR 时自动切换的 **33 特征光学+纹理回退套件**。
  - 支持直接零校准反演、无监督对照品种（CK）特征对齐（`L2`）以及有监督 CK 跨年仿射校准（`L3/L4`，仅需目标年每期 1–3 个 CK 实测值），并内置标定域 Winsorization 抗拼接缝异常保护。
  - 支持本地**自定义模型训练**，自动输出五折交叉验证精度并导出 `.joblib` 模型包。
- **单机无人机 LiDAR 3D 点云与 905 nm 主动表型反演（`lidar3d_engine.py`、`lidar3d_ui.py`）**：
  - 零拷贝 `numpy.memmap` 流式解析单架次原始 `.las` 1.2/1.4 点云（如 DJI Zenmuse L1），直接匹配 UTM 小区边界（支持当前工程、`.pproj`、`_seg_cache.pkl` 或 `.geojson`）。
  - **跨过道 2.5 m 形态学双线性 DTM 修复（`alley_2.5m`）**：减轻高郁闭单回波点云的地面遮挡与地形高估问题。
  - **无监督单航次 905 nm 扫描角辐射自校正**：内置 1° 经验查表法（`C5_EmpLUT`，消除 0–29° 余弦衰减与 31–35° 直立株型回波上翘）及跨年无定标板裸土锚定校正（`C4_SelfCos_Soil`），自动输出 2° 扫描角自校正诊断曲线图。
  - **点云密度标准化（`500 pts/m²`）与 36 项密度不变特征**：提取 17 项 3D 结构特征、14+3 项 905 nm 主动强度特征与 5 项 L1 赋色混合特征；内置单机 L1 预训练生理反演模型包（`models/lidar3d_l1_wheat_v1.joblib`，9.3 MB，含 `S4_SingleL1_Dens500` 年内套件与 `S3_PureActive_C4Soil` 跨年纯主动套件）及本地五折/留品种（LOVO）自定义训练界面。
- **多生育期时序动力学与多格式矢量导出（步骤 4）**：
  - 支持 `V_LAI`、`V_SPAD`、`V_CCC`、`V_CIRE`、`V_PH` 等生长/持绿速率及 `AUC_LAI`、`AUC_SPAD`、`AUC_CCC`、`AUC_I_P90`、`AUC_I_Mean`、`AUC_L_GridVol10` 等全生育期梯形累积积分计算，支持 `.emf` / `.svg` / `.pdf` / 300 DPI LZW `.tif` / `.png` 批量导出。

---

## 四步式桌面工作流

1. **步骤 1（小区分割）**：基于 ST-PRNet 与流式 BigTIFF 读取（15–18 GB 大图预览内存 `< 180 MB`，提取峰值 `< 2.2 GB`），选择 `9.0 × 1.5 m` 或 `4.5 × 1.5 m` 预设并设定旋转角，自动完成分割、粘连切分与 2D 行列编号。
2. **步骤 2（多模态表型提取）**：基于 `Dual-Modal CHM` 掩膜自动提取 50 项多模态表型并输出 Excel 汇总表与高清热力图。
3. **步骤 3（生理反演与 CK 校准）**：
   - **Tab 1（生理反演与 CK 校准）**：一键调用内置模型包反演小区级 `LAI`、`SPAD`、`CCC`，支持自动读取种植图识别 CK 小区、输入少量目标年 CK 实测值完成跨年域适应，并直接渲染 300 DPI 生理空间热力图。
   - **Tab 2（自定义模型训练）**：导入本地表型与地面实测数据训练并导出专属模型包。
4. **步骤 4（时序动力学分析）**：计算小区级与品种级多期速率及累积积分（`AUC_*`，涵盖生理反演与 905 nm 主动强度指标），自动生成生长曲线与对比图。
5. **扩展工具（单机激光雷达 3D 与 905 nm 主动表型反演）**：通过顶部菜单【工具】→【单机激光雷达 3D 与 905 nm 主动表型反演 (L1)】打开双标签页窗口，支持多航次 `.las` 流式提取 36 项密度不变特征、905 nm 扫描角自校正诊断、LAI/SPAD/CCC 反演与本地自定义单机模型训练。

---

## 环境要求与快速启动

- **操作系统**：Windows 10 / 11 (64 位)
- **硬件建议**：NVIDIA GPU（≥ 8 GB 显存，CUDA），内存 ≥ 16 GB
- **核心依赖**：Python 3.8+、PyTorch、MMDetection 3.3.0、PyQt5、Rasterio、OpenCV、Shapely、scikit-learn、joblib、Pandas、Matplotlib、Pillow

```bash
# 请确保项目路径为纯英文，勿包含中文或空格
pip install -r requirements.txt
python run_app.py
```

> **模型权重说明**：受 GitHub 单文件 100 MB 限制，ST-PRNet 分割权重（`models/weight.pth`，约 607 MB）请通过 Release 或联系作者获取；多模态预训练生理反演模型包（`models/physio_wheat_v1.joblib`，9.9 MB）与单机 L1 激光雷达生理反演模型包（`models/lidar3d_l1_wheat_v1.joblib`，9.3 MB）均已直接内置在仓库中，开箱即用。

---

## 目录结构

```text
PlotPheno/
├── core_engine.py                         # 流式 LAS→CHM 8波段融合、旋转 ROI、ST-PRNet 推理、粘连切分、50 项表型与时序引擎
├── physio_inversion.py                    # LAI/SPAD/CCC 生理反演、33 特征回退、Winsorization 保护、CK 跨年校准与自定义训练
├── physio_ui.py                           # 步骤 3 生理反演与自定义训练 PyQt5 界面
├── lidar3d_engine.py                      # 零拷贝 LAS 1.2/1.4 读取、2.5 m 跨过道 DTM、905 nm 角度自校正、500 pts/m² 36 特征提取与 L1 反演
├── lidar3d_ui.py                          # 单机 LiDAR 3D 与 905 nm 主动表型反演及自定义训练 PyQt5 界面
├── run_app.py                             # 主桌面应用界面、异步多线程调度与 *.pproj 工程管理
├── ui_main.py                             # 主窗口布局定义
├── config.json                            # 默认小区预设、Dual-Modal CHM 阈值与出图参数
├── models/
│   ├── st_prnet.py                        # ST-PRNet 网络配置
│   ├── params.py                          # 模型辅助参数
│   ├── physio_wheat_v1.joblib             # 内置 2025–2026 多模态预训练生理反演模型包（50 特征 + 33 特征回退）
│   └── lidar3d_l1_wheat_v1.joblib         # 内置单机 L1 3D 与 905 nm 生理反演模型包（S4 年内 + S3 纯主动跨年）
├── scripts/
│   ├── train_builtin_physio_model.py      # 内置多模态生理反演模型包训练脚本
│   └── train_builtin_lidar3d_model.py     # 内置单机 L1 生理反演模型包训练脚本
├── requirements.txt                       # Python 依赖清单
├── start_plotpheno.bat                    # Windows 一键启动脚本
├── README.md                              # 英文说明文档
└── readme_zh.md                           # 中文说明文档
```

---

## 引用格式

如本系统或 ST-PRNet 网络对您的研究有所帮助，请引用：

- 梁毅竞, 朱俊科, 唐志诚, 郭可旭, 杨宁, 兰玉彬. 基于 ST-PRNet 网络的小麦育种小区高精度分割方法[J]. 农业工程学报, 2026, 42(18): 75–83. https://doi.org/10.11975/j.issn.1002-6819.202603108
