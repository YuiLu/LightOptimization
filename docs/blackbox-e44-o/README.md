# E44-O · Point + Spot 混合灯型、可选全局环境光与真实《崩坏：星穹铁道》`Mar7thRoom.unity` 实测

**本轮工作将统一 Material-Free 逆向打光框架扩展至 Point + Spot 混合灯型与可选全局环境光（`fit_global=True/False`），并首次直接接入真实商业工程 `Mar7thRoom.unity`（StarRail Deferred `CRP-PipelineAsset`，保留其原生 `SceneLit` + `SimpleSSS` + `UnLit` + 角色 Shader、烘焙 GI、贴花与屏幕空间反射 SSR）。在真实 `Mar7thRoom.unity` 受控 5 Point + 3 Spot 基准上，Live Native StarRail CRP Defect-GN 将真实引擎残差再降 `99.8%`，实现 `8/8 (100%)` 灯型分类准确、中位 3D 定位 `1 mm`、Spot 朝向误差 `1.24°`、未见新视角 `V3 / V4` 高达 `65.17 / 74.48 dB`；面对原版未修改 40+ 盏原厂商业灯光（零合成 GT），仅凭 3 张显示域截图自动发现 16 盏紧凑混合灯，在新视角 `V3 / V4` 上达到 `28.29 / 27.42 dB`（训练集 `V0 = 30.28 dB`）。**

![真实 Mar7thRoom.unity Held-out V3/V4 视觉对比](examples/e44-mar7th-visuals.png)

## 一、统一混合灯型与可选全局环境光设计（[e44_mixed_host.py](../../mvp/e44_mixed_host.py) · [e44_mixed_solver.py](../../mvp/e44_mixed_solver.py)）

1. **统一前向模型（100% Material-Free）**：
   $$\mathbf{I}_i = \mathbf{I}_{\text{base},i} + \mathbf{a}_{\text{amb}} \odot \mathbf{g}_{\text{amb},i} + \sum_{k=1}^{K} \mathbf{c}_k \odot \hat{f}_i(\boldsymbol{\omega}_{ik})\, A_{\text{URP}}(\|\mathbf{p}_k - \mathbf{x}_i\|^2; r_k)\, V_{\sigma,\tau}(\mathbf{x}_i, \mathbf{p}_k)\, \Phi_k(\boldsymbol{\omega}_{ik})$$
   - **Point 灯（7 DoF）**：$\Phi_k \equiv 1$；**Spot 灯（11 有效 DoF）**：精确匹配 URP 与 StarRail `CRPDeferred.hlsl` 的 `AngleAttenuation`，含 Coarse-to-Fine 延续光锥软裙边（`skirt_deg: 12° → 0°`）以及 Stage 4 单位球面 $S^2$ 正交切向基 `(t1, t2)` 雅可比。
   - **全局环境光单一开关 `fit_global=True/False`**：
     - `fit_global=False`（已知全局环境/天光/平行光/烘焙 GI）：将 $\mathbf{I}_{\text{base}}$ 设为关闭局部灯时的基准帧（0 额外自由度），与未来上游 Agentic Lighting 负责高层语义全局氛围的分工无缝对接。
     - `fit_global=True`（未知全局环境光）：额外采集 **1 帧**白环境光探针即可 100% Material-Free 测得 $\mathbf{g}_{\text{amb},i}$（实测在 URP/Lit `A` 与风格化 `S` 上线性误差均为 `0.000000`），仅增加 3 DoF 联合求解，避免用伪造大范围补光灯硬凑环境光。
2. **Stage 1 零额外探针混合字典 + 类型感知 MDL-ADCG**：
   - 将 256 个 Point 字典列逐元素乘以 20 方向 Fibonacci 紧光锥（`96 × 20 = 1,920` Spot 原子）+ 可选全局环境光列，零额外 Embree/BRDF 计算即可完成严格凸组稀疏联合反卷积。
   - 统一目标 $\mathcal{J}_{\text{MDL}} = \log(\mathcal{L} + \epsilon_0) + \beta_{\text{pt}} K_{\text{pt}} + \beta_{\text{sp}} K_{\text{sp}}$ 驱动双候选（Point + Spot 并行滑动）Birth、Prune、Dipole Split、Relocate 与 Point↔Spot 类型翻转。

## 二、`BK_AlchemistHouse` 混合灯型与全局环境光对照（[alchemist-mixed.csv](alchemist-mixed.csv)）

![BK_AlchemistHouse E44 Held-out V3 视觉对比](examples/e44-alchemist-visuals.png)

| 实验配置 | 材质/着色器 | `fit_global` | 恢复灯数 / 类型准确率 | $d_{\text{med}}$ | 全局环境光 MAE | Held-out `V3` PSNR (`Raw`) | Held-out `V4` PSNR (`Raw`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `k8-A-known-global` (4Pt+4Sp) | URP PBR `A` | `False` (已知) | `6/8` (`4Pt+2Sp`), **6/6 (100%)** | **`1.9 cm`** | `0.0000` (已知) | **`42.83 dB`** (`0.307`) | **`39.77 dB`** (`0.091`) |
| `k8-A-unknown-global` (4Pt+4Sp) | URP PBR `A` | `True` (未知) | `6/8` (`4Pt+2Sp`), **6/6 (100%)** | **`2.1 cm`** | **`0.0013`** | **`42.55 dB`** (`0.320`) | **`40.03 dB`** (`0.116`) |
| `k10-S-unknown-global` (6Pt+4Sp) | 实时 Forward+ 风格化 `S` | `True` (未知) | `8/10` (`6Pt+2Sp`), **8/8 (100%)** | **`1.0 cm`** | **`0.0001`** | **`40.04 dB`** (`0.049`) | **`39.44 dB`** (`0.050`) |

## 三、真实商业场景《崩坏：星穹铁道》`Mar7thRoom.unity` 实测（[mar7th-crp.csv](mar7th-crp.csv)）

通过无损临时桥接（[e44_mar7th_host.py](../../mvp/e44_mar7th_host.py) · [e44_mar7th_solver.py](../../mvp/e44_mar7th_solver.py)）直接运行在 `CRP-PipelineAsset` 延迟管线上：
- **几何与代理**：导出 215,787 真实三角形（含 `SkinnedMeshRenderer.BakeMesh` 角色）并采集 3×513 帧 StarRail CRP 无阴影探针（`43.1s`），Material-Free 代理在完全不了解 StarRail 自定义 Shader 的前提下达到 **`1.004` 中位辐射比值**（中位误差 `0.0015`）。
- **StarRail SSR 稳态刷新发现**：排查并消除 `ScreenSpaceReflectionPass` 读取上一帧 `_ColorPyramidTexture` 导致的 1 帧历史滞后，使 Live Native StarRail CRP Defect-GN 在真实延迟管线上实现稳定收敛（确定性误差 `0.00000000`）。

| 实测任务（Display-Only `V0/T1/T2` 训练） | 恢复灯阵 / 类型准确率 | 3D 定位与 Spot 精度 | Native-GN 残差降幅 / 相机数 | 训练集 `V0` PSNR (`Raw`) | Held-out `V3` PSNR (`Raw`) | Held-out `V4` PSNR (`Raw`) |
|---|---|---|---:|---:|---:|---:|
| **M1: `mar7th-mixed-gt-k8`**<br>5 Point + 3 Spot 混合真值 + StarRail 真实 GI 基线 | `9/8` (`6Pt+3Sp`, 1 冗余极暗灯 `0.01`)<br>**`8/8 (100%)`** | **`d_med = 0.1 cm (1 mm)`**, `7/8 ≤ 5cm`<br>`RGB cos = 1.0000`, **Spot 朝向 `1.24°`, 开角 `3.6°`** | `0.00026 → 0.00000`<br>**`-99.8%`** (`54 cams`, `24.7s`) | **`68.10 dB`** (`0.0013`) | **`65.17 dB`** (`0.0008`) | **`74.48 dB`** (`0.0023`) |
| **M2: `mar7th-authored-real`**<br>原版未修改 40+ 盏原厂商业灯光（零合成 GT） | 自动发现紧凑灯阵<br>**`16 盏 (14Pt + 2Sp)`** | 含自动反演吊顶补光、窗外天光与门外走廊灯光 | `0.00594 → 0.00523`<br>**`-12.0%`** (`93 cams`, `23.3s`) | **`30.28 dB`** (`0.1149`) | **`28.29 dB`** (`0.1466`) | **`27.42 dB`** (`0.1934`) |

![Mar7thRoom 6 视角原厂灯光 ON vs 烘焙 GI 基线巡检](examples/e44-mar7th-views-inspect.png)

## 归档文件索引

| 文件 | 说明 |
|---|---|
| [alchemist-mixed.csv](alchemist-mixed.csv) · [mar7th-crp.csv](mar7th-crp.csv) | Alchemist 混合灯型/环境光消融与真实 Mar7thRoom StarRail CRP 量化汇总表 |
| [alchemist-benchmarks.json](alchemist-benchmarks.json) · [alchemist-solutions.json](alchemist-solutions.json) | Alchemist 混合基准真值与最终恢复灯阵 |
| [mar7th-benchmarks.json](mar7th-benchmarks.json) · [mar7th-solutions.json](mar7th-solutions.json) | Mar7thRoom M1/M2 基准配置与最终恢复灯阵 |
| [examples/e44-alchemist-visuals.png](examples/e44-alchemist-visuals.png) · [examples/e44-mar7th-visuals.png](examples/e44-mar7th-visuals.png) | 新视角 `V3 / V4` 原生 Unity / StarRail CRP 视觉对比图 |
| [reproduce.md](reproduce.md) · [hashes.txt](hashes.txt) | 完整复现命令与归档文件 SHA-256 校验表 |
