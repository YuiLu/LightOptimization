# E42-O · Material-Free 无振铃代理、二阶偶极子分裂与原生缺陷修正

**本轮统一框架在 E40 全量 24 用例（12 Material A + 12 Material C）原生 Unity Held-out 评测中，以 0 严重回归一次性通过全部五组基线对照准入门槛，留出画面 `Raw` 实现 `60/60` 全胜，Material C 对 H1 实现 `E_geo 12/12`、`Raw 12/12` 双满贯（中位误差降 `85%`），物理精确恢复（`≤ 5cm & 5%`）由 E40 的 `0/60` 跃升至 `9/24` 组整阵 7/7 达标（`127/168 = 75.6%` 单灯达标），并同步恢复对硬分段风格化 Toon+Rim 着色器的 Material-Free 支持。**

![E42-O 全量 24 用例基准汇总](examples/e42-benchmark-summary.png)

## 核心技术路线（三支柱统一闭环）

1. **Material-Free 零振铃代理 + 双向平滑可见度**（[e42_proxy.py](../../mvp/e42_proxy.py)）
   - 彻底替代 AutoLight（`arXiv:2612.12511`）在强镜面下产生剧烈 Gibbs 振铃（系数达 `207,015`）的三次球面样条，改用仅从黑盒 512 方向无阴影探针（`basis.f32`）拟合的全非负广义基：**可学习结点 8 段 1D 软阶梯 Ramp + 能量守恒 GGX 镜面瓣 + 自由方向球面高斯残差瓣**。
   - 在 Embree 深度立方图上采用角向高斯 + 径向 Sigmoid 双向光滑可见度，恢复跨遮挡体的非零径向梯度 $\partial V / \partial d$，使全部 **168/168 盏灯自然满足 Unity 碰撞体合法性（24/24 用例全部 `0/7` 投影）**。
2. **四维同步 Coarse-to-Fine 延拓 + 二阶偶极子分裂**（[e42_solver.py](../../mvp/e42_solver.py)）
   - 在严格仅读显示域训练目标图的条件下，采用 **严格凸 $C^2$ 非对称 Pseudo-Huber 截断对数 HDR 损失**，同步推进四维延拓：全局凸稀疏反卷积（256 池）→ 连续合并 → Nyquist 门控高频高光（$\beta \to 1$）与色带锐化（$\tau_{\text{ramp}}: 0.12 \to \tau_{\text{fit}}$）→ 光滑阴影锐化（`6°/0.15m → 3°/0.035m`）。
   - 在 Frank-Wolfe 支撑交换旁引入数学对偶操作——**ADCG 二阶偶极子分裂判据**，通过二阶残差曲率精准识别并拆分合并的重叠双灯（如 `alchemist-overlap-C` 从 `2.89m` 降至 `6.1cm`）。
3. **Proxy-Jacobian + Native-Residual 缺陷修正（Inexact Gauss-Newton）**（[e42_defect_gn.py](../../mvp/e42_defect_gn.py)）
   - 在同一目标函数下，每步仅需 **1 次实时 Unity 原生渲染（3 相机，~40ms）** 提供零偏差残差 $r_{\text{native}}$，由 Material-Free 代理零渲染提供雅可比 $J_{\text{proxy}}$，配合标准 7 级 LM 阻尼与原生残差偶极子分裂，仅用 `30–240` 相机图（`1.5–16s`）即可锁定原生引擎真值固定点。

## E40 全量 24 用例原生 Unity Held-out 汇总

| 材质 & 对照基线 | `E_geo` 胜场 / 中位增益 | `E_rest` 胜场 / 中位增益 | `Raw` 胜场 / 中位增益 | 严重回归 | 中位 `d_max` | 全部门槛 |
|---|---|---|---|---:|---|:---:|
| **Material A vs C3** (n=12) | **11/12** (`+76.6%`) | **10/12** (`+86.7%`) | **12/12** (`+91.4%`) | **0** | `3.32m → 0.23m` | PASS |
| **Material A vs H1** (n=12) | **11/12** (`+58.3%`) | **11/12** (`+55.4%`) | **12/12** (`+76.3%`) | **0** | `2.86m → 0.23m` | PASS |
| **Material A vs AL7-3** (n=12) | **9/12** (`+75.0%`) | **9/12** (`+81.8%`) | **12/12** (`+83.2%`) | **0** | `3.22m → 0.23m` | PASS |
| **Material C vs C3** (n=12) | **11/12** (`+86.1%`) | **9/12** (`+82.0%`) | **12/12** (`+83.7%`) | **0** | `3.34m → 0.11m` | PASS |
| **Material C vs H1** (n=12) | **12/12** (`+84.9%`) | **10/12** (`+76.9%`) | **12/12** (`+85.7%`) | **0** | `3.30m → 0.11m` | PASS |

## 三路代理消融与风格化验证（[proxy-ablation.csv](proxy-ablation.csv) · [stylized-7light.csv](stylized-7light.csv)）

| 材质 | AutoLight 样条 (`r^3`) | Iter 2F 纯 PBR | **E42 Material-Free** |
|---|---:|---:|---:|
| URP Material A（Rel-L2 / Log-RMSE） | `0.5345 / 0.0277` | `0.0708 / 0.0215` | **`0.0703 / 0.0209`** |
| URP Material C（Rel-L2 / Log-RMSE） | `1.0071 / 0.2483` | `0.2904 / 0.0249` | **`0.2904 / 0.0248`** |
| 风格化 Toon + 蓝边缘光（Rel-L2 / Log-RMSE） | `0.0936 / 0.1261` | `0.2597 / 0.2567` | **`0.0577 / 0.0756`** |

- 端到端 7 灯硬分段风格化重建（[StylizedPointResponse.shader](../../Light/Assets/LightingMvp/Shaders/StylizedPointResponse.shader)）：`museum-spread` 实现 **`7/7 ≤ 6.5cm`（`6/7 ≤ 5cm`，`d_mean = 2.6cm`，耗时 `26.6s`）**。

![Held-out V3 原生 Unity 视觉对比](examples/e42-heldout-visuals.png)

## 归档文件索引

| 文件 | 说明 |
|---|---|
| [paired-24.csv](paired-24.csv) | 全部 24 用例与 E40 `C3 / H1 / AL7` 及 `E42-Iter3-PBR / E42-Iter4-MatFree` 逐项指标对照 |
| [physical-recovery.csv](physical-recovery.csv) | 24 用例逐项 `≤ 5cm & 5%`、`≤ 10cm`、`d_max / d_mean` 与原生渲染相机数统计 |
| [gates.json](gates.json) | 5 组 E40 准入门槛机器可读核验结果 |
| [solutions-iter4.json](solutions-iter4.json) | 24 组已过碰撞体检验的最终灯阵参数（可直接复拍评测） |
| [reproduce.md](reproduce.md) · [hashes.txt](hashes.txt) | 完整复现命令与归档文件 SHA-256 校验表 |
