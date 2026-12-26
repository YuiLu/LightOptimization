# E43-O · 未知灯数 $K$、彩色 RGB、可变衰减半径与实时 Forward+ 风格化着色器验证

**本轮实验将 E42-O 统一 Material-Free 逆向打光框架从固定 7 盏白光点光源（固定半径）完整推广至真实商业场景设定：未知灯数 $K$、每灯独立 RGB 颜色、可变 URP 衰减半径（每灯 7 DoF），并在真实 Unity URP Forward+ 硬三段卡通着色 + 青色 Fresnel 边缘光（Material `S`）上完成原生引擎闭环验证。三组真实基准全部实现严格未知 $K$ 精确命中（`3/3`），`23/24 (95.8%)` 单灯定位精度达到 `≤ 5 cm`，全部 `24/24` 盏灯自然合法（`0` 次碰撞体投影），未见新视角 `V3 / V4` 达到 `32.9–44.1 dB`。**

![E43-O Held-out V3 原生 Unity 视觉对比](examples/e43-visual-results.png)

## 核心方法扩展（[e43_host.py](../../mvp/e43_host.py) · [e43_solver.py](../../mvp/e43_solver.py)）

1. **每灯 7 DoF 参数化与 Group-Sparse RGB 全局凸反卷积**：
   - 将点光源推广为 $(x, y, z, R, G, B, r_{\text{range}})$，在 Stage 1 采用严格凸组稀疏 $\ell_{2,1}$ 惩罚（耦合每候选位置的 RGB 三通道）配合 2 轮 IRLS 重加权，从 256 空间池全局反演多色光源分布。
2. **尺度不变 MDL-ADCG 自动发现未知灯数 $K$**：
   - 采用 $\mathcal{J}_{\text{MDL}}(\mathcal{L}, K) = \log(\mathcal{L} + \epsilon_0) + \beta K$ 统一门控 Stage 1b 连续合并以及 Stage 2 的 Birth（$K \to K+1$）、Dipole Split（$K \to K+1$）、Prune（$K \to K-1$）与 Relocate（$K \to K$）离散操作，无需提前告知光源数量。
3. **7K-DoF Live Native Defect-GN（`E43RgbEval`）**：
   - 解析计算每灯 $(\log R, \log G, \log B)$ 雅可比列 + 批处理中心差分 $(x, y, z, \log r_{\text{range}})$ 代理雅可比（0 次 Unity 渲染），配合实时 Unity 3 相机原生残差（`45–66` 张相机图，`23–27s`）锁定原生引擎固定点。
4. **真实 Unity URP Forward+ 风格化材质（Material `S`）**：
   - 在临时托管工程中将 `BK_AlchemistHouse` 所有不透明子材质替换为支持 `_FORWARD_PLUS` 与 `LIGHT_LOOP_BEGIN` 的 `StylizedPointResponse.shader`（保留原纹理 `_BaseMap` 与 `_BaseColor`），重新采集原生 512 方向无阴影探针，Material-Free 代理自动学习出硬阶梯色阶（中位宽度 $\tau_r \approx 0.008$）。

## 三组真实基准原生 Unity Held-out 结果汇总（[results.csv](results.csv)）

> 所有训练阶段严格仅读取 Display-Only `V0 / T1 / T2` 渲染图；新视角 `V3 / V4` 仅用于最终盲测。

| 基准场景 | 材质/着色器 | 真值 $K$ | 估计 $K$ | `≤ 5cm` 达标 | 中位/最大定位误差 | RGB 余弦相似度 (相对误差) | 半径 MAE | Native-GN 相机数 / 耗时 | Held-out `V3` PSNR (`Raw`) | Held-out `V4` PSNR (`Raw`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `alchemist-real-rgb-k6` | URP PBR `A` | 6 | **6** | **6/6** | **`0.4 cm` / `1.0 cm`** | **`1.0000`** (`0.4%`) | **`0.03 m`** | `66` / `23.8s` | **`44.06 dB`** (`0.162`) | **`40.90 dB`** (`0.197`) |
| `alchemist-mar7th-k10` | URP Glossy `C` | 10 | **10** | **9/10** | **`0.8 cm` / `14.1 cm`** | **`0.9997`** (`4.6%`) | **`0.06 m`** | `45` / `26.8s` | **`32.90 dB`** (`1.109`) | **`41.40 dB`** (`0.173`) |
| `alchemist-stylized-k8` | 实时 Forward+ 风格化 `S` | 8 | **8** | **8/8** | **`0.9 cm` / `1.8 cm`** | **`1.0000`** (`0.2%`) | **`0.03 m`** | `60` / `23.1s` | **`39.12 dB`** (`0.055`) | **`39.81 dB`** (`0.062`) |

## 归档文件索引

| 文件 | 说明 |
|---|---|
| [results.csv](results.csv) | 3 组 E43 真实多色/变半径/未知 $K$/风格化基准逐项量化指标 |
| [benchmarks.json](benchmarks.json) | 3 组基准真值灯阵配置（含位置、RGB、可变半径） |
| [solutions-e43.json](solutions-e43.json) | 3 组最终原生 Defect-GN 恢复灯阵与全量指标记录 |
| [examples/e43-visual-results.png](examples/e43-visual-results.png) | 未见新视角 `V3` 原生 Unity 渲染对比（真值 vs E43 恢复 vs 5× 误差图） |
| [reproduce.md](reproduce.md) · [hashes.txt](hashes.txt) | 完整复现命令与归档文件 SHA-256 校验表 |
