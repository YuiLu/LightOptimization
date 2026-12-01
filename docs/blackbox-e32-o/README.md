# E32-O · Unity 原生 RGB 联合恢复与曲率审计

冻结参照：`96457d7a56842b6a8d0c1bdfe38dc11fab444c65`。全部在线试次以 Unity URP Native Hard RGB、Signed Log、Strict Collider 为准；Point 用 C3，Spot 方向用 C3-A。每次以 300 秒为墙钟上限，返回预算内真实训练 F 最低的合法灯阵。GT 与独立留出只用于离线评价。

## 门槛结果

| 实验 | 测量范围 | 结果 |
|---|---|---|
| O-R | 冻结输入、GPU FD 与四个成功控制 | `pass` |
| O-A | 两个独立 GT，13 个初值因素臂 | `pass`（2 通过、11 未达标、0 阻塞） |
| O-B | 12 个单视角 Point + 4 个三视角混合臂 | `pass`（10 通过、6 未达标、0 阻塞） |
| O-C2 | 6 个固定状态；不是完整恢复 | `pass` |
| O-C3 | 跨失败状态的等成本曲率门槛 | `not_triggered` |
| O-D | C 线真实 Candidate 输入副本 | `blocked` |

`O-A`/`O-B` 的门槛表示试次已完整测量；单次物理恢复另列。物理通过要求最大位置误差 ≤5 cm、强度误差 ≤5%，Spot 朝向/开放锥角 ≤3°，彩色最大 log 色比误差 ≤0.05。训练表为 √F（加权 Signed Log 误差）；留出为两个独立机位的 Signed Log NRMSE RMS。二者不参与物理门槛。

## O-R · 冻结回归

四个历史成功角色中，本轮匹配目标实际恢复 4/4。训练目标字节变化的角色：OR-OK20, OR-point-color-42D, OR-double-spot-color, OR-room-color-48D。历史字节不同的条目单列重拍目标，不称逐位复跑；同状态重复捕获、原生相机矩阵、映射 scale 和输入散列分别归档。E31 发布的 S/D 原始回执使用 CPU FD，E32-O 使用稳定 GPU Anchored FD + CPU Gram；历史回执是冻结输入对照，不与本轮合并为同配置样本。

| 试次 | 物理 | 训练 √F（初→末） | 独立留出（初→末） | 最大位置 cm | 最大方向 ° | 优化 s | 相机图 |
|---|---|---:|---:|---:|---:|---:|---:|
| OR-OK20-live | 通过 | 0.3571 → 0.00228 | 0.142 → 0.01113 | 0.10 | 0.00 | 17.9 | 1437 |
| OR-point-color-42D-live | 通过 | 0.377 → 2.619e-06 | 0.2431 → 9.018e-08 | 0.00 | 0.00 | 62.1 | 3675 |
| OR-double-spot-color-live | 通过 | 0.05451 → 0.0001224 | 0.2987 → 0.0007708 | 0.24 | 0.03 | 22.6 | 1701 |
| OR-room-color-48D-live | 通过 | 0.3174 → 4.87e-06 | 0.3278 → 1.503e-05 | 0.62 | 0.11 | 174.9 | 10419 |

## O-A · 初值因素

A0 是原 E31 组合扰动；A1 只改位置，A2 只改 Spot 方向，A3 只改 log 强度，A4 只改彩色 GT 色度，A5 改位置和方向，A6 再将强度/可调颜色设为标称/中性。A1–A6 未改动的分量仍从第一步开放。固定色的 A4 不适用。

| 试次 | 物理 | 训练 √F（初→末） | 独立留出（初→末） | 最大位置 cm | 最大方向 ° | 优化 s | 相机图 |
|---|---|---:|---:|---:|---:|---:|---:|
| OA-fixed-A0 | 未通过 | 0.2008 → 0.01889 | 0.3172 → 0.1848 | 7.65 | 4.60 | 37.8 | 4068 |
| OA-fixed-A1 | 未通过 | 0.1787 → 0.01639 | 0.2565 → 0.03974 | 8.15 | 2.79 | 47.4 | 4743 |
| OA-fixed-A2 | 未通过 | 0.0171 → 0.005752 | 0.1083 → 0.01548 | 5.77 | 1.77 | 23.9 | 2418 |
| OA-fixed-A3 | 未通过 | 0.1211 → 0.0148 | 0.1287 → 0.02043 | 6.17 | 1.93 | 23.4 | 2196 |
| OA-fixed-A5 | 未通过 | 0.1818 → 0.01896 | 0.2584 → 0.1849 | 6.05 | 4.69 | 40.8 | 4281 |
| OA-fixed-A6 | 未通过 | 0.2133 → 0.02037 | 0.2862 → 0.1862 | 7.34 | 4.25 | 30.0 | 3429 |
| OA-color-A0 | 未通过 | 0.2537 → 0.05589 | 0.2743 → 0.1627 | 51.90 | 12.24 | 33.0 | 2397 |
| OA-color-A1 | 未通过 | 0.1471 → 0.06185 | 0.286 → 0.2114 | 62.97 | 13.27 | 27.3 | 1803 |
| OA-color-A2 | 未通过 | 0.03022 → 0.006621 | 0.09576 → 0.01805 | 29.21 | 6.40 | 38.9 | 2430 |
| OA-color-A3 | 通过 | 0.2039 → 0.00498 | 0.2237 → 0.005011 | 3.18 | 0.42 | 34.2 | 2100 |
| OA-color-A4 | 通过 | 0.1547 → 0.001031 | 0.1837 → 0.002235 | 1.46 | 0.39 | 83.6 | 5127 |
| OA-color-A5 | 未通过 | 0.1479 → 0.06559 | 0.2579 → 0.2122 | 99.23 | 19.96 | 21.3 | 1506 |
| OA-color-A6 | 未通过 | 0.2919 → 0.05419 | 0.3905 → 0.1751 | 86.98 | 19.70 | 31.2 | 2118 |

物理恢复通过臂：fixed：无通过臂（0/6）；color：A3, A4（2/7）。
仅扰动 Spot 方向的 A2 也在两套 GT 上均未通过：位置从 GT 起步，最终最大偏移分别为 5.77 cm 和 29.21 cm。训练误差可以继续下降，而位置恢复变差；位置扰动不是组合失败的唯一条件。

同一 GT 内分别比较各臂。跨 GT 的结果差异同时包含场景照明状态与 seed，不归因于单一因素。[初值因素表](initial-factor.csv)保留逐臂最大/中位位置、方向、绝对 log 强度、色度，以及首个任意候选和首个 incumbent 达标记录。

## O-B · 恢复区

Point 为 Room / Complex 各一套独立的三盏灯 GT，两个方向种子、5/10/20 cm，训练只用冻结主机位 v0。混合灯阵使用 O-A 的两个独立 GT，复用合法扰动方向，分别取 5 cm/2° 与 20 cm/10°，三视角。全部使用标称强度／中性色起点，保持参数全开。

| 样本组 | 位置档 | 通过/完成 | Wilson 95% CI |
|---|---:|---:|---:|
| color / 3 view | 5 cm | 0/1 | [0%, 79%] |
| color / 3 view | 20 cm | 0/1 | [0%, 79%] |
| complex / 1 view | 5 cm | 2/2 | [34%, 100%] |
| complex / 1 view | 10 cm | 1/2 | [9%, 91%] |
| complex / 1 view | 20 cm | 1/2 | [9%, 91%] |
| fixed / 3 view | 5 cm | 0/1 | [0%, 79%] |
| fixed / 3 view | 20 cm | 0/1 | [0%, 79%] |
| room / 1 view | 5 cm | 2/2 | [34%, 100%] |
| room / 1 view | 10 cm | 2/2 | [34%, 100%] |
| room / 1 view | 20 cm | 2/2 | [34%, 100%] |

单视角 Point 通过 10/12（room 6/6, complex 4/6）；三视角混合通过 0/4。不同灯型、扰动和目标的通过率分别报告。

本轮未建立可支持 ≥80% 整套恢复率的可靠区间。历史 E31 的 envelope 12 例和 confirm 8 例在[恢复区台账](recovery-envelope.csv)按各自 GT、目标散列、扰动和视角分开，未与人工单视角 Point 混估。离线区分最近邻距离、同类型位置 Hungarian 指派、位置/方向联合门槛覆盖和优化输出。

## O-C · 原生曲率与直接试探

C2 使用 E31 末态，各测完整 H1 与 C3(-A) Gram 和 g。扫描用共同初始信任域单位， 0.25/0.5/1 倍步长；只有真实位移对称且两端合法才计算中心曲率。这里 F 写成 ½‖r‖²，对应表中 `*_half`；因此曲率可直接与 `dᵀJᵀJd` 对照。Classroom L6 保留历史 Off 目标作为隔离视角冲突对照，其他五例用 Hard。

| 固定状态 | 起始 ½‖r‖² | H1/C3 g 余弦 | 两尺度负中心差分方向数 | 最佳下降：模型 / 等成本直接 | 诊断图数（模型/中心 + 扫描） |
|---|---:|---:|---:|---:|---:|
| OC-high-complex | 0.04464 | 0.709 | 0 | -0.002511 / 0.00485 | 432 + 210 |
| OC-low-complex | 1.23e-06 | 0.491 | 2 | 8.7e-07 / -1.204e-06 | 600 + 207 |
| OC-independent-fixed | 0.001113 | 0.720 | 3 | 3.298e-06 / 5.222e-06 | 432 + 213 |
| OC-classroom-L6-off | 0.009648 | 0.727 | 0 | -2.179e-05 / -4.091e-05 | 72 + 216 |
| OC-success-double-spot | 7.096e-09 | 0.855 | 0 | -1.098e-08 / -3.547e-08 | 216 + 216 |
| OC-success-room-mixed | 1.101e-11 | 0.977 | 0 | -2.856e-11 / -5.919e-09 | 600 + 216 |

同时通过两个尺度、噪声下限与等相机成本比较的失败状态：1/4（OC-low-complex）。C3 在线状态：`not_triggered`。负中心差分、合法下降端点和超过直接试探是独立证据；硬阴影处的有限差分不等同于经典 Hessian 特征值；跨尺度信号也不等同于异次端点复拍。

## O-D · 真实 Candidate 回放

`blocked`：本地与远端两条分支均未找到可核验的 E32-C 实际候选灯阵、主相机、训练目标、合法域和冻结后端回执。Point 主机位使用冻结 E31 v0；与 C 实际机位是否一致尚无法核验。O-A 的标称起点单列。

## 成本与证据

原生恢复批次（含匹配重拍）记录 37 个完整试次，合计 92,710 张在线相机图、21.1 分钟优化时间；单次中位 27.3 秒。原生进程墙钟、审计图、验收复拍与固定状态前缀成本分列在 [timing.csv](timing.csv)、[curvature-states.csv](curvature-states.csv)。

首批单视角 Point 作业在进入优化前被布局校验拦截。修正后以原目标、原 seed 和原灯阵重跑；零优化预检单独归档，没有计作物理失败。

[清单与输入散列](manifest.json) · [全部恢复试次](trials.csv) · [预算检查点](checkpoints.csv) · [重复捕获](input-repeat.csv) · [曲率扫描](curvature-scan.csv) · [模型审计](model-audit.csv) · [单灯原生响应](lamp-response.csv) · [门槛](gates.json)

- [OR-room-color-48D-live：训练/独立留出，GT/初值/返回灯阵](figures/OR-room-color-48D-live.png)
- [OR-double-spot-color-live：训练/独立留出，GT/初值/返回灯阵](figures/OR-double-spot-color-live.png)
- [OA-fixed-A0：训练/独立留出，GT/初值/返回灯阵](figures/OA-fixed-A0.png)
- [OA-fixed-A5：训练/独立留出，GT/初值/返回灯阵](figures/OA-fixed-A5.png)
- [OA-color-A0：训练/独立留出，GT/初值/返回灯阵](figures/OA-color-A0.png)
- [OA-color-A5：训练/独立留出，GT/初值/返回灯阵](figures/OA-color-A5.png)
- [OB-point-room-32011-10：训练/独立留出，GT/初值/返回灯阵](figures/OB-point-room-32011-10.png)
- [OB-point-complex-32011-10：训练/独立留出，GT/初值/返回灯阵](figures/OB-point-complex-32011-10.png)
- [OB-mixed-fixed-05：训练/独立留出，GT/初值/返回灯阵](figures/OB-mixed-fixed-05.png)
- [OB-mixed-color-05：训练/独立留出，GT/初值/返回灯阵](figures/OB-mixed-color-05.png)

复验：在仓库根目录运行 `python mvp/blackbox_e32_o.py --project tmp/e32-o/repro-project --output tmp/e32-o/repro --unity <Unity.exe>`，然后运行 `python mvp/blackbox_e32_o_report.py --output tmp/e32-o/repro --dest tmp/e32-o/repro-report --archive`。原生 Assets 和历史冻结目标来自归档。控制和标定的全部 native receipt、逐查询数值台账、关键原生图以及新训练 RGB 随报告归档；逐步截图、缓存和完整高分辨率 HDR 不入库。

Classroom 纹理补件为 Christophe Seux 的 Classroom 样例（CC0，[来源](https://www.blender.org/download/demo-files/#classroom)）。补件字节与 E31 冻结 SHA-256 一致，仅用于恢复历史 Classroom L6 Off 场景。
