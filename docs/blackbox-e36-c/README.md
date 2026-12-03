# E36-C · 稀疏候选恢复与观测诊断

复用 E35-C `86e5093` 的目标和位置顺序。Unity 2022.3.62f3c1、URP 14.0.12、D3D11、Forward+、448×256 线性 HDR、白色 Point。冻结 E31 L0 `96457d7`。物理通过要求一对一联合满足位置 ≤5 cm 和强度相对误差 ≤5%，由 Unity 保证灯位和强度合法。

记录 77 个实际原生恢复臂和 30 个实际采集的字典批次。单臂端到端时限 300 s，候选开发上限 90 s，60 s 单列告警。评估图和共享列各自记账。

## R 重拍与求解正确性

| 样本 | 正式复拍比较 | 冷启动异常 | 哈希变化 | 门槛 |
| --- | ---: | ---: | ---: | --- |
| alchemist256-3509 | 50/50 | 0 | 2 | 通过 |
| complex512-3301 | 50/50 | 0 | 2 | 通过 |
| museum256-3509 | 50/50 | 3 | 20 | 通过 |
| museum256-3541 | 50/50 | 0 | 11 | 通过 |
| room-oracle-3319 | 50/50 | 0 | 2 | 通过 |
| stage256-3433 | 46/50 | 3 | 20 | 阻断 |

每个样本包含无灯、8 个固定 OLAT 位置和完整多灯 Hard，第一次进程内三轮，另有两次独立 Unity 初始化。阈值为相对 Raw L2 ≤1e−5 且对冻结目标的 Log F 变化 ≤1e−10。Inside Stage 4 次超阈值，隔离复跑后同样有 4 次超阈值。该池的近邻阶梯和开发配对标为阻断。
可枚举小字典验证了 364 个有效三原子集合，Raw 残差和 Gram 形式最大误差为 5.5e-12。有界拟合覆盖零列、弱列、重复列与强度饱和。两组单视角、一组三视角的 S0 原生回归，选中 ID 和强度均一致。

[重拍逐列](dictionary-repeat.csv) · [全量字典哈希](dictionary-index.json) · [FP64 Gram](dictionary-grams.zip) · [原生帧样例](dictionary-native-samples.zip)

## A 自然近邻 Oracle 与字典可辨识性

| 固定近邻梯级 | 通过 / 完成 |
| --- | ---: |
| A0 S0 | 0/5 |
| A1 瓶颈一对一 + GT 强度 | 0/5 |
| A2 同位置 + Raw bounded NNLS | 0/5 |
| A3 同位置 + Signed-Log bounded 拟合 | 0/5 |

近邻阶梯最接近的末值来自 complex512-3337 的 A3，瓶颈位置误差为 5.63 cm，Hungarian 配对最大相对强度误差为 8.9%。结果把这些固定近邻起点的 L0 吸引域纳入失败归因。A1–A3 单列为诊断。
原生幅值-only 额外诊断触发数为 0。逐列替换的 Raw 分数使用完整的有界重拟合，Log 分数基于同一振幅作全分辨率映射。分差用同一 GT 重拍中最大目标波动复核，比率计算采用 1e−15 的数值下限。
每个池的原生 Hard 探针包含最近支撑、S0 与最多两个替换支撑。

[近邻阶梯与逐灯误差](near-support-oracle.csv) · [范数、谱与相关性](sparse-dictionary-audit.csv) · [S0 插入排名](atom-rank.csv) · [替换分差](support-swap-margin.csv)

## B 固定 K 非负稀疏求解

| 方法 | 自然拟合阶段近邻改善 | 严重回退 | 原生 Hard 改善 |
| --- | ---: | ---: | ---: |
| B1 | 0 | 2 | 1 |
| B2 | 0 | 3 | 0 |
| B3 | 0 | 3 | 0 |

按冻结规则选择 B1 作为开发验证臂。自然配对胜、负、平分别为 0、0、5。独立确认和 K2/K3 控制状态为 `not_triggered`。
默认选择器为 S0。B1 是穷举单次加入后重拟合，B2 和 B3 采用同一归一化稀疏投影结构，分别使用 Raw 与 Signed-Log。每个方法只交付一个完整灯阵。E35 HardTop8 为历史参照，另有同轮共享字典的配对数据。

| 方法 | 合成精确 Support | 真实 Hard 目标精确 Support |
| --- | ---: | ---: |
| B0 | 2/6 | 2/6 |
| B1 | 2/6 | 2/6 |
| B2 | 0/6 | 0/6 |
| B3 | 0/6 | 0/6 |

[真实及合成求解](sparse-solver-trials.csv) · [逐轮投影和更新](sparse-iteration-trace.csv) · [自然配对](natural-paired.csv) · [独立确认状态](independent-confirmation.csv)

## C 固定视角 2×2 与近扰动

| 场景 / 种子 | V11 | V31 | V13 | V33 |
| --- | ---: | ---: | ---: | ---: |
| alchemist256-3509 | 0 | 0 | 0 | 0 |
| museum256-3541 | 0 | 0 | 1 | 1 |
| room256-3319 | 0 | 0 | 0 | 0 |

Vij 中 i 是 Candidate 视角数，j 是 L0 视角数。三个视角共享 T0 原始帧、候选位置和 T0 OLAT 列。L0 初值与迭代在各视角的原尺度下等价归一至同一辐亮度单位，原 C3 GPU 核和 LM 代码沿用冻结版本。Room 第二个新增训练相机的初选与柜体碰撞，正式相机在选择或恢复前按几何预审重新登记。原留出相机独立评价。

精确位置 bounded NNLS 和 20 cm 近扰动共 10 个 L0 对照。Alchemist 近扰动的物理成功数为单视角 2、三视角 2。相机级与最坏 Raw、Log、Display NRMSE 以及共同相机帧预算检查点随表归档。

[因子对照](view-factorial.csv) · [视角可辨识性](view-observability.csv) · [相机预算检查点](view-checkpoints.csv) · [独立逐帧保真度](view-fidelity.csv)

## D 条件低成本双初值

正式对照的胜、负、平分别为 0、0、8，另有 1 组阻断。固定 U256 字典并比较其前 64 列和全池 S0 两个起点，每支 L0 上限 120 s。最低训练 Hard 选错有物理通过的支路次数为 0。
按净增和控制门槛，双初值基线本轮未达到保留条件。 [逐支路结果](dual-start-paired.csv)

## 复现与交接

沿用现有 Light 工程及 E34、E35 的固定场景依赖。Museum 与 Alchemist 使用 E35 已登记的静态 URP 材质适配。完整原始 OLAT 和暗帧放在本地 E36 工作目录，完整差分列另有无损压缩档。远端归档包含逐列 SHA、FP64 Gram、原生样例和抓取脚本。

~~~powershell
python mvp/blackbox_e36c.py all --unity <Unity.exe> --spec <E36-C_candidate_sparse_recovery_requirements.md>
~~~

开始回放时，盲包提供训练 RGB、L0 入参及 `l0-replay.json`。实际交付参数与 L0 规范化后的首帧参数分别保存为原生 float32 与 SHA。评估包保存 GT、留出目标和诊断起点。

[状态台账](manifest-status.csv) · [时延与图像预算](trial-budget.csv) · [失败归因](failure-ledger.csv) · [实际灯阵](actual-lamps.jsonl) · [优化盲包](optimizer-blind-handoff.zip) · [独立评估包](independent-evaluator.zip) · [验收和 SHA](manifest.json)
