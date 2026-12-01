# E31 原生灯光恢复批量实验

使用 E30 冻结基线 0480fba，环境为 Unity 2022.3.62f3c1、URP 14.0.12 和 RTX 4070 Ti SUPER。计划登记 597 条，已有 561 份通过台账核验的原生回执。历史索引包含 412 条 E30 回执，其中 249 条在本轮作为历史证据引用。

主恢复臂计入真实优化墙钟。冻结目标、预热、审计和最终复拍各有台账。图数和时间检查点取已到达阈值以内最低的合法完整训练 F，未到达记为 unreached。

## 执行覆盖

| 阶段 | 通过 | 未达到物理门槛 | 固定诊断 | 同法复用 | 其余 |
|---|---:|---:|---:|---:|---:|
| S-long | 6 | 16 | 0 | 0 | 0 |
| S-cma | 2 | 10 | 0 | 0 | 0 |
| S-stop | 0 | 8 | 0 | 0 | 0 |
| A-dynamic | 4 | 4 | 0 | 0 | 0 |
| A-fixed | 0 | 0 | 105 | 0 | 0 |
| A-snapshot | 6 | 6 | 0 | 0 | 0 |
| A-order | 14 | 34 | 0 | 0 | 0 |
| B-fixed | 0 | 0 | 12 | 0 | 0 |
| B-online | 5 | 4 | 0 | 0 | 0 |
| B-independent | 0 | 4 | 0 | 0 | 0 |
| B-combined | 0 | 4 | 0 | 0 | 0 |
| C-off | 2 | 6 | 0 | 0 | 0 |
| C-local-audit | 0 | 0 | 12 | 0 | 0 |
| C-branch | 6 | 18 | 0 | 0 | 0 |
| C-ladder | 0 | 24 | 0 | 0 | 0 |
| C-joint | 1 | 3 | 0 | 16 | 0 |
| C-oracle-spot | 3 | 5 | 0 | 0 | 0 |
| C-off-view | 3 | 5 | 0 | 0 | 0 |
| C-independent-cma | 0 | 12 | 0 | 0 | 0 |
| D-envelope | 0 | 12 | 0 | 12 | 0 |
| D-confirm | 3 | 5 | 0 | 8 | 0 |
| D-point | 4 | 0 | 0 | 0 | 0 |
| U5-online | 2 | 6 | 0 | 0 | 0 |
| U5-branches | 17 | 11 | 0 | 0 | 0 |
| U6-cache | 11 | 1 | 0 | 0 | 0 |
| U7-visual | 1 | 0 | 0 | 0 | 0 |
| G1-timing | 18 | 6 | 0 | 0 | 0 |
| G1-coordinate | 0 | 0 | 4 | 0 | 0 |
| U8-parity | 0 | 0 | 6 | 0 | 0 |
| U8-timing | 6 | 6 | 0 | 0 | 0 |
| U1-replay | 0 | 12 | 0 | 0 | 0 |
| G2-switch | 0 | 6 | 0 | 0 | 0 |
| G2-method | 4 | 0 | 0 | 0 | 0 |
| A-fresh-hot | 1 | 1 | 0 | 0 | 0 |
| A-fresh-cold | 10 | 2 | 0 | 0 | 0 |
| U6-positive | 2 | 0 | 0 | 0 | 0 |
| G1-B2-numeric | 0 | 0 | 4 | 0 | 0 |
| G1-fixed-work | 0 | 0 | 24 | 0 | 0 |
| A-fixed-snapshots | 0 | 0 | 20 | 0 | 0 |
| U5-branch-audit | 0 | 0 | 4 | 0 | 0 |
| U5-cost-restart | 6 | 2 | 0 | 0 | 0 |

## 长预算和历史对照

| 起点 | 图类型 | 相机图 | 优化秒 | 停止 | 物理通过 |
|---|---|---:|---:|---|---|
| complex-mix-p1 | L0 | 3282 | 62.58 | no_decreasing_step | 否 |
| complex-mix-p1 | L2 | 3069 | 58.41 | no_decreasing_step | 否 |
| complex-mix-p1 | L0.5 | 3492 | 66.69 | no_decreasing_step | 否 |
| complex-mix-p2 | L0 | 6849 | 130.81 | no_decreasing_step | 否 |
| complex-mix-p2 | L2 | 11328 | 216.33 | no_decreasing_step | 是 |
| complex-mix-p2 | L0.5 | 3873 | 73.69 | no_decreasing_step | 否 |
| complex-mix-C-p1 | L0 | 4536 | 95.27 | no_decreasing_step | 否 |
| complex-mix-C-p1 | L2 | 3039 | 63.38 | no_decreasing_step | 否 |
| complex-mix-C-p1 | L0.5 | 4836 | 101.40 | no_decreasing_step | 否 |
| complex-mix-C-p2 | L0 | 7458 | 155.31 | no_decreasing_step | 否 |
| complex-mix-C-p2 | L2 | 5661 | 118.32 | no_decreasing_step | 否 |
| complex-mix-C-p2 | L0.5 | 7743 | 162.31 | no_decreasing_step | 是 |
| complex-double-C-p2 | L0 | 1806 | 35.32 | no_decreasing_step | 是 |
| complex-double-C-p2 | L2 | 3405 | 66.84 | no_decreasing_step | 是 |
| complex-double-C-p2 | L0.5 | 5496 | 107.27 | no_decreasing_step | 否 |
| complex-S3-C-L2-p1 | L0 | 705 | 13.44 | no_decreasing_step | 是 |
| complex-S3-C-L2-p1 | L2 | 477 | 9.26 | no_decreasing_step | 是 |
| complex-S3-C-L2-p1 | L0.5 | 249 | 4.84 | no_decreasing_step | 否 |
| independent-fixed-p1 | L0 | 2769 | 53.03 | no_decreasing_step | 否 |
| independent-fixed-p2 | L0 | 4086 | 78.28 | no_decreasing_step | 否 |
| independent-color-p1 | L0 | 5427 | 113.37 | no_decreasing_step | 否 |
| independent-color-p2 | L0 | 4461 | 93.25 | no_decreasing_step | 否 |

原混合起点中通过的单一坐标长跑如下。

- complex-mix-p2 L2 在第 10,245 图达到物理门槛，首次达标耗时 195.7 秒。最终最大位置误差 0.159 cm。
- complex-mix-C-p2 L0.5 在第 5,349 图达到物理门槛，首次达标耗时 112.2 秒。最终最大位置误差 0.948 cm。

原起点固定种子 CMA→LM共有 2/12 个实测试次物理达标。

独立起点固定种子 CMA→LM共有 0/12 个实测试次物理达标。

停止规则和一次同坐标重建共有 0/8 个实测试次物理达标。

## 机制与独立验证

独立确认前锁定的方法是 L0。成功控制、独立收益和历史起点对照见 [选择回执](locked-selection.json)。

B1 物理步等价检查通过 12/12 个状态。B2 的旧独立起点新增通过数为 0。

共有 24 对使用同一真实前缀的图类型比较。切换比原图冷重启多恢复 4 个，退化 0 个。长预算和图数对照的明细见 [配对结果](paired-trials.csv)。

D3 设计门槛通过。已计量 20/20 个独立冷启动。20 cm 固定颜色档的达标结果来自 2 套 GT，彩色确认集中达标的新 GT 有 1 套。明细见 [恢复范围统计](initialization-envelope-summary.csv)。

下一阶段可在固定灯数下小规模评估 Candidate 初值质量，主对照采用球面 C3-A 和 300 秒 Research。旧独立 GT 的 D1 起点保留为恢复范围的反例。

在线缓存累计复用了 16 个模型中的 356 列。原生台账同时记录了无复用的回退、探测费用与物理结果。见 [HDR 响应复用](response-cache.csv)。

## 计时

CPU/GPU 配对的耗时差仅汇总了实际相机成本及完整模型数相同的重复。不同轨迹仍保留在逐次计时和配对表中。见 [配对计时](gpu-timing-summary.csv)。

## 断点回放

同进程图切换有 2/2 对逐位一致。跨进程图切换有 2/2 对超出预注册数值容差。保存了逐查询首次分歧、固定灯阵像素差和状态文件散列。见 [断点回放](checkpoint-replay.csv)。

## 复验

在仓库根目录用 Python 3.12 执行以下命令，先冻结计划和独立灯阵，再从隔离 Unity 项目运行。

    python mvp/blackbox_e31.py plan
    python mvp/blackbox_e31.py capture --sync --revision r3
    python mvp/blackbox_e31.py pipeline --revision r3
    python mvp/blackbox_e31_report.py verify

各臂的实际执行版本见 [执行版本](execution-revisions.json)。需要复现某一旧版本时，使用对应的 native-source ZIP 和源文件清单。

执行清单与缺口见 [试次状态](manifest-status.csv) 和 [E30 缺口核对](e30-gap-ledger.csv)。归档、继承目标和原生回执由 [证据索引](evidence-index.json) 关联。
