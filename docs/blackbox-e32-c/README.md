# E32-C Candidate MVP

完成 24 个配对主试次与 12 个独立诊断试次。4 个 Unity 原生目标来自 Room 与 Complex，灯数为 2 或 3。
通过门槛为每盏 Point 位置误差 ≤5 cm，强度相对误差 ≤5%，并满足一对一联合匹配。最长主试次 85.28 秒，总原生相机图数 16,107。

## 固定 L0 实际恢复

| 臂 | 恢复 | Wilson 95% CI | 初始训练 F 中位数 | 初始最大位置误差中位数 cm | 最终 held Signed Log NRMSE 中位数 | 候选阶段中位数 s | 总耗时中位数 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C0 | 1/8 | 2.2%–47.1% | 1.04 | 413.8 | 0.6601 | 0.11 | 6.26 |
| C1 | 4/8 | 21.5%–78.5% | 0.1769 | 135.2 | 0.03159 | 4.99 | 8.21 |
| C2 | 4/8 | 21.5%–78.5% | 0.1504 | 129.5 | 0.08801 | 4.94 | 11.39 |

| 目标 | C0 | C1 | C2 |
| --- | ---: | ---: | ---: |
| room-near2 | 1/2 | 2/2 | 2/2 |
| complex-free2 | 0/2 | 1/2 | 1/2 |
| room-free3 | 0/2 | 1/2 | 0/2 |
| complex-near3 | 0/2 | 0/2 | 1/2 |

C0→C1 由失败转通过 3/8，由通过转失败 0/8。C1→C2 相应为 1/8 和 1/8。Wilson 区间按试次汇总，同一 GT 的两个 seed 存在依赖，结论限于四个已测试目标。

## 候选覆盖与技术选型

| 池 | M | 20 cm 灯位召回 | 60 cm 灯位召回 | 60 cm 全灯阵一对一覆盖 |
| --- | ---: | ---: | ---: | ---: |
| U | 32 | 1/20 | 3/20 | 0/8 |
| U | 64 | 1/20 | 6/20 | 0/8 |
| U | 128 | 1/20 | 11/20 | 1/8 |
| G | 32 | 0/20 | 3/20 | 0/8 |
| G | 64 | 0/20 | 4/20 | 0/8 |
| G | 128 | 0/20 | 6/20 | 1/8 |

MVP 默认采用 C1。C1 使用均匀合法池和 Hard OLAT 字典，工程上只需全局合法域与原生渲染。C2 增加共面 Mesh 预处理，保留为几何对照。C1 和 C2 的初始真实 F 分别在 8/8 和 8/8 的配对中低于 C0。M=64 时 U/G 的 60 cm 全灯阵覆盖分别是 0/8 和 0/8。

候选字典以 Raw HDR 的增量相加，以训练目标能量固定逐视角权重。筛 U/G 候选时按非负归一化相关选位置，每次插入后联合求解有界 NNLS，最终完整 Hard 复拍。L0 联合优化 XYZ 与 logI。
分阶段位置提议和响应拟合借鉴了点灯定位的搜索组织。现有 Unity 任意材质输入直接使用原生最终 RGB。LightOpt 的实时减灯机制和视角无关伴随光追需要不同的照明观测与渲染入口。 [Intensity Distance Fields](https://grail.cs.washington.edu/projects/lightlocalization/) · [LightOpt](https://doi.org/10.1145/3799902.3811072) · [Adjoint Light Tracing](https://arxiv.org/abs/2310.02043)

[Recall–radius](recall-radius.svg) · [Recall–pool-size](recall-pool-size.svg) · [几何和合法域审计](geometry-audit.csv)

## 渲染、oracle 和恢复区

独立进程 exact-GT 复拍按 E31 的每视角相对平方误差门槛 1e-12 校验。Raw 与 Signed Log 的最大跨进程差异为 2.09e-15。Unity 2022.3.62f3c1、URP 14.0.12、D3D11 与 RTX 4070 Ti SUPER，448×256 float32 线性 HDR，实际离屏相机关闭后处理和 TAA。
Hard／Off 在双视角汇总的 top-1 分别为 6/6 和 6/6。正式训练视角 0 分别为 6/6 和 5/6。合成增量相对 L2 的最大值分别为 5.28% 和 6.75e-08。逐视角可见灯和 atlas 页表记录在 OLAT 审计中，Hard 原生复拍决定真实 F。

瓶颈匹配 oracle 恢复 2/4，近 GT 注入 oracle 恢复 4/4。前者从 U64 取互异点并使用标称强度，后者替换 K 个池尾候选后执行相同盲筛。
对照 room-free3 seed 1109 的 C1，单视角物理恢复为 0/1，三视角为 1/1。视角 4 同时保留为两个臂的 held-out。单视角报告聚合视角 3/4，三视角报告单列视角 4。视角数同时影响字典筛选与 L0，单个对照只能观察完整流程的变化。
三个 LM-only 诊断中物理恢复 0/3，均达到各自的求解停止条件。七灯扩展条件包含 U 或 G 在 60 cm 内至少 4/8 全灯阵覆盖，本轮实测分别为 0/8 和 0/8。
原生 shortlist 诊断执行 0 个臂。预注册触发检查使用每场景三组双视角排序。Spot 方向提议在单独测试中得到 6 条原生响应，最大响应方向索引为 1。
5/10/20/30/60 cm 仅用于覆盖与初值分档。E31 联合扰动和独立验证合计 3/20，本轮按初值位置、logI、训练 F、弱灯响应和视角数分组。样本不足以标定高恢复率区间。

## 完整性与复现

| 验收项 | 状态 |
| --- | --- |
| C_R | `completed_pass` |
| C_P | `completed_pass` |
| C_S | `completed_pass` |
| C_M1 | `completed_pass` |
| C_M2 | `completed_pass` |
| C_M3 | `completed_pass` |
| C_M4 | `completed_pass` |
| development | `completed_pass` |
| all_24_native | `completed_pass` |
| exact_GT_cross_process | `completed_pass` |
| oracle | `completed_pass` |
| LM_only | `completed_pass` |
| multiview | `completed_pass` |
| spot_direction_feasibility | `completed_pass` |
| conditional_color | `not_triggered` |
| conditional_mixed_point_spot | `not_triggered` |
| conditional_native_shortlist | `not_triggered` |
| conditional_seven_point | `not_triggered` |

每个主臂的 300 秒包括原生 warm-up、候选生成、几何、字典、匹配、Hard 初值复拍和一次 L0。三条 LM-only 按预注册主臂的初值哈希回放，300 秒从 LM 入口计。实际墙时、图数节点、未达到的检查点与最低合法完整 F 字段见原生日志。最先达到物理门槛的状态通过离线匹配得出。
正式 `blind` 目录含训练 HDR 和必要运行元数据。独立 `evaluator` 工作流持有 GT、留出帧和误差，在完成盲运行后复拍初值与最终状态。离线指标与失败快照用于审阅。
归档保留最初冻结的配置、实际运行的 driver 和复现入口。正式运行前校正了跨进程复拍比较，按需求采用 E31 的 1e-12 数值容差，冻结算法、GT、池、筛选规则和 L0 保持同一哈希。
每个场景 collider 审计记录未直接挂 collider 的 MeshRenderer。合法性使用全局包围盒和活动 collider 的 6 cm 排斥球。固定的两个场景和已知灯数限制了结果的外推范围。

- [主试次、预注册、环境和证据索引](manifest.json)
- [试次](trials.csv) · [配对](paired.csv) · [池](pool.csv) · [覆盖](coverage.csv) · [逐灯初值与结果](selection.csv)
- [响应审计](olat-audit.csv) · [排序](olat-rank.csv) · [计时](timing.csv) · [检查点](checkpoints.csv)
- [初始灯阵接口](initial-rigs.jsonl) · [经验恢复区](recovery-envelope.csv) · [失败归因账本](failure-ledger.csv)
- [冻结输入和原生 HDR](frozen-inputs.zip) · [原生台账和完整灯阵](native-evidence.zip)
- [room-near2](case-room-near2.png) · [complex-free2](case-complex-free2.png) · [room-free3](case-room-free3.png) · [complex-near3](case-complex-near3.png) · [room-free3-multi](case-room-free3-multi.png)

使用隔离的 Unity 项目和原生 D3D11。复制 `Light` 的源码到独立目录，`restore` 校验并写入缺失的冻结资产及项目配置。对需替换的项目配置，先从独立副本备份原文件，再使用归档 `frozen-inputs.zip` 中的 `unity-project/` 版本。执行器需要 Python、NumPy，报告绘图需要 Pillow。新工作目录开展 `formal` 时需提供原始需求文件。

```powershell
python mvp/blackbox_e32c.py restore --project <isolated-Unity-project>
python mvp/blackbox_e32c.py formal --project <isolated-Unity-project> --unity <Unity.exe> --requirements <E32-C_candidate_requirements.md>
python mvp/blackbox_e32c_report.py --project <isolated-Unity-project>
```
