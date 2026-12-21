# E37-O：Optimization–Candidate 交叉验证（部分交付，P0-R 阻断）

> **P0-R 后续：** [灯槽漂移修复与兼容性复验](p0-r-repair/README.md)。本页下方保留首轮未对齐基线的原始结论和证据；修复后的对照另存，不回写首轮结果。

**结论：原生七灯 GT 复拍通过；Point 后端的严格等价验收未通过，主矩阵没有启动。** 在相同的 O0 编译产物上重跑，两个困难初值也出现首帧、首个模型及后续轨迹差异。现有对照不能把差异归因于 O1；不能登记 alias，也不升级默认算法。本报告不把输入验证、原有成功复现或图像误差下降算作 E37 主实验的新增恢复。

## P0-R：复拍和求解兼容性是两道不同的门槛

- 隔离工程使用冻结 E36-C 的 Room/Complex 七白色 Point 目标、线性 HDR RGB、Hard、Signed Log、V0 拟合和 V3/V4 独立留出。Unity 2022.3.62f3c1、URP 14.0.12、D3D11，实际复拍设备为 GTX 1060 6GB。源场景、相机、渲染器、URP、阴影与 GI 参数见各原生 `scene.json`。没有修改工作树中用户的两处 `ProjectSettings` 改动。发布清单中的 Graphics/Quality 设置文件与隔离工程的序列化文件并非同一字节；只对实测的相机/管线与复拍指标作判断，不宣称整个 Unity 项目逐字节重建。
- Exact GT：48/48 比较在 Raw 相对 L2 ≤ `1e-5`、Log F 差 ≤ `1e-10` 内。最大分别为 `5.79e-8`、`1.84e-15`；18/18 同进程逐位一致，归档目标和跨进程比较为数值一致，不是逐位一致。[复拍台账](repeat-audit.csv)
- Point O0 使用 E36-C 的实际 `E32Candidate.RunArm/Refine → ImageJacobianLm.RunTrust`，Runtime L0 源码与 `96457d7` 一致；O1 在**同一 Candidate 渲染/坐标适配器**上运行 `157f026` 的 E36 Runtime，active set、JD、低秩、rescue、额外 fallback 均关闭。本试验隔离 Runtime，不等于验证 E36-O 原 E27/E31 编辑器入口或 Spot C3-A。
- 两套均用 XYZ + logI、Collider 合法域、GPU C3 阴影关闭位置差分、CPU Gram/gradient、Lamp-scaled Dense LM、Hard 原生验收。位置/对数强度名义 FD 步分别 `0.02 m`/`0.04`，初始半径 `0.24 m`/`0.28`，最大半径 `0.70 m`/`0.75`，初始阻尼 `0.002`；逐列 stencil/实际步长和逐提案半径、裁剪、ρ 见 [原生回执](native-receipts.zip)。在线 `lm-only` 上限 300 秒，未将离线 GT 或留出帧传给优化器。数值比较用 `abs(a-b) ≤ 1e-10 + 1e-6 × max(abs(a),abs(b))`；另要求首帧和 Jacobian 列字节等证据一致，该门槛未事后调整。
- O0/O1 严格验收 **0/4**。4/4 目标与输入灯阵哈希、规范化首个 float32 灯阵、首个 F 数值、FD stencil/步长一致；4/4 首帧与 Jacobian 列哈希不同，Gram 也未过预登记逐元素门槛。首个 F 最大绝对差约 `1.52e-10`，四组停止原因一致；两个困难起点的模型/接受步数与最终灯阵不一致。差异在首次接受步之前已经出现。 [后端对账](baseline-parity.csv)
- 同一 O0 重新独立启动：Runtime 和 Editor 两个 DLL 哈希均与首轮 O0 相同；两组 E32-C 历史成功输入严格一致，两组 E36-C 历史失败输入再次出现首帧与 Jacobian 差异。Room/Complex 困难输入的首 Gram 最大绝对差分别 `1.50e-7`、`3.96e-7`。这说明**跨进程的原生输入波动与轨迹分离不需要换求解器就会出现**，并不说明已定位波动根因或两后端必然等价。 [同后端重复](same-backend-parity.csv)

## 实测物理与图像结果（仅 P0-R Point，不是主矩阵）

| 初值 | O0 / O1 / 同构建 O0 重复 | O0 训练 F：初始 → 终态 | O0 最坏留出 Raw NRMSE：初始 → 终态 | O0 终态瓶颈灯位误差 |
|---|---|---:|---:|---:|
| E32-C Room `room-near2-1109-C1` | 恢复 / 恢复 / 恢复 | 0.1910 → 3.47e-13 | 0.9069 → 3.85e-6 | <0.001 cm |
| E32-C Complex `complex-free2-1109-C1` | 恢复 / 恢复 / 恢复 | 0.01346 → 2.56e-5 | 1.139 → 0.02540 | 0.583 cm |
| E36-C Room `room256-3319-A0` | 未达标 / 未达标 / 未达标 | 0.01759 → 0.001072 | 0.5802 → 0.1984 | 203.3 cm |
| E36-C Complex `complex512-3337-A0` | 未达标 / 未达标 / 未达标 | 0.08999 → 0.006175 | 0.9817 → 0.5315 | 423.3 cm |

- 物理主门槛是同类型一对一联合满足位置 ≤5 cm 且相对强度误差 ≤5%；严格档 ≤0.5 cm/≤1%。逐灯诊断误差使用先最小瓶颈、再最小总距离的匹配，独立求最大可行联合匹配数。结果表同时保留 incumbent 首次物理达标、严格档、训练 F 和 `sqrt(F)`。没有初始就通过主门槛的样本，保持率不适用。
- O0/O1 均为 **2/4 完整物理恢复、2/4 损失下降但未恢复、0/4 Unity 运行失败**。配对 0 胜、0 负、4 平，净新增 0；重复只用于对账，不增加独立灯阵数。不把这个小样本当作通过 O0/O1 兼容性或优化方法的证据。
- 合计 12 个已完成在线对照（含 4 个同构建重复）：优化 141.77 s，16,749 张 LM 图，含设立和首评 16,785 张。全部在 60 秒前按原停止条件返回，没有耗尽 300 秒；60/120/300 秒的表项区分“未到达”和终态延续值。GT 复拍另有 54 图，端点训练/留出复拍另有 144 图，后者原生采集合计 2.45 s（不含场景与进程启动）。原生返回仅据合法训练 Hard F；留出和物理判据只在离线用于评分。
- [物理误差](physical-errors.csv) · [试次](paired-trials.csv) · [预算检查点](budget-checkpoints.csv) · [耗时](timing.csv) · [逐视角 Raw / Log / Display](endpoint-images.csv)

![Room 3319：冻结 GT、原生初值和终态；列为训练 V0 及留出 V3/V4](room-3319-gt-initial-final.png)

该代表例说明训练误差下降不等于物理恢复：训练 `sqrt(F)` 约 0.0327，位置仍错约 2 m，独立留出最坏 Raw NRMSE 约 0.198。它不是“现有观测下近似等价”的证据。

## P0-A 的离线候选核对

只读取 E36-C 的 4 个历史自然池和实际 S0 输出，没有用 oracle 注入位置代替任一自然池。冻结档案哈希、GT 哈希、池位置、ID、原生 S0、N2/N4 诊断输入与逐灯距离均可回查。

| 自然池 | N2 最小一对一覆盖瓶颈 | N3/N4 S0 位置瓶颈 |
|---|---:|---:|
| Room U256 `3319` | 54.68 cm | 280.71 cm |
| Complex U512 `3301` | 49.10 cm | 514.35 cm |
| Complex U512 `3337` | 52.98 cm | 454.96 cm |
| Complex U512 `3359` | 58.44 cm | 531.14 cm |

四个历史起点属两个场景、两个固定七灯 GT，不能把同 GT 的 seed 计成独立灯阵。N2 的离线覆盖已明显优于 S0，但仍远于 10 cm；没有配对连续恢复数据，不能从这个差值单独断言选择器、优化器或光度初值哪个是主瓶颈。[覆盖与匹配](initial-support.csv) · [历史起点](historical-starts.json)

## 尚未执行及下一步

1. **P0-R 未完成**。先用冻结输入隔离非 GT 中心的 Hard/Off 帧及 shadow atlas/排序状态，做同构建的固定状态复拍与两 Runtime 同输入模型对照；不能用缓存目标替代在线原生真实验收。保留 O0/O1 配对，不登记 alias。Spot C3-A 原入口及至少两组历史控制仍未运行。Inside Stage 3433 保持 `blocked`，不替 seed。
2. **P0-A 60 个在线计划臂均 `blocked`**，并非 0/60 物理失败。Room 补充 seed 3301/3337 已预选；实际无注入 U256 池和 S0 未原生冻结，N1/N5 合法扰动也未冻结。附件同时要求 R 优先和两个 Room 池在任何新优化结果前冻结；本交付只在 R 中产生控制结果、未生成晚到的主矩阵输入。正式后续应明确采集/冻结顺序，不能把晚冻结结果回填为本轮预注册。10 cm 的条件阶梯没有有效触发数据。
3. **P0-B、P0-C、P1 `blocked`**。未出具 SVD、block coupling、原生弱方向、停滞续跑或新视角配对结果。没有证据可以在“连续求解”“观测不足”“候选组合”之间做总的优先级决策。新视角实验不要重算已有 Room 3319 S0 比较；选独立名册的近邻+候选起点，V3/V4 仍专用于留出。
4. **晋级和独立确认未触发。** 未改默认求解器；暂无新机制收益可复验。

## 复现与校验

在 `blackbox` 仓库根运行。需能访问 Git 冻结引用、现有 Unity 2022.3.62f3c1、Python（NumPy、SciPy、Pillow）和带原生场景/材质与锁定包的隔离资产副本（例如 E36-O 的 `tmp/e36-o/project`）。不改写当前 Unity 工程。`point_parity.py` 返回 2 代表兼容验收未过，而非 Unity 崩溃。

```powershell
git fetch origin main
py -3 mvp/test_blackbox_e37_o.py
py -3 mvp/blackbox_e37_o_support.py tmp/e37-o/historical
py -3 mvp/blackbox_e37_o_preflight.py --spec <E37-design.md> --asset-project tmp/e36-o/project
py -3 mvp/blackbox_e37_o_point_parity.py
py -3 mvp/blackbox_e37_o_point_parity.py --o0-control
py -3 mvp/blackbox_e37_o_retake.py
py -3 mvp/blackbox_e37_o_report.py --verify
```

[协议与观测输入](frozen-protocol.json) · [逐臂状态](manifest-status.csv) · [执行、机制、晋级与独立确认门槛](gates.json) · [原生证据索引与 SHA-256](evidence-index.json)。报告生成器可在本地重算表格；`--verify` 可不启动 Unity 核验提交中的证据。未提交运行缓存、原始逐查询 RGB 或本地设置修改。
