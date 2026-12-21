# E37-O · P0-R 灯槽漂移修复与复验

**结论：白色 Point、单 V0 的 Candidate 宿主已修复输入漂移。** 四个冻结 Point 案例的 O0 跨进程复跑和 O0/O1 Runtime 对照均 4/4 通过严格检查。这个结论不外推到 E36-O 原外层适配器、多视角 Point、Spot 或 Inside Stage；不登记全局 alias，不改默认算法。P0-A/B/C 和 P1 主实验未运行。

## 首个分歧：原生可见灯顺序

只用冻结 L0，在 Room 3319 和 Complex 3337 两个原失败起点截取首模型。每个配置分别运行两个独立 Unity 进程；进程内对每个起点重复两次原始捕获和两次原始捕获＋阴影观测。每个前缀 62 帧（2 张预热＋60 张实际灯阵，包括初评、Hard/Off 中心、差分端点），在任何试步以前停止。输入物理灯阵、渲染阶段和调用顺序逐项对齐。

| 配置与对照 | Room 3319 | Complex 3337 |
|---|---:|---:|
| 原路径，4 worker，跨进程＋阴影观测：不同 RGB / 顺序不同 / 图集布局不同 | 60 / 60 / 0 | 60 / 60 / 0 |
| 原路径，4 worker，跨进程＋阴影观测：逐位一致 J / 未过容差的 Gram 元素 | 0/28 / 154 | 0/28 / 278 |
| 原路径，1 worker，跨进程＋阴影观测：不同 RGB / 顺序不同 / 图集布局不同 | 60 / 60 / 0 | 60 / 60 / 0 |
| 固定灯槽，4 worker：逐位一致 RGB / J | 62/62 / 28/28 | 62/62 / 28/28 |

在原路径里，**第一张带灯帧即分歧，早于 GPU 差分与 CPU Gram**；跨进程对照中 Hard 17/17、Off 43/43 均有变化，空灯预热逐位一致。房间的一个原生顺序是 `1;3;6;7;5;4;2`，另一进程则为 `1;2;4;3;7;5;6`。图集布局按逻辑灯槽与面记录，不是按即将变化的可见下标匹配；观测未见分辨率、偏移或偏置变化。Raw 相对 L2 仍为约 `4e-8–6e-8`，但有 Complex 差分帧的 Log F 差超过 `1e-10`；差分进一步放大数值影响。禁用阴影或改用单工作线程都没有解决。观测器关闭的原始捕获控制同样复现漂移。

[4 worker 原路径](unmodified-w4.csv) · [1 worker 反证](unmodified-w1.csv) · [修复首模型](aligned-first-model.csv)

## 修复与完整 Point 验收

在**隔离 Candidate 工程**中增加一张计入成本的 V0 Off 校准图，读取原生可见灯顺序，将逻辑灯槽一对一重新绑定到该排列。只在冻结白色 Point/V0 试验启用；缺灯、重复灯或后续任何非规范顺序立即报错，不默默继续。未修改 Unity 渲染器、材质、阴影图集算法、物理灯阵或目标。Hard 接受仍使用实际 URP HDR RGB；无缓存帧代替在线接受。未修改 FD、阻尼、信赖域、Collider 或停机条件。300 s 上限和原阈值不变：复拍 Raw 相对 L2 ≤ `1e-5`、Log F 差 ≤ `1e-10`，模型容差 `1e-10 + 1e-6 * max(|a|,|b|)`。

- **固定状态：**同进程与跨进程共 14 个首模型成对比较全部通过；每对 62/62 帧、28/28 J 列逐位相同，Gram 和 gradient 最大差均为 0。用于诊断的前缀不计为在线恢复。
- **完整运行：**同一组 4 个起点，用 O0、同二进制 O0 复跑、E36-O Runtime O1 各运行一次。8 个配对均通过首灯阵、首帧、FD、J/Gram/gradient、接受提案、预算、终态和停止原因的核对。O1 关闭 JD、解锁、低秩、救援以及额外 fallback；O0 为 `E32Candidate.RunArm → Refine → RunTrust`，L0 Runtime 的 blob 与冻结 E31 相同。只有该共宿主单 V0 Point 路径可以视为本地数值等价；两套运行仍分别保留。
- **物理结果：**每套运行均 2/4 完整恢复（两组历史成功控制），2/4 训练 F 下降却未恢复（3319、3337），0 运行失败。没有新增恢复，不将重复进程当独立灯阵。真实位置/强度按同类型一对一联合门槛评分。12 臂共 **141.19 s 优化，17,160 张 LM 图，17,208 张总图**，其中 12 张为额外校准；均在 60 s 前主动停机，而非耗尽预算。独立终态采集在 V0/V3/V4，V3/V4 从未进入 Point 拟合。两个困难起点终态的留出最坏 Raw NRMSE 分别约 0.198 和 0.526，训练改善不是物理恢复。

[完整 Point 配对](aligned-point-parity.csv) · [物理恢复及成本](aligned-point-trials.csv) · [60/120/300 s 检查点](aligned-point-checkpoints.csv) · [训练/留出复拍](aligned-point-retakes.csv)

## Spot/C3-A 和剩余门槛

两组发布的成功控制 `OR-double-spot-color-live` 和 `OR-room-color-48D-live` 都用冻结 E32-O 原生 `E31Refine → RunLm(C3，开启方向锚定) → RunTrust` 跑完 O0/O1，共 4 臂。目标、渲染环境与观察相机矩阵、float32 实际灯阵、Signed Log scale 和首 FD 步长/模板均对齐。原生训练 GT 同进程复拍逐位一致，跨进程和归档的数值复拍通过冻结门槛（最大跨进程 Raw 相对 L2 `5.16e-8`、Log F 差 `2.78e-16`）。历史 `Compare` 记录的是相对平方误差，取平方根再对齐 E37 Raw 门槛。归档 `theta` 的 JSON 双精度末位按既有 E32-O 的 `4e-16` 容差核对；实际 float32 物理灯阵和所有 E37 模型门槛没有放宽。

| Spot 控制 | 物理结果 O0 / O1 | 首帧 Raw 相对 L2 | 逐位一致 J 列 | Gram 超容差元素 | 预算内优化秒 / 图 O0；O1 |
|---|---|---:|---:|---:|---|
| Complex 双 Spot | 完整恢复 / 完整恢复 | `4.79e-8` | 0/16 | 6 | 22.03 / 1,911；18.63 / 1,596 |
| Room mixed 48D | 完整恢复 / 完整恢复 | `2.80e-9` | 0/48 | 288 | 137.72 / 10,419；138.87 / 10,419 |

四臂优化合计 **317.26 s / 24,345 图**，均 `no_decreasing_step`，无 Unity 运行失败。物理评价仅匹配冻结的活动灯：同型联合位置 ≤5 cm、相对功率 ≤5%、方向与锥角 ≤3°，色度沿 E36-O 的冻结参数空间计算（彩色两个 `6 × 坐标` 的最大绝对差 ≤0.05），不是 RGB 图像色差。

**Spot 严格兼容性 0/2。** 两组首帧都已在实际首模型前发生 RGB 差异，随后 J、Gram、接受提案与终态不同，因此不能把这批输入漂移解释成 Runtime 收益，也不能声称单 V0 Point 的修复适用于三视角混合灯。Spot 尚未采集原生可见灯顺序，不能仅凭幅度断定与 Point 同因；下一步先用同一 C3-A 二进制捕获各视角可见灯顺序与首批 Hard/Off 差分端点，验证多视角、混合灯稳定化后再重跑既定控制。

[Spot 严格对照](spot-parity.csv) · [Spot GT 复拍](spot-gt.csv) · [Spot 预算检查点](spot-checkpoints.csv)

E36-O 的真实外层路径是 `E28RunPolicy → E33UnlockRun(e33Unlock=0) → E31Refine → RunLm → RunTrust`；U0 不建立 active-set，但此路径还含自己的坐标、捕获和记账适配。共宿主 Runtime 对照不能替代它与 Candidate 适配器的独立核对。Inside Stage 3433 继续 `blocked`，无替换种子，不计成物理失败。P0-A 新 Room 实际候选池/S0 与合法 N1/N5 需先解决冻结顺序再启动；没有晋级或独立确认触发。未改变默认 Unity 工程或用户的两处本地设置。

## 复现和证据

复用 [首轮 P0-R](../README.md) 的隔离 Candidate 工程与已经冻结的 `point-parity-blind/protocol.json`，以及 Unity 2022.3.62f3c1 / URP 14.0.12 / D3D11 / GTX 1060 6 GB。Spot 另外需要与发布源码哈希相符的 `tmp/e32-o/project`，及完整历史目标 `tmp/e32-o/native/targets`；Git 发布压缩包本身只含训练 RGB 子集，不能将其冒充完整原生目标。代码分别核对训练与完整 RGB 的 SHA-256，不重新生成目标。Spot 使用历史三训练视角 V0/V1/V2，分开报告，不改变 E37 Point 留出规则。

```powershell
py -3 mvp/test_blackbox_e37_o.py
py -3 mvp/blackbox_e37_o_first_model.py --workers 4
py -3 mvp/blackbox_e37_o_first_model.py --workers 1
py -3 mvp/blackbox_e37_o_slot_parity.py --first-model
py -3 mvp/blackbox_e37_o_slot_parity.py
py -3 mvp/blackbox_e37_o_spot_parity.py
py -3 mvp/blackbox_e37_o_retake.py --aligned-point
py -3 mvp/blackbox_e37_o_p0r_report.py
py -3 mvp/blackbox_e37_o_p0r_report.py --verify
```

成功完成原生臂但严格配对不通过时，配对脚本退出 2；与 Unity 运行失败区分。[证据索引](evidence-index.json) 和 [原生回执包](repair-receipts.zip) 包含作业、源码/DLL 校验、原生 RGB 哈希、图集签名、模型、真实提案及成本。全部 RGB32F 原始捕获保留于 `tmp/e37-o` 对应诊断目录，未把多 GB 原始帧、Unity 缓存或个人设置提交到 Git。原始轮次报告与回执未改写。
