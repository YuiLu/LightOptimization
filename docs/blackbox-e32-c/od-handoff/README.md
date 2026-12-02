# E32-C 向 E32-O 的 O-D 初值交接

O-D 正式初值使用 `candidate-starts.jsonl` 中的 `rig_native_parameters`。它是 C 线完成位置筛选、有界 NNLS 与 Hard 复拍后，作为 `initial` 交给冻结 L0 的整套 Unity 灯阵。每个灯按原槽位给出世界 XYZ 和 `Light.intensity`。逐行核对了 C 线选中池索引、原生结果、`initial_retake` 及 `initial_hash`。同一行单独保留 L0 经坐标编码和解码后的 `first_native_lm_evaluation`，供逐步回放对账。

| `group` | 试次数 | 用途 |
| --- | ---: | --- |
| `ranked_candidate` | 16 | 四个单视角目标 × 两个种子 × C1/C2 |
| `random_control` | 8 | C0 随机初值对照 |
| `three_view_control` | 1 | C1 的固定三视角对照 |

C 源提交为 `9523e19efcbe2e566a18919da8a89ff383710052`，冻结 E31 参照为 `96457d7a56842b6a8d0c1bdfe38dc11fab444c65`。主矩阵候选的源档案、场景、目标和后端 SHA-256 在 [清单](manifest.json) 中。每个 `initial_hash` 对原槽位顺序的 little-endian float32 `x,y,z,Light.intensity` 计算。要保证精确的浮点位模式，可从 `initial_xyzI_f32le_hex` 解包。

## 生成可运行输入

从仓库根执行以下命令。导出器从上述固定提交读取现有 E32-C 证据，复用原始 HDR 和场景资源。

```powershell
python docs/blackbox-e32-c/od-handoff/export_od_inputs.py
```

如使用独立下载的资料，`--from-dir` 指向包含原版 `manifest.json`、`initial-rigs.jsonl`、`trials.csv`、`native-evidence.zip` 和 `frozen-inputs.zip` 的 E32-C 目录。可加 `--unity-project <当前 Unity 工程>` 校验并安装其中缺失的原生场景资源，已有同路径资源必须通过哈希校验。

- `results/e32o-candidate-handoff/e32o-blind-inputs.zip` 包含候选灯阵、训练 HDR、逐相机矩阵、可行域、Unity 场景资源和 `l0-replay.json`。使用 `id` / `case_id` / `initial_hash` / `target_hash` 联结，原灯槽位顺序用于回放。
- `results/e32o-candidate-handoff/e32o-offline-evaluator.zip` 包含隐藏 GT、独立留出帧及历史对照回执。该包由评价端单独解压，优化进程只接收盲测包。

所有正式灯均为已知灯数的固定白色 Point，优化轴为 XYZ 和 logI。使用 `manifest.json` 中记录的场景资产和训练相机。场景加载后禁用原有灯，再按槽位建立候选灯。相机原生输出为 448×256 float32 线性 HDR，数组采用 Unity 像素顺序。采用 stock URP Forward+、Hard 阴影、相同的 shadow atlas、每例记录的 Signed Log P90 和严格碰撞域。原生输入加载和配置示例见固定 C 源码。[C 线 Unity 输入适配器](https://github.com/YuiLu/LightOptimization/blob/9523e19efcbe2e566a18919da8a89ff383710052/Light/Assets/LightingMvp/Editor/E32CandidateExperiment.cs)

`l0-replay.json` 默认含 16 个排序候选。O-D 冻结本轮配对名单后，可以多次传入 `--trial <试次 ID>` 生成对应的 LM-only 作业。解压盲测包后，把同一目录下的 `l0-replay.json` 传给现有 Unity 入口 `LightingMvp.Editor.NativeRecoveryExperiment.BatchE32Candidate` 的 `-e32Job`，先核对原生回执的 `initial_hash`、`target_hash` 和相机顺序。O 自己的求解器读取同一作业中的 `rig` 和训练观测。

## 对照预算

C 主试次的 300 秒涵盖准备、候选筛选与 LM。O-D 若使用 300 秒 LM-only 须为 L0 使用相同预算，计时从 LM 入口开始。离线回执列出三个已经按同一输入执行的 LM-only 历史对照，覆盖 `room-free3` 的 C0/C1/C2。是否复用仍取决于 O 端的后端、环境与预算匹配。其余初值有完整原生输入可独立复跑。

本机逐条核验了 25 套灯阵的哈希，并用其中四套在 Room 与 Complex 实际执行了 Unity L0 输入回放。四套初值、训练观测及首个 LM 原生姿态的哈希均匹配，初始训练 F 的最大绝对差为约 1.9×10⁻¹⁰。[输入核验](input-verification.json)
