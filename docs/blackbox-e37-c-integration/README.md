# E37-C · Candidate 优化器整合与盲重放交接

本分支把冻结的 Optimization E36 求解器加入 Candidate 的显式重放入口。Candidate 的默认 `L0-E31` 继续走原有 `Refine`，显式选择 `L0-E31` 得到同一路径。`L0-E36-Experimental` 使用独立命名空间内的原始 E36 求解器，实验默认 U0，全维度开启。此 PR 以草稿交付，冻结轨迹和 E36 原生复验仍有阻断。

## 版本与范围

| 对象 | 冻结提交 |
| --- | --- |
| Candidate `main` | `0b04f0d2e565dde982a57d5bfba652fe8a9f099b` |
| Optimization `blackbox` | `157f026cc7e1e31a0022bc033cefb64ff16417a7` |
| E31 L0 与分叉点 | `96457d7a56842b6a8d0c1bdfe38dc11fab444c65` |

E36 的七份运行时 partial 保留原始 O 实现，只更换命名空间及 Unity GUID。Candidate 的求解器、S0、固定 K、渲染与选择规则沿用冻结实现。新入口复用原生场景、约束、相机、C3 拟合与 GPU anchored columns。逐模型日志记录 Gram、梯度、active mask、stencil、物理步、裁剪、信赖域和 `rho`，耗时计入在线预算。U1、U4、U5 需显式选择，U4、U5 和 JD 仅接收带 Spot 方向轴的合法配置。Native Correction、低秩和 Rescue 留在原 O 线研究入口。保留历史原生证据的出处和逐项纳入决策。 [整合 manifest](integration-manifest.json) · [逐文件审计](merge-file-audit.csv)

原生运行使用现有 `Light` 工程、Unity `2022.3.62f3c1`、URP `14.0.12`、D3D11 与 RTX 4070 Ti SUPER。Point 对照固定为 `448 × 256`、线性 HDR RGB 与登记的 Forward+ 资产。混合灯型沿用 O 线的 3 个训练相机及 2 个独立高分辨率留出相机。运行机的桌面 Graphics 和 Quality 默认项已有本地差异，Point 入口始终显式装载同一冻结 Forward+ profile。分支补丁只含入口、隔离的求解器、脚本与本轮证据。

## 验收结果

| 检查 | 结果 |
| --- | --- |
| 原生编译和 CLI | Unity 实跑两个后端及独立评估器。按提交范围重新编译运行时和 Editor 程序集。16 个可运行的既有 Python 测试通过。完整旧套件另有 Python 版本、旧 integration fixture 与 Mitsuba 依赖限制。 |
| 默认 Candidate | 两组 E32 C1 的选中 ID、候选排序及并列规则一致。两组冻结字典的 Unity S0 复验逐字节一致。4 组历史成功和 2 组自然失败的物理判定全部保留。 |
| E31 轨迹 | 隐式默认 1/6、显式 E31 2/6 达到预登记的完整阈值。相同未整合的 Candidate 冷启动重复 2/6 达阈，Museum 的 466→448 图差也在同版复现。另有样本在首次 Hard 评分或 FD 时已经出现差异。 |
| E36 Point 对原始 O | 2/6 严格一致。对显式 E31 为 3/6 严格一致。单例关闭诊断后轨迹一致。切换后端后再切回 E31 已在同一 Unity 进程执行，严格轨迹门仍阻断。 |
| E36 混合灯型对原始 O | `U-35023-A-U0` 为 4 Point + 3 Spot。训练目标、相机、初值、48 维配置和首个模型 stencil 相同。原 O 与整合版均通过物理判定，查询分别为 7,758 与 7,461，接受步分别为 25 与 24，末态训练 Hard F 分别为 `6.4051e-6` 与 `8.2981e-6`。独立留出也超出严格差值阈值。 |
| 原生复拍 | 六组 GT 复拍和六组真实 L0 首帧固定姿态复拍均满足 Raw 相对 L2 ≤ `1e-5`、Log F 差 ≤ `1e-10`。三组固定首帧冷启动有逐位差，进程内复拍一致。Inside Stage 3433 仍单列阻断，50 次固定复拍有 3 次超出，最大 Log F 差 `5.4182e-10`，与主对照分开。 |
| 预算 | 40 个回归臂全部核对 60、120、300 秒时的训练 incumbent 以及原生图账。Point 计入实际 Candidate 时间或冻结交付的历史 Candidate charge，独立留出单列。实测样本均在上限内结束。 |

原生每帧通过数值复拍门的微小波动仍会累积到 LM 的分支决定。未整合版本的同版复跑支持这一解释，此外仍需定位整合与原 O 混合灯型轨迹分叉的来源。物理判定保留与严格轨迹一致性分别记账。数值和逐位差都存入回执。Point U0 保留独立实验标签。 [默认轨迹](baseline-parity.csv) · [实验轨迹](experimental-parity.csv) · [复拍](repeat-audit.csv) · [离线评估](regression-trials.csv) · [在线账本](timing.csv) · [放行状态](manifest-status.csv)

## E37-O 重放

Room 和 Complex 各使用预登记的 `3301`、`3319`、`3337`，共六组真实七灯 S0。Room `3337` 在本轮首次运行前冻结种子，用 Unity G0 和原生 S0 生成。记录包含原始 XYZ、强度与选中 ID，也保留经 chart 解码后的第一帧实际 Unity 灯阵和逐位 SHA-256。盲包仅含训练数据与盲重放配置。GT、独立留出和诊断构造放在独立评估包。 [盲输入](optimizer-blind-handoff.zip) · [独立评估](independent-evaluator.zip) · [交接 manifest](optimizer-handoff-manifest.json) · [原生回执](native-receipts.zip)

在仓库根目录执行。需要已安装的 Unity 版本及原生场景。干净检出时可用 `python mvp/blackbox_e32c.py restore --project Light` 从 E32-C 冻结资产归档恢复原生 Room 与 Complex。若 Unity 安装位置不同，追加 `--unity` 指向该版本的 `Unity.exe`，必要时用 `--project` 指向现有工程。

```powershell
python mvp/blackbox_e37_handoff.py replay --backend L0-E31
python mvp/blackbox_e37_handoff.py replay --backend L0-E36-Experimental
python mvp/blackbox_e37_handoff.py replay --backend L0-E36-Experimental --id room-3337
```

脚本核对盲包 SHA、目标 RGB、场景、训练相机、点灯起点和第一帧实际参数。六组起点在两个后端共 12 次原生调用，第一帧实际灯阵均逐位匹配。旧 E36-C 可继续用 `BatchE32Candidate -e32Job ...` 的 `e36-l0` job 与 `targets` 目录。向任务增加 `"e37_backend": "L0-E36-Experimental"` 选用 U0，增加 `"e37_diagnostics": true` 输出逐模型诊断。

评估包提供 `N1` 10 cm 偏移及 GT 强度、`N2` 先最小化一对一瓶颈再最小化平方距离的池内支撑及 GT 强度、`N3` 真实 S0、`N4` 实际 S0 支撑及匹配的 GT 强度、`N5` 已达标的 1 cm 偏移。30 组灯阵均有独立原生合法性与 Hard 复拍回执。以下命令只把选定诊断任务和盲训练目标载入 Unity，GT、留出和配对分数留在独立评估包。

```powershell
python mvp/blackbox_e37_handoff.py replay --backend L0-E36-Experimental --id room-3337-N5 --diagnostic-pack docs/blackbox-e37-c-integration/independent-evaluator.zip
```

复跑混合灯型时，解压盲包中的 `mixed` 目录，让 `training.rgb` 与 `experimental.json` 或 `frozen.json` 同目录，按以下方式从现有工程启动。独立评价使用 `BatchE37TypedEvaluate`，由 `blackbox_e37_validate.py mixed-eval` 调用。

```powershell
& $UnityExe -batchmode -force-d3d11 -job-worker-count 4 -projectPath $LightProject `
    -executeMethod LightingMvp.Editor.NativeRecoveryExperiment.BatchE37Typed `
    -e37TypedJob $MixedTrainingJob -e37Output $MixedReceipts -logFile $UnityLog
```

## 复核与回退

从原 Candidate 提交先运行 `blackbox_e37_inputs.py baseline --spec <E37需求文件>`，再对整合提交执行 `blackbox_e37_inputs.py integrated`、`blackbox_e37_typed.py source` 和 `blackbox_e37_typed.py integrated`。原 O 对照临时使用冻结的源码差异，复跑结束恢复原文件。`blackbox_e37_validate.py` 重放 S0、同版冷启动、逐条交接、Inside Stage 与独立留出；S0 和 Stage 复验使用 E36-C 已采集的原生 OLAT 本地缓存。`blackbox_e37_report.py` 从这些回执生成验收表。原协议阈值及每次运行的数据身份以 manifest 为准。

要停用实验后端，使用默认配置或显式选择 `L0-E31`。要撤回此 PR 的代码，撤回 manifest 所指的独立整合代码提交与随后的证据提交即可恢复到 Candidate 基准。
