# 独立复核和队列复跑

## 只读取仓库

检出本次提交及其 E39-O 基线文件。在仓库根目录用 Python 3.10 以上、NumPy 和 SciPy 运行，不需要 Unity 和 GPU。保留 Python 断言。

```powershell
python mvp/e39_verify.py
python mvp/e40_verify.py
python mvp/test_e40.py -q
```

复核入口读取 [摘要](hashes.txt)、[源文件索引](source-index.csv)、冻结协议、开发复测和原生回执，重新验证训练输入和首帧配对。复算脚本单独实现几何匹配和响应计分，从三块逐灯内积枚举 7! 个共享排列，按同一真值灯在两台留出相机上的合计响应重新计算误差。从逐镜平方和还原外观指标，用候选坐标和 SciPy 指派算法独立求瓶颈距离，再重建每个 GT 的比较、逐场景统计、逐一剔除场景的统计和门槛。配对统计按冻结规则重放。复算还核对重封前后的 52 个未替换结果、三镜补采列摘要、起点与终态四格表、反例选择。像素摘要用于对账，内积不能还原原图。

## 本机原生队列

本轮在 Windows 上复用 [E39 的运行环境和共享工程](../blackbox-e39-o/reproduce.md)，保持 Unity 2022.3.62f3c1、URP 14.0.12、D3D11、Forward+ 和四个工作线程。所有场景使用同一个临时工程，按阶段独占，退出时还原覆盖的脚本。每次冷启动单独开启 Unity。原生求解批次在进程内串行执行，已完成的任务有独立完成标记。无图像生成或模型推理。

需要历史 Git 对象、Unity 有效授权、E37 共享工程和 E39 原生缓存。使用 E39 的场景导入索引、几何与深度面、固定的 10,000 点索引、插物掩码，另取开发用的 inside-spread 三镜显示图、Room 和 Complex 两组 V0 采样索引与八个历史中心目标。缺缓存时先按 E39 说明在独立检出中重建，核实历史摘要。E40 会重新拍摄新目标、暗场和候选列。请在独立工作区复跑并保留原发布目录的副本。新运行使用空的 tmp/e40-o 和空的输出目录 docs/blackbox-e40-o，以免新计时与已有封存冲突。

在仓库根目录执行，按本机环境填写 CUDA Python 的可执行文件路径。工作进程自动设置线程数和模块搜索路径。

```powershell
$env:E40_GPU = (Get-Command python).Source  # 若默认 Python 支持 CUDA
$python = (Get-Command python).Source
$root = (Get-Location).Path
$dir = New-Item -Path (Join-Path $root 'tmp/e40-o') -ItemType Directory -Force
$log = Join-Path $dir.FullName ('controller-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
Start-Process -FilePath $python -ArgumentList '-u mvp/e40_driver.py' `
  -WindowStyle Hidden -WorkingDirectory $root -PassThru `
  -RedirectStandardOutput "$log.out" -RedirectStandardError "$log.err"
Get-Content tmp/e40-o/status.json
```

启动后可关闭前台聊天。运行依赖本机持续开机、用户会话、可用 GPU 和 Unity 授权。单实例文件锁防止同一工作区并发。状态文件含当前阶段和进程号，每阶段日志为 tmp/e40-o 下的同名 log 文件。queue 子目录逐阶段保存完成时间和耗时。控制器只对下述两类已知复现性故障做整组处理。其他异常保留输出并停止。排除问题并确认共享工程已还原后，用同一条启动命令续跑。不会自动更改已封存的输入或重抽灯阵。

| 顺序 | 阶段 | 产物 |
|---|---|---|
| 1 | cold、precheck | 三次独立参照、四组合冷启动、历史中心原步长、噪声下限 |
| 2 | prepare、lock | 开发列核验、碰撞审查、候选和基响应、冻结协议 |
| 3 | targets、native、al | A 与 C 的训练目标和独立起点、48 个原生终态、12 个代理终态 |
| 4 | seal、render、score | 训练端封存后才部署至留出镜头，计算主检验和 P1 触发条件 |
| 5 | p1 | 仅在触发后追加 T1、T2 候选列、联合初选、24 个终态和独立评估 |
| 6 | finish | 补齐两种 A 初选的 B、C 和插物，按冻结规则选取反例，归档回执、成本、文件索引 |

## 本次执行、故障处理和重跑范围

本轮由 [e40_queue.py](../../mvp/e40_queue.py) 分阶段在后台执行。触发对账检查后，先运行 [e40_recheck.py](../../mvp/e40_recheck.py) 和 [Resume-E40.ps1](../../mvp/Resume-E40.ps1) 隔离整组，再在目标复核失败后依次运行 [e40_reference.py](../../mvp/e40_reference.py)、[e40_three.py](../../mvp/e40_three.py)、[e40_repair.py](../../mvp/e40_repair.py)。最后一个脚本在重封并部署完 44 个任务后自动续跑主队列。详见[两次完整处理](controls.md)。

上述启动命令使用后续整合的 [e40_driver.py](../../mvp/e40_driver.py) 串接相同的步骤。它只对 Alchemist C 的首次两臂初始帧不一致、训练与评估参考不一致这两个位置分别处理一次。若独立三镜与五镜复拍不相等或 V0 变化，会停止重封。已完成的队列可以检查跳过逻辑。尚未以整合入口另跑一轮完整盲测。机器或运行次序改变后，原有采集差异可能不会复现。

起点补充迁移评估由 [e40_transfer.py](../../mvp/e40_transfer.py) 在主门槛和条件门槛均已写出后执行，复用 P0 的 B、C、插物 GT、A 的固定配对和原掩码。Alchemist 的 C 部署仍为每个返回单独冷启动。这部分只补齐四格表，没有在起点上再次选解或调整门槛。已有评估任务按完成标记复用。

大体积原图、逐像素列、深度和 Unity 工程仅留在本地，远端三份 ZIP 保留复算用回执。正式数据由本机后台进程生成，推送在结果齐备和复核完成后单独进行。报告整理后以 `python mvp/e40_report.py index` 重建摘要。机器计时、首次着色器开销和浮点实现会影响跨机器结果。
