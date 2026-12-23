# E39-O 复核和复跑

## 只看发布的结果

检出包含 `docs/blackbox-e38-o`、`docs/blackbox-e39-o` 和 `mvp` 的同一份代码，在仓库根目录用 Python 3.10 以上及 NumPy 执行。先复核保存的版本，再在独立输出目录做新的测量。

```powershell
python mvp/blackbox_e38_o_compare.py
python mvp/e39_verify.py
python mvp/test_e39.py -q
```

[摘要](hashes.txt) 覆盖证据目录中除它本身以外的文件。[源码索引](source-index.csv) 将换行统一为 LF。复算入口检查 E38 的封存原件、响应范数与误差内积、三种映射、单灯和成组误差、风险选择、留出计分、分场景统计、时间和决策。仅凭内积无法恢复原始图像。下列原生步骤用于独立重新采集。

## 运行环境和资产

- 与 [E38-O](../blackbox-e38-o/reproduce.md) 同一台 Windows 机器，Unity 2022.3.62f3c1、URP 14.0.12、Forward+、Direct3D 11、RTX 4070 Ti SUPER，4 个 Unity worker。CPU 流程使用 Python 3.10、NumPy、SciPy、Pillow、PyTorch、scikit-learn 和 embreex。GPU 端另用 PyTorch 2.1.2+cu118 及可用的 NVRTC、NumPy、SciPy、Pillow、scikit-learn。
- 需要 E38-O 与其冻结的历史 Git 对象、原有的 E37 共享测试工程以及同级 LightOptimization/Light 中 E34InsideStage 和 E35Scenes 的依赖。共享工程初始化见 E38-O 重跑说明。三个场景沿用已有几何、Collider 和项目相机，E35 的静态 URP Lit 转换也用于 Inside Stage。Inside 取原有主相机，另外两景使用各自 E35 训练相机。旧两台留出映射到 V3、V4，新增两台训练相机映射到 T1、T2（编号 5、6）。默认测试工程为 `tmp/e37-o/preflight-project`，运行时保持独占。工程里临时覆盖实验脚本，进程退出后还原。用户主工程不写入实验脚本。
- 每个新场景只需一次导入。所有灯阵、相机、材质和插物条件在同一个测试工程串行切换，不保存改动后的场景。保持 `tmp/e39-o` 与已有归档分开，完整新一轮须用空的实验输出路径。已完成的同一轮任务可由完成标记复用。定时结果、GPU 和 Unity 二进制摘要不能跨机器假设等同。
- 历史两份 Spot 原件、RoMa、DINOv2、生成模型及论文作者场景均不参与本轮。原生灯具图使用同一线性曝光及 E38 显示变换。响应计算发生在转换到显示域之前。

## 原生顺序

以下为新工作区的运行顺序。$gpu 指向具备上述 CUDA 依赖的 Python。旧归档的 `protocol.json`、回执、图和摘要应保存在原提交中。全新计时请在独立检出中仅将结果目录另行保存，避免将新记录覆盖到原归档。

```powershell
$env:PYTHONPATH = "mvp;tmp/embree"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:LOKY_MAX_CPU_COUNT = "4"
python mvp/e39_replay.py
python mvp/e39_metrics.py
python mvp/e39_host.py install
python mvp/e39_host.py audit
python mvp/e39_host.py geometry
python mvp/e39_design.py build
python mvp/e39_design.py fixtures
python mvp/e39_solve.py preflight
python mvp/e39_solve.py acquire
python mvp/e39_solve.py freeze
python mvp/e39_solve.py targets
& $gpu mvp/e39_solve.py al
python mvp/e39_solve.py native
python mvp/e39_warning.py
python mvp/e39_eval.py render
python mvp/e39_consistency.py
python mvp/e39_analysis.py
python mvp/e39_sensitivity.py
python mvp/e39_groups.py
```

在生成目标前冻结几何、相机、候选池、灯阵、共有像素、噪声、决策阈值和求解代码。只对 V0 建立一次 S0。两条路线都逐臂全额计入共享采集成本。两法均从同一份训练显示目标读取。AL7 的每次位置更新通过本机内存映射文件发送七组三维坐标，Unity 仅返回 7 位碰撞合法掩码。由此复用项目中盒、球、胶囊、网格与角色控制器的真实碰撞规则。O7 由相同的 Unity 可行性函数直接检查。此通道不读取任何观测。

先写入全部求解回执，再由训练端封存 [选择](risk-blind.csv) 和 [摘要](risk-freeze.json)。只有封存后才由独立评估器读取 GT 和留出帧。视角 A 的训练配对沿用至 B 和 C。每臂原生帧使用 V3、V4 顺序，A 的评估任务在其后另附 V0、T1、T2，仅按该臂实际训练视角计算配对。渲染后全部条件共用相同的目标、相机和求解终态。

## 代理检查与归档

```powershell
python mvp/e39_cornell.py acquire
& $gpu mvp/e39_cornell.py measure
python mvp/e39_forward.py render
& $gpu mvp/e39_forward.py measure
python mvp/e39_lm.py native
& $gpu mvp/e39_lm.py directions
python mvp/e39_lm.py test
python mvp/e39_examples.py
python mvp/e39_evidence.py replay blind evaluation costs
python mvp/e39_release.py
```

固定中心 LM 检查只在预警未通过、主要差距未归于配对，且 Room 和 Complex 的历史高光代理偏差在同一点集上重现时运行。其余情况脚本会跳过。将正式报告与说明放在结果目录后用 `python mvp/e39_evidence.py index` 生成摘要。当前版本的 [首次预检记录](preflight.json) 含失败输入的追溯信息，只在这一轮存在。新机器不需要复现这个错误。

独立评估器记录以 GT 为单位。单、三视角重复使用同一套灯阵，两台相机、七盏灯、21 种灯对及材质变体都不增加样本量。
