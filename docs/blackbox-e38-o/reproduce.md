# 复核及重跑

## 无 Unity 核验

从本分支仓库根目录运行。核心复核用 Python 3.10 和 NumPy，保留同提交中的 E37 辅助模块。校验原始回执、物理匹配、预算、编辑差分、GT 分组、光照一致性及未执行状态。先做散列核对，避免将当前机器的新样本与已归档分数混合。

```powershell
python mvp/blackbox_e38_o_verify.py
python mvp/blackbox_e38_o_x_verify.py
python mvp/e38_supplement_verify.py
python mvp/blackbox_e38_o_compare.py
python mvp/blackbox_e38_o_spot_verify.py
```

[训练交接](training-inputs.zip)、[原生结果](solver-receipts.zip)、[独立评价](independent-evaluator.zip)、[历史响应](archive-diagnostics.zip) 和 [论文试验回执](autolight/receipts.zip) 彼此分列。[文件摘要](SHA256SUMS.txt) 覆盖交付目录，源文件按 LF 归一化。已发布每例灯阵和逐项计量，大型几何缓存、未压缩中间帧、方向字典、GPU 缓存和模型权重不进入交付包，已清理可重建的副本。仅用回执可核对表格算术，重新生成所有原始图像需要本地资产。

## 原生依赖

- 沿用 blackbox 工作分支。将新一轮输入、计时输出和历史归档分开。要求可从本地 Git 对象读取 blackbox、main、E31、E36-O、E37-C 的 [冻结版本](protocol.json)。不要在已有计时目录上更改算法重跑。脚本检查不可变任务描述与完成标记。
- Windows、D3D11、Unity 2022.3.62f3c1 有效许可证、URP 14.0.12、4 workers。默认编辑器位于同级 LightOptimization/.local/Unity/2022.3.62f3c1/Editor/Unity.exe。提供同级 LightOptimization/Light 的原生 Room、Complex、Cornell、Packages、ProjectSettings、Library/PackageCache 和 LightOptimize/Assets/ClassroomScale。共用 Point、X 和 AutoLight 的同一个 Unity 实验工程，按需装入和还原采集脚本。Spot 在一个历史工程里串行轮换 E32 和 E36 代码。各条件的进程、求解缓存和日志独立。
- 具备 E36-C 训练交接文件，含 LightOptimization/results/e36c/evaluator/C-training-targets-legal/room256-3319/pixels.rgb。归档字典可直接复核，重新打包需 E36-C 本地 blind 目录。Spot 的两个历史控制必须另行提供完整文件，不能用本机复拍替代，见下文。
- CPU 环境为 Python 3.10、NumPy、SciPy、scikit-learn、Pillow、PyTorch 和 embreex 4.4.0.post1。另用具备 PyTorch 2.1.2+cu118、NVRTC、NumPy、SciPy、scikit-learn 和 Pillow 的 CUDA 环境执行搜索。配准使用 romatch 0.1.2。下文 $gpu 指向该环境的 Python 可执行文件，$spec 指向原需求文件。计时进程串行启动。
- [RoMa](https://github.com/Parskatt/RoMa) 的室内权重与 [DINOv2](https://github.com/facebookresearch/dinov2) 的 ViT-L/14 权重只用于重跑早期配准诊断，当时的临时路径为 tmp/weights，本次已清理。文件名和哈希由 blackbox_e38_o_quality.matcher 检查。RoMa 使用[同名权重镜像](https://huggingface.co/xmanifold/roma/blob/main/roma_indoor.pth)取得，并比对作者下载源中已取得的 33,933,295 字节。权重只以 weights_only 模式载入。它只做图像匹配。

## 工程与输出目录

使用 `blackbox_e38_o_workspace.py` 初始化或校验共用工程。冻结的旧入口 `blackbox_e38_o_lock.py --preflight` 保留用于追溯，它会另建一份资产缓存。新流程只需一份 `tmp/e37-o/preflight-project`。本轮旧运行目录中已回收中间帧的部分加了 `-closed-20261224` 后缀，不能再作为渲染缓存使用。每次全量重跑应使用空的输出目录，保留本地不可重建的输入。历史 Spot 只在需要复核时从源码、资产归档及包缓存装配临时工程。

`blackbox_e38_o_workspace_verify.py` 会实际启动 Unity，使用 8 个开发视角的网格和显示 GT 复测共享工程。常规离线检查只读已提交的 `shared-host.csv`。本轮未重新计时 90 臂。要核对调整工程前的原始计时环境，可查看 [首次实验提交](https://github.com/YuiLu/LightOptimization/commit/cc09fa06dc0f0bd1fef1d4c695dbff8d1e920666)。

## 七灯历史组

```powershell
$env:PYTHONPATH = "mvp;tmp/embree"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:LOKY_MAX_CPU_COUNT = "4"
python mvp/blackbox_e38_o_workspace.py --spec $spec
python mvp/blackbox_e38_o_native.py freeze
python mvp/blackbox_e38_o_native.py matrix
python mvp/blackbox_e38_o_probes.py
python mvp/blackbox_e38_o_native.py C
python mvp/blackbox_e38_o_matched.py
python mvp/blackbox_e38_o_evaluate.py render
python mvp/blackbox_e38_o_diagnostics.py
python mvp/blackbox_e38_o_archive.py
python mvp/blackbox_e38_o_spot.py capture
python mvp/blackbox_e38_o_package.py packs
python mvp/blackbox_e38_o_package.py frames
```

## §5.4 历史目标

用 Python 3.12 及 NumPy、SciPy、Pillow 执行此处原生程序。E29 等历史模块用到了 Python 3.12 的语法。把两份原件放在忽略目录 `tmp/e32-o/native/targets`。按 [输入表](spot-transfer.csv) 核对文件名与整包哈希。完整原件只在历史回放时需要，普通离线核验不依赖其内容。先用前述命令建立 Point 工程。历史环境由 E30 资产、E32 补充包与锁定源码恢复，不要求旧机器的 Unity Library。

```powershell
python mvp/blackbox_e38_o_spot.py verify --targets tmp/e32-o/native/targets
python mvp/blackbox_e38_o_spot_run.py cold
python mvp/blackbox_e38_o_spot_run.py cold-canonical
python mvp/blackbox_e38_o_spot_run.py cold-fixed
python mvp/blackbox_e38_o_spot_run.py paired-fixed
python mvp/blackbox_e38_o_spot_outer.py
python mvp/blackbox_e38_o_spot_verify.py --build
```

首次两种冷启动为反例对照。正式配对以 cold-fixed 在同一构建两次运行的 GT、实际灯阵、端点和列哈希复现为前提。E35、E36 两个困难起点直接读取已发布输入与目标。原始 E36 外层单独执行。不要将同名不同版本的结果写入已封存的目录。

## 替代资产和开发检查

```powershell
python mvp/test_blackbox_e38_o.py -v
python mvp/test_e38_project.py -v
python mvp/test_e38_followup.py -v
& $gpu mvp/blackbox_e38_o_gpu_test.py
& $gpu mvp/blackbox_e38_o_autolight.py dev
& $gpu mvp/blackbox_e38_o_batch.py gt
& $gpu mvp/blackbox_e38_o_batch.py tables
& $gpu mvp/blackbox_e38_o_batch.py held
python mvp/blackbox_e38_o_quality.py chart
python mvp/e38_autolight_forward.py
& $gpu mvp/blackbox_e38_o_quality.py sweep
python mvp/blackbox_e38_o_redeploy.py
# 可选的历史配准诊断，不属于项目对照
# python mvp/blackbox_e38_o_quality.py oracle --device cpu
# & $gpu mvp/blackbox_e38_o_quality.py roma --weights tmp/weights
& $gpu mvp/blackbox_e38_o_sensitivity.py
python mvp/blackbox_e38_o_al_report.py
python mvp/blackbox_e38_o_x_masks.py
python mvp/blackbox_e38_o_x.py native
& $gpu mvp/blackbox_e38_o_x.py optimizers
```

开发检查使用历史输入。正式运行以独立评估器产生的 6 套预登记灯阵为准。配准、消融、颜色补测均不参与盲包选参。

## P0-X 正式对照

方法锁记录在 [x-lock.json](autolight/x-lock.json)。在共享工程里先完成开发检查，再冻结和生成评估输入。换机复跑时实际计时、首帧摘要和开发收据会改变，归档保留在原提交中，新一轮使用空的输出目录。训练侧只读本条件的显示目标。评估端保管 GT 和留出图。

```powershell
python mvp/blackbox_e38_o_x_series.py targets
foreach ($condition in 'AA','BB','CC','BA','CA') {
    python mvp/blackbox_e38_o_x_series.py native --condition $condition
    if ($LASTEXITCODE -ne 0) { throw $condition }
    & $gpu mvp/blackbox_e38_o_x_series.py al --condition $condition
    if ($LASTEXITCODE -ne 0) { throw $condition }
}
python mvp/blackbox_e38_o_x_eval.py all
python mvp/blackbox_e38_o_x_case.py
& $gpu mvp/blackbox_e38_o_x_diagnostics.py
python mvp/blackbox_e38_o_x_package.py
python mvp/blackbox_e38_o_x_verify.py --build
python mvp/blackbox_e38_o_workspace_verify.py
python mvp/blackbox_e38_o_compare.py --build
python mvp/blackbox_e38_o_tables.py
python mvp/blackbox_e38_o_package.py index
python mvp/blackbox_e38_o_verify.py
python mvp/blackbox_e38_o_x_verify.py
python mvp/blackbox_e38_o_compare.py
python mvp/blackbox_e38_o_spot_verify.py
python mvp/e38_supplement_verify.py
```

无 Unity 复核时只需运行文首的命令。x-targets-room.zip 和 x-targets-complex.zip 各存九个显示目标文件，浮点小端 RGB，按相机、256 行、448 列、3 通道排列，Unity 原点在左下角。A-056 的首帧即单视角 A 输入。B、C 各一份 V0，材质失配与匹配实验共享同一文件内容。x-inputs.zip 包含每视角的 samples.i32、相机和共用 S0。x-returns.zip 存放求解过程。x-evaluator.zip 含封存返回、真值及图集，仅供独立复算。掩码以 NumPy packbits 的默认大端位序存放。

从空目录完整重跑会重新生成计时记录。归档接收方应先在未改动的检出目录运行离线检查。正式输入的原件和求解日志不从说明文字反推。
