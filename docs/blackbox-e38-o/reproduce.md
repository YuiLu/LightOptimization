# 复核及重跑

## 无 Unity 核验

从本分支仓库根目录运行。核心复核用 Python 3.10 和 NumPy，保留同提交中的 E37 辅助模块。校验原始回执、物理匹配、预算、编辑差分、GT 分组、光照一致性及未执行状态。先做散列核对，避免将当前机器的新样本与已归档分数混合。

```powershell
python mvp/blackbox_e38_o_verify.py
python mvp/blackbox_e38_o_x_verify.py
python mvp/e38_supplement_verify.py
```

[训练交接](training-inputs.zip)、[原生结果](solver-receipts.zip)、[独立评价](independent-evaluator.zip)、[历史响应](archive-diagnostics.zip) 和 [论文试验回执](autolight/receipts.zip) 彼此分列。[文件摘要](SHA256SUMS.txt) 覆盖交付目录，源文件按 LF 归一化。已发布每例灯阵和逐项计量，几何、全量未压缩浮点帧、方向字典、GPU 缓存及模型权重留在本机。仅用回执可核对表格算术，重新生成所有原始图像需要本地资产。

## 原生依赖

- 新建独立工作树，保留本分支脚本。要求可从本地 Git 对象读取 blackbox、main、E31、E36-O、E37-C 的 [冻结版本](protocol.json)。不要在已有计时目录上更改算法重跑。脚本检查不可变任务描述与完成标记。
- Windows、D3D11、Unity 2022.3.62f3c1 有效许可证、URP 14.0.12、4 workers。默认编辑器位于同级 LightOptimization/.local/Unity/2022.3.62f3c1/Editor/Unity.exe。提供同级 LightOptimization/Light 的原生 Room、Complex、Cornell、Packages、ProjectSettings、Library/PackageCache 和 LightOptimize/Assets/ClassroomScale。只在临时副本中注入采集代码。
- 具备 E36-C 训练交接文件，含 LightOptimization/results/e36c/evaluator/C-training-targets-legal/room256-3319/pixels.rgb。归档字典可直接复核，重新打包需 E36-C 本地 blind 目录。Spot 按本机复拍路径执行，旧机完整目标未提供。
- CPU 环境为 Python 3.10、NumPy、SciPy、scikit-learn、Pillow、PyTorch 和 embreex 4.4.0.post1。另用具备 PyTorch 2.1.2+cu118、NVRTC、NumPy、SciPy、scikit-learn 和 Pillow 的 CUDA 环境执行搜索。配准使用 romatch 0.1.2。下文 $gpu 指向该环境的 Python 可执行文件，$spec 指向原需求文件。计时进程串行启动。
- [RoMa](https://github.com/Parskatt/RoMa) 的室内权重与 [DINOv2](https://github.com/facebookresearch/dinov2) 的 ViT-L/14 权重保存在 tmp/weights。文件名和哈希由 blackbox_e38_o_quality.matcher 检查。RoMa 使用[同名权重镜像](https://huggingface.co/xmanifold/roma/blob/main/roma_indoor.pth)取得，并比对作者下载源中已取得的 33,933,295 字节。权重只以 weights_only 模式载入。它只做图像匹配。

## 七灯历史组

```powershell
$env:PYTHONPATH = "mvp;tmp/embree"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:LOKY_MAX_CPU_COUNT = "4"
python mvp/blackbox_e38_o_lock.py --spec $spec --preflight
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

## 替代资产和开发检查

```powershell
python mvp/test_blackbox_e38_o.py -v
python mvp/test_e38_project.py -v
& $gpu mvp/blackbox_e38_o_gpu_test.py
& $gpu mvp/blackbox_e38_o_autolight.py dev
& $gpu mvp/blackbox_e38_o_batch.py gt
& $gpu mvp/blackbox_e38_o_batch.py tables
& $gpu mvp/blackbox_e38_o_batch.py held
python mvp/blackbox_e38_o_quality.py chart
python mvp/e38_autolight_forward.py
& $gpu mvp/blackbox_e38_o_quality.py sweep
python mvp/blackbox_e38_o_redeploy.py
python mvp/blackbox_e38_o_quality.py oracle --device cpu
& $gpu mvp/blackbox_e38_o_quality.py roma --weights tmp/weights
& $gpu mvp/blackbox_e38_o_sensitivity.py
python mvp/blackbox_e38_o_al_report.py
python mvp/blackbox_e38_o_x_masks.py
python mvp/blackbox_e38_o_x.py native
& $gpu mvp/blackbox_e38_o_x.py optimizers
```

开发检查使用历史输入。正式运行以独立评估器产生的 6 套预登记灯阵为准。配准、消融、颜色补测均不参与盲包选参。

## P0-X 正式对照

方法锁记录在 [x-lock.json](autolight/x-lock.json)。在独立副本里以同一分支为起点，先跑完开发检查，再冻结和生成评估输入。换机复跑时实际计时、首帧摘要和开发收据会改变，应将已发布版本作为只读参照，将新一轮输出写入独立工作树。训练侧只读本条件的显示目标。评估端保管 GT 和留出图。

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
python mvp/blackbox_e38_o_tables.py
python mvp/blackbox_e38_o_package.py index
python mvp/blackbox_e38_o_verify.py
python mvp/blackbox_e38_o_x_verify.py
python mvp/e38_supplement_verify.py
```

无 Unity 复核 P0-X 时仅需运行上面最后三条命令。x-targets-room.zip 和 x-targets-complex.zip 各存九个显示目标文件，浮点小端 RGB，按相机、256 行、448 列、3 通道排列，Unity 原点在左下角。A-056 的首帧即单视角 A 输入。B、C 各一份 V0，材质失配与匹配实验共享同一文件内容。x-inputs.zip 包含每视角的 samples.i32、相机和共用 S0。x-returns.zip 存放求解过程。x-evaluator.zip 含封存返回、真值及图集，仅供独立复算。掩码以 NumPy packbits 的默认大端位序存放。

从空目录完整重跑会重新生成计时记录。归档接收方应先在未改动的检出目录运行离线检查。正式输入的原件和求解日志不从说明文字反推。
