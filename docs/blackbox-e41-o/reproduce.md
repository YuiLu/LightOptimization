# E41-O 独立复核与原生回放说明

## 1. 仅读取仓库的离线复核（无需 Unity、GPU 或本地原图缓存）

检出本提交后，在仓库根目录使用 Python 3.10+、NumPy 和 SciPy 运行以下全部核验（保留 Python 断言，同时确认 E39-O 与 E40-O 保持只读未改）：

```powershell
$env:PYTHONPATH='mvp;tmp/embree'
python mvp/e39_verify.py
python mvp/e40_verify.py
python mvp/test_e40.py -q
python mvp/e41_verify.py
python mvp/test_e41.py -q
```

[e41_verify.py](../../mvp/e41_verify.py) 独立完成以下核验：
1. 校验 `docs/blackbox-e39-o/hashes.txt`、`docs/blackbox-e40-o/hashes.txt` 只读完整，校验 `docs/blackbox-e41-o/hashes.txt` 与 [source-index.csv](source-index.csv) 覆盖全部交付产物与源码；
2. 直接从 `docs/blackbox-e40-o/solver.zip` 与 `returned.csv` 独立重建 72 条轨迹、1,482 个事件、1,439 个去重状态与 173 个端点状态，逐行比对 [events.csv](events.csv)；
3. 从 `docs/blackbox-e40-o/contrasts.csv` 独立重建 9 组严重/正常配对，比对 [controls.csv](controls.csv)；
4. 核对 18 次冷启动噪声（[noise.csv](noise.csv)）、216 项端点对账与 `Alchemist C` 固定 3 像素共面墙缝审计（[endpoint-check.csv](endpoint-check.csv)、[alchemist-c-coplanar-audit.csv](alchemist-c-coplanar-audit.csv)），并独立重算全部 48 组四组合（[last-vs-return.csv](last-vs-return.csv)）；
5. 核对 1,482 条轨迹的去重一致性、逐镜分子分母和 `F` 零失配（[trajectory.csv](trajectory.csv)），不调用主实现代码独立在 `cameras_net` 与 `billed_s` 双轴重算全部 48 组事件并比对 [crossings.csv](crossings.csv)；
6. 从 [p2-gram.csv](p2-gram.csv) 与 `evaluation.zip/rigs.json` 独立枚举 7! 几何排列重算 P2 全部逐灯占比、动态 `E_geo_dyn`/`E_rest_dyn` 与固定 R 映射 `E_geo_fixR`/`E_rest_fixR`，比对 [lamp-response.csv](lamp-response.csv)；
7. 校验 [coverage.csv](coverage.csv)、[material-replay.csv](material-replay.csv)、[cost.csv](cost.csv)、[receipts.zip](receipts.zip)（含全部图集与槽序回执，零本机路径泄露）及 11 张诊断图板。

## 2. 本机原生回放流程（Windows + Unity 2022.3.62f3c1）

沿用 E39/E40 的同一套本机环境与共享临时工程（`tmp/e37-o/preflight-project`，URP 14.0.12、Forward+、D3D11、448×256、4 工作线程），并依赖本地 E39 几何缓存（`tmp/e39-o/V/geometry/`）与 E40 原图缓存（`tmp/e40-o/evaluation/`、`tmp/e40-o/online/p0/targets/`）。全流程不重新运行任何优化器，只重放封存灯阵；`Alchemist C` 严格逐任务冷启动，其余场景材质按批执行。每个状态有独立 `complete` 标记，支持断点续跑。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:LOKY_MAX_CPU_COUNT='4'
$env:PYTHONIOENCODING='utf-8'
$env:PYTHONPATH='mvp;tmp/embree'

python -u mvp/e41_manifest.py   # 锁定清单与对照表
python -u mvp/e41_p0.py         # 18 次噪声冷启动 + 173 端点 + 65 独立 L 复拍 + 四组合对账
python -u mvp/e41_p1.py all     # 分阶段补全 1,439 状态 + 双轴轨迹与穿越事件
python -u mvp/e41_p2.py         # 143 调半状态 + 15 GT + 84 A/D 材质复测 + Embree 覆盖与信号分解
python -u mvp/e41_examples.py   # 生成 11 张同曝光诊断图板与轨迹图
python -u mvp/e41_report.py     # 汇总成本、归档 receipts.zip、写入 protocol.json 与 hashes.txt
```

## 3. 交付文件索引

| 文件 | 用途 |
|---|---|
| [protocol.json](protocol.json) · [hashes.txt](hashes.txt) · [source-index.csv](source-index.csv) | 冻结版本、依赖摘要、噪声与容差、代码及产物 SHA-256 |
| [events.csv](events.csv) · [controls.csv](controls.csv) · [noise.csv](noise.csv) | 1,482 轨迹事件清单、9 组冻结配对对照、18 次冷启动噪声 |
| [endpoint-check.csv](endpoint-check.csv) · [last-vs-return.csv](last-vs-return.csv) · [alchemist-c-coplanar-audit.csv](alchemist-c-coplanar-audit.csv) | 216 项端点对账、§2.3 L 估算校验、48 组 L/R 四组合与共面墙缝审计 |
| [trajectory.csv](trajectory.csv) · [crossings.csv](crossings.csv) · [aligned-events.csv](aligned-events.csv) | 72 条完整五镜曲线与 48 组双时间轴穿越事件 |
| [p2-timepoints.csv](p2-timepoints.csv) · [lamp-response.csv](lamp-response.csv) · [p2-gram.csv](p2-gram.csv) · [coverage.csv](coverage.csv) · [material-replay.csv](material-replay.csv) | P2 逐灯差分、动态/固定 R 几何配对、Embree 三容差反投影与 A/D 材质复查 |
| [cost.csv](cost.csv) · [native-cost.csv](native-cost.csv) · [process-cost.csv](process-cost.csv) · [receipts.zip](receipts.zip) | 实际采图、耗时、磁盘统计与全部紧凑原生回执 |
| [decision.md](decision.md) · [examples/](examples/) | 完整诊断结论、立项条件检验与 11 张同曝光诊断图板 |
