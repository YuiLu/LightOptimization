# E42-O 复现与校验说明

在 `F:\Light\E38-O` 根目录执行以下命令（保持 `docs/blackbox-e39-o..e41-o` 与 `tmp/e40-o` 只读不变）：

1. **运行单元测试与归档 SHA-256 校验（无需 Unity）：**
   ```powershell
   $env:PYTHONPATH = "mvp;tmp/embree"
   python mvp/test_e42.py
   ```

2. **从冻结 `tmp/e40-o` 离线采集数据重跑全部 24 用例 E42-O 完整求解 + 原生缺陷修正 + Held-out Unity 评测：**
   ```powershell
   $env:PYTHONPATH = "mvp;tmp/embree"
   python mvp/e42_solver.py all
   python mvp/e42_defect_gn.py tmp/e42-o/e42_proxy_solutions.json tmp/e42-o/e42_gn_solutions.json
   python mvp/e42_eval.py tmp/e42-o/e42_gn_solutions.json e42-repro
   ```

3. **仅复拍已归档的 24 组灯阵（跳过代理拟合与求解，约 2 分钟）：**
   ```powershell
   $env:PYTHONPATH = "mvp;tmp/embree"
   python mvp/e42_eval.py docs/blackbox-e42-o/solutions-iter4.json e42-replay
   ```
