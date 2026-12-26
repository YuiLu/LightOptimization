# E43-O Reproduction Guide

All commands run from the repository root `F:\Light\E38-O` with the project Python environment (PyTorch, NumPy, SciPy, Pillow, Embree) and Unity `2022.3.62f3c1` configured via `mvp/blackbox_e38_o_lock.py`.

## Prerequisites
- E40/E42 preflight project (`tmp/e37-o/preflight-project`) and Alchemist pool (`tmp/e40-o/pool/alchemist/stream.csv`).
- Material-Free proxy cache for `alchemist-A` and `alchemist-C` (set via `E42_PROXY_CACHE`, default `tmp/e42-o/proxy_cache`).

## Step 1: Acquire Real Forward+ Stylized Probes & Render GT Benchmarks
```powershell
python mvp/e43_host.py
```
This non-destructively stages the Forward+ `StylizedPointResponse.shader` and `E43RgbEval` oracle into the disposable preflight project, captures 512-dir probes for `alchemist-S`, fits `matfree-alchemist-S.pt`, renders strictly display-only training targets (`V0, T1, T2`) and held-out references (`V3, V4`), and automatically restores the preflight project.

## Step 2: Run Unknown-K + RGB + Variable-Range Solver & Live Native Defect-GN
```powershell
python mvp/e43_solver.py
```
Outputs recovered rigs and native Unity held-out metrics to `tmp/e43-o/e43_results.json`.

## Step 3: Verify Unit Tests & Archive SHA-256 Hashes
```powershell
python mvp/test_e43_e44.py
```
