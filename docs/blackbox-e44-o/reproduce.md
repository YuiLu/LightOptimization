# E44-O Reproduction Guide

All commands run from the repository root `F:\Light\E38-O`.

## Part A: BK_AlchemistHouse Mixed Point + Spot + Optional Global Ambient
Requires E42 proxy cache (`E42_PROXY_CACHE`, default `tmp/e42-o/proxy_cache`) and E43 stylized proxy (`E43_WORK/matfree-alchemist-S.pt`).

```powershell
# 1. Capture exact Material-Free ambient sensitivity g_amb(x) & render Mixed Point+Spot GT benchmarks
python mvp/e44_mixed_host.py

# 2. Run controlled fit_global=False vs fit_global=True and Stylized K=10 mixed solves + Live Native Defect-GN
python mvp/e44_mixed_solver.py
```

## Part B: Real Honkai: Star Rail `Mar7thRoom.unity` (StarRail Deferred `CRP-PipelineAsset`)
Requires the local `LightOptimize` Unity project (`MAR7TH_PROJECT`, default `F:\Light\LightOptimize`) and Unity `2022.3.42f1` (`MAR7TH_UNITY`). The bridge stages a temporary Editor script inside a context manager and removes it automatically on exit.

```powershell
# 1. Export Mar7thRoom geometry (MeshRenderer + SkinnedMeshRenderer), build Embree cubes/pool,
#    capture 3x513 StarRail CRP probes, fit Material-Free proxy, and render M1 & M2 steady-state GT targets
python mvp/e44_mar7th_host.py

# 2. Run Unknown-K + Unknown-Type mixed reconstruction + Live Native StarRail CRP Defect-GN + held-out V3/V4 eval
python mvp/e44_mar7th_solver.py
```

## Verification (No Unity Required)
```powershell
python mvp/test_e43_e44.py
```
