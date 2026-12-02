# E34-C · 候选几何、OLAT 一致性和七灯诊断

沿用 E33-C `573e7bb`、E32-O `bbb4628` 与冻结 E31 L0 `96457d7`。原生 Unity 448×256 线性 HDR、Forward+、Hard、白色 Point，强度范围 0.055–9，Range 9 m。每个恢复臂上限 300 秒，成功要求每盏灯一对一匹配满足 5 cm 和 5%。 [冻结配置与哈希](manifest.json)

## A Mesh 与 Collider 审计

Complex 的 11648 条池点记录中，有 313 条与缺少直接 Collider 的真实三角网格冲突，其中 95 条命中无层级 Collider 且无 AABB 重叠的网格。150 个初始选中灯位、17 个 GT 灯位上的对应冲突为 0 与 0。记录按试次保留，同一位置可出现在多个试次。MeshFree 配对门槛未触发。
以 AABB 限制候选面搜索，再计算三角面最短距离和 6 cm 球交。封闭且定向一致的网格另外计算立体角内点。开口网格保留表面交叉。 [逐点审计](mesh-candidate-overlap.csv) · [渲染几何](mesh-renderers.csv) · [类别计数](mesh-summary.csv)

## B 原生 OLAT 叠加

完成 36 套固定灯阵、564 张原生图。等强度单灯叠加的最大 Hard 相对 L2 为 6.08%（`B-complex-near3-1109-S1`），所有 Off 对照的最大误差为 7.3e-08。结果支持把偏差归类为 Hard 可见性或阴影相关交互。
Complex-near3 的六套盲选组合中，标称强度 2 的线性 OLAT 预测相对原生多灯 Hard Signed Log 排名，代理用 Signed Log 时翻转 0/14，用 Raw 时翻转 2/14。对照只覆盖这些已测组合。
最大偏差样本中，0.9% 的高响应像素贡献 78.9% 的误差能量，阴影梯度代理区贡献 12.8%。阴影梯度来自 Hard−Off 图像的空间差分。

| 固定 GT 前缀 | K1 Hard | K2 Hard | K3 Hard | K7 Hard | K7 Off |
| --- | ---: | ---: | ---: | ---: | ---: |
| e33-room-seven | 0 | 8.73e-07 | 0.00768 | 0.00332 | 5.83e-08 |
| e33-complex-seven | 0 | 8.61e-07 | 0.00406 | 0.00604 | 6.02e-08 |

[Raw/Log/Display 与像素分位](olat-additivity.csv) · [排序对照](olat-ranking.csv) · [抓图与图集回执](olat-native-frames.csv)

## C 七灯 Oracle

| 试次 | 实际查询 | 选中注入灯数 | 初始 Hard F | 末值瓶颈 cm | 物理通过 | 原生图数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| e33-room-seven-K7-A | 0 | — | 1.881e-15 | 0.00 | 1 | 131 |
| e33-complex-seven-K7-A | 0 | — | 1.237e-15 | 0.00 | 1 | 130 |
| e33-room-seven-K7-B | 7 | — | 1.69e-08 | 0.01 | 1 | 256 |
| e33-room-seven-3301-K7-C | 256 | 2 | 0.007602 | 25.38 | 0 | 2051 |
| e33-room-seven-3319-K7-C | 256 | 1 | 0.01472 | 269.95 | 0 | 1160 |
| e33-complex-seven-K7-B | 7 | — | 4.809e-08 | 0.00 | 1 | 76 |
| e33-complex-seven-3301-K7-C | 256 | 7 | 4.809e-08 | 0.00 | 1 | 325 |
| e33-complex-seven-3319-K7-C | 256 | 7 | 4.809e-08 | 0.00 | 1 | 325 |

K7-A 与 K7-B 在两套场景都通过。Room 的两个 K7-C 完整池均含 7 个精确位置，S0 分别选中 2、1 个，二者均未恢复。Complex 的两个 K7-C 各选满七个注入点并恢复，原始 G0 均未通过，60 cm 池匹配为 6 与 5。
原始 E33 U64/G0 八条作为同输入历史对照。每个位置与每盏灯强度、首次 LM 姿态、选中 ID、NNLS 状态和边界记录在回执中。 [Oracle 阶梯](k7-oracle-ladder.csv) · [实际初值](k7-initial-rigs.jsonl) · [失败证据](failure-ledger.csv)

## D 新几何配对

使用发布者原生 `Scn_InsideMood.unity`，固定于 `f55fb25`。源场景有 9 个 Light 组件，其中 9 个启用。沿用原 Main Camera，另固定两台独立留出视角。可见网格与 Collider 在候选采样前完成审计，GT 的五个灯位均通过。 [原始场景与许可](https://github.com/freesleeperr/inside-stage-unity/tree/f55fb25a9031a940821998470cd87336ad75ef6b/Samples~/InsideStageDemo) · [资产锁定](scene-source-lock.json) · [预审](new-scene-mesh-preflight.csv)

留出预审发现原湿地材质随时间改变。正式捕获在内存中固定波纹速率为零，训练和留出统一重新捕获并通过 1e-12 重拍门槛。 [复拍修订](capture-amendment.json)

| GT / 种子 | U64 物理通过 | G0 物理通过 | U64 / G0 初值瓶颈 cm | U64 / G0 留出 Log NRMSE | U64 / G0 原生图 |
| --- | ---: | ---: | ---: | ---: | ---: |
| e34-stage-two / 3407 | 1 | 0 | 492.6 / 303.6 | 2.928e-07 / 0.04181 | 2273 / 418 |
| e34-stage-two / 3433 | 1 | 1 | 166.2 / 39.1 | 4.677e-07 / 5.406e-07 | 220 / 355 |
| e34-stage-three / 3407 | 0 | 1 | 435.6 / 222.9 | 0.1712 / 0.0008679 | 294 / 482 |
| e34-stage-three / 3433 | 1 | 0 | 281.2 / 347.7 | 0.001308 / 0.211 | 317 / 704 |

G0 与 U64 在该场景的结果为 2/4 与 3/4。对照仅包含两个 GT，每个 GT 使用两种候选随机种子。按登记规则，这个场景优先保留 U64 参考。 [配对及 20/30/60 cm 覆盖](new-scene-paired.csv) · [逐臂时延和误差](new-scene-trials.csv) · [训练与留出图](new-scene-native.png)

E 的条件是应用侧具备可靠漫游参考。本轮只取得受控留出，因此保留了单视角主矩阵。 [条件回执](gates.json)

## 复现与交接

使用仓库已有 `Light/` 工程和 Unity 2022.3.62f3c1。随报告提供的 MIT 静态资产会自动导入。

```powershell
python mvp/blackbox_e34c.py all --unity <Unity.exe> --spec <E34-C_candidate_diagnostic_requirements.md>
```

[原生回执与最强偏差样本的帧](native-evidence.zip) · [新场景盲包](new-scene-blind-inputs.zip) · [独立评估包](new-scene-offline-evaluator.zip) · [静态场景资产](inside-stage-native.zip)
