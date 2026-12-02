# E35-C · Support 选择、候选池规模与新几何

完成 58 个新原生恢复臂和 16 组跨场景配对，其中 4 组沿用 E34 Inside Stage。物理成功要求所有灯一一匹配后分别满足位置误差 ≤5 cm、相对强度误差 ≤5%。沿用冻结 E31 L0 `96457d7`，每个恢复臂 300 秒。统一使用 Unity 2022.3.62f3c1、URP 14.0.12、D3D11、448×256 线性 HDR 和固定白色 Point 灯。

## A Room 七灯 Support 选择

每个种子共 256 个候选，包含同一序列的 249 个均匀点与 7 个精确位置。按种子打乱 ID，再逐臂核对原生 OLAT SHA。精确位置与物理真值标记仅供离线计算召回。四个 E34 K7-A/B 精确位置与强度对照均通过。Oracle 恢复单列。

| 选择器 | ≥6 个注入位置的种子数 | 物理通过 | 相对 S0 新通过 | 初值瓶颈中位数 cm |
| --- | ---: | ---: | ---: | ---: |
| S0 | 0/4 | 0/4 | 0 | 245.20 |
| S-B16 | 2/4 | 1/4 | 1 | 154.19 |
| S-Swap | 0/4 | 1/4 | 1 | 157.78 |
| S-HardTop8 | 2/4 | 2/4 | 2 | 117.53 |

S-HardTop8 在同池同 L0 下新增 2 次恢复，支持将 Room 七灯的部分失败归因于 Support 选择。该臂的注入召回为 2/4 个种子达到至少 6/7，验收要求 3/4。S-B16 固定宽度 16，每次最多 8 个扩展。S-Swap 做两轮 one-out 和 two-out-with-refill。各臂作 bounded NNLS，候选通过完整 Signed-Log 抢占，最多 8 套完整灯阵进入原生 Hard 选择。

[选择逐臂](selection-ablation.csv) · [逐灯召回与误差](k7-support-recall.csv)

## B Complex 七灯池规模

同种子的候选位置和原生 OLAT 列均逐列验证 U256 ⊂ U512 ⊂ U1024。选择统一用 S0。每盏灯到候选池的最近距离按 GT 顺序记录，独立于一对一的瓶颈配对。

| 池规模 | 完整 60 cm 覆盖 | 保留完整覆盖的初值 | 物理通过 | Candidate 中位数 s |
| --- | ---: | ---: | ---: | ---: |
| U256 | 0/4 | 0/4 | 0/4 | 3.43 |
| U512 | 3/4 | 0/4 | 0/4 | 6.57 |
| U1024 | 3/4 | 0/4 | 0/4 | 13.00 |

沿用 E34 Complex 七灯 3301 的注入上界，物理通过为 1。本轮扩大自然池的推广条件是完整覆盖与最终成功数同时提升。通过门槛的扩池规模数为 0。

[逐种子、逐灯距离、初值和时间](k7-pool-scale.csv)

## C 自然池复验

| 自然池 | S0 物理通过 | 替代臂物理通过 | S0 丢失已有覆盖 | 替代臂丢失已有覆盖 |
| --- | ---: | ---: | ---: | ---: |
| e34-stage-three / 3433 | 0 | 1 | 1 | 1 |
| e33-room-seven / 3319 | 0 | 0 | 1 | 1 |
| e33-complex-seven / 3319 | 0 | 0 | 0 | 0 |

自然池的 S-HardTop8 新增 1 次恢复。两个有完整覆盖的自然池仍出现选中 Support 丢失覆盖。Inside Stage 首个预备抓取出现异常暗帧，正式配对重新预热并由两臂共享同一份原生暗帧和 256 列 OLAT。承担实际抓取的臂记录 256 张 OLAT 与 2 张暗帧，复用臂分别记录 0 张原生 OLAT 和 256 列复用，原生 Hard 复核与 L0 仍逐臂计费。默认选择器在本轮继续采用 S0。

[自然池逐臂](natural-pool-selector.csv) · [验收及共享列 SHA](gates.json)

## D 两套新原生几何与 Inside Stage

Museum 和 Alchemist Demo 取自固定提交中的现成 .unity 文件，在已有 Light 工程下运行。依赖按场景引用导入。保留网格、变换与现有 Collider，运行时将外部材质映射为静态 URP Lit，关闭源场景灯光和 GI，用固定训练相机、独立留出相机以及 K2、K3 点灯重拍。新场景的 U64 是各自 G0/U256 的前 64 个位置和原生 OLAT 列。全部 4 个训练目标和 4 个留出目标的 Raw、Signed-Log 重拍损失均为 0。
独立抓取时有 3 组 Museum 前缀未通过逐位哈希，正式配对共享对应 U64 原生列，G0 补拍剩余 192 列。保留门槛使用包含 U64 抓取时间的 G0 保守单臂时间，原生图像账使用实际抓取次数。

- e35-museum 的场景文件写有 10 个 Light 组件，展开 Prefab 后共 10 个，其中 10 个启用。运行时适配了 12 种材质。 [源场景](https://github.com/jalagam-saineha/VR-Virtual-Museum/blob/a861c6bcaca3ebcd16649d2dc828944e389726e4/Assets/Scenes/MuseumScene.unity)
- e35-alchemist 的场景文件写有 6 个 Light 组件，展开 Prefab 后共 25 个，其中 23 个启用。运行时适配了 123 种材质。 [源场景](https://github.com/Praneet4042/TheForgottenHouse/blob/a56df0beff8920699ddc14dfdb5153218b15e9af/ForgottenHouse/Assets/BK_AlchemistHouse/Scenes/Scene.unity)

| 几何 | 配对数 | U64 通过 | G0 通过 | G0 胜/负/平 | 初值瓶颈中位数改善 | G0 最慢 Candidate s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| e35-museum | 6 | 3 | 4 | 1/0/5 | 58.3% | 3.17 |
| e35-alchemist | 6 | 1 | 3 | 2/0/4 | 24.0% | 3.02 |
| inside-stage | 4 | 3 | 2 | 1/2/1 | 26.6% | 2.75 |
| combined | 16 | 7 | 9 | 4/2/10 | 43.4% | 3.17 |

按物理成功数优先规则，合并样本的 G0 保留门槛通过。新场景审计覆盖 60 个选中位置与 60 个末值位置，记录 0 个 Collider 非法点与 0 条三角面重叠或封闭网格内点。选中几何在优化后独立审计，原生候选约束仍采用既有的 Collider 球测。

[16 组配对含 Raw/Log/Display 留出指标](new-geometry-paired.csv) · [选中与末值三角面检查](d-geometry-acquired.csv) · [源资产 SHA](scene-source-lock.json)

## E Signed-Log 与原生 Hard

| 代理 | 与原生 Hard top-1 同 ID | 排序翻转 / 可比较对 | 原生 Hard 图 |
| --- | ---: | ---: | ---: |
| Signed-Log | 12/12 | 3/336 | 96 |
| Raw | 10/12 | 38/336 | 96 |

排名表使用 A 中每个有两个及以上复核项的选择臂。Raw 负对照只给同一组已渲染候选重排，表中每个代理引用同一批 Hard 图。候选最终排序取真实完整灯阵的原生 Hard。
全矩阵实际记录 16,192 张 OLAT、163 张候选 Hard 复核、47,294 张 L0 评估和 63,815 张原生图。全图数还含预热和初始化。留出复拍单独记账。

[每臂复核排名](selector-hard-rerank.csv) · [细分预算](trial-budget.csv) · [归因记录](failure-ledger.csv)

## 复现与交接

在仓库已有 Light 工程下运行。先将 Museum 固定提交的 codeload ZIP 放到 `results/e35c/sources/museum-a861c6bcaca3ebcd16649d2dc828944e389726e4.zip`，将 TheForgottenHouse 的固定提交稀疏签出到 `results/e35c/sources/alchemist-source`，只检出 `ForgottenHouse/Assets/BK_AlchemistHouse`（`a56df0beff8920699ddc14dfdb5153218b15e9af`）。依赖目录和 SHA 可从源锁核验。

~~~powershell
python mvp/blackbox_e35c.py all --unity <Unity.exe> --spec <E35-C_candidate_next_experiments.md>
~~~

第三方原始资产由对应上游取得。对于优化线，可用盲包中的训练 RGB、候选灯阵和 `l0-replay.json`复播冻结 L0。JSONL 分别保存候选端交付时的 float32 坐标与强度，以及冻结 L0 归一化后首次原生帧的坐标、强度和目标值，两种状态各有哈希。新场景 GT 和留出 RGB 在独立评估包。

[完整灯阵 JSONL](actual-lamps.jsonl) · [优化盲包](optimizer-blind-handoff.zip) · [独立评估包](new-geometry-evaluator.zip) · [原生回执](native-evidence.zip) · [参数与哈希](manifest.json)
