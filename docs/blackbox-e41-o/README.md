# E41-O　精修从哪一步开始损害跨视角表现？

**维持 E31 为默认方案，不改变 E40 门槛，暂不立项统一预警器或单一环节算法改动。** 本轮冻结 E40-O（提交 `5b25430`）的全部灯阵与 72 条原生 LM 轨迹，不做重新优化，依次完成 P0（18 次冷启动噪声、173 端点与 65 次独立 L 复拍、48 组 L/R 四组合对账）、P1（1,439 去重状态、1,482 轨迹事件与双时间轴穿越分析）和 P2（18 组比较的 143 个调半状态、Embree 反投影可见性与信号流失分解、84 个 A/D 材质复查）。

![9 个核心比较的相机图数双侧轨迹](examples/trajectories-core9.png)

## 关键结果

- **8/9 严重退化在最后接受步 `(L, L)` 即已发生；仅 `H-C alchemist-overlap` 由最终 2 cm 位置探针 `R` 触发**（且所属 `Alchemist C` 整层因 `BK_AlchemistHouse` 墙体 53–84 nm 共面重叠在 V4 固定 3 像素上出现跨进程绘制序翻转，已按失败批次留痕并在归因中严格分口径报告）。
- **全部 1,482 条轨迹事件的采样训练损失 `F` 与原求解日志零失配**；36 臂 C3 的 §2.3 线性缩放 L 估算与原生复拍偏差 ≤ `1.94e-6`。
- **瞬时严重在正常对照中普遍存在**：48 组比较中 33 组曾触及首次严重、23 组触及持续严重，但 18/23 随后自行恢复；其中 `H-C museum-overlap`、`H-A inside-spread` 与 `P1-H1 museum-spread` 最终严重段均在单侧停步、另一侧独自推进后形成。
- **跨场景机制异质，未达单机制立项门槛**：严格剔除 `Alchemist C` 后的 44 组复现比较中，五类机制（未覆盖、可见缺响应、显示压缩、采样漏掉、被他区抵消）均未达到“至少两个场景且配对对照无同等变化”的立项条件；3 例 H-C 严重退化在事件当次切换至原材质 A 或中性漫反射 D 后全部消失。

## 阅读与复核入口

| 目的 | 入口 |
|---|---|
| 看完整诊断结论、立项核验与下一步建议 | [决策与分析](decision.md) · [9 例双侧轨迹图](examples/trajectories-core9.png) · [H-C 材质复查图](examples/material-replay-HC.png) |
| 核对 P0 噪声、端点对账与 L/R 四组合 | [noise.csv](noise.csv) · [endpoint-check.csv](endpoint-check.csv) · [last-vs-return.csv](last-vs-return.csv) · [alchemist-c-coplanar-audit.csv](alchemist-c-coplanar-audit.csv) |
| 查 P1 全量轨迹与双时间轴穿越事件 | [events.csv](events.csv) · [trajectory.csv](trajectory.csv) · [crossings.csv](crossings.csv) · [aligned-events.csv](aligned-events.csv) |
| 查 P2 逐灯差分、训练覆盖与材质复查 | [controls.csv](controls.csv) · [p2-timepoints.csv](p2-timepoints.csv) · [lamp-response.csv](lamp-response.csv) · [p2-gram.csv](p2-gram.csv) · [coverage.csv](coverage.csv) · [material-replay.csv](material-replay.csv) |
| 查成本、协议与离线独立复核 | [cost.csv](cost.csv) · [protocol.json](protocol.json) · [receipts.zip](receipts.zip) · [复核说明](reproduce.md) · [独立核验脚本](../../mvp/e41_verify.py) · [文件摘要](hashes.txt) |
