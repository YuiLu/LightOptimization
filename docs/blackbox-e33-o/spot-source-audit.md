# S0 — 原生 URP Spot 实现核对

| 路径（安装的 URP 14.0.12 / 冻结工程） | 已核对行为 |
|---|---|
| `ShaderLibrary/RealtimeLights.hlsl:78–87,170–177` | `lightDirection` 从表面指向光源；Spot 角度项对 `dot(spotDirection, lightDirection)` 线性重映射，再 `saturate` 后平方。|
| `Runtime/UniversalRenderPipelineCore.cs:1655–1663,1687–1719` | 传入 `-localToWorld.GetColumn(2)`，与上述表面→灯方向相乘得到 `dot(forward, surface−light)`（后一项归一化）。Unity 的 inner/outer 是全角（度），取余弦前乘 `Deg2Rad × .5`；实际分母至少 `0.001`（余弦空间），不是最小 0.001°。无 inner 参数时才用旧的锥角回退。|
| `Runtime/Passes/AdditionalLightsShadowCasterPass.cs:715–737`；`Runtime/ShadowUtils.cs:145–156` | Spot 阴影矩阵来自 native `ComputeSpotShadowMatricesAndCullingPrimitives`，随后写入 atlas。固定灯位改方向不会改变灯到点连线，但会改变阴影投影、裁剪、采样和潜在 atlas 行为。|
| `Assets/LightingMvp/Editor/NativeRecoveryExperiment.cs:65–106` | 原生测试管线为 stock URP Forward+、额外灯逐像素、移除自定义 renderer features、额外灯阴影 atlas 2048、Medium 档 256、阴影距离 22m、HDR 64-bit、render scale 1、MSAA 1。|
| `Assets/LightingMvp/Runtime/NativeRenderBackend.cs:79–99,213–228`；`Editor/E23Study.cs:186–254` | HDR RGB、关相机后处理；`sign(x) log(1+abs(x)/P90)`，每视角按目标映射能量加权。不是 irradiance、深度或外部 renderer。|
| `Editor/E28Spot.cs:14–45,67–103` | 切基由单位光轴与确定性参考轴的叉积构造，球面指数映射，最终用 `Quaternion.LookRotation`；只有两个方向轴。默认方向探测步长 1°，常规方向半径 10°、上限 30°。只比较轴夹角；没有独立 roll。|
| `Editor/E27Search.cs:61–102,214–236`；`Editor/E24Jacobian.cs:19–88`；`Shaders/E25AnchoredFd.compute:55–106` | H1 用目标对应 shadow mode 的原生映射逐轴 FD。C3-A 的 XYZ 和 Spot 切轴以 Shadow Off 探测，测 `Hard(center)+Off(probe)−Off(center)` 并应用同一目标映射；其余列直接在目标模式差分（主臂为 Hard）。历史 Off C3-A 仍用 Hard anchor，因而 Off 目标、H1-Off 和 C3-A 不是同一个导数。|

无保护项介入时，标准 Lit 的角度衰减在核心与锥外饱和，过渡带方向敏感；余弦分母保护介入时以实际公式为准。角度响应实验测的是整个原生 RGB 输出，而非只测该照明函数。
