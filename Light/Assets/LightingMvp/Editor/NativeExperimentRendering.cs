using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using Mapping = LightingMvp.NativeRenderBackend.HdrMapping;
using Object = UnityEngine.Object;

namespace LightingMvp.Editor
{
    internal static class NativeExperimentRendering
    {
        internal const string PipelinePath = "Assets/Settings/URP-HighFidelity.asset";
        internal const string RendererPath = "Assets/Settings/URP-HighFidelity-Renderer.asset";
        internal const int FitWidth = 448, FitHeight = 256, ChannelsPerView = FitWidth * FitHeight * 3;

        internal sealed class ExperimentPipeline : IDisposable
        {
            private readonly RenderPipelineAsset originalGraphics = GraphicsSettings.defaultRenderPipeline;
            private readonly RenderPipelineAsset originalQuality = QualitySettings.renderPipeline;
            private readonly ScriptableRendererData renderer;
            internal UniversalRenderPipelineAsset Asset { get; }

            internal ExperimentPipeline()
            {
                var source = AssetDatabase.LoadAssetAtPath<UniversalRenderPipelineAsset>(PipelinePath);
                var sourceRenderer = AssetDatabase.LoadAssetAtPath<UniversalRendererData>(RendererPath);
                if (!source || !sourceRenderer) throw new FileNotFoundException("The experiment's reference URP assets are missing.");
                Asset = Object.Instantiate(source);
                renderer = Object.Instantiate(sourceRenderer);
                try
                {
                    Asset.hideFlags = renderer.hideFlags = HideFlags.HideAndDontSave;
                    Asset.name = "Black-box Classroom reference URP Forward+";
                    var rendererSettings = new SerializedObject(renderer);
                    rendererSettings.FindProperty("m_RendererFeatures").ClearArray();
                    rendererSettings.FindProperty("m_RendererFeatureMap").ClearArray();
                    rendererSettings.FindProperty("m_RenderingMode").intValue = (int)RenderingMode.ForwardPlus;
                    rendererSettings.ApplyModifiedPropertiesWithoutUndo();
                    var pipelineSettings = new SerializedObject(Asset);
                    var list = pipelineSettings.FindProperty("m_RendererDataList");
                    list.arraySize = 1;
                    list.GetArrayElementAtIndex(0).objectReferenceValue = renderer;
                    pipelineSettings.FindProperty("m_DefaultRendererIndex").intValue = 0;
                    pipelineSettings.FindProperty("m_AdditionalLightsShadowmapResolution").intValue = 2048;
                    pipelineSettings.FindProperty("m_AdditionalLightsShadowResolutionTierMedium").intValue = 256;
                    pipelineSettings.ApplyModifiedPropertiesWithoutUndo();
                    Asset.shadowDistance = 22;
                    Asset.msaaSampleCount = 1;
                    Asset.renderScale = 1;
                    Asset.hdrColorBufferPrecision = HDRColorBufferPrecision._64Bits;
                    if (!Asset.supportsAdditionalLightShadows || Asset.additionalLightsRenderingMode != LightRenderingMode.PerPixel)
                        throw new InvalidOperationException("Experiments require per-pixel additional lights and realtime shadows.");
                    GraphicsSettings.defaultRenderPipeline = Asset;
                    QualitySettings.renderPipeline = Asset;
                }
                catch { Dispose(); throw; }
            }

            public void Dispose()
            {
                QualitySettings.renderPipeline = originalQuality;
                GraphicsSettings.defaultRenderPipeline = originalGraphics;
                Object.DestroyImmediate(Asset);
                Object.DestroyImmediate(renderer);
            }
        }

        internal static double PositiveP90(float[] linear)
        {
            var positive = linear.Where(v => v > 0 && !float.IsInfinity(v)).ToArray();
            if (positive.Length == 0) throw new InvalidDataException("The target has no positive HDR energy.");
            int rank = (int)Math.Ceiling(.90 * positive.Length) - 1;
            int left = 0, right = positive.Length - 1;
            while (left < right)
            {
                int i = left, j = right;
                float pivot = positive[(left + right) / 2];
                while (i <= j)
                {
                    while (positive[i] < pivot) ++i;
                    while (positive[j] > pivot) --j;
                    if (i <= j) { (positive[i], positive[j]) = (positive[j], positive[i]); ++i; --j; }
                }
                if (rank <= j) right = j;
                else if (rank >= i) left = i;
                else break;
            }
            return Math.Max(1e-8, positive[rank]);
        }

        internal sealed class FrameObjective
        {
            private readonly Mapping mapping;
            private readonly float[] target;
            internal readonly double Scale;
            internal readonly double[] Weights;
            internal int Size => target.Length;

            internal FrameObjective(float[] rgb, Mapping mapping, double scale)
            {
                if (rgb.Length == 0 || rgb.Length % ChannelsPerView != 0)
                    throw new ArgumentException("Expected complete native RGB views.");
                this.mapping = mapping;
                Scale = scale;
                target = new float[rgb.Length];
                Weights = new double[rgb.Length / ChannelsPerView];
                for (int view = 0, k = 0; view < Weights.Length; ++view)
                {
                    double energy = 0;
                    for (int i = 0; i < ChannelsPerView; ++i, ++k)
                    {
                        float t = target[k] = NativeRenderBackend.Map(rgb[k], mapping, Scale);
                        energy += (double)t * t;
                    }
                    Weights[view] = 1 / Math.Sqrt(Weights.Length * (energy + 1e-12));
                }
            }

            internal double Evaluate(float[] rgb, float[] residual = null)
            {
                double loss = 0;
                int k = 0;
                foreach (double weight in Weights)
                {
                    double energy = 0;
                    int end = k + ChannelsPerView;
                    for (; k < end; ++k)
                    {
                        double delta = NativeRenderBackend.Map(rgb[k], mapping, Scale) - target[k];
                        if (residual != null) residual[k] = (float)(delta * weight);
                        energy += delta * delta;
                    }
                    loss += energy * weight * weight;
                }
                return loss;
            }
        }

        internal sealed class AnchoredColumns : IDisposable
        {
            private readonly ComputeShader shader;
            private readonly ComputeBuffer hard, off, plus, minus, mask, output, weights;
            private readonly int kernel, size;
            internal int Columns { get; private set; }
            internal double UploadSeconds { get; private set; }
            internal double SubmitSeconds { get; private set; }
            internal double ReadbackSeconds { get; private set; }

            internal AnchoredColumns(FrameObjective fit)
            {
                if (!SystemInfo.supportsComputeShaders) throw new NotSupportedException("Stable anchored FD requires compute shaders.");
                var asset = AssetDatabase.LoadAssetAtPath<ComputeShader>("Assets/LightingMvp/Shaders/E25AnchoredFd.compute");
                if (!asset) throw new InvalidOperationException("Missing stable anchored FD kernel.");
                shader = Object.Instantiate(asset);
                size = fit.Size;
                try
                {
                    kernel = shader.FindKernel("StableAnchoredFd");
                    hard = new ComputeBuffer(size, sizeof(float)); off = new ComputeBuffer(size, sizeof(float));
                    plus = new ComputeBuffer(size, sizeof(float)); minus = new ComputeBuffer(size, sizeof(float));
                    // The frozen kernel declares a mask buffer. The C3 model dispatches unmasked.
                    mask = new ComputeBuffer(size / 3, sizeof(float)); output = new ComputeBuffer(size, sizeof(float));
                    shader.SetBuffer(kernel, "_Hard", hard); shader.SetBuffer(kernel, "_Off", off);
                    shader.SetBuffer(kernel, "_Plus", plus); shader.SetBuffer(kernel, "_Minus", minus);
                    shader.SetBuffer(kernel, "_Mask", mask); shader.SetBuffer(kernel, "_Column", output);
                    shader.SetFloat("_Scale", (float)fit.Scale);
                    shader.SetInt("_Length", size);
                    shader.SetInt("_ViewChannels", ChannelsPerView);
                    shader.SetInt("_Masked", 0);
                    weights = new ComputeBuffer(fit.Weights.Length, sizeof(float));
                    weights.SetData(fit.Weights.Select(w => (float)w).ToArray());
                    shader.SetBuffer(kernel, "_Weights", weights);
                }
                catch { Dispose(); throw; }
            }

            internal void Anchor(float[] h, float[] o)
            {
                long start = Stopwatch.GetTimestamp();
                hard.SetData(h);
                off.SetData(o);
                UploadSeconds += SecondsSince(start);
            }

            internal void Position(float[] p, float[] m, double d, int stencil, float[] result)
            {
                long start = Stopwatch.GetTimestamp();
                plus.SetData(p);
                if (stencil != 1) minus.SetData(m);
                UploadSeconds += SecondsSince(start);
                start = Stopwatch.GetTimestamp();
                double a = (stencil == 3 ? .5 : stencil == 2 ? 2 : 1) / d;
                double b = stencil == 1 ? 0 : -.5 / d;
                shader.SetFloat("_A", (float)a); shader.SetFloat("_B", (float)b); shader.SetInt("_Stencil", stencil);
                shader.Dispatch(kernel, (size + 255) / 256, 1, 1);
                SubmitSeconds += SecondsSince(start);
                start = Stopwatch.GetTimestamp();
                output.GetData(result);
                ReadbackSeconds += SecondsSince(start);
                ++Columns;
            }

            private static double SecondsSince(long start) => (double)(Stopwatch.GetTimestamp() - start) / Stopwatch.Frequency;

            public void Dispose()
            {
                hard?.Dispose(); off?.Dispose(); plus?.Dispose(); minus?.Dispose();
                mask?.Dispose(); output?.Dispose(); weights?.Dispose();
                if (shader) Object.DestroyImmediate(shader);
            }
        }

        internal sealed class ShadowAtlasObserver : IDisposable
        {
            private const BindingFlags Fields = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;
            private static readonly FieldInfo features = typeof(ScriptableRenderer).GetField("m_RendererFeatures", Fields);
            private static readonly FieldInfo shadowPass = typeof(UniversalRenderer).GetField("m_AdditionalLightsShadowCasterPass", Fields);
            private readonly AtlasFeature feature;
            private readonly Light[] lamps;
            private List<ScriptableRendererFeature> attached;
            private string signature;

            internal ShadowAtlasObserver(Light[] lights)
            {
                lamps = lights;
                feature = ScriptableObject.CreateInstance<AtlasFeature>();
                feature.hideFlags = HideFlags.HideAndDontSave;
                feature.observe = Read;
            }

            internal string Observe(Action render)
            {
                if (attached != null) throw new InvalidOperationException("A shadow atlas observation is already in progress.");
                signature = null;
                RenderPipelineManager.beginCameraRendering += Attach;
                try
                {
                    render();
                    return signature ?? throw new InvalidOperationException("The URP atlas observer did not execute.");
                }
                finally
                {
                    RenderPipelineManager.beginCameraRendering -= Attach;
                    attached?.Remove(feature);
                    attached = null;
                }
            }

            private void Attach(ScriptableRenderContext context, Camera camera)
            {
                if (attached != null) return;
                var renderer = camera.GetUniversalAdditionalCameraData().scriptableRenderer;
                if (!(renderer is UniversalRenderer)) throw new InvalidOperationException("Atlas audit needs the URP Universal Renderer.");
                attached = features?.GetValue(renderer) as List<ScriptableRendererFeature>;
                if (attached == null) throw new InvalidOperationException("Could not observe the active renderer features in URP 14.");
                attached.Add(feature);
            }

            private void Read(ref RenderingData data)
            {
                var renderer = data.cameraData.camera.GetUniversalAdditionalCameraData().scriptableRenderer;
                var pass = shadowPass?.GetValue(renderer) ?? throw new InvalidOperationException("Missing additional-light shadow pass.");
                var type = pass.GetType();
                var visible = data.lightData.visibleLights;
                var shadow = data.shadowData;
                var present = Enumerable.Range(0, visible.Length).Select(i => Array.IndexOf(lamps, visible[i].light) + 1)
                    .Where(l => l > 0).OrderBy(l => l);
                var slices = type.GetField("m_AdditionalLightsShadowSlices", Fields)?.GetValue(pass) as ShadowSliceData[];
                var plane = type.GetField("m_GlobalShadowSliceIndexToPerLightShadowSliceIndex", Fields)?.GetValue(pass) as List<int>;
                var map = type.GetField("m_ShadowSliceToAdditionalLightIndex", Fields)?.GetValue(pass) as List<int>;
                var indices = type.GetField("m_AdditionalLightIndexToVisibleLightIndex", Fields)?.GetValue(pass) as int[];
                var guard = type.GetMethod("GetPointLightShadowFrustumFovBiasInDegrees", BindingFlags.NonPublic | BindingFlags.Static);
                if (map == null || indices == null || plane == null || guard == null)
                    throw new InvalidOperationException("URP 14 atlas metadata is unavailable.");
                var faces = new List<(int lamp, int face, string record)>();
                if (slices != null)
                {
                    for (int i = 0; i < Math.Min(map.Count, slices.Length); ++i)
                    {
                        int index = indices[map[i]];
                        if (index < 0 || index >= visible.Length) continue;
                        var visibleLight = visible[index];
                        var lamp = visibleLight.light;
                        int id = Array.IndexOf(lamps, lamp) + 1;
                        var slice = slices[i];
                        if (id <= 0 || !lamp || !lamp.enabled || lamp.shadows == LightShadows.None || slice.resolution <= 0) continue;
                        var bias = ShadowUtils.GetShadowBias(ref visibleLight, index, ref shadow, slice.projectionMatrix, slice.resolution);
                        float angle = (float)guard.Invoke(null, new object[] { slice.resolution, lamp.shadows == LightShadows.Soft });
                        string F(double value) => value.ToString("G17", CultureInfo.InvariantCulture);
                        faces.Add((id, plane[i], $"{id}:{plane[i]}:{slice.resolution}:{slice.offsetX}:{slice.offsetY}:{F(bias.x)}:{F(bias.y)}:{F(angle)}"));
                    }
                }
                var atlas = faces.Count == 0 ? null : type.GetField("m_AdditionalLightsShadowmapHandle", Fields)?.GetValue(pass) as RTHandle;
                signature = $"{atlas?.rt?.width ?? 0}x{atlas?.rt?.height ?? 0}|{string.Join(";", present)}|" +
                    string.Join(";", faces.OrderBy(f => f.lamp).ThenBy(f => f.face).Select(f => f.record));
            }

            public void Dispose() => Object.DestroyImmediate(feature);

            private sealed class AtlasFeature : ScriptableRendererFeature
            {
                internal delegate void Observe(ref RenderingData data);
                internal Observe observe;
                private AtlasPass pass;
                public override void Create() => pass = new AtlasPass(this);
                public override void AddRenderPasses(ScriptableRenderer renderer, ref RenderingData renderingData) => renderer.EnqueuePass(pass);

                private sealed class AtlasPass : ScriptableRenderPass
                {
                    private readonly AtlasFeature feature;
                    internal AtlasPass(AtlasFeature feature)
                    {
                        this.feature = feature;
                        renderPassEvent = RenderPassEvent.BeforeRenderingOpaques;
                    }
                    public override void Execute(ScriptableRenderContext context, ref RenderingData renderingData) => feature.observe(ref renderingData);
                }
            }
        }
    }
}
