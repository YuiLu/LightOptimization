using System;
using System.IO;
using System.IO.Compression;
using System.Linq;
using UnityEngine;
using Mapping = LightingMvp.NativeRenderBackend.HdrMapping;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        public static void BatchE30Parity()
        {
            try
            {
                E21RoomStudy.E30ParityPixels(Arg("-bbE30ParityInputs", ""), Arg("-bbOutput", ""));
                UnityEditor.EditorApplication.Exit(0);
            }
            catch (Exception error)
            {
                UnityEngine.Debug.LogException(error);
                UnityEditor.EditorApplication.Exit(1);
            }
        }

        private sealed partial class E21RoomStudy
        {
            private static double E30Log1p(double ratio) => ratio < 1e-4
                ? ratio * (1 - ratio * (.5 - ratio / 3)) : Math.Log(1 + ratio);

            private static double E30SignedDifference(double p, double m, double delta, double scale)
            {
                if ((p < 0) != (m < 0))
                {
                    double total = E30Log1p(Math.Abs(p) / scale) + E30Log1p(Math.Abs(m) / scale);
                    return p < 0 ? -total : total;
                }
                double difference = E30Log1p(Math.Abs(delta) / (scale + Math.Min(Math.Abs(p), Math.Abs(m))));
                return delta < 0 ? -difference : difference;
            }

            private static double E30ColumnValue(float hard, float off, float plus, float minus, double mask, double a, double b, int stencil, double scale)
            {
                double dp = mask * ((double)plus - off), dm = stencil == 1 ? 0 : mask * ((double)minus - off);
                double p = hard + dp, m = hard + dm;
                if (stencil == 3) return a * E30SignedDifference(p, m, mask * ((double)plus - minus), scale);
                double result = a * E30SignedDifference(p, hard, dp, scale);
                if (stencil == 2) result += b * E30SignedDifference(m, hard, dm, scale);
                return result;
            }

            private static void E30StableColumn(E23FrameObjective fit, float[] hard, float[] off, float[] plus, float[] minus,
                float[] mask, double step, int stencil, float[] column)
            {
                var (a,b) = E24Weights(step, stencil);
                for (int i = 0; i < column.Length; ++i)
                    column[i] = (float)(fit.weights[i / E23ChannelsPerView] * E30ColumnValue(hard[i], off[i], plus[i], minus[i],
                        mask == null ? 1 : mask[i / 3], a, b, stencil, fit.scale));
            }

            internal static void E30ParityPixels(string input, string output)
            {
                if (!Application.isBatchMode || !SystemInfo.supportsComputeShaders)
                    throw new InvalidOperationException("E30 numeric replay requires a native compute device in batch mode.");
                var files = Directory.GetFiles(input, "*.gz").OrderBy(x => x).ToArray();
                if (files.Length == 0) throw new InvalidDataException("No archived E29 probes supplied.");
                using var log = new StreamWriter(Path.Combine(output, "gpu-pixel-replay.csv"));
                log.WriteLine("case,target_sha256,axis,stencil,step,channels,backend,relative_l2,absolute_l2,cosine,max_v0,max_v1,max_v2,parity_pass");
                foreach (string file in files)
                {
                    using var stream = new BinaryReader(new GZipStream(File.OpenRead(file), CompressionMode.Decompress));
                    if (stream.ReadString() != "e29-parity-v1") throw new InvalidDataException("Unknown E29 pixel envelope.");
                    string target = stream.ReadString();
                    int n = stream.ReadInt32();
                    if (n != E23Channels) throw new InvalidDataException("Wrong E29 channel count.");
                    double scale = stream.ReadDouble();
                    var weights = Enumerable.Range(0, E19FitViews).Select(_ => stream.ReadDouble()).ToArray();
                    float[] ReadRgb()
                    {
                        var result = new float[n];
                        for (int i = 0; i < n; ++i) result[i] = stream.ReadSingle();
                        return result;
                    }
                    float[] hard = ReadRgb(), off = ReadRgb();
                    using var legacy = new E25GpuColumns(n, scale, weights, false);
                    using var candidate = new E25GpuColumns(n, scale, weights, true);
                    legacy.Anchor(hard, off); candidate.Anchor(hard, off);
                    while (true)
                    {
                        int axis;
                        try { axis = stream.ReadInt32(); }
                        catch (EndOfStreamException) { break; }
                        int stencil = stream.ReadInt32(); double step = stream.ReadDouble(); stream.ReadDouble();
                        Replay(Path.GetFileNameWithoutExtension(file), target, axis, stencil, step, scale, weights, hard, off,
                            ReadRgb(), ReadRgb(), legacy, candidate);
                    }
                }

                // Fixed values cover signed HDR, a lost anchor increment, and overflow-safe denominators.
                var hardValues = new[] { 2000f, -2000f, -.02f, .02f, -0f, 1e-8f, 2e38f, -2e38f, 1.2f };
                var offValues = new[] { .5f, .5f, .4f, .4f, 0f, 1e-8f, 2e38f, -2e38f, .7f };
                var plusValues = new[] { .500001f, .500001f, .45f, .36f, 1e-7f, 1.003e-8f, -2e38f, 2e38f, .73f };
                var minusValues = new[] { .499999f, .499999f, .35f, .46f, -1e-7f, .997e-8f, 1e38f, -1e38f, .67f };
                float[] Expand(float[] values) => Enumerable.Range(0, E23Channels).Select(i => values[i % values.Length]).ToArray();
                var synthetic = new[] { hardValues, offValues, plusValues, minusValues }.Select(Expand).ToArray();
                var w0 = new[] { .0003, .0002, .0004 };
                using var oldSynthetic = new E25GpuColumns(E23Channels,.38417816,w0,false);
                using var newSynthetic = new E25GpuColumns(E23Channels,.38417816,w0,true);
                oldSynthetic.Anchor(synthetic[0], synthetic[1]); newSynthetic.Anchor(synthetic[0], synthetic[1]);
                foreach (int stencil in new[] { 1, 2, 3 })
                foreach (double step in new[] { .003, -.003 })
                    Replay("synthetic_signed_extreme_hdr", "", 0, stencil, step, .38417816, w0,
                        synthetic[0], synthetic[1], synthetic[2], synthetic[3], oldSynthetic, newSynthetic);

                void Replay(string name, string target, int axis, int stencil, double step, double scale, double[] weights,
                    float[] hard, float[] off, float[] plus, float[] minus, E25GpuColumns legacy, E25GpuColumns candidate)
                {
                    int n = hard.Length;
                    var cpu = new float[n]; var old = new float[n]; var stable = new float[n]; var reference = new double[n];
                    legacy.Position(plus, minus, null, 0, step, stencil, old);
                    candidate.Position(plus, minus, null, 0, step, stencil, stable);
                    var (a,b) = E24Weights(step, stencil);
                    for (int i = 0; i < n; ++i)
                    {
                        double w = weights[i / E23ChannelsPerView];
                        float x = hard[i] + (plus[i] - off[i]), y = hard[i] + (minus[i] - off[i]);
                        double m = NativeRenderBackend.Map(y, Mapping.SignedLog, scale);
                        double p = NativeRenderBackend.Map(x, Mapping.SignedLog, scale);
                        double center = NativeRenderBackend.Map(hard[i], Mapping.SignedLog, scale);
                        cpu[i] = (float)(w * (stencil == 3 ? a * (p - m) : a * (p - center) + b * (m - center)));
                        reference[i] = w * E30ColumnValue(hard[i], off[i], plus[i], minus[i], 1, a, b, stencil, scale);
                    }
                    var oldCpu = cpu.Select(x => (double)x).ToArray();
                    Measure("legacy_cpu_to_fp64", cpu, reference);
                    Measure("legacy_gpu_to_fp64", old, reference);
                    Measure("stable_gpu_to_fp64", stable, reference);
                    Measure("legacy_gpu_to_legacy_cpu", old, oldCpu);
                    Measure("stable_gpu_to_legacy_cpu", stable, oldCpu);

                    void Measure(string backend, float[] values, double[] expected)
                    {
                        double rr = 0, vv = 0, rv = 0, ee = 0;
                        var maxima = new double[E19FitViews];
                        for (int i = 0; i < n; ++i)
                        {
                            double e = values[i] - expected[i];
                            rr += expected[i] * expected[i]; vv += (double)values[i] * values[i];
                            rv += values[i] * expected[i]; ee += e * e;
                            int v = i / E23ChannelsPerView;
                            maxima[v] = Math.Max(maxima[v], Math.Abs(e));
                        }
                        log.WriteLine(string.Join(",", name, target, axis, stencil, F(step), n, backend,
                            F(Math.Sqrt(ee) / Math.Max(1e-12,Math.Sqrt(rr))), F(Math.Sqrt(ee)),
                            F(rr > 0 && vv > 0 ? rv / Math.Sqrt(rr * vv) : double.NaN), string.Join(",", maxima.Select(F)),
                            Flag(Math.Sqrt(ee) <= Math.Max(1e-12, 1e-4 * Math.Sqrt(rr)))));
                    }
                }
            }
        }
    }
}
