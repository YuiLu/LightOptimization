using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Runtime.InteropServices;
using UnityEditor;
using UnityEngine;
using Lm = LightingMvp.ImageJacobianLm;
using Object = UnityEngine.Object;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed partial class E21RoomStudy
        {
            private sealed class E31GpuNormal : IDisposable
            {
                [StructLayout(LayoutKind.Sequential)]
                private struct Pair { internal int left, right; }
                private const int Tiles = 32;
                private readonly int width, length, kernel;
                private readonly ComputeShader shader;
                private readonly ComputeBuffer inputs, indices, partials;
                private readonly Pair[] pairs;
                private readonly float[] output;
                internal double Upload, Submit, Readback, Finish;
                internal long Bytes => 4L * (width + 1) * length + 8L * pairs.Length + 4L * output.Length;

                internal E31GpuNormal(int width, int length)
                {
                    if (!SystemInfo.supportsComputeShaders) throw new NotSupportedException("E31 dense Gram needs compute shaders.");
                    this.width = width; this.length = length;
                    var asset = AssetDatabase.LoadAssetAtPath<ComputeShader>("Assets/LightingMvp/Shaders/E31Normal.compute");
                    if (!asset) throw new InvalidDataException("Missing E31 dense Gram shader.");
                    shader = Object.Instantiate(asset);
                    pairs = new Pair[width * (width + 1) / 2 + width];
                    int pair = 0;
                    for (int i = 0; i < width; ++i)
                    {
                        for (int j = 0; j <= i; ++j) pairs[pair++] = new Pair { left = i, right = j };
                        pairs[pair++] = new Pair { left = i, right = width };
                    }
                    output = new float[pairs.Length * Tiles];
                    try
                    {
                        kernel = shader.FindKernel("ReduceDenseGram");
                        inputs = new ComputeBuffer(checked((width + 1) * length), sizeof(float));
                        indices = new ComputeBuffer(pairs.Length, 2 * sizeof(int));
                        partials = new ComputeBuffer(output.Length, sizeof(float));
                        indices.SetData(pairs);
                        shader.SetBuffer(kernel, "_Inputs", inputs);
                        shader.SetBuffer(kernel, "_Pairs", indices);
                        shader.SetBuffer(kernel, "_Partials", partials);
                        shader.SetInt("_Length", length);
                        shader.SetInt("_Tiles", Tiles);
                    }
                    catch { Dispose(); throw; }
                }

                internal void Fill(float[][] columns, float[] residual, double[,] h, double[] g)
                {
                    long t = Stopwatch.GetTimestamp();
                    for (int i = 0; i < width; ++i) inputs.SetData(columns[i], 0, i * length, length);
                    inputs.SetData(residual, 0, width * length, length);
                    Upload = Seconds(t);
                    t = Stopwatch.GetTimestamp();
                    shader.Dispatch(kernel, pairs.Length, Tiles, 1);
                    Submit = Seconds(t);
                    t = Stopwatch.GetTimestamp();
                    partials.GetData(output);
                    Readback = Seconds(t);
                    t = Stopwatch.GetTimestamp();
                    for (int p = 0; p < pairs.Length; ++p)
                    {
                        double sum = 0;
                        for (int tile = 0; tile < Tiles; ++tile) sum += output[p * Tiles + tile];
                        if (double.IsNaN(sum) || double.IsInfinity(sum)) throw new InvalidDataException("Nonfinite GPU normal-equation entry.");
                        var pair = pairs[p];
                        if (pair.right == width) g[pair.left] = sum;
                        else h[pair.left, pair.right] = h[pair.right, pair.left] = sum;
                    }
                    Finish = Seconds(t);
                }

                public void Dispose()
                {
                    inputs?.Dispose(); indices?.Dispose(); partials?.Dispose();
                    if (shader) Object.DestroyImmediate(shader);
                }
            }

            private sealed partial class E27Trial
            {
                private StreamWriter e31GramLog;

                private void E31GramReceipt(E31GpuNormal device)
                {
                    e31GramLog ??= Open("gpu-gram-cost.csv", "arm,images,dimensions,bytes,upload_s,submit_s,sync_readback_s,final_reduction_s");
                    e31GramLog.WriteLine(string.Join(",", arm.id, result.cameras, layout.Count, device.Bytes,
                        F(device.Upload), F(device.Submit), F(device.Readback), F(device.Finish)));
                }

                private void E31GramParity()
                {
                    var pose = sample.initial;
                    var run = RunLm(pose, arm.method, arm.cap, "gram_fixed", limit: 1, modelOnly: true);
                    if (run == null || fixedModel?.auditColumns == null) throw new InvalidDataException("Missing fixed Gram input.");
                    var cpu = fixedModel.jac;
                    var hg = new double[layout.Count, layout.Count]; var gg = new double[layout.Count];
                    using var device = new E31GpuNormal(layout.Count, fixedModel.auditResidual.Length);
                    device.Fill(fixedModel.auditColumns, fixedModel.auditResidual, hg, gg);
                    E31GramReceipt(device);
                    string Hash(float[] data)
                    {
                        using var sha = SHA256.Create();
                        var bytes = new byte[sizeof(float) * data.Length];
                        Buffer.BlockCopy(data, 0, bytes, 0, bytes.Length);
                        return BitConverter.ToString(sha.ComputeHash(bytes)).Replace("-", "").ToLowerInvariant();
                    }
                    using var log = Open("gpu-gram-parity.csv",
                        "arm,dimensions,gram_abs,gram_relative,gradient_abs,gradient_relative,step_abs,step_relative,step_cosine,symmetry,legal_cpu,legal_gpu,f0,f_cpu,f_gpu,predicted_cpu,predicted_gpu,accepted_cpu,accepted_gpu,pass,columns_sha256,residual_sha256,cpu_gram,gpu_gram,cpu_gradient,gpu_gradient,cpu_physical_step,gpu_physical_step");
                    var x = Local(pose);
                    (double f, double predicted, bool legal, bool accept, double[] step) Score(double[,] h, double[] g, string source)
                    {
                        var model = new Lm.TrustDampingModel(h, layout, Lm.TrustDampingMode.LampScaled);
                        var proposed = model.Solve(g, x, .002);
                        bool Allowed(double[] local)
                        {
                            var rig = Expand(local, pose);
                            return Legal(rig) && E30WorldAngleAllowed(pose, rig, .28);
                        }
                        var move = model.Clip(x, proposed, layout, Allowed, true);
                        double predicted = Lm.TrustPredicted(h, g, move.delta);
                        double f = move.feasible ? Full(Expand(move.candidate, pose), source, observe: false) : double.NaN;
                        double actual = fixedModel.fullLoss - f;
                        double minimum = Math.Max(1e-14, 1e-9 * fixedModel.fullLoss);
                        return (f, predicted, move.feasible, predicted > 0 && actual > minimum && actual / predicted >= .02,
                            move.delta.Select((v, i) => v * layout.Axis(i).Unit).ToArray());
                    }
                    var a = Score(cpu.Gram, cpu.Gradient, "cpu_gram_proposal");
                    var b = Score(hg, gg, "gpu_gram_proposal");
                    var hc = cpu.Gram.Cast<double>().ToArray(); var hh = hg.Cast<double>().ToArray();
                    double Error(double[] u, double[] v) => L2(u.Zip(v, (i, j) => i - j));
                    double he = Error(hc, hh), ge = Error(cpu.Gradient, gg), se = Error(a.step, b.step);
                    double hn = L2(hc), gn = L2(cpu.Gradient), sn = L2(a.step), bn = L2(b.step);
                    double cosine = sn > 1e-12 && bn > 1e-12 ? Cos(a.step, b.step) : double.NaN;
                    double symmetry = 0;
                    for (int i = 0; i < layout.Count; ++i)
                    for (int j = 0; j < i; ++j) symmetry = Math.Max(symmetry, Math.Abs(hg[i, j] - hg[j, i]));
                    bool pass = he <= Math.Max(1e-12, 1e-4 * hn) && ge <= Math.Max(1e-12, 1e-4 * gn) &&
                        (sn > 1e-12 && bn > 1e-12 ? cosine >= .99999 : se <= 1e-12) &&
                        symmetry <= 1e-12 && a.legal == b.legal && a.accept == b.accept;
                    log.WriteLine(string.Join(",", arm.id, layout.Count, F(he), F(he / Math.Max(1e-12, hn)),
                        F(ge), F(ge / Math.Max(1e-12, gn)), F(se), F(se / Math.Max(1e-12, sn)), F(cosine), F(symmetry),
                        Flag(a.legal), Flag(b.legal), F(fixedModel.fullLoss), F(a.f), F(b.f), F(a.predicted), F(b.predicted),
                        Flag(a.accept), Flag(b.accept), Flag(pass), string.Join(";", fixedModel.auditColumns.Select(Hash)),
                        Hash(fixedModel.auditResidual), T(hc), T(hh), T(cpu.Gradient), T(gg), T(a.step), T(b.step)));
                    result.stop = pass ? "gpu_gram_parity_pass" : "gpu_gram_parity_failed";
                }
            }
        }
    }
}
