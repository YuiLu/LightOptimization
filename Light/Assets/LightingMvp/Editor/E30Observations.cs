using System;
using System.IO;
using System.Linq;
using UnityEngine;
using Frame = LightingMvp.NativeRenderBackend.Frame;
using Lm = LightingMvp.ImageJacobianLm;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed partial class E21RoomStudy
        {
            private sealed partial class E27Trial
            {
                private static readonly int[] E30Views = { 0, 1, 2, 3, 4 };
                private Frame[] e30ObservedLow, e30ObservedHeld;
                private NativeRenderBackend e30Held;
                private E23FrameObjective e30FullFit;

                private static void E30WriteFrame(BinaryWriter file, Frame frame)
                {
                    for (int i = 0; i < frame.PixelCount; ++i)
                    {
                        var p = frame.Pixel(i);
                        file.Write(p.r); file.Write(p.g); file.Write(p.b);
                    }
                }

                private static Frame E30ReadFrame(BinaryReader file, int pixels)
                {
                    var rgb = new Color[pixels];
                    for (int i = 0; i < pixels; ++i) rgb[i] = new Color(file.ReadSingle(), file.ReadSingle(), file.ReadSingle(), 1);
                    return Frame.FromPixels(rgb);
                }

                private static string E30FrameHash(Frame frame)
                {
                    using var data = new MemoryStream();
                    using var file = new BinaryWriter(data);
                    E30WriteFrame(file, frame);
                    return E28Hash(data.ToArray());
                }

                private void E30Observations()
                {
                    var p = new[] { Vector3.Lerp(h.room.Views[0], h.room.Views[3], .58f), Vector3.Lerp(h.room.Views[1], h.room.Views[4], .57f) };
                    var q = p.Select(x => Quaternion.LookRotation(new Vector3(0, .3f, 0) - x, Vector3.up)).ToArray();
                    e30Held = new NativeRenderBackend(h.room.Camera, p, q, E19HighW, E19HighH, -1);
                    string folder = Path.Combine(Path.GetDirectoryName(Arg("-bbE28Targets", "")), "observations");
                    Directory.CreateDirectory(folder);
                    string path = Path.Combine(folder, sample.e28Target + ".rgb");
                    string checksum = Path.ChangeExtension(path, ".sha256");
                    if (!File.Exists(path))
                    {
                        h.E27Apply(sample.truth, sample, E27Mode(sample));
                        using (var file = new BinaryWriter(File.Create(path + ".pending")))
                        {
                            foreach (int v in new[] { 3, 4 }) E30WriteFrame(file, h.low.Capture(v));
                            for (int v = 0; v < 2; ++v) E30WriteFrame(file, e30Held.Capture(v));
                        }
                        result.auditCameras += 4;
                        Query("observe_new_target", E27Mode(sample), sample.truth, new[] { 3, 4, 5, 6 });
                        File.Move(path + ".pending", path);
                        File.WriteAllText(checksum, E29FileHash(path));
                    }
                    if (File.ReadAllText(checksum) != E29FileHash(path)) throw new InvalidDataException("Additional observation pixels changed.");
                    using var input = new BinaryReader(File.OpenRead(path));
                    e30ObservedLow = target.low.Concat(new[] { E30ReadFrame(input, E19FitW * E19FitH), E30ReadFrame(input, E19FitW * E19FitH) }).ToArray();
                    e30ObservedHeld = new[] { E30ReadFrame(input, E19HighW * E19HighH), E30ReadFrame(input, E19HighW * E19HighH) };
                    if (input.BaseStream.Position != input.BaseStream.Length) throw new InvalidDataException("Observation frame dimensions changed.");
                    e30FullFit = new E23FrameObjective(e30ObservedLow, main.mapping, target.scale);
                    using var cameras = Open("observation-cameras.csv",
                        "arm,view,width,height,role,target_sha256,map_scale,weight,world_to_camera,projection,gpu_projection");
                    static double[] Matrix(Matrix4x4 x) => Enumerable.Range(0, 16).Select(i => (double)x[i / 4, i % 4]).ToArray();
                    for (int v = 0; v < 7; ++v)
                    {
                        var camera = v < 5 ? h.low.CaptureCameraGeometry(v) : e30Held.CaptureCameraGeometry(v - 5);
                        var frozen = v < 5 ? e30ObservedLow[v] : e30ObservedHeld[v - 5];
                        cameras.WriteLine(string.Join(",", arm.id, v, v < 5 ? E19FitW : E19HighW, v < 5 ? E19FitH : E19HighH,
                            v < 5 ? "observation" : "independent_held", E30FrameHash(frozen), F(target.scale),
                            v < 5 ? F(e30FullFit.weights[v]) : "", T(Matrix(camera.view)), T(Matrix(camera.projection)), T(Matrix(GL.GetGPUProjectionMatrix(camera.projection, true)))));
                    }
                }

                private void E30ViewAudit()
                {
                    var pose = sample.initial;
                    if (RunLm(pose, arm.method, arm.cap, "view_fd", limit: 1, views: E30Views, modelOnly: true) == null || fixedModel == null)
                        throw new InvalidDataException("Missing five-view normal model.");
                    var model = fixedModel;
                    int n = layout.Count;
                    var scale = TrustScale();
                    double[][,] gram = new double[7][,];
                    double[][] grad = new double[7][];
                    var spectra = new (double[] values, double[][] vectors)[7];
                    int[][] sets = { new[] { 0 }, new[] { 1 }, new[] { 2 }, new[] { 3 }, new[] { 4 }, E27Views, E30Views };
                    using var normals = Open("observation-normal.csv",
                        "arm,state,set,views,mean_f,rank,mean_spectrum,sum_spectrum,trust_scale,sum_gram,sum_gradient,min_nonzero,weakest,weakest_2");
                    for (int group = 0; group < sets.Length; ++group)
                    {
                        var views = sets[group];
                        gram[group] = new double[n, n]; grad[group] = new double[n];
                        for (int i = 0; i < n; ++i)
                        {
                            grad[group][i] = views.Sum(v => model.views[v].gradient[i]) * E30Views.Length;
                            for (int j = 0; j < n; ++j) gram[group][i, j] = views.Sum(v => model.views[v].gram[i, j]) * E30Views.Length;
                        }
                        var eigen = spectra[group] = E28Eigen(E30ScaleGram(gram[group], scale));
                        var ranks = Enumerable.Range(0, n).Where(i => eigen.values[i] > eigen.values.Last() * 1e-9).ToArray();
                        normals.WriteLine(string.Join(",", arm.id, arm.e29State, group, string.Join(";", views),
                            F(views.Average(v => model.losses[v]) * E30Views.Length), ranks.Length,
                            T(eigen.values.Select(x => x / views.Length).ToArray()), T(eigen.values), T(scale), T(gram[group].Cast<double>().ToArray()), T(grad[group]),
                            ranks.Length == 0 ? "" : F(eigen.values[ranks[0]]), ranks.Length == 0 ? "" : T(eigen.vectors[ranks[0]]),
                            ranks.Length < 2 ? "" : T(eigen.vectors[ranks[1]])));
                    }
                    using var scans = Open("observation-weak-scan.csv",
                        "arm,state,group,mode,multiple,legal,energy_sum3,energy_sum5,center_f3,center_f5,f3,f5,relative_f3,relative_f5,held_raw,held_log,held_display,train_raw,train_log,train_display,position_m,intensity_relative,maximum_abs_encoded_change,direction_deg,theta");
                    var fit = Objective(E30Views);
                    var rgb = new float[fit.Size]; var rgb3 = new float[main.Size];
                    double f3center = model.losses.Take(3).Sum() * 5 / 3;
                    foreach (int group in new[] { 5, 6 })
                    {
                        var eigen = spectra[group];
                        var modes = Enumerable.Range(0, n).Where(i => eigen.values[i] > eigen.values.Last() * 1e-9).Take(group == 5 ? 2 : 1);
                        foreach (int mode in modes)
                        {
                            var direction = eigen.vectors[mode].Select((x, j) => x * scale[j]).ToArray();
                            double Energy(int g)
                            {
                                double sum = 0;
                                for (int i = 0; i < n; ++i)
                                for (int j = 0; j < n; ++j) sum += direction[i] * gram[g][i, j] * direction[j];
                                return sum;
                            }
                            foreach (double step in new[] { -2d, -1d, -.5, -.25, .25, .5, 1d, 2d })
                            {
                                var (_, rig, legal) = E30CommonStep(pose, direction, step, false);
                                double f3 = double.NaN, f5 = double.NaN;
                                double[] raw = null, log = null, display = null, held = null;
                                if (legal)
                                {
                                    Capture(rig, E27Mode(sample), E30Views, rgb);
                                    Array.Copy(rgb, rgb3, rgb3.Length);
                                    f3 = main.Evaluate(rgb3); f5 = fit.Evaluate(rgb);
                                    Query("observation_weak_scan", E27Mode(sample), rig, E30Views, f5);
                                    var scores = E30Views.Select(v =>
                                    {
                                        var pix = new Color[E19FitW * E19FitH];
                                        for (int i = 0, k = v * E23ChannelsPerView; i < pix.Length; ++i, k += 3)
                                            pix[i] = new Color(rgb[k], rgb[k + 1], rgb[k + 2], 1);
                                        return E25FrameScores(Frame.FromPixels(pix), e30ObservedLow[v], target.scale);
                                    }).ToArray();
                                    raw = scores.Select(x => x[0]).ToArray(); log = scores.Select(x => x[1]).ToArray(); display = scores.Select(x => x[2]).ToArray();
                                    var independent = new[] { 0, 1 }.Select(v => E25FrameScores(e30Held.Capture(v), e30ObservedHeld[v], target.scale)).ToArray();
                                    held = Enumerable.Range(0, 3).Select(c => Math.Sqrt(independent.Average(x => x[c] * x[c]))).ToArray();
                                    result.auditCameras += 2;
                                    Query("observation_independent_held", E27Mode(sample), rig, new[] { 5, 6 });
                                }
                                scans.WriteLine(string.Join(",", arm.id, arm.e29State, group, mode, F(step), Flag(legal), F(Energy(5)), F(Energy(6)),
                                    F(f3center), F(model.fullLoss), F(f3), F(f5), F((f3 - f3center) / Math.Max(1e-30, f3center)),
                                    F((f5 - model.fullLoss) / Math.Max(1e-30, model.fullLoss)), F(held?[0] ?? double.NaN), F(held?[1] ?? double.NaN), F(held?[2] ?? double.NaN),
                                    T(raw), T(log), T(display),
                                    T(sample.active.Select(l => (double)Vector3.Distance(h.room.PositionOf(pose, l), h.room.PositionOf(rig, l))).ToArray()),
                                    T(sample.active.Select(l => h.room.PowerOf(rig, l) / h.room.PowerOf(pose, l) - 1).ToArray()),
                                    F(rig.Zip(pose, (x, y) => Math.Abs(x - y)).Max()), T(E29DirectionChange(pose, rig)), T(rig)));
                            }
                        }
                    }
                    result.stop = "fixed_observation_audit";
                }

                private void E30RenderReplay()
                {
                    var rig = sample.initial;
                    h.E27Apply(rig, sample, E27Mode(sample));
                    using var csv = Open("render-replay.csv", "arm,repeat,view,width,height,hdr_sha256,atlas_w,atlas_h,atlas_layout");
                    using var observer = new E23AtlasObserver(h.lights, true);
                    using var file = new BinaryWriter(File.Create(Path.Combine(dir, "render-replay.rgb")));
                    for (int repeat = 0; repeat < 3; ++repeat)
                    {
                        foreach (int v in E27Views)
                        {
                            Frame frame = default;
                            var state = observer.Observe(() => frame = h.low.Capture(v));
                            E30WriteFrame(file, frame);
                            ++result.auditCameras;
                            csv.WriteLine(string.Join(",", arm.id, repeat, v, E19FitW, E19FitH, E30FrameHash(frame), state.width, state.height,
                                state.Signature.Replace(",", "|")));
                        }
                    }
                    result.stop = "fixed_render_replay";
                }
            }
        }
    }
}
