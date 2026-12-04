using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using UnityEngine;
using Lm = LightingMvp.ImageJacobianLm;
using Mapping = LightingMvp.NativeRenderBackend.HdrMapping;
using static LightingMvp.Editor.NativeExperimentRendering;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed partial class E32Candidate
        {
            [Serializable]
            private sealed class ArmReceipt
            {
                public string id, case_id, method, scene, target_hash, scene_hash, initial_hash, final_hash, stop, best_phase;
                public string proxy_kind;
                public int k, seed, setup_cameras, candidate_cameras, lm_cameras, hard_cameras, off_cameras, total_cameras;
                public int models, accepted, rejected, blocked_columns, gpu_columns;
                public int[] camera_ids;
                public double initial_F, final_F, proxy_loss, setup_time, candidate_time, lm_time, total_time, budget_time;
                public double log_p90, render_time, readback_time, cpu_gram_time, gpu_column_time;
                public double weakest_initial_response, initial_train_raw, initial_train_display;
                public Lamp[] initial, final;
            }

            private sealed class TimeLimit : Exception { }

            private sealed class Arm : IDisposable
            {
                internal readonly Snapshot Scene;
                internal readonly E32Task Task;
                internal readonly Stopwatch Watch;
                internal readonly float[] Target;
                internal readonly double Scale;
                internal readonly FrameObjective Log;
                private readonly int[] lmViews;
                private readonly double[] observationScales;
                private readonly StreamWriter draws, scores;
                internal Lamp[] Best;
                internal double BestF = double.PositiveInfinity, ProxyLoss = -1, BudgetStart;
                internal double Guard = .25;
                internal double LmDeadline = double.PositiveInfinity;
                internal string BestPhase;
                internal int Hard, Off;
                internal Action<string> Observer;
                internal float[] CandidateInitialRgb;
                internal bool Expiring => Watch.Elapsed.TotalSeconds - BudgetStart + Guard >= Budget ||
                    Watch.Elapsed.TotalSeconds + Guard >= LmDeadline;

                internal Arm(Snapshot scene, E32Task task, string root, string dir, Stopwatch watch)
                {
                    Scene = scene; Task = task; Watch = watch;
                    Target = LoadTarget(root, task.case_id, task.target_hash, scene.Channels);
                    observationScales = task.e36_scales;
                    if (observationScales?.Length > 0)
                    {
                        if (observationScales.Length != task.views.Length || observationScales.Any(s => !(s > 0) || double.IsInfinity(s)) ||
                            task.e36_pre_spent < 0 || task.e36_pre_spent >= Budget)
                            throw new InvalidDataException("Invalid E36 per-view scale or pre-spent budget.");
                        Scale = observationScales[0];
                        NormalizeViews(Target);
                        BudgetStart = Watch.Elapsed.TotalSeconds - task.e36_pre_spent;
                    }
                    else Scale = task.fixed_scale > 0 ? task.fixed_scale : PositiveP90(Target);
                    Log = new FrameObjective(Target, Mapping.SignedLog, Scale);
                    lmViews = CaptureIndices(scene, task.views);
                    draws = new StreamWriter(Path.Combine(dir, "draws.csv"));
                    scores = new StreamWriter(Path.Combine(dir, "scores.csv"));
                    draws.WriteLine("stage,shadow,elapsed_s,cameras,group_cameras,group_s");
                    scores.WriteLine("stage,elapsed_s,cameras,F,new_incumbent,rig_xyzI");
                }

                internal static int[] CaptureIndices(Snapshot scene, int[] views) => views.Select(id =>
                    Array.FindIndex(scene.Receipt.camera_ids, camera => camera.id == id)).ToArray();

                internal static float[] LoadTarget(string root, string name, string hash, int channels)
                {
                    if (string.IsNullOrEmpty(name) || name.Any(c => !char.IsLetterOrDigit(c) && c != '-'))
                        throw new InvalidDataException("Invalid blind observation ID.");
                    var data = File.ReadAllBytes(Path.Combine(root, "targets", name + ".rgb"));
                    var target = Unpack(data);
                    if (Sha(data) != hash || target.Length != channels || target.Any(x => float.IsNaN(x) || float.IsInfinity(x)))
                        throw new InvalidDataException("Frozen train RGB, dimensions or identity changed.");
                    return target;
                }

                internal void Check() { if (Expiring) throw new TimeLimit(); }

                private void NormalizeViews(float[] rgb)
                {
                    if (observationScales == null || observationScales.Length <= 1) return;
                    // The original scalar-scale kernel consumes radiance in units of the first camera.
                    for (int view = 1; view < observationScales.Length; ++view)
                    {
                        double factor = Scale / observationScales[view];
                        int end = (view + 1) * ChannelsPerView;
                        for (int p = view * ChannelsPerView; p < end; ++p) rgb[p] = (float)(rgb[p] * factor);
                    }
                }

                internal float[] Capture(Lamp[] rig, LightShadows shadows, string stage, float[] rgb = null, int[] views = null)
                {
                    Check();
                    views ??= lmViews;
                    int n = views.Length;
                    double start = Watch.Elapsed.TotalSeconds;
                    rgb = Scene.Capture(rig, shadows, rgb, indices: views);
                    NormalizeViews(rgb);
                    double end = Watch.Elapsed.TotalSeconds;
                    // Keep a conservative reserve for in-flight draws without extending the clock.
                    Guard = Math.Max(.25, Math.Max((end - start) * 1.5, Guard * .99));
                    if (shadows == LightShadows.Hard) Hard += n; else Off += n;
                    draws.WriteLine(Fields(stage, shadows, end, Hard + Off, n, end - start));
                    Observer?.Invoke("capture");
                    return rgb;
                }

                internal void Record(string stage, Lamp[] rig, double loss)
                {
                    if (!Scene.Legal(rig) || double.IsNaN(loss) || double.IsInfinity(loss)) return;
                    bool improved = loss < BestF;
                    if (improved) { BestF = loss; Best = (Lamp[])rig.Clone(); BestPhase = stage; }
                    var pose = string.Join(";", rig.SelectMany(l => new[] { l.p.x, l.p.y, l.p.z, l.intensity }).Select(x => Num(x)));
                    scores.WriteLine(Fields(stage, Watch.Elapsed.TotalSeconds, Hard + Off, loss, improved ? 1 : 0, pose));
                }

                public void Dispose() { draws.Dispose(); scores.Dispose(); }
            }

            private static string RigHash(Lamp[] rig)
            {
                var pose = rig.SelectMany(l => new[] { l.p.x, l.p.y, l.p.z, l.intensity }).ToArray();
                return Sha(Pack(pose));
            }

            private static void RunArm(Snapshot scene, string root, E32Task task, string dir, Stopwatch watch,
                Func<Arm, float[], Lamp[]> candidate = null)
            {
                using var arm = new Arm(scene, task, root, dir, watch);
                using var gpu = new AnchoredColumns(arm.Log);
                var empty = Array.Empty<Lamp>();
                var dark = arm.Capture(empty, LightShadows.Hard, "warm_dark");
                arm.Capture(empty, LightShadows.None, "warm_off");
                gpu.Anchor(dark, dark);
                gpu.Position(dark, dark, .02, 3, new float[dark.Length]);
                int setupCameras = scene.Backend.RenderCount;
                double setupSeconds = watch.Elapsed.TotalSeconds;
                Lamp[] initial;
                if (candidate != null)
                    initial = candidate(arm, dark);
                else if (task.method is "oracle-bottleneck" or "lm-only")
                    initial = task.rig;
                else
                {
                    var geometry = task.method == "C2" ? ReadGeometry() : null;
                    var pool = BuildPool(scene, geometry, task.seed, task.method == "C0" ? task.k : MainPool, watch, setupSeconds);
                    if (task.method == "oracle-injection")
                    {
                        if (task.pool_override?.Length != task.k) throw new InvalidDataException("Missing oracle replacements.");
                        for (int i = 0; i < task.k; ++i)
                        {
                            var p = task.pool_override[i];
                            if (!scene.Free(p) || pool.Take(MainPool - task.k + i).Any(q => TooClose(q.Position, p, Separation)))
                                throw new InvalidDataException("Oracle replacement is not distinct and legal.");
                            pool[MainPool - task.k + i] = new PoolEntry { Position = p, Source = "oracle_injection", Plane = -1 };
                        }
                    }
                    SavePool(dir, "online-pool.csv", pool);
                    if (geometry != null) WriteGeometry(dir, geometry);
                    initial = task.method == "C0" ? pool.Select(p => Nominal(p.Position)).ToArray() :
                        Choose(arm, pool, dark, dir, task.method == "C1-native");
                }
                if (!scene.Legal(initial)) throw new InvalidDataException("Output initial rig violates the frozen native domain.");
                for (int i = 0; i < initial.Length; ++i)
                    for (int j = 0; j < i; ++j)
                        if (TooClose(initial[i].p, initial[j].p, Separation))
                            throw new InvalidDataException("Output initial rig contains a repeated position.");

                var fitRaw = new FrameObjective(arm.Target, Mapping.Raw, arm.Scale);
                var fitDisplay = new FrameObjective(arm.Target.Select(NativeRenderBackend.Display).ToArray(), Mapping.Raw, arm.Scale);
                double weakest = -1;
                // Dictionary responses are already charged. The evaluator separately measures response for every initial rig.
                if (File.Exists(Path.Combine(dir, "selected.csv")))
                    weakest = File.ReadLines(Path.Combine(dir, "selected.csv")).Skip(1)
                        .Min(s => double.Parse(s.Split(',')[4], System.Globalization.CultureInfo.InvariantCulture));
                var initialRgb = arm.CandidateInitialRgb ?? arm.Capture(initial, LightShadows.Hard, "initial_retake");
                double initialF = arm.Log.Evaluate(initialRgb);
                arm.Record("initial_retake", initial, initialF);
                double initialRaw = fitRaw.Evaluate(initialRgb);
                double initialDisplay = fitDisplay.Evaluate(initialRgb.Select(NativeRenderBackend.Display).ToArray());
                int candidateCameras = scene.Backend.RenderCount - setupCameras;
                double lmStart = watch.Elapsed.TotalSeconds;
                if (task.method == "lm-only") arm.BudgetStart = lmStart;
                if (task.e36_lm_limit > 0) arm.LmDeadline = lmStart + task.e36_lm_limit;
                var timing = new Lm.TrustTiming();
                int beforeLm = scene.Backend.RenderCount;
                Lm.TrustResult solver = null;
                var backend = E37HasOptions(task) ? E37Options(task) : (E37Optimizer.FrozenBackend, 0);
                bool useE37 = backend.Item1 == E37Optimizer.ExperimentalBackend || task.e37_diagnostics;
                string stop;
                try
                {
                    solver = useE37 ? E37RefinePoint(arm, initial, gpu, timing, dir, backend.Item1, backend.Item2) : Refine(arm, initial, gpu, timing);
                    stop = solver.Stop;
                    if (solver.Evaluations * task.views.Length != scene.Backend.RenderCount - beforeLm)
                        throw new InvalidDataException("Native camera receipts disagree with the frozen trust solver.");
                }
                catch (TimeLimit) { stop = "wall_clock"; }
                double end = watch.Elapsed.TotalSeconds;
                if (end - arm.BudgetStart > Budget && !(useE37 && stop == "wall_clock"))
                    throw new InvalidDataException("Full pipeline exceeded its wall budget.");
                if (scene.Backend.RenderCount != arm.Hard + arm.Off)
                    throw new InvalidDataException("Native renderer disagrees with the per-arm image ledger.");

                Save(dir, "result.json", new ArmReceipt { id = task.id, case_id = task.case_id, method = task.method, scene = task.scene,
                    k = task.k, seed = task.seed, target_hash = task.target_hash, scene_hash = task.scene_hash, camera_ids = task.views,
                    initial_hash = RigHash(initial), final_hash = RigHash(arm.Best), initial = initial, final = arm.Best,
                    initial_F = initialF, final_F = arm.BestF, initial_train_raw = Math.Sqrt(initialRaw), initial_train_display = Math.Sqrt(initialDisplay),
                    weakest_initial_response = weakest, best_phase = arm.BestPhase, stop = stop,
                    proxy_kind = arm.ProxyLoss >= 0 ? "Hard_OLAT_Raw_weighted" : "",
                    proxy_loss = arm.ProxyLoss, log_p90 = arm.Scale, setup_time = setupSeconds, candidate_time = lmStart - setupSeconds,
                    lm_time = end - lmStart, total_time = end, budget_time = end - arm.BudgetStart,
                    setup_cameras = setupCameras, candidate_cameras = candidateCameras, lm_cameras = scene.Backend.RenderCount - beforeLm,
                    hard_cameras = arm.Hard, off_cameras = arm.Off, total_cameras = scene.Backend.RenderCount,
                    models = solver?.Jacobians ?? -1, accepted = solver?.Accepted ?? -1, rejected = solver?.Rejected ?? -1,
                    blocked_columns = solver?.Blocked ?? -1, gpu_columns = gpu.Columns - 1,
                    render_time = scene.Backend.RenderSeconds, readback_time = scene.Backend.ReadbackSeconds,
                    cpu_gram_time = timing.GramGradientSeconds, gpu_column_time = gpu.UploadSeconds + gpu.SubmitSeconds + gpu.ReadbackSeconds });
            }

            private static Lm.TrustResult Refine(Arm arm, Lamp[] initial, AnchoredColumns gpu, Lm.TrustTiming timing)
            {
                var min = arm.Scene.Min; var range = arm.Scene.Max - min;
                double[] Encode(Lamp[] rig) => rig.SelectMany(l => new[] { ((double)l.p.x - min.x) / range.x,
                    ((double)l.p.y - min.y) / range.y, ((double)l.p.z - min.z) / range.z,
                    Math.Max(0, Math.Min(1, PowerCoordinate(l.intensity))) }).ToArray();
                Lamp[] Decode(double[] x) => Enumerable.Range(0, initial.Length).Select(i => new Lamp {
                    p = new Vector3(Mathf.Lerp(min.x, arm.Scene.Max.x, (float)x[4 * i]),
                        Mathf.Lerp(min.y, arm.Scene.Max.y, (float)x[4 * i + 1]), Mathf.Lerp(min.z, arm.Scene.Max.z, (float)x[4 * i + 2])),
                    intensity = (float)(PowerMin * Math.Exp(x[4 * i + 3] * LogPowerSpan)) }).ToArray();
                bool Legal(double[] x) => x.All(v => v >= 0 && v <= 1) && arm.Scene.Legal(Decode(x));
                var axes = Enumerable.Range(0, 4).Select(i => new Lm.TrustAxis((Lm.TrustCoordinate)i,
                    i == 3 ? LogPowerSpan : range[i], i == 3 ? .04 : .02,
                    i == 3 ? .28 : .24, i == 3 ? .75 : .70, i == 3 ? Math.Log(PowerMin) : min[i])).ToArray();
                var layout = new Lm.TrustLayout(Enumerable.Repeat(axes, initial.Length).ToArray());
                var hard = new float[arm.Log.Size]; var off = new float[hard.Length];
                var plus = new float[hard.Length]; var minus = new float[hard.Length];
                var frame = new float[hard.Length]; var probe = new double[layout.Count];

                // Same E31 C3 raw captures, signed-log target normalization, GPU kernel and strict FD stencils.
                void Anchor(int _, double[] x)
                {
                    var rig = Decode(x);
                    arm.Capture(rig, LightShadows.Hard, "lm_anchor_hard", hard);
                    arm.Record("lm_anchor_hard", rig, arm.Log.Evaluate(hard));
                    arm.Capture(rig, LightShadows.None, "lm_anchor_off", off);
                    gpu.Anchor(hard, off);
                }

                void Position(int _, double[] x, int axis, double step, int stencil, float[] col)
                {
                    Array.Copy(x, probe, x.Length);
                    probe[axis] = x[axis] + step;
                    arm.Capture(Decode(probe), LightShadows.None, "lm_xyz_off", plus);
                    if (stencil != 1)
                    {
                        probe[axis] = x[axis] + (stencil == 3 ? -step : 2 * step);
                        arm.Capture(Decode(probe), LightShadows.None, "lm_xyz_off", minus);
                    }
                    gpu.Position(plus, minus, step, stencil, col);
                }

                var settings = new Lm.TrustSettings {
                    Budget = (MaxCameras - arm.Scene.Backend.RenderCount) / arm.Task.views.Length,
                    Iterations = arm.Task.case_id == "dev-room2" ? 2 : int.MaxValue,
                    Layout = layout, FixedProbeScale = true, ProbeAllowed = Legal, CandidateAllowed = Legal, FinalAllowed = Legal,
                    Timing = timing, DeadlineReached = () => arm.Expiring,
                    NormalMode = Lm.TrustNormalMode.LampScaledDense, PositionModel = new Lm.TrustPositionModel(2, 1, Anchor, Position)
                };
                return Lm.RunTrust(Encode(initial), frame.Length, (x, phase, residual) =>
                {
                    var rig = Decode(x);
                    arm.Capture(rig, LightShadows.Hard, "lm_" + phase, frame);
                    double f = arm.Log.Evaluate(frame, residual);
                    arm.Record("lm_" + phase, rig, f);
                    return f;
                }, settings);
            }
        }
    }
}
