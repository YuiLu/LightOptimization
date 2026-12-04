using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using Lm = LightingMvp.ImageJacobianLm;
using Mapping = LightingMvp.NativeRenderBackend.HdrMapping;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        [Serializable]
        private sealed class E37TypedJob
        {
            public E27Case input;
            public string backend, preset, training_sha256;
            public bool diagnostics, jd, native_correction, low_rank, rescue;
            public double scale;
        }

        [Serializable]
        private sealed class E37PhysicalLight
        {
            public string type;
            public Vector3 position, forward;
            public Color color;
            public float intensity, range, inner_angle, outer_angle;
        }

        [Serializable]
        private sealed class E37TypedReceipt
        {
            public string backend, preset, source, stop, scene_hash, target_hash, initial_hash, final_hash;
            public double initial_F, final_F, candidate_time, lm_time, setup_time, late_query_s;
            public int setup_images, lm_images, hard_images, off_images, models, accepted, rejected;
            public bool legal;
            public double[] initial, first, final;
            public E37PhysicalLight[] native_initial, native_final;
        }

        public static void BatchE37Typed()
        {
            try
            {
                if (!Application.isBatchMode) throw new InvalidOperationException("E37 typed replay is batch-only.");
                var jobFile = Path.GetFullPath(Arg("-e37TypedJob", ""));
                var job = JsonUtility.FromJson<E37TypedJob>(File.ReadAllText(jobFile));
                var input = job.input ?? throw new InvalidDataException("Missing typed input.");
                if (input.id != "U-35023-A-U0" || input.scene != "room" || input.mode != "colored" || input.target != "Hard" ||
                    input.e28Spots?.Length != 3 || input.active?.Length != 7 || input.truth?.Length > 0 ||
                    input.e28Axes?.Length != 7 || input.initial == null || input.initial.Length != 57)
                    throw new InvalidDataException("The typed adapter requires the registered blind mixed fixture and its original chart.");
                var options = E37Optimizer.Validate(job.backend, job.preset, true, job.jd,
                    job.native_correction, job.low_rank, job.rescue);
                var outDir = Path.GetFullPath(Arg("-e37Output", ""));
                Directory.CreateDirectory(outDir);
                using var pipeline = new TestPipeline(classroom: true);
                using var scene = new RoomSensitivityScene();
                using var study = new E21RoomStudy(scene, "e37-typed", Path.Combine(outDir, "scene"),
                    "Assets/Scenes/UrpNativeRoom.unity");
                study.E30VerifyScene(new[] { input });
                bool before = GraphicsSettings.lightsUseColorTemperature;
                try
                {
                    GraphicsSettings.lightsUseColorTemperature = true;
                    study.E37RunTyped(job, Path.Combine(Path.GetDirectoryName(jobFile), "training.rgb"), outDir, options.backend, options.unlock);
                }
                finally { GraphicsSettings.lightsUseColorTemperature = before; }
                EditorApplication.Exit(0);
            }
            catch (Exception error)
            {
                UnityEngine.Debug.LogException(error);
                EditorApplication.Exit(1);
            }
        }

        private sealed partial class E21RoomStudy
        {
            internal void E37RunTyped(E37TypedJob job, string targetPath, string outDir, string backend, int unlock)
            {
                var request = new E27Arm { id = job.input.id, @case = job.input.id, method = "C3", policy = "e37-blind",
                    e28 = true, e30WorldTrust = true, e28AnchorDirection = !job.jd, e30StableNumeric = true, gpu = true,
                    e30FitViews = 3, e31Seconds = 300, cap = 1_000_000 };
                using var trial = new E27Trial(this, request, job.input, outDir, E37Optimizer.ExperimentalCommit);
                trial.E37FitTyped(job, targetPath, backend, unlock);
            }

            private sealed partial class E27Trial
            {
                private sealed class E37FitDeadline : Exception { }

                internal void E37FitTyped(E37TypedJob job, string targetPath, string backend, int unlock)
                {
                    watch.Start();
                    byte[] bytes = File.ReadAllBytes(targetPath);
                    if (bytes.Length != 3 * E23ChannelsPerView * sizeof(float) || E28Hash(bytes) != job.training_sha256)
                        throw new InvalidDataException("Typed target must contain the three registered training cameras.");
                    var packed = new float[bytes.Length / sizeof(float)];
                    Buffer.BlockCopy(bytes, 0, packed, 0, bytes.Length);
                    if (packed.Any(x => float.IsNaN(x) || float.IsInfinity(x)) || E25Scale(packed) != job.scale)
                        throw new InvalidDataException("Typed target scale or channel content changed.");
                    main = E29Objective(packed, job.scale, sample);
                    MakeLayout(.02);
                    if (!Legal(sample.initial)) throw new InvalidDataException("Typed initial is not collider-legal.");
                    E28LayoutReceipt();
                    E28WarmStart();
                    var result37 = new E37TypedReceipt { backend = backend,
                        source = backend == E37Optimizer.FrozenBackend ? E37Optimizer.FrozenCommit : E37Optimizer.ExperimentalCommit,
                        preset = "U" + unlock, scene_hash = sample.scene_sha256_actual, target_hash = job.training_sha256,
                        initial = sample.initial, native_initial = Physical(sample.initial), initial_hash = ChartHash(sample.initial),
                        setup_images = result.auditCameras, setup_time = watch.Elapsed.TotalSeconds };
                    using var nativeLog = Open("e37-draws.csv", "phase,shadow,axis,step,images,cumulative,completed_s,eligible");
                    using var values = Open("e37-scores.csv", "phase,cameras,elapsed_s,F,eligible,incumbent,theta");
                    var frame = new float[main.Size];
                    var views = E27Views;
                    double[] origin = sample.initial, incumbent = null;
                    double value = double.PositiveInfinity;
                    double t0 = watch.Elapsed.TotalSeconds;
                    double Elapsed() => watch.Elapsed.TotalSeconds - t0;
                    double[] Unpack(double[] x) => Expand(x, origin);
                    bool CanMove(double[] x) => Legal(Unpack(x));
                    using var trace = job.diagnostics ? new E37TrustTrace(dir, Elapsed) : null;
                    using var gpu = new E25GpuColumns(main, true);
                    void Render(double[] pose, LightShadows shadows, string phase, int axis, double step, float[] rgb)
                    {
                        if (Elapsed() >= arm.e31Seconds) throw new E37FitDeadline();
                        int at = result.cameras;
                        Capture(pose, shadows, views, rgb);
                        bool eligible = Elapsed() <= arm.e31Seconds;
                        nativeLog.WriteLine(string.Join(",", phase, shadows, axis, F(step), result.cameras-at, result.cameras, F(Elapsed()), Flag(eligible)));
                        if (!eligible) throw new E37FitDeadline();
                    }

                    var settings = new Lm.TrustSettings {
                        Budget = arm.cap / views.Length, Layout = layout, NormalMode = Lm.TrustNormalMode.LampScaledDense,
                        FixedProbeScale = true, ProbeAllowed = CanMove, CandidateAllowed = CanMove, FinalAllowed = CanMove,
                        PhysicalStepAllowed = (from, to, radius) => E30WorldAngleAllowed(Unpack(from), Unpack(to), radius),
                        RecenterAccepted = local => { origin = Unpack(local); Array.Copy(Local(origin), local, local.Length); },
                        CancelRequested = E28Cancel, DeadlineReached = () => Elapsed() >= arm.e31Seconds,
                        TraceProposalClipping = job.diagnostics, Timing = timing
                    };
                    h.E24Configure(settings, Unpack, sample.active, "C3", main,
                        (_, pose, shadows, phase, axis, step, rgb) => Render(pose, shadows, phase, axis, step, rgb),
                        arm.id, cachedMapping: true, metrics: counters, gpu: gpu,
                        anchoredAxis: arm.e28AnchorDirection ? j => layout.Axis(j).IsPosition || E28IsDirection(layout.Axis(j).Coordinate) : null,
                        layoutAxisInLedger: true, stableMapping: true);
                    Lm.TrustResult sol = null;
                    try
                    {
                        sol = E37Optimizer.Run(backend, unlock, Elapsed, Local(sample.initial), frame.Length, (x, phase, residual) =>
                        {
                            var pose = Unpack(x);
                            Render(pose, LightShadows.Hard, phase, -1, 0, frame);
                            double f = main.Evaluate(frame, residual);
                            bool eligible = Elapsed() <= arm.e31Seconds;
                            bool candidate = IsCandidate(phase) && eligible && Legal(pose);
                            bool improved = candidate && f < value;
                            if (phase == "initial") { result37.first = pose; result37.initial_F = f; }
                            if (improved) { value = f; incumbent = (double[])pose.Clone(); }
                            values.WriteLine(string.Join(",", phase, result.cameras, F(Elapsed()), F(f), Flag(eligible), Flag(improved), T(pose)));
                            if (!eligible) throw new E37FitDeadline();
                            return f;
                        }, settings, trace == null ? null : new Action<Lm.TrustJacobian, bool[]>(trace.Model),
                            trace == null ? null : new Action<Lm.TrustTrial>(t => trace.Proposal(t, layout)));
                        if (sol.Evaluations * views.Length != result.cameras)
                            throw new InvalidDataException("Typed native budget ledger lost a draw.");
                        result37.stop = sol.Stop;
                    }
                    catch (E37FitDeadline) { result37.stop = "wall_clock"; }
                    result37.lm_time = Elapsed();
                    result37.late_query_s = Math.Max(0, result37.lm_time - arm.e31Seconds);
                    result37.lm_images = result.cameras;
                    result37.hard_images = hardCamera; result37.off_images = offCamera;
                    result37.models = sol?.Jacobians ?? trace?.Models ?? -1;
                    result37.accepted = sol?.Accepted ?? trace?.Accepted ?? -1;
                    result37.rejected = sol?.Rejected ?? trace?.Rejected ?? -1;
                    result37.final = incumbent ?? throw new InvalidDataException("No eligible typed incumbent.");
                    result37.final_hash = ChartHash(result37.final);
                    result37.final_F = value; result37.legal = Legal(result37.final);
                    result37.native_final = Physical(result37.final);
                    WriteJson(dir, "result.json", result37);
                    using var cameras = Open("e37-cameras.csv", "view,weight,view_matrix,projection");
                    foreach (int v in E27Views)
                    {
                        var camera = h.low.CaptureCameraGeometry(v);
                        double[] Matrix(Matrix4x4 matrix) => Enumerable.Range(0, 16).Select(i => (double)matrix[i / 4, i % 4]).ToArray();
                        cameras.WriteLine(string.Join(",", v, F(main.weights[v]), T(Matrix(camera.view)), T(Matrix(camera.projection))));
                    }
                    WriteJson(dir, "e37-backend.json", new E37BackendReceipt {
                        backend = backend, solver_commit = result37.source, preset = result37.preset,
                        diagnostics = job.diagnostics, JD = job.jd, query_images_per_frame = 3,
                        axis = Enumerable.Range(0, layout.Count).Select(j => layout.Axis(j).Coordinate.ToString()).ToArray(),
                        physical_fd = Enumerable.Range(0, layout.Count).Select(j => layout.Axis(j).Step).ToArray(),
                        log_weights = main.weights, views_scales = new[] { job.scale, job.scale, job.scale }
                    });
                }

                private static string ChartHash(double[] values)
                {
                    var bytes = new byte[values.Length * sizeof(double)];
                    Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
                    return E28Hash(bytes);
                }

                private E37PhysicalLight[] Physical(double[] pose)
                {
                    h.E27Apply(pose, sample, LightShadows.Hard);
                    return h.lights.Where(l => l.enabled).Select(l => new E37PhysicalLight {
                        type = l.type.ToString(), position = l.transform.position, forward = l.transform.forward,
                        color = l.color, intensity = l.intensity, range = l.range, inner_angle = l.innerSpotAngle, outer_angle = l.spotAngle
                    }).ToArray();
                }
            }
        }
    }
}
