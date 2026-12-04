using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using UnityEngine;
using Lm = LightingMvp.ImageJacobianLm;
using static LightingMvp.Editor.NativeExperimentRendering;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed class E37TrustTrace : IDisposable
        {
            private readonly StreamWriter models, proposals;
            private readonly Func<double> elapsed;
            internal int Models, Accepted, Rejected;

            internal E37TrustTrace(string dir, Func<double> elapsed)
            {
                this.elapsed = elapsed;
                models = new StreamWriter(Path.Combine(dir, "e37-models.csv"));
                proposals = new StreamWriter(Path.Combine(dir, "e37-proposals.csv"));
                models.WriteLine("model,query,seconds,active_mask,center,stencils,physical_steps,gram_row_major,gradient,blocked");
                proposals.WriteLine("model,query,seconds,accepted,legal,status,source,constraint,lambda,radius_xyz,radius_intensity,predicted,actual,rho,unclipped,radius_limited,step,physical_step,state");
            }

            private static string F(double n) => n.ToString("R", CultureInfo.InvariantCulture);
            private static string V(double[] a) => a == null ? "" : string.Join(";", a.Select(F));

            internal void Model(Lm.TrustJacobian j, bool[] active)
            {
                ++Models;
                models.WriteLine(string.Join(",", j.Iteration, j.Query, F(elapsed()), string.Join(";", active.Select(x => x ? 1 : 0)),
                    V(j.Theta), string.Join(";", j.Stencils), V(j.PhysicalSteps), V(j.Gram.Cast<double>().ToArray()), V(j.Gradient), j.Blocked));
            }

            internal void Proposal(Lm.TrustTrial t, Lm.TrustLayout layout)
            {
                if (t.Accepted) ++Accepted; else ++Rejected;
                proposals.WriteLine(string.Join(",", t.Iteration, t.Query, F(elapsed()), t.Accepted ? 1 : 0, t.Legal ? 1 : 0,
                    t.Status, t.Source, t.Constraint, V(t.Damping), V(t.PositionRadius), V(t.IntensityRadius),
                    F(t.Predicted), F(t.Actual), F(t.Ratio), V(t.UnclippedStep), V(t.RadiusLimitedStep), V(t.Step),
                    V(t.Step?.Select((x, j) => x * layout.Axis(j).Unit).ToArray()), V(t.Theta)));
            }

            public void Dispose() { models.Dispose(); proposals.Dispose(); }
        }

        [Serializable]
        private sealed class E37BackendReceipt
        {
            public int schema = 1, query_images_per_frame;
            public string backend, solver_commit, preset, derivative = "C3", normal = "LampScaledDense",
                position_probes = "native Off, anchored to Hard", intensity_probes = "native Hard",
                jacobian_device = "GPU anchored columns; CPU FP64 Gram", stencil = "central / bounded one-sided",
                stopping = "native legal monotone trust; 300 s, frozen image ceiling";
            public string[] axis;
            public bool[] initial_active_mask;
            public bool JD, native_correction, low_rank, rescue, diagnostics;
            public double[] physical_fd, views_scales, log_weights;
            public double damping = .002, position_radius = .24, intensity_radius = .28;
        }

        private sealed partial class E32Candidate
        {
            private static bool E37HasOptions(E32Task task) =>
                !string.IsNullOrEmpty(task.e37_backend) || !string.IsNullOrEmpty(task.e37_preset) || task.e37_diagnostics ||
                task.e37_jd || task.e37_native_correction || task.e37_low_rank || task.e37_rescue;

            private static (string backend, int unlock) E37Options(E32Task task) =>
                E37Optimizer.Validate(task.e37_backend, task.e37_preset, false, task.e37_jd, task.e37_native_correction,
                    task.e37_low_rank, task.e37_rescue);

            private static void E37S0Timed(Snapshot scene, string root, E32Task task, string dir, Stopwatch watch)
            {
                double start = watch.Elapsed.TotalSeconds;
                E36S0Regression(scene, root, task, dir, watch);
                File.WriteAllText(Path.Combine(dir, "selection-seconds.txt"), F(watch.Elapsed.TotalSeconds - start));
            }

            private static void E37Smoke(string dir)
            {
                var defaults = E37Optimizer.Validate(null, null, false);
                int rejected = 0;
                void Reject(Action action)
                {
                    try { action(); }
                    catch (ArgumentException) { ++rejected; return; }
                    throw new InvalidDataException("Invalid backend combination was accepted.");
                }
                Reject(() => E37Optimizer.Validate("unknown", null, false));
                Reject(() => E37Optimizer.Validate(null, "U1", false));
                Reject(() => E37Optimizer.Validate(E37Optimizer.ExperimentalBackend, "U4", false));
                Reject(() => E37Optimizer.Validate(E37Optimizer.ExperimentalBackend, "U5", false));
                Reject(() => E37Optimizer.Validate(E37Optimizer.ExperimentalBackend, "U0", false, jd: true));
                Reject(() => E37Optimizer.Validate(E37Optimizer.ExperimentalBackend, "U4", true, jd: true));
                Reject(() => E37Optimizer.Validate(E37Optimizer.ExperimentalBackend, "U0", true, correction: true));
                Reject(() => E37Optimizer.Validate(E37Optimizer.ExperimentalBackend, "U0", true, lowRank: true));
                Reject(() => E37Optimizer.Validate(E37Optimizer.ExperimentalBackend, "U0", true, rescue: true));
                if (defaults.backend != E37Optimizer.FrozenBackend || defaults.unlock != 0 ||
                    E37Optimizer.Validate(E37Optimizer.ExperimentalBackend, "U0", false).unlock != 0)
                    throw new InvalidDataException("Backend default changed.");
                File.WriteAllLines(Path.Combine(dir, "e37-switches.txt"),
                    new[] { "default=" + defaults.backend, "experimental_default=U0", "invalid_rejections=" + rejected }
                        .Concat(E37Optimizer.AuditSchedules()));
            }

            private static Lm.TrustResult E37RefinePoint(Arm arm, Lamp[] initial, AnchoredColumns gpu, Lm.TrustTiming timing,
                string dir, string backend, int unlock)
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
                double Elapsed() => arm.Watch.Elapsed.TotalSeconds - arm.BudgetStart;
                bool Late() => Elapsed() > Budget || arm.Watch.Elapsed.TotalSeconds > arm.LmDeadline;
                float[] CheckedCapture(Lamp[] rig, LightShadows shadows, string stage, float[] capture)
                {
                    var rgb = arm.Capture(rig, shadows, stage, capture);
                    // Capture bills the draw when it returns. The late pose is ineligible for Record.
                    if (Late()) throw new TimeLimit();
                    return rgb;
                }

                void Anchor(int _, double[] x)
                {
                    var rig = Decode(x);
                    CheckedCapture(rig, LightShadows.Hard, "lm_anchor_hard", hard);
                    arm.Record("lm_anchor_hard", rig, arm.Log.Evaluate(hard));
                    CheckedCapture(rig, LightShadows.None, "lm_anchor_off", off);
                    gpu.Anchor(hard, off);
                }

                void Position(int _, double[] x, int axis, double step, int stencil, float[] col)
                {
                    Array.Copy(x, probe, x.Length);
                    probe[axis] = x[axis] + step;
                    CheckedCapture(Decode(probe), LightShadows.None, "lm_xyz_off", plus);
                    if (stencil != 1)
                    {
                        probe[axis] = x[axis] + (stencil == 3 ? -step : 2 * step);
                        CheckedCapture(Decode(probe), LightShadows.None, "lm_xyz_off", minus);
                    }
                    gpu.Position(plus, minus, step, stencil, col);
                }

                var settings = new Lm.TrustSettings {
                    Budget = (MaxCameras - arm.Scene.Backend.RenderCount) / arm.Task.views.Length,
                    Iterations = arm.Task.case_id == "dev-room2" ? 2 : int.MaxValue,
                    Layout = layout, FixedProbeScale = true, ProbeAllowed = Legal, CandidateAllowed = Legal, FinalAllowed = Legal,
                    Timing = timing, DeadlineReached = () => arm.Expiring, TraceProposalClipping = arm.Task.e37_diagnostics,
                    NormalMode = Lm.TrustNormalMode.LampScaledDense, PositionModel = new Lm.TrustPositionModel(2, 1, Anchor, Position)
                };
                using var trace = arm.Task.e37_diagnostics ? new E37TrustTrace(dir, Elapsed) : null;
                Save(dir, "e37-backend.json", new E37BackendReceipt {
                    backend = backend, solver_commit = backend == E37Optimizer.FrozenBackend ? E37Optimizer.FrozenCommit : E37Optimizer.ExperimentalCommit,
                    preset = "U" + unlock, diagnostics = trace != null, query_images_per_frame = arm.Task.views.Length,
                    axis = Enumerable.Range(0, layout.Count).Select(j => layout.Axis(j).Coordinate.ToString()).ToArray(),
                    physical_fd = Enumerable.Range(0, layout.Count).Select(j => layout.Axis(j).Step).ToArray(),
                    initial_active_mask = Enumerable.Range(0, layout.Count).Select(j => unlock == 0 || layout.Axis(j).IsPosition).ToArray(),
                    views_scales = arm.Task.e36_scales?.Length > 0 ? arm.Task.e36_scales : new[] { arm.Scale },
                    log_weights = arm.Log.Weights
                });
                return E37Optimizer.Run(backend, unlock, Elapsed, Encode(initial), frame.Length, (x, phase, residual) =>
                {
                    var rig = Decode(x);
                    CheckedCapture(rig, LightShadows.Hard, "lm_" + phase, frame);
                    double f = arm.Log.Evaluate(frame, residual);
                    if (Late()) throw new TimeLimit();
                    arm.Record("lm_" + phase, rig, f);
                    return f;
                }, settings, trace == null ? null : new Action<Lm.TrustJacobian, bool[]>(trace.Model),
                    trace == null ? null : new Action<Lm.TrustTrial>(t => trace.Proposal(t, layout)));
            }
        }
    }
}
