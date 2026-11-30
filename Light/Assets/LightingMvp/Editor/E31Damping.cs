using System;
using System.IO;
using System.Linq;
using Lm = LightingMvp.ImageJacobianLm;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed partial class E21RoomStudy
        {
            private sealed partial class E27Trial
            {
                private StreamWriter e31DampingLog;

                private static Lm.TrustDampingMode E31DampingMode(string name) => name switch
                {
                    "B1" => Lm.TrustDampingMode.Covariant,
                    "B2" => Lm.TrustDampingMode.Decoupled,
                    "diag" => Lm.TrustDampingMode.Diagonal,
                    _ => throw new InvalidDataException("Unknown E31 damping policy: " + name)
                };

                private void E31DampingReceipt(string label, Lm.TrustDampingModel model)
                {
                    e31DampingLog ??= Open("damping-models.csv",
                        "arm,segment,model,cameras,mode,hdd_low,hdd_high,coupling_norm,block_status,transform_trust,chart_damping,physical_damping_trust,physical_damping_encoded");
                    e31DampingLog.WriteLine(string.Join(",", arm.id, label, result.models, result.cameras, model.Mode,
                        T(model.Blocks.Select(x => x.low).ToArray()), T(model.Blocks.Select(x => x.high).ToArray()),
                        T(model.Blocks.Select(x => x.norm).ToArray()), string.Join(";", model.Blocks.Select(x => x.status)),
                        T(model.Transform.Cast<double>().ToArray()), T(model.ChartDamping.Cast<double>().ToArray()),
                        T(model.PhysicalTrustDamping.Cast<double>().ToArray()), T(model.PhysicalDamping.Cast<double>().ToArray())));
                }

                private void E31DampingAudit()
                {
                    var origin = sample.initial;
                    var run = RunLm(origin, arm.method, arm.cap, "shared_model", limit: 1, modelOnly: true);
                    if (run == null || fixedModel == null) throw new InvalidDataException("No shared native FD model for B");
                    var jac = fixedModel.jac;
                    var x = Local(origin);
                    var baseStep = new Lm.TrustDampingModel(jac.Gram, layout, Lm.TrustDampingMode.LampScaled).Solve(jac.Gradient, x, .002);
                    var frame = new float[main.Size];
                    using var log = Open("damping-audit.csv",
                        "arm,state,mode,lambda,legal,shrinks,relative_raw_step_error,predicted,actual,rho,f_before,f_after,raw_step,physical_step,theta,gram,gradient");
                    foreach (var mode in new[] { Lm.TrustDampingMode.LampScaled, Lm.TrustDampingMode.Covariant, Lm.TrustDampingMode.Decoupled })
                    {
                        var model = new Lm.TrustDampingModel(jac.Gram, layout, mode);
                        E31DampingReceipt("shared_model", model);
                        var proposed = model.Solve(jac.Gradient, x, .002);
                        double norm = jac.Gradient.Select((_, i) => Math.Pow(baseStep[i] * layout.Axis(i).Unit, 2)).Sum();
                        double difference = proposed.Select((v, i) => Math.Pow((v - baseStep[i]) * layout.Axis(i).Unit, 2)).Sum();
                        double error = Math.Sqrt(difference / Math.Max(1e-40, norm));
                        bool Allowed(double[] local)
                        {
                            var rig = Expand(local, origin);
                            return Legal(rig) && E30WorldAngleAllowed(origin, rig, .28);
                        }
                        var clipped = model.Clip(x, proposed, layout, Allowed, true);
                        var theta = Expand(clipped.candidate, origin);
                        double f = double.NaN;
                        if (clipped.feasible)
                        {
                            Capture(theta, E27Mode(sample), E27Views, frame);
                            f = main.Evaluate(frame);
                            Query("damping_proposal_" + mode, E27Mode(sample), theta, E27Views, f);
                        }
                        double predicted = Lm.TrustPredicted(jac.Gram, jac.Gradient, clipped.delta);
                        double actual = fixedModel.fullLoss - f;
                        log.WriteLine(string.Join(",", arm.id, arm.e29State, mode, ".002", Flag(clipped.feasible), clipped.shrinks,
                            F(error), F(predicted), F(actual), F(predicted > 0 ? actual / predicted : double.NaN),
                            F(fixedModel.fullLoss), F(f), T(proposed), T(clipped.delta.Select((d, i) => d * layout.Axis(i).Unit).ToArray()),
                            T(theta), T(jac.Gram.Cast<double>().ToArray()), T(jac.Gradient)));
                    }
                    result.stop = "fixed_damping_audit";
                }

                private bool E31DampingNumeric(double[] pose, double center, double[,] cpu, double[] cg, double[,] gpu, double[] gg)
                {
                    var local = Local(pose);
                    bool Allowed(double[] x)
                    {
                        var rig = Expand(x, pose);
                        return Legal(rig) && E30WorldAngleAllowed(pose, rig, .28);
                    }
                    (double[] step, double predicted, double scored, bool legal, bool accepted) Check(double[,] gram, double[] gradient, string phase)
                    {
                        var model = new Lm.TrustDampingModel(gram, layout, Lm.TrustDampingMode.Decoupled);
                        var move = model.Clip(local, model.Solve(gradient, local, .002), layout, Allowed, true);
                        double predicted = Lm.TrustPredicted(gram, gradient, move.delta);
                        double f = move.feasible ? Full(Expand(move.candidate, pose), phase, observe: false) : double.NaN;
                        double actual = center - f;
                        return (move.delta.Select((d, i) => d * layout.Axis(i).Unit).ToArray(), predicted, f, move.feasible,
                            predicted > 0 && actual > Math.Max(1e-14, 1e-9 * center) && actual / predicted >= .02);
                    }
                    var a = Check(cpu, cg, "gpu_b2_cpu_trial");
                    var b = Check(gpu, gg, "gpu_b2_device_trial");
                    double am = L2(a.step), bm = L2(b.step), diff = L2(a.step.Zip(b.step, (x, y) => x - y));
                    double cosine = am > 1e-12 && bm > 1e-12 ? Cos(a.step, b.step) : double.NaN;
                    bool pass = (am > 1e-12 && bm > 1e-12 ? cosine >= .99999 : diff <= 1e-12) &&
                        a.legal == b.legal && a.accepted == b.accepted;
                    using var log = Open("gpu-b2-parity.csv",
                        "arm,step_absolute,step_relative,cosine,center_f,cpu_f,gpu_f,cpu_predicted,gpu_predicted,cpu_legal,gpu_legal,cpu_accept,gpu_accept,pass");
                    log.WriteLine(string.Join(",", arm.id, F(diff), F(diff / Math.Max(1e-12, am)), F(cosine), F(center),
                        F(a.scored), F(b.scored), F(a.predicted), F(b.predicted), Flag(a.legal), Flag(b.legal), Flag(a.accepted), Flag(b.accepted), Flag(pass)));
                    return pass;
                }
            }
        }
    }
}
