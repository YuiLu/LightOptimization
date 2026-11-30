using System;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using UnityEngine;
using Lm = LightingMvp.ImageJacobianLm;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed partial class E21RoomStudy
        {
            private sealed partial class E27Trial
            {
                private double[] e31PlaneOverride;
                private StreamWriter e31ChartLog;
                [Serializable] private sealed class E31Prefix
                {
                    public int cameras, models;
                    public double seconds, loss;
                    public double[] theta, chart;
                    public string checkpointSha256;
                }

                private void E31BoundaryPixels(double[] pose, string phase)
                {
                    var frame = new float[main.Size];
                    var layouts = new string[3];
                    bool old = audit;
                    try
                    {
                        audit = true;
                        using var atlas = new E23AtlasObserver(h.lights);
                        Capture(pose, E27Mode(sample), E27Views, frame, atlasObserver: atlas,
                            atlasReceipt: (view, signature) => layouts[view] = signature);
                    }
                    finally { audit = old; }
                    var bytes = new byte[frame.Length * sizeof(float)];
                    Buffer.BlockCopy(frame, 0, bytes, 0, bytes.Length);
                    using var hash = SHA256.Create();
                    var path = Path.Combine(dir, phase + ".rgb");
                    File.WriteAllBytes(path, bytes);
                    using var log = Open(phase + ".csv", "arm,phase,cameras,diagnostic_count,elapsed_s,f,frames_sha256,theta,atlas_v0,atlas_v1,atlas_v2");
                    log.WriteLine(string.Join(",", arm.id, phase, result.cameras, result.auditCameras, F(E31Seconds), F(main.Evaluate(frame)),
                        BitConverter.ToString(hash.ComputeHash(bytes)).Replace("-", "").ToLowerInvariant(), T(pose),
                        layouts[0], layouts[1], layouts[2]));
                }

                private int E31ChartSurvey(double[] pose, string method, int[] views, string label, int queryBudget)
                {
                    var previous = e31PlaneOverride ?? new double[layout.Lamps];
                    int entry = result.cameras;
                    e31PlaneOverride = new double[layout.Lamps];
                    try
                    {
                        var model = RunLm(pose, method, queryBudget * views.Length, "chart_survey", limit: 1, views: views, modelOnly: true);
                        if (model == null) { e31PlaneOverride = previous; return -1; }
                        E31SelectChart(pose, fixedModel.jac, previous);
                        int used = result.cameras - entry;
                        return used / views.Length;
                    }
                    finally
                    {
                        result.e31SurveyImages += result.cameras - entry;
                        segment = label;
                    }
                }

                private void E31SelectChart(double[] pose, Lm.TrustJacobian jac, double[] previous)
                {
                    e31ChartLog ??= Open("dynamic-chart.csv",
                        "arm,cameras,model,lamp,candidate_m,score,norm,condition,coupling,selected_m,previous_m,reason,position_steps,direction_steps");
                    var hessian = jac.Gram;
                    var scale = TrustScale();
                    for (int owner = 0; owner < layout.Lamps; ++owner)
                    {
                        var axes = Enumerable.Range(layout.Start(owner), layout.Width(owner)).ToArray();
                        var positions = axes.Where(j => layout.Axis(j).IsPosition).ToArray();
                        var dirs = axes.Where(j => E28IsDirection(layout.Axis(j).Coordinate)).ToArray();
                        if (positions.Length != 3 || dirs.Length != 2) continue;
                        int lamp = sample.active[owner];
                        var basis = E28Basis(E28Direction(pose, E28SpotIndex(sample, lamp)));
                        var tangent = new[] { basis.u, basis.v };
                        double baseEnergy = positions.Sum(p => hessian[p, p] * scale[p] * scale[p]);
                        var candidates = new[] { 2d, 1d, 4d, .5 }.Select(distance =>
                        {
                            double energy = 0, covariance = 0;
                            var b = new double[2, 3];
                            for (int p = 0; p < 3; ++p)
                            {
                                int j = positions[p];
                                for (int k = 0; k < 2; ++k)
                                    b[k, p] = -(double)tangent[k][p] * layout.Axis(j).Unit * 180 /
                                        (Math.PI * distance * layout.Axis(dirs[k]).Unit);
                                double e = hessian[j, j];
                                for (int k = 0; k < 2; ++k)
                                {
                                    e += 2 * b[k, p] * hessian[j, dirs[k]];
                                    for (int l = 0; l < 2; ++l) e += b[k, p] * b[l, p] * hessian[dirs[k], dirs[l]];
                                    double v = hessian[j, dirs[k]];
                                    for (int l = 0; l < 2; ++l) v += b[l, p] * hessian[dirs[l], dirs[k]];
                                    covariance += v * v / Math.Max(1e-30, hessian[j, j] * hessian[dirs[k], dirs[k]]);
                                }
                                energy += e * scale[j] * scale[j];
                            }
                            double uu = 0, uv = 0, vv = 0;
                            for (int p = 0; p < 3; ++p)
                            {
                                double u = b[0, p] * scale[positions[p]] / scale[dirs[0]];
                                double v = b[1, p] * scale[positions[p]] / scale[dirs[1]];
                                uu += u * u; uv += u * v; vv += v * v;
                            }
                            double norm = Math.Sqrt(.5 * (uu + vv + Math.Sqrt((uu - vv) * (uu - vv) + 4 * uv * uv)));
                            double condition = Math.Pow((Math.Sqrt(norm * norm + 4) + norm) * .5, 2);
                            return (distance, score: energy / Math.Max(1e-30, baseEnergy), norm, condition, coupling: Math.Sqrt(covariance));
                        }).ToArray();
                        var valid = candidates.Where(c => c.score >= 0 && c.score <= .99 && c.norm <= 8).ToArray();
                        string reason = "insufficient_reduction";
                        double selected = 0;
                        if (positions.Concat(dirs).Any(j => jac.Stencils[j] == 0) || !(baseEnergy > 1e-30))
                            reason = "incomplete_columns";
                        else if (valid.Length > 0)
                        {
                            double bestRatio = valid.Min(c => c.score);
                            var tied = valid.Where(c => c.score <= bestRatio * 1.01).ToArray();
                            selected = tied.Any(c => c.distance == previous[owner]) ? previous[owner] : tied[0].distance;
                            reason = tied.Length > 1 ? "near_tie" : "minimum";
                        }
                        e31PlaneOverride[owner] = selected;
                        foreach (var c in candidates)
                            e31ChartLog.WriteLine(string.Join(",", arm.id, result.cameras, result.models + 1, lamp + 1,
                                F(c.distance), F(c.score), F(c.norm), F(c.condition), F(c.coupling), F(selected), F(previous[owner]), reason,
                                T(positions.Select(j => jac.PhysicalSteps[j]).ToArray()), T(dirs.Select(j => jac.PhysicalSteps[j]).ToArray())));
                    }
                }

                private void E31Switch()
                {
                    if (!string.IsNullOrEmpty(arm.e31ControllerCheckpoint))
                    {
                        E31SwitchReplay();
                        return;
                    }
                    int half = arm.cap / 2;
                    bool AtBoundary(Lm.TrustBoundary state, double[] chart) =>
                        arm.e31Seconds > 0 ? E31Seconds >= arm.e31Seconds * .5 :
                        result.cameras + (layout.Count + 1) * 3 >= half;
                    var first = RunLm(sample.initial, arm.method, E28Left, "chart_prefix", boundary: AtBoundary);
                    result.stop = first?.Stop ?? "insufficient_remaining_model_budget";
                    if (best == null) return;
                    WriteJson(dir, "order-prefix.json", new E31Prefix
                    {
                        cameras = result.cameras, models = result.models, seconds = E31Seconds, loss = bestLoss, theta = best
                    });
                    if (E31TimedOut() || result.stop == "near_zero_residual") return;
                    using var log = Open("chart-switch.csv", "arm,from_m,to_m,cameras,elapsed_s,models,trigger,f,theta");
                    log.WriteLine(string.Join(",", arm.id, F(arm.e30Distance), F(arm.e31NextDistance), result.cameras, F(E31Seconds),
                        result.models, result.stop, F(bestLoss), T(best)));
                    e31PlaneOverride = Enumerable.Repeat(arm.e31NextDistance, layout.Lamps).ToArray();
                    var second = RunLm(best, arm.method, E28Left, "chart_restart");
                    result.stop = second?.Stop ?? "insufficient_remaining_model_budget";
                }

                private void E31SharedRestart()
                {
                    using var log = Open("chart-switch.csv", "arm,from_m,to_m,cameras,elapsed_s,models,trigger,f,theta");
                    log.WriteLine(string.Join(",", arm.id, F(arm.e30Distance), F(arm.e30Distance), arm.e31PrefixImages, F(arm.e31PrefixSeconds),
                        arm.e31PrefixModels, "paired_cold_restart", "", T(sample.initial)));
                    E31Refine();
                }

                private void E31SwitchReplay()
                {
                    string type = arm.e31ControllerCheckpoint;
                    bool pausedVariant = type is "same" or "cross";
                    if (e29ResumeState == null)
                    {
                        e31PlaneOverride = Enumerable.Repeat(arm.e30Distance, layout.Lamps).ToArray();
                        int entry = result.cameras;
                        bool Pause(Lm.TrustBoundary state, double[] pose)
                        {
                            if (state.jacobians < 5) return false;
                            E31BoundaryPixels(best, "switch_before");
                            E29Save("lm", pose, entry, state, e31Phase: "switch_before",
                                stateFile: pausedVariant ? null : "switch-before.state");
                            return true;
                        }
                        var prefix = RunLm(sample.initial, arm.method, E28Left, "chart_prefix", boundary: Pause);
                        result.stop = prefix?.Stop ?? "insufficient_remaining_model_budget";
                        if (result.stop != "checkpoint_paused" || pausedVariant) return;
                    }
                    else if (e29ResumeState.e31Phase != "switch_before")
                        throw new InvalidDataException("E31 switch resumed outside the registered controller boundary.");

                    E31BoundaryPixels(best, "switch_replayed");
                    using var switchLog = Open("chart-switch.csv", "arm,from_m,to_m,cameras,elapsed_s,models,trigger,f,theta");
                    switchLog.WriteLine(string.Join(",", arm.id, F(arm.e30Distance), F(arm.e31NextDistance), result.cameras, F(E31Seconds),
                        result.models, type, F(bestLoss), T(best)));
                    e31PlaneOverride = Enumerable.Repeat(arm.e31NextDistance, layout.Lamps).ToArray();
                    int restart = result.cameras;
                    bool saved = false;
                    bool SaveAfter(Lm.TrustBoundary state, double[] pose)
                    {
                        if (saved) return false;
                        E29Save("lm", pose, restart, state, e31Phase: "switch_after", stateFile: "switch-after.state");
                        saved = true;
                        return false;
                    }
                    var run = RunLm(best, arm.method, E28Left, "chart_restart", boundary: SaveAfter);
                    result.stop = run?.Stop ?? "insufficient_remaining_model_budget";
                }

                private void E31ViewBranches()
                {
                    int[] masks = arm.e31ViewMask > 0 ? new[] { arm.e31ViewMask } :
                        arm.e31BranchKind == "pair" ? new[] { 3, 5, 6 } : new[] { 1, 2, 4 };
                    int perBranch = E28Left / masks.Length;
                    using var log = Open("e31-view-branches.csv", "arm,mask,models_requested,models_completed,cameras,stop,overall_best_f,theta");
                    foreach (int mask in masks)
                    {
                        var views = Enumerable.Range(0, 3).Where(i => (mask & (1 << i)) != 0).ToArray();
                        int entry = result.cameras;
                        var run = RunLm(sample.initial, arm.method, perBranch, "view_mask_" + mask,
                            limit: arm.e31Models, views: views, completeBranchModels: true);
                        log.WriteLine(string.Join(",", arm.id, mask, arm.e31Models, run?.Jacobians ?? 0,
                            result.cameras - entry, run?.Stop ?? "insufficient_remaining_model_budget", F(bestLoss), T(best)));
                    }
                    result.stop = "fixed_view_branches";
                }

                private void E31SingleView()
                {
                    var run = RunLm(sample.initial, arm.method, E28Left, "view_" + arm.e31View, views: new[] { arm.e31View });
                    result.stop = run?.Stop ?? "insufficient_remaining_model_budget";
                }

                private void E31ThreeViewAudit()
                {
                    var pose = sample.initial;
                    if (RunLm(pose, arm.method, arm.cap, "oracle_three_view_fd", limit: 1, modelOnly: true) == null)
                        throw new InvalidDataException("Missing native three-view oracle model.");
                    var j = fixedModel.jac;
                    var s = TrustScale();
                    using var spectrum = Open("oracle-normal.csv", "arm,method,mask,rank,eigenvalues,gradient,gram,cos_01,cos_02,cos_12");
                    var gradients = fixedModel.views.Select(m => m.gradient.Select((g, i) => g * s[i]).ToArray()).ToArray();
                    foreach (int mask in new[] { 1, 2, 4, 3, 5, 6, 7 })
                    {
                        var (gram, gradient) = Subset(fixedModel, mask);
                        var values = E28Eigen(E30ScaleGram(gram, s)).values;
                        spectrum.WriteLine(string.Join(",", arm.id, arm.method, mask, values.Count(x => x > 1e-9 * values.Last()),
                            T(values), T(gradient), T(gram.Cast<double>().ToArray()), F(Cos(gradients[0], gradients[1])),
                            F(Cos(gradients[0], gradients[2])), F(Cos(gradients[1], gradients[2]))));
                    }
                    using var probes = Open("oracle-proposals.csv", "arm,method,kind,multiple,legal,f_before,f_after,predicted,actual,theta");
                    var state = Local(pose);
                    var b0 = new Lm.TrustDampingModel(j.Gram, layout, Lm.TrustDampingMode.LampScaled);
                    bool Allowed(double[] local)
                    {
                        var rig = Expand(local, pose);
                        return Legal(rig) && E30WorldAngleAllowed(pose, rig, .28);
                    }
                    var proposal = b0.Clip(state, b0.Solve(j.Gradient, state, .002), layout, Allowed, true);
                    Log("LM", 1, Expand(proposal.candidate, pose), proposal.delta, proposal.feasible);
                    var eigen = E28Eigen(E30ScaleGram(j.Gram, s));
                    foreach (int index in Enumerable.Range(0, s.Length).Where(k => eigen.values[k] > eigen.values.Last() * 1e-9).Take(2))
                    {
                        var direction = eigen.vectors[index].Select((v, i) => v * s[i]).ToArray();
                        foreach (double multiple in new[] { -.5, -.25, .25, .5, 1d })
                        {
                            var move = E30CommonStep(pose, direction, multiple, true);
                            Log("weak_" + index, multiple, move.rig, move.local.Zip(state, (a, b) => a - b).ToArray(), move.legal);
                        }
                    }
                    result.stop = "fixed_oracle_audit";

                    void Log(string kind, double multiple, double[] rig, double[] step, bool legal)
                    {
                        double f = legal ? Full(rig, "oracle_" + kind, observe: false) : double.NaN;
                        probes.WriteLine(string.Join(",", arm.id, arm.method, kind, F(multiple), Flag(legal), F(fixedModel.fullLoss),
                            F(f), F(Lm.TrustPredicted(j.Gram, j.Gradient, step)), F(fixedModel.fullLoss - f), T(rig)));
                    }
                }
            }
        }
    }
}
