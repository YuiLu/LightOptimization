using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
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
                private sealed class FixedModel
                {
                    internal Lm.TrustJacobian jac;
                    internal double[] losses;
                    internal double fullLoss;
                    internal (double[,] gram, double[] gradient)[] views;
                    internal float[][] auditColumns;
                    internal float[] auditResidual;
                }
                private FixedModel fixedModel;

                private bool RunPolicy()
                {
                    if (arm.e28) return E28RunPolicy();
                    if (arm.policy == "audit") { FixedAudit(); return true; }
                    if (arm.policy == "gpu-parity") { GpuParity(); return true; }
                    if (arm.policy is "A2" or "A3" or "A4" or "A5" or "A6" or "A7" or "G4" or "M2" or "M3" or "X1" or "X2" or "X3" or "X5")
                        return RunSearch();
                    if (arm.policy is "color-audit" or "temperature-audit" or "mixed-layout" or "rgb" or "hist16" or "hist32" or "mix16" or "mix32" or "selected-histogram" or "selected-exploration" or "gram-gpu")
                        return RunExtra();
                    var l = arm.policy == "single-view" ? RunLm(sample.initial, arm.method, arm.cap, "L6-view0", limit: 24, views: new[] { 0 }) :
                        RunLm(sample.initial, arm.method, arm.cap, "main", stopping: false);
                    result.stop = l?.Stop ?? "insufficient_budget";
                    return true;
                }

                private Lm.TrustResult RunLm(double[] seed, string method, int budget, string label, int limit = int.MaxValue,
                    int[] views = null, double[] viewWeight = null, bool modelOnly = false, bool stopping = false,
                    Lm.TrustFallback localFallback = Lm.TrustFallback.None, bool completeBranchModels = false,
                    Func<Lm.TrustBoundary, double[], bool> boundary = null)
                {
                    views ??= TrainingViews;
                    int count = views.Length;
                    int fullCount = TrainingViews.Length;
                    bool shared = views.SequenceEqual(TrainingViews) && viewWeight == null;
                    int available = audit ? budget : Math.Min(budget, arm.cap - result.cameras);
                    // A subset's full scores are separately billed. Bound an unbounded model limit
                    // by the native cap before reserving full-target evaluations.
                    if (!shared && !modelOnly && limit == int.MaxValue)
                        limit = Math.Max(0, (available - 2 * fullCount) / (fullCount + count));
                    int scoringReserve = shared || modelOnly ? 0 : (2 + limit) * fullCount;
                    int queryBudget = (available - scoringReserve) / count;
                    var resume = label=="checkpoint_lm" ? e29ResumeState?.trust : null;
                    if (resume!=null) queryBudget=resume.budget;
                    int minModel = 2 * layout.Count + 2 + (method is "C3" or "C4" ? 2 : 0);
                    if (queryBudget < minModel) return null;
                    segment = label;
                    var obj = arm.e32SingleView && shared ? E32Primary() : Objective(views, viewWeight);
                    var sh = E27Mode(sample);
                    var frame = new float[obj.Size];
                    var units = Enumerable.Range(0, layout.Count).Select(i => layout.Axis(i).Unit).ToArray();
                    var steps = Enumerable.Range(0, layout.Count).Select(i => layout.Axis(i).Step).ToArray();
                    int entry = result.cameras;
                    int entryAudit = result.auditCameras;
                    double[] chartOrigin = seed, lastBranchState = seed;
                    var x0 = Local(seed);
                    double[] ExpandSeed(double[] x) => Expand(x, chartOrigin);
                    bool LocalLegal(double[] x) => Legal(ExpandSeed(x));
                    using var response = !modelOnly && !string.IsNullOrEmpty(arm.e31Cache)
                        ? new E31ResponseCache(this, method, obj, count, arm.e31Cache) : null;
                    var fallback = localFallback != Lm.TrustFallback.None ? localFallback : arm.policy switch {
                        "A1" => Lm.TrustFallback.ViewPool, "X4" => Lm.TrustFallback.Nonmonotone, _ => Lm.TrustFallback.None };
                    int small=resume==null?0:e29ResumeState.smallImprovements;
                    var settings = new Lm.TrustSettings
                    {
                        Budget = queryBudget, Iterations = limit, Layout = arm.policy == "legacy" ? null : layout, Units = units,
                        PhysicalSteps = steps, Timing = timing, ActiveSet = e33Schedule, FixedProbeScale = arm.policy is not ("legacy" or "adaptive" or "A1" or "X4") && arm.stage != "0",
                        ProbeAllowed = LocalLegal, CandidateAllowed = LocalLegal, FinalAllowed = LocalLegal,
                        Fallback = fallback, TraceProposalClipping = true,
                        StallModelLimit = stopping ? 2 : completeBranchModels ? limit : 0,
                        ReserveRemainingModels = completeBranchModels,
                        Query = (q, phase, x, f, axis, step) =>
                        {
                            Query(phase, sh, ExpandSeed(x), views, shared ? f : double.NaN, shared ? double.NaN : f,
                                axis < 0 ? -1 : arm.e28 ? axis : indices[axis], step);
                            if (axis >= 0 && phase.StartsWith("fd", StringComparison.Ordinal))
                            {
                                e30ResponseCapture?.Invoke(axis, sh, step, frame);
                                response?.Capture(axis, sh, frame);
                            }
                        }
                    };
                    if(!modelOnly && arm.e36RescueStep!=null && arm.e36RescueStep.Length>0)
                    {
                        var terminal=sample.e36Stall??throw new InvalidDataException("Missing rescue terminal state");
                        if(terminal.mask.Any(v=>!v)) throw new InvalidDataException("E36 rescue requires a full terminal active set");
                        settings.InitialResearchStep=arm.e36RescueStep;
                        settings.InitialDamping=terminal.lambda;
                        settings.PositionRadius=terminal.positionRadius;
                        settings.IntensityRadius=terminal.intensityRadius;
                    }
                    if (arm.e30WorldTrust && sample.e28Spots?.Length > 0)
                        settings.PhysicalStepAllowed = (from, to, intensityRadius) =>
                            E30WorldAngleAllowed(ExpandSeed(from), ExpandSeed(to), intensityRadius);
                    if (arm.e28) settings.CancelRequested = E28Cancel;
                    if (!modelOnly && arm.e31Seconds > 0) settings.DeadlineReached = E31TimedOut;
                    if (boundary != null) settings.PauseAtBoundary = state => boundary(state, chartOrigin);
                    if (!modelOnly && arm.e31Chart == "dynamic")
                        settings.PrepareModel = (local, availableQueries) =>
                            E31ChartSurvey(ExpandSeed(local), method, views, label, availableQueries);
                    if (!modelOnly && !string.IsNullOrEmpty(arm.e31Damping))
                    {
                        settings.DampingMode = E31DampingMode(arm.e31Damping);
                        settings.DampingAudit = model => E31DampingReceipt(label, model);
                    }
                    if (response != null)
                    {
                        settings.BeginColumnModel = x => response.Begin(ExpandSeed(x));
                        settings.ReuseColumn = response.Reuse;
                        settings.RefreshAfterFailedReuse = response.ForceFullAfterFailure;
                    }
                    if (label=="checkpoint_lm")
                    {
                        settings.ResumeBoundary=resume;
                        if (!arm.e29Resume && arm.e29Checkpoint!="continuous") settings.PauseAtBoundary = state =>
                        {
                            bool atBoundary = arm.e31BoundaryImages > 0 ? result.cameras >= arm.e31BoundaryImages :
                                arm.stage == "U1-replay" ? state.jacobians >= 1 :
                                arm.e29Checkpoint=="accepted" ? state.accepted>=2 : state.stalledModels>=1 || state.jacobians>=5;
                            if (atBoundary)
                            {
                                if (arm.e31Ledger) E31BoundaryPixels(ExpandSeed(state.current), "checkpoint_before");
                                E29Save("lm", chartOrigin, entry, state, smallImprovements: small,
                                    e31Phase: arm.e31BoundaryImages > 0 ? "shared_prefix" : null);
                            }
                            return atBoundary;
                        };
                    }
                    if (!modelOnly && arm.e29Visual == "practical") settings.StopOnRealIncumbent = E29VisualStop;
                    if (!modelOnly && arm.e29Visual == "refine") settings.StopOnRealIncumbent = () => e29Strict;
                    if (!modelOnly && shared && arm.e29Secant>0) E29SecantSettings(settings, ExpandSeed);
                    if (sample.e28Spots != null && sample.e28Spots.Length > 0 && E28DirectionActive)
                        settings.RecenterAccepted = local =>
                        {
                            var next = ExpandSeed(local);
                            e28Charts ??= Open("chart-updates.csv", "arm,cameras,segment,lamp,old_axis,tangent_u,tangent_v,delta_uv_deg,new_axis,theta");
                            for (int j=0;j<layout.Count;++j) if(layout.Axis(j).Coordinate==Lm.TrustCoordinate.SpotTangentU)
                            {
                                int lamp=sample.active[layout.Owner(j)], index=E28SpotIndex(sample,lamp); var d=E28Direction(chartOrigin,index); var b=E28Basis(d);
                                string V(Vector3 v)=>T(new double[]{v.x,v.y,v.z});
                                e28Charts.WriteLine(string.Join(",",arm.id,result.cameras,label,lamp+1,V(d),V(b.u),V(b.v),
                                    T(new[]{(local[j]-.5)*layout.Axis(j).Unit,(local[j+1]-.5)*layout.Axis(j+1).Unit}),V(E28Direction(next,index)),T(next)));
                            }
                            chartOrigin = next;
                            var recentered = Local(chartOrigin);
                            Array.Copy(recentered, local, local.Length);
                        };
                    if (fallback == Lm.TrustFallback.ViewPool) settings.ViewBlocks = Enumerable.Repeat(E23ChannelsPerView, count).ToArray();
                    if (arm.policy == "B1")
                        settings.LampPositionAllowed = (x, j) => h.room.Contains(ExpandSeed(x).Skip(4 * sample.active[j]).Take(4).ToArray());
                    if (arm.policy is "G1" or "G2" or "G3") settings.ProposalGradient = (j, columns, residual) =>
                        AggregateGradient(arm.policy, ViewModels(columns, residual, false).Select(v => v.gradient).ToArray());
                    float[][] borrowed = null;
                    if (modelOnly) settings.AuditColumns = (_, cols) => { borrowed = cols; e29CompareColumns?.Invoke(cols); };
                    settings.Jacobian = j =>
                    {
                        response?.Finished();
                        if (e29CompareColumns == null && !j.IsSecant)
                        {
                            if (label == "chart_survey") ++result.e31SurveyModels;
                            else
                            {
                                ++result.models;
                                if (result.models is 4 or 8 or 16) Checkpoint("model", result.models);
                            }
                        }
                        if (arm.e29Secant>0 && !modelOnly)
                        {
                            e29Refresh ??= Open("jacobian-refresh.csv","arm,cameras,local_model,kind,blocked,steps,stencils");
                            e29Refresh.WriteLine(string.Join(",",arm.id,result.cameras,j.Iteration,j.IsSecant?"secant":"fd",j.Blocked,T(j.PhysicalSteps),string.Join(";",j.Stencils)));
                        }
                        if (!modelOnly && arm.stage is "C-ladder" or "B-plane" or "C-ratio" or "A-online" or "C-core")
                            E29LadderGram(label, j, chartOrigin, ExpandSeed(j.Theta), views);
                        if (e33Trace!=null) E33ModelTrace("model",ExpandSeed(j.Theta),bestLoss,double.NaN,double.NaN,double.NaN,j);
                        if (modelOnly)
                        {
                            var r = new float[obj.Size]; double centerLoss = obj.Evaluate(frameAtCenter, r);
                            fixedModel = new FixedModel { jac = j, views = ViewModels(borrowed, r, true), losses = ViewLoss(r), fullLoss = centerLoss,
                                auditColumns = arm.policy is "e29-spot-audit" or "e30-response" or "e31-gram-parity" or "e33-residual" or "e36-shadow" or "e36-scale" or "e36-stall" or "e35-shadow" or "e35-correction" ? borrowed : null,
                                auditResidual = arm.policy is "e30-response" or "e31-gram-parity" or "e36-shadow" or "e36-scale" or "e36-stall" or "e35-shadow" or "e35-correction" ? r : null };
                        }
                    };
                    if(e33Schedule!=null) e33Schedule.Trace=(phase,x,f,lambda,pr,ir)=>E33ModelTrace(phase,ExpandSeed(x),f,lambda,pr,ir);
                    if (modelOnly) { settings.DiagnosticProbeSteps = e29AuditSteps; settings.BuildModelAtZero = true; settings.FinishAfterModel = _ => true; }
                    if (stopping) settings.StopAfterIteration = () => small >= 3;
                    settings.Trial = t =>
                    {
                        response?.Trial(t);
                        var rig = ExpandSeed(t.Theta);
                        if (t.Accepted) ++result.accepted;
                        if (t.Accepted) small = t.Actual / Math.Max(t.CurrentLoss, 1e-30) < .0001 ? small + 1 : 0;
                        if (!shared && t.Accepted) { lastBranchState = rig; Full(rig, "branch_accept_full"); }
                        if (arm.e30WorldTrust) E30RecordMotion(label, t.Source, chartOrigin, rig, t.RadiusLimitedStep, t.Step, t.Shrinks, t.Legal, t.Accepted);
                        E31Trial(label, t);
                        if(e33Trace!=null) E33ModelTrace(t.Status,rig,t.CurrentLoss,t.Damping[0],t.PositionRadius[0],t.IntensityRadius[0],t:t);
                        decisions.WriteLine(string.Join(",", arm.id, result.cameras, label, t.Iteration, t.Source, t.Status, Flag(t.Legal), Flag(t.Accepted),
                            F(t.Predicted), F(t.Actual), F(t.Ratio), t.Shrinks, F(t.CurrentLoss), F(bestLoss), T(t.Step), T(rig), T(t.UnclippedStep),
                            T(t.RadiusLimitedStep), t.LampShrinks == null ? "" : string.Join(";", t.LampShrinks), F(t.UnclippedPrediction), t.Constraint,
                            T(t.Step?.Select((d, i) => d * layout.Axis(i).Unit).ToArray()), F(t.ReferenceLoss)));
                    };
                    if (arm.gpu && method=="C3" && (obj.customRgb!=null || obj.customMap!=null))
                        throw new InvalidDataException("The signed-log GPU kernel cannot score a custom transform.");
                    using var gpu = arm.gpu && method == "C3" ? new E25GpuColumns(obj, arm.e30StableNumeric) : null;
                    using var gramDevice = arm.e31NormalGpu ? new E31GpuNormal(layout.Count, obj.Size) : null;
                    if (gramDevice != null)
                        settings.NormalEquations = (columns, residual, gram, gradient) =>
                        {
                            gramDevice.Fill(columns, residual, gram, gradient);
                            E31GramReceipt(gramDevice);
                        };
                    h.E24Configure(settings, ExpandSeed, sample.active, method, obj, (_, rig, mode, phase, axis, d, y) =>
                    {
                        if (response?.Collecting == true && phase == "anchor" && mode == LightShadows.Hard)
                            Capture(rig, mode, views, y, atlasObserver: response.Atlas, atlasReceipt: response.RecordAtlas);
                        else Capture(rig, mode, views, y);
                        Query(phase, mode, rig, views, axis: axis, step: d);
                        e30ResponseCapture?.Invoke(axis, mode, d, y);
                        response?.Capture(axis, mode, y);
                        if (arm.e30WorldTrust && axis >= 0)
                            E30RecordProbe(label, phase, chartOrigin, rig, axis, d);
                    }, arm.id, cachedMapping: method == "C3", metrics: counters, gpu: gpu,
                        anchoredAxis: !string.IsNullOrEmpty(arm.e35Columns) || !string.IsNullOrEmpty(e35AuditColumns) ? (Func<int, bool>)E35AnchoredAxis :
                        arm.e28AnchorDirection || arm.e28AnchorCones ? j => layout.Axis(j).IsPosition ||
                            arm.e28AnchorDirection && E28IsDirection(layout.Axis(j).Coordinate) ||
                            arm.e28AnchorCones && (layout.Axis(j).Coordinate is Lm.TrustCoordinate.InnerAngle or Lm.TrustCoordinate.OuterAngle) : null,
                        layoutAxisInLedger: arm.e28, stableMapping: arm.e30StableNumeric);
                    E33InstallCorrection(settings,ExpandSeed,count);
                    if (!shared && !modelOnly)
                    {
                        Full(seed,"branch_start_full");
                        if (E29VisualStop()) return null;
                    }
                    if (arm.e31Ledger && resume != null)
                        E31BoundaryPixels(ExpandSeed(resume.current), "checkpoint_after");
                    Lm.TrustResult run;
                    try
                    {
                        run = Lm.RunTrust(x0, obj.Size, (x, phase, y) =>
                        {
                            var rig = ExpandSeed(x);
                            Capture(rig, sh, views, frame);
                            if (modelOnly && phase == "initial") frameAtCenter = (float[])frame.Clone();
                            long start = Stopwatch.GetTimestamp();
                            double f = obj.Evaluate(frame, y);
                            mapSeconds += Seconds(start);
                            if (shared && !modelOnly && IsCandidate(phase)) { E29Quality(frame,y,f,rig,phase); E29RememberResidual(rig,f,y); Observe(rig, f); }
                            else if (shared && modelOnly && e29CompareColumns == null && IsCandidate(phase)) Observe(rig,f);
                            return f;
                        }, settings);
                    }
                    finally
                    {
                        if (gpu != null)
                        { gpuColumns += gpu.Columns; gpuUpload += gpu.UploadSeconds; gpuSubmit += gpu.SubmitSeconds; gpuSync += gpu.ReadbackSeconds; }
                        frameAtCenter = null;
                    }
                    if ((shared || modelOnly) && (run.Evaluations-(resume?.evaluations??0)) * count != (audit ? result.auditCameras - entryAudit : result.cameras - entry))
                        throw new InvalidDataException("Native ledger disagrees with solver.");
                    if (!shared && !modelOnly && !E29VisualStop()) Full(arm.e28 ? lastBranchState : ExpandSeed(run.Best), "branch_end_full");
                    return run;
                }
                private float[] frameAtCenter;
                private StreamWriter e28Charts;
                private static bool IsCandidate(string phase) => !(phase.StartsWith("fd", StringComparison.Ordinal) || phase.StartsWith("probe", StringComparison.Ordinal));
                private static double[] ViewLoss(float[] residual) => Enumerable.Range(0, residual.Length / E23ChannelsPerView)
                    .Select(v => E21Dot(residual, residual, v * E23ChannelsPerView, (v + 1) * E23ChannelsPerView)).ToArray();
                private static (double[,] gram, double[] gradient)[] ViewModels(float[][] j, float[] r, bool gram) => Enumerable.Range(0, r.Length / E23ChannelsPerView).Select(v =>
                    gram ? E25Normal(j, r, v * E23ChannelsPerView, E23ChannelsPerView) :
                    (null, j.Select(col => E21Dot(col, r, v * E23ChannelsPerView, (v + 1) * E23ChannelsPerView)).ToArray())).ToArray();
                private (double[,] gram, double[] gradient) Subset(FixedModel model, int mask)
                {
                    int n = layout.Count; var g = new double[n]; var m = new double[n, n];
                    for (int v = 0; v < 3; ++v)
                        if ((mask & (1 << v)) != 0)
                            for (int i = 0; i < n; ++i)
                            {
                                g[i] += model.views[v].gradient[i];
                                for (int j = 0; j < n; ++j) m[i, j] += model.views[v].gram[i, j];
                            }
                    return (m, g);
                }
                private bool Proposal(double[] seed, FixedModel model, int mask, double fraction, StreamWriter table, bool cauchy = false, double[] overrideG = null, string name = null)
                {
                    var x = Local(seed); var normals = Subset(model, mask);
                    var delta = Lm.LampScaledTrustProposal(normals.gram, overrideG ?? normals.gradient, x, layout, t => Legal(Expand(t, seed)), out int shrinks, fraction, cauchy);
                    string source = name ?? "V" + mask;
                    if (TestDelta(seed, model, delta, source, fraction, shrinks, table)) return true;
                    bool diagnosticSubset = audit && arm.stage == "A1" && name == null;
                    bool onlineSubset = !audit && arm.policy == "A2" && result.cameras + 3 <= arm.cap;
                    if (!diagnosticSubset && !onlineSubset) return false;
                    // Same subset and normal equations. Salvage the proposal without moving a blocked
                    // lamp across a collider, using the existing E26 per-lamp constraint fallback.
                    bool LampLegal(double[] t, int owner) => h.room.Contains(Expand(t, seed).Skip(4 * sample.active[owner]).Take(4).ToArray());
                    foreach (bool useCauchy in new[] { false, true })
                    {
                        var perLamp = new int[layout.Lamps];
                        var repaired = Lm.LampScaledTrustProposal(normals.gram, overrideG ?? normals.gradient, x, layout,
                            t => Legal(Expand(t, seed)), out int whole, fraction, useCauchy, LampLegal, perLamp);
                        if (TestDelta(seed, model, repaired, source + (useCauchy ? "-lamp-cauchy" : "-lamp-lm"), fraction, whole, table, perLamp))
                            return true;
                    }
                    return false;
                }
                private bool TestDelta(double[] seed, FixedModel model, double[] delta, string source, double fraction, int shrinks, StreamWriter table, int[] lampShrinks = null)
                {
                    var x = Local(seed); var move = Expand(x.Zip(delta, (v, d) => v + d).ToArray(), seed);
                    bool legal = Legal(move); bool evaluated = legal && delta.Any(d => d != 0) && (audit || result.cameras + 3 <= arm.cap);
                    double[] after = null; double actual = double.NaN;
                    if (evaluated)
                    {
                        var f = new float[E23Channels]; var r = new float[E23Channels];
                        Capture(move, E27Mode(sample), E27Views, f); double loss = main.Evaluate(f, r);
                        after = ViewLoss(r); actual = model.fullLoss - loss;
                        Observe(move, loss); Query(source, E27Mode(sample), move, E27Views, loss);
                    }
                    double pred = Lm.TrustPredicted(model.jac.Gram, model.jac.Gradient, delta);
                    table.WriteLine(string.Join(",", arm.id, source, F(fraction), result.cameras, result.auditCameras, Flag(legal), Flag(evaluated), shrinks,
                        F(pred), F(actual), T(model.losses), T(after), T(delta.Select((d, i) => d * layout.Axis(i).Unit).ToArray()), T(move),
                        lampShrinks == null ? "" : string.Join(";", lampShrinks)));
                    return evaluated;
                }
                private StreamWriter Proposals() => Open("fixed-proposals.csv", "arm,source,fraction,cameras,audit_cameras,legal,evaluated,shrinks,predicted,actual,previous_views,next_views,step_physical,theta,lamp_shrinks");
                private void FixedAudit()
                {
                    RunLm(sample.initial, arm.method, arm.cap, "fixed", limit: 1, modelOnly: true);
                    var model = fixedModel;
                    if (model == null) { incomplete = true; result.stop = "no_fixed_model"; return; }
                    var rebuilt = Subset(model, 7);
                    double gerr = L2(rebuilt.gradient.Zip(model.jac.Gradient, (a, b) => a - b)) / Math.Max(1e-30, L2(model.jac.Gradient));
                    double herr = L2(rebuilt.gram.Cast<double>().Zip(model.jac.Gram.Cast<double>(), (a, b) => a - b)) /
                                  Math.Max(1e-30, L2(model.jac.Gram.Cast<double>()));
                    if (gerr > 1e-7 || herr > 1e-7 || Math.Abs(model.losses.Sum() - model.fullLoss) > 1e-7)
                        throw new InvalidDataException("Per-view model/score no longer reconstructs full F.");
                    using var view = Open("view-gradient.csv", "arm,physical_fd_mm,coordinates,view,rank,singular,columns,gradient,gram,gradient_retention,pair_cos,stencil,physical_steps");
                    using var table = Proposals();
                    double[] axis = Enumerable.Range(0, layout.Count).Select(i => layout.Axis(i).Unit).ToArray();
                    double[] scales = TrustScale();
                    foreach (var setting in new[] { ("normalized", axis.Select(_ => 1d).ToArray()),
                        ("physical", axis.Select(u => 1 / u).ToArray()), ("trust", scales) })
                    {
                        var per = model.views.Select(v => v.gradient.Select((g, j) => g * setting.Item2[j]).ToArray()).ToArray();
                        var sum = per[0].Select((a, j) => a + per[1][j] + per[2][j]);
                        double keep = L2(sum) / Math.Max(1e-30, per.Sum(L2));
                        var cos = new[] { Cos(per[0], per[1]), Cos(per[0], per[2]), Cos(per[1], per[2]) };
                        for (int m = 0; m <= 3; ++m)
                        {
                            var normal = Subset(model, m == 3 ? 7 : 1 << m);
                            int n = layout.Count;
                            for (int i = 0; i < n; ++i)
                            for (int j = 0; j < n; ++j) normal.gram[i, j] *= setting.Item2[i] * setting.Item2[j];
                            var spec = ClassroomDiagnosis.GetSpectrum(normal.gram, n);
                            view.WriteLine(string.Join(",", arm.id, arm.step_mm, setting.Item1, m, spec.rank, T(spec.singular), T(spec.columnNorms),
                                T(normal.gradient.Select((g, j) => g * setting.Item2[j]).ToArray()), Series(normal.gram.Cast<double>()),
                                F(keep), T(cos), string.Join(";", model.jac.Stencils), T(model.jac.PhysicalSteps)));
                        }
                    }
                    for (int mask = 1; mask <= 7; ++mask)
                    {
                        bool rendered = false;
                        foreach (double f in mask == 7 ? new[] { 1d } : new[] { 1d, .5, .25 })
                            rendered |= Proposal(sample.initial, model, mask, f, table);
                        if (!rendered) { incomplete = true; result.reason = "one or more diagnostic subsets had no legal nonzero proposal"; }
                    }
                    foreach (string g in new[] { "G0", "G1", "G2", "G3" })
                    {
                        var a = AggregateGradient(g, model.views.Select(v => v.gradient).ToArray());
                        var direction = a.Select((z, i) => -z * scales[i] * scales[i]).ToArray();
                        double max = direction.Select((d, i) => Math.Abs(d / scales[i])).Max();
                        if (max > 0) for (int i = 0; i < direction.Length; ++i) direction[i] /= max;
                        for (int i = 0; i < direction.Length; ++i) direction[i] *= .25;
                        ClipToLegal(Local(sample.initial), direction, sample.initial, out int shrinks);
                        TestDelta(sample.initial, model, direction, g + "-pure", 1, shrinks, table);
                        Proposal(sample.initial, model, 7, 1, table, overrideG: a, name: g + "-preconditioned");
                    }
                    if (sample.id == "L6-S" && arm.step_mm == 20) Explore(sample.initial, arm.cap, "X1");
                    result.stop = "fixed_diagnostic";
                }
                private double[] TrustScale() => Enumerable.Range(0, layout.Count).Select(i => layout.Axis(i).Radius / layout.Axis(i).Unit).ToArray();
                private static double Cos(double[] a, double[] b) => Dot(a, b) / Math.Max(1e-30, L2(a) * L2(b));
                private static double Dot(double[] a, double[] b) { double s = 0; for (int i = 0; i < a.Length; ++i) s += a[i] * b[i]; return s; }
                private void ClipToLegal(double[] x, double[] d, double[] ori, out int shrinks)
                {
                    for (shrinks = 0; shrinks <= 16; ++shrinks)
                    {
                        if (Legal(Expand(x.Zip(d, (a, b) => a + b).ToArray(), ori))) return;
                        for (int i = 0; i < d.Length; ++i) d[i] *= .5;
                    }
                    Array.Clear(d, 0, d.Length);
                }



            }

        }
    }
}
