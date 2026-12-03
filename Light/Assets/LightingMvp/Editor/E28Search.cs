using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using Lm = LightingMvp.ImageJacobianLm;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed partial class E21RoomStudy
        {
            // Symmetric Jacobi eigensolver; dimensions in E28 are at most the active rig width.
            private static (double[] values, double[][] vectors) E28Eigen(double[,] gram)
            {
                int n = gram.GetLength(0); var g = (double[,])gram.Clone(); var v = new double[n,n];
                for (int i = 0; i < n; ++i) v[i,i] = 1;
                double tolerance = Math.Max(1e-30, Enumerable.Range(0,n).Max(i => Math.Abs(g[i,i])) * 1e-13);
                for (int iter = 0; iter < 80; ++iter)
                {
                    double largest = 0;
                    for (int p = 0; p < n; ++p) for (int q = p+1; q < n; ++q)
                    {
                        double pq = g[p,q]; largest = Math.Max(largest, Math.Abs(pq)); if (Math.Abs(pq) < tolerance) continue;
                        double tau = (g[q,q] - g[p,p]) / (2*pq);
                        double t = (tau < 0 ? -1 : 1) / (Math.Abs(tau) + Math.Sqrt(1 + tau*tau));
                        double c = 1 / Math.Sqrt(1 + t*t), s = t*c;
                        g[p,p] -= t*pq; g[q,q] += t*pq; g[p,q] = g[q,p] = 0;
                        for (int i = 0; i < n; ++i)
                        {
                            if (i != p && i != q) { var a = g[i,p]; var b = g[i,q]; g[i,p] = g[p,i] = c*a-s*b; g[i,q] = g[q,i] = s*a+c*b; }
                            var x = v[i,p]; var y = v[i,q]; v[i,p] = c*x-s*y; v[i,q] = s*x+c*y;
                        }
                    }
                    if (largest < tolerance) break;
                }
                var order = Enumerable.Range(0,n).OrderBy(i => g[i,i]).ToArray();
                return (order.Select(i => g[i,i]).ToArray(), order.Select(j => Enumerable.Range(0,n).Select(i => v[i,j]).ToArray()).ToArray());
            }

            private sealed partial class E27Trial
            {
                private sealed class PollCandidate
                {
                    internal double[] rig;
                    internal double f;
                    internal string source;
                    internal int ordinal;
                }
                private bool E28Cancel() => arm.e28 && File.Exists(Path.Combine(dir, "cancel.request"));
                private int E28Left => arm.cap - result.cameras;
                private int E28Min => ModelCost(arm.method, 3);
                private bool E28RunPolicy()
                {
                    switch (arm.policy)
                    {
                        case "e28-parity": GpuParity(); break;
                        case "e28-spot-audit": E28SpotAudit(); break;
                        case "e29-spot-audit": E29SpotAudit(); break;
                        case "e29-replay-target": E29ReplayTarget(); break;
                        case "e29-gauge": E29Gauge(); break;
                        case "e29-checkpoint": E29CheckpointPolicy(); break;
                        case "e30-plane-audit": E30PlaneAudit(); break;
                        case "e30-view-audit": E30ViewAudit(); break;
                        case "e30-render-replay": E30RenderReplay(); break;
                        case "e30-response": E30Response(); break;
                        case "e30-visual-refine": E30VisualRefine(); break;
                        case "e30-visual-fit": result.stop = RunLm(sample.initial, arm.method, arm.cap, "visual_fit", stopping: true)?.Stop ?? "insufficient_budget"; break;
                        case "e30-view-branch": E30ViewBranch(); break;
                        case "e31-lm": E31Refine(); break;
                        case "e31-damping-audit": E31DampingAudit(); break;
                        case "e31-switch": E31Switch(); break;
                        case "e31-shared-restart": E31SharedRestart(); break;
                        case "e31-view-branches": E31ViewBranches(); break;
                        case "e31-single-view": E31SingleView(); break;
                        case "e31-three-view-audit": E31ThreeViewAudit(); break;
                        case "e32-curvature": E32Curvature(); break;
                        case "e33-spot-scan": E33SpotScan(); break;
                        case "e33-residual": E33ResidualAudit(); break;
                        case "e33-spot-gram": E33SpotGram(); break;
                        case "e34-same-target": E34SameTarget(); break;
                        case "e34-heldout": E34HeldOut(); break;
                        case "e35-round-trip": E35RoundTrip(); break;
                        case "e35-unlock-parity": E35UnlockParity(); break;
                        case "e36-checkpoints": E36CheckpointViews(); break;
                        case "e36-shadow": E36Shadow(); break;
                        case "e36-scale": E36ScaleSweep(); break;
                        case "e36-stall": E36OrthogonalStall(); break;
                        case "e35-shadow": E35Shadow(); break;
                        case "e35-stall": E35Stall(); break;
                        case "e35-stall-rebuild": E35StallRebuild(); break;
                        case "e35-correction": E35Correction(); break;
                        case "e33-unlock": E33UnlockRun(); break;
                        case "e33-unlock-parity": E33UnlockParity(); break;
                        case "e33-correction": E33CorrectionRun(false); break;
                        case "e33-correction-parity": E33CorrectionRun(true); break;
                        case "e32-evidence": E32Evidence(); break;
                        case "e31-gram-parity": E31GramParity(); break;
                        case "e28-x1": return RunSearch("X1");
                        case "e28-legacy-branch": return RunSearch("A3");
                        case "e28-coord": case "e28-orth": case "e28-full": case "e28-gram":
                        case "e28-k1": case "e28-k3": case "e28-kr": E28SearchSnapshot(); break;
                        case "e28-poll": case "e28-branch": case "e28-double-view": case "e28-hybrid": case "e28-h1-first": E28Adaptive(); break;
                        case "e28-cma": case "e29-cma": E28CmaPolicy(); break;
                        case "e28-cdf": E28HistogramPolicy(); break;
                        default: E28Refine(sample.initial, "main"); break;
                    }
                    return true;
                }
                private void E28Refine(double[] rig, string label = "refine") => result.stop =
                    RunLm(rig, arm.method, E28Left, label, limit: arm.e31Models > 0 ? arm.e31Models : int.MaxValue)?.Stop ?? "insufficient_remaining_model_budget";

                private List<PollCandidate> E28Poll(double[] origin, string mode, int budget, StreamWriter csv, int episode)
                {
                    int n = layout.Count, cap = result.cameras + Math.Min(E28Left, budget), ordinal = 0, scored = 0;
                    double reference = bestLoss; var entries = new List<PollCandidate>();
                    var seen = new HashSet<string> { T(origin) }; segment = "poll_" + episode;
                    var effective = Local(origin);
                    if (mode == "gram")
                    {
                        fixedModel = null;
                        if (cap - result.cameras >= E28Min + 3)
                            RunLm(origin, arm.method, cap - result.cameras - 3, segment + "_model", limit: 1, modelOnly: true);
                        if (fixedModel == null) return entries;
                        segment = "poll_" + episode;
                        double[,] gram = (double[,])fixedModel.jac.Gram.Clone(); var scale = ExploreUnits(false);
                        for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) gram[i,j] *= scale[i] * scale[j];
                        var eigen = E28Eigen(gram);
                        var good = Enumerable.Range(0,n).Where(i => eigen.values[i] > Math.Max(1e-30,eigen.values[n-1]*1e-10)).ToArray();
                        foreach (int k in good.Take(4).Concat(Enumerable.Range(0,n).Reverse().Take(4)).Distinct())
                            for (int s = 0; s < 4; ++s)
                                Try("gram", k, eigen.vectors[k], s % 2 == 0 ? 1 : -1, s >= 2, eigen.values[k], double.NaN);
                    }
                    if (mode is "coord" or "full")
                        for (int j = 0; j < n; ++j) for (int s = 0; s < 4; ++s)
                        { var e = new double[n]; e[j] = 1; Try("coordinate", j, e, s%2 == 0 ? 1 : -1, s>=2, double.NaN, 0); }
                    if (mode is "orth" or "full")
                    {
                        var basis = new List<double[]>();
                        for (int j = 0; j < n; ++j)
                        {
                            var v = Enumerable.Range(0,n).Select(_ => Gaussian()).ToArray();
                            foreach (var q in basis) { double a = Dot(v,q); for (int i = 0; i < n; ++i) v[i] -= a*q[i]; }
                            double norm = L2(v); if (norm < 1e-12) continue;
                            for (int i = 0; i < n; ++i) v[i] /= norm;
                            double residual = basis.Select(b => Math.Abs(Dot(b,v))).DefaultIfEmpty().Max();
                            basis.Add(v);
                            for (int s = 0; s < 2; ++s) Try("orthogonal", j, v, s == 0 ? 1 : -1, j%2 == 1, double.NaN, residual);
                        }
                    }
                    return entries;

                    void Try(string source, int k, double[] direction, int sign, bool wide, double eigen, double orth)
                    {
                        ++ordinal;
                        var scale = ExploreUnits(wide); var desired = effective.Select((x,j) => x+sign*direction[j]*scale[j]).ToArray();
                        var bounded = desired.Select(x => Math.Min(1,Math.Max(0,x))).ToArray();
                        var rig = Expand(bounded, origin); bool duplicate = !seen.Add(T(rig)); bool legal = Legal(rig);
                        double f = double.NaN;
                        if (!E29VisualStop() && !E28Cancel() && result.cameras+3 <= cap && legal && (!duplicate || mode == "full"))
                        {
                            f = Full(rig, source); ++scored;
                            entries.Add(new PollCandidate { rig = rig, f = f, source = source, ordinal = ordinal });
                        }
                        csv.WriteLine(string.Join(",", arm.id, episode, ordinal, scored, result.cameras, source, k, sign, Flag(wide), Flag(legal),
                            Flag(duplicate), Flag(!bounded.SequenceEqual(desired)), F(f), F(bestLoss), F(reference), F(eigen), F(orth), T(direction),
                            T(bounded.Select((x,j) => (x-effective[j])*layout.Axis(j).Unit).ToArray()), T(rig)));
                    }
                }
                private StreamWriter E28PollTable() => Open("polling-trace.csv", "arm,episode,ordinal,scored,cameras,source,axis_or_basis,sign,wide,legal,duplicate,bound_clipped,full_f,best_f,start_f,eigenvalue,orthogonal_residual,direction,physical_delta,theta");
                private StreamWriter E28Sources() => Open("poll-selected.csv", "arm,episode,source,ordinal,poll_f,cameras,theta");
                private static void E28Source(StreamWriter csv, string id, int round, PollCandidate c, int cameras)
                { if (c != null) csv.WriteLine(string.Join(",",id,round,c.source,c.ordinal,F(c.f),cameras,T(c.rig))); }
                private void E28SearchSnapshot()
                {
                    var origin = sample.initial; segment = "snapshot"; double f = Full(origin,"snapshot_full");
                    int budget = Math.Min((int)(arm.cap * .4), E28Left-E28Min);
                    bool refineTop = arm.policy == "e28-k3"; bool topTrial = refineTop || arm.policy == "e28-k1" || arm.policy == "e28-kr";
                    if (arm.policy == "e28-kr") { E28Refine(origin,"budget-matched-restart"); return; }
                    int common = 0;
                    if (topTrial)
                    {
                        common = Math.Min(3, (E28Left-budget-E28Min)/(3*E28Min));
                        if (common < 1) { incomplete = true; result.reason = "budget cannot pay three common branch models"; }
                    }
                    using var csv = E28PollTable(); using var source = E28Sources();
                    var candidates = E28Poll(origin, string.IsNullOrEmpty(arm.selected) ? arm.policy.Substring(4) : arm.selected, budget, csv, 0).OrderBy(x => x.f).ToArray();
                    E28Source(source,arm.id,0,candidates.FirstOrDefault(x=>x.f<f),result.cameras);
                    result.triggered = true; result.explored = bestLoss < f;
                    if (refineTop && common > 0)
                    {
                        var selected = new List<PollCandidate>(); var scales = ExploreUnits(false);
                        bool Far(PollCandidate a, PollCandidate b) => L2(Local(a.rig).Select((x,j) => (x-Local(b.rig)[j])/scales[j]).ToArray()) >= .25;
                        foreach (var c in candidates.Where(x=>x.f <= 1.35*f))
                            if (selected.Count < 3 && selected.All(prev=>Far(prev,c))) selected.Add(c);
                        if (selected.Count == 3 && selected.All(c=>c.f <= f))
                        {
                            var alternative = candidates.FirstOrDefault(c=>c.f>f && c.f<=1.35*f && selected.Take(2).All(prev=>Far(prev,c)));
                            if (alternative != null) selected[2] = alternative;
                        }
                        using var table = Open("top-k.csv","arm,branch,source,ordinal,cameras,models,initial_f,global_best,stop,theta");
                        if (selected.Count < 3) { incomplete = true; result.reason = "fewer than three separated candidates within the fixed F band"; }
                        for (int j = 0; j < selected.Count; ++j)
                        {
                            var c = selected[j]; int before = result.cameras;
                            var r = RunLm(c.rig,arm.method,(E28Left-E28Min)/(selected.Count-j),"top_"+j,limit:common,completeBranchModels:true);
                            if (r == null || r.Jacobians < common && r.Stop != "near_zero_residual") { incomplete = true; result.reason = "missing top-k branch models"; }
                            table.WriteLine(string.Join(",",arm.id,j,c.source,c.ordinal,result.cameras-before,r?.Jacobians??0,F(c.f),F(bestLoss),r?.Stop,T(c.rig)));
                        }
                    }
                    E28Refine(arm.policy == "e28-k1" && candidates.Length > 0 ? candidates[0].rig : best);
                }
                private void E28Adaptive()
                {
                    using var log = Open("search-controller.csv", "arm,round,reason,trigger_camera,scored_camera,delta_cameras,start_f,end_f,outcome");
                    using var csv = E28PollTable(); using var source = E28Sources();
                    var schedule = new LightingSearchSchedule(arm.cap);
                    for (int round = 0; round < 3; ++round)
                    {
                        var fit = RunLm(best??sample.initial,arm.method,E28Left,"joint_"+round,stopping:true);
                        result.stop = fit?.Stop ?? "insufficient_remaining_model_budget";
                        bool stalled = result.stop is "stalled_models" or "small_improvements" or "no_decreasing_step" or "zero_jacobian";
                        if (!stalled || round == 2 || best == null) return;
                        if (arm.e29Visual == "strict" && e29Strict)
                        {
                            log.WriteLine($"{arm.id},{round},{result.stop},{result.cameras},{result.cameras},0,{F(bestLoss)},{F(bestLoss)},visual_stall");
                            result.stop = "visual_stall"; return;
                        }
                        int budget = schedule.Offer(result.stop, E28Left, E28Min, 3);
                        int entry = result.cameras; double before = bestLoss; var origin = best;
                        if (budget < 3) { log.WriteLine($"{arm.id},{round},{result.stop},{entry},{entry},0,{F(before)},{F(before)},insufficient_budget"); return; }
                        result.triggered = true; long start = Stopwatch.GetTimestamp();
                        int scored = 0;
                        if (arm.policy == "e28-h1-first" && budget>=ModelCost("H1",3))
                            RunLm(origin,"H1",budget,"hard_local_model",limit:3);
                        if (arm.policy == "e28-poll" || arm.policy == "e28-hybrid" || arm.policy == "e28-h1-first" && bestLoss >= before)
                        {
                            int remaining = budget - (result.cameras - entry);
                            int branchNeed = 3*(6 + 3*(ModelCost(arm.method,1)+3));
                            if (arm.policy == "e28-hybrid" && remaining >= branchNeed+3) remaining -= branchNeed;
                            var candidates = E28Poll(origin,string.IsNullOrEmpty(arm.selected) ? "coord" : arm.selected,remaining,csv,round);
                            scored = candidates.Count;
                            E28Source(source,arm.id,round,candidates.Where(c=>c.f<before).OrderBy(c=>c.f).FirstOrDefault(),result.cameras);
                        }
                        bool Significant() => string.IsNullOrEmpty(arm.e29Visual) ? bestLoss < before :
                            before-bestLoss > Math.Max(e29RepeatF,1e-4*before);
                        if (!E29VisualStop() && (arm.policy is "e28-branch" or "e28-double-view" || arm.policy == "e28-hybrid" && !Significant()))
                            E28ViewBranch(origin,budget - (result.cameras-entry),round,arm.policy=="e28-double-view");
                        int cost = result.cameras-entry; schedule.Charge(budget, cost); orchestrationSeconds += Seconds(start);
                        bool improvement = LightingSearchSchedule.Improved(before, bestLoss);
                        log.WriteLine(string.Join(",",arm.id,round,result.stop,entry,result.cameras,cost,F(before),F(bestLoss),
                            improvement ? "improved" : cost == 0 ? "no_affordable_or_legal_candidate" : scored == 0 ? "no_branch_improvement" : "no_poll_improvement"));
                        if (E29VisualStop()) { result.stop = "visual_incumbent"; return; }
                        if (!improvement || !string.IsNullOrEmpty(arm.e29Visual) && !Significant()) return;
                        result.explored = true;
                    }
                }
                private StreamWriter e28Branches;
                private void E28ViewBranch(double[] origin, int budget, int round, bool pairs)
                {
                    int requested = arm.branch_models>0 ? arm.branch_models : 3;
                    int[][] views = pairs ? new[] {new[]{0,1},new[]{0,2},new[]{1,2}} : new[]{new[]{0},new[]{1},new[]{2}};
                    int per = budget/3, count = views[0].Length;
                    int common = Math.Min(requested,Math.Max(0,(per-6)/(ModelCost(arm.method,count)+3)));
                    e28Branches ??= Open("view-branches.csv","arm,round,branch,views,requested,common,models,cameras,branch_f,global_f,stop");
                    for (int i=0;i<3 && !E29VisualStop();++i)
                    {
                        int start=result.cameras; var r=common>0 ? RunLm(origin,arm.method,per,$"view_{round}_{i}",limit:common,views:views[i],completeBranchModels:true) : null;
                        e28Branches.WriteLine(string.Join(",",arm.id,round,i,string.Join(";",views[i]),requested,common,r?.Jacobians??0,result.cameras-start,
                            F(r?.BestLoss??double.NaN),F(bestLoss),r?.Stop??"not_affordable"));
                    }
                }
                private static bool E29IsStall(string stop) => stop is "stalled_models" or "small_improvements" or "no_decreasing_step" or "zero_jacobian";
                private void E28CmaPolicy()
                {
                    bool e29 = arm.policy == "e29-cma";
                    if(e29ResumeState?.boundary=="cma_handoff") { E28Refine(best,"cma_refine"); return; }
                    var origin = sample.initial;
                    int prefixCount = 0; string prefixStop = "none";
                    if (e29 && arm.e29Prefix > 0)
                    {
                        var prefix = RunLm(origin, arm.method, arm.e29Prefix, "cma_prefix", stopping: true);
                        prefixCount = result.cameras;
                        prefixStop = prefix?.Stop ?? "insufficient_remaining_model_budget";
                        origin = best ?? origin;
                    }
                    segment="cma";
                    e30InCma = arm.e30WorldTrust;
                    int startCma=result.cameras;
                    int cap = e29 ? Math.Min(startCma + arm.e29CmaCap, arm.cap-E28Min-6) :
                        Math.Min(arm.cap*arm.e28Fraction/100,arm.cap-(arm.e28Fraction==100?0:E28Min));
                    if (result.cameras+3<=cap) Full(origin,"cma_initial");
                    var engine=new E27Cma(layout.Count,()=> { ++e29GaussianCalls; return Gaussian(); }); var center=Local(origin); var scales=ExploreUnits(false);
                    var seen = new HashSet<string> { T(origin) }; int generations=0, incompleteGenerations=0, repeats=0, clipped=0;
                    using var table=Open("cma-trials.csv","arm,generation,scored,population,legal_draws,illegal_draws,cameras,sigma,incumbent_f,complete,seconds");
                    using var draws=Open("cma-draws.csv","arm,generation,index,draw,cameras,legal,f,theta");
                    for(int gen=0;result.cameras+3<=cap && !E28Cancel();++gen)
                    {
                        int rejected=0, legal=0; long start=Stopwatch.GetTimestamp(); var accepted=new List<(double[] x,double f)>();
                        for(int k=0;k<engine.Lambda && result.cameras+3<=cap;++k)
                            for (int attempt=0;attempt<16;++attempt)
                            {
                                var draw=engine.Sample(); var x=draw.Select((z,j)=>Math.Min(1,Math.Max(0,center[j]+z*scales[j]))).ToArray();
                                var rig=Expand(x,origin); bool valid=Legal(rig); double f=double.NaN;
                                if (e29) { if (!seen.Add(T(rig))) ++repeats;
                                    if (draw.Where((z,j)=>x[j] != center[j]+z*scales[j]).Any()) ++clipped; }
                                if(valid) { ++legal; f=Full(rig,"cma_"+gen); accepted.Add((x.Select((z,j)=>(z-center[j])/scales[j]).ToArray(),f)); } else ++rejected;
                                draws.WriteLine(string.Join(",",arm.id,gen,k,attempt,result.cameras,Flag(valid),F(f),T(rig)));
                                if(valid) break;
                            }
                        if(legal>=engine.Mu) engine.Update(accepted.OrderBy(x=>x.f).Take(engine.Mu).Select(x=>x.x).ToArray());
                        table.WriteLine(string.Join(",",arm.id,gen,legal,engine.Lambda,legal,rejected,result.cameras,F(engine.Sigma),F(bestLoss),Flag(legal==engine.Lambda),F(Seconds(start))));
                        ++generations; if (legal != engine.Lambda) ++incompleteGenerations;
                        if(legal==0) break;
                    }
                    e30InCma = false;
                    if (e29)
                    {
                        using var handoff = Open("cma-handoff.csv", "arm,prefix_cameras,prefix_stop,prefix_kind,cma_cameras,cma_allocated,generations,incomplete_generations,duplicates,clipped,handoff_f,handoff_theta,handoff_cm,handoff_intensity,handoff_color,lm_cameras,lm_f,stop");
                        int mark = result.cameras; var theta = best ?? origin; double f = bestLoss; var err = Errors(theta);
                        try
                        {
                            if (arm.e29Checkpoint=="cma_handoff")
                            {
                                table.Flush(); draws.Flush();
                                E29Save("cma_handoff",theta,mark,null,engine.BoundaryReceipt(center,scales));
                                result.stop="checkpoint_paused";
                            }
                            else if (best != null) E28Refine(best,"cma_refine"); else result.stop = "no_legal_cma_state";
                        }
                        catch (E31Deadline) { result.stop = "wall_clock"; throw; }
                        finally
                        {
                            handoff.WriteLine(string.Join(",",arm.id,prefixCount,prefixStop,arm.e29Prefix==0?"none":
                                E29IsStall(prefixStop)?"stall":"fixed_prefix",mark-startCma,cap-startCma,generations,incompleteGenerations,repeats,clipped,
                                F(f),T(theta),T(err.cm),T(err.intensity),T(err.chroma),result.cameras-mark,F(bestLoss),result.stop));
                        }
                    }
                    else if(arm.e28Fraction<100) E28Refine(best); else result.stop="cma_budget_or_no_legal_draw";
                }
                private void E28HistogramPolicy()
                {
                    var origin=sample.initial; segment="cdf"; Full(origin,"cdf_start");
                    var hist=new E27Histogram(target.packed,main,arm.e28Window,arm.e28Bins); bool mixed=arm.e28Fraction==50;
                    double factor=mixed?Math.Sqrt(.5):1; int offset=mixed?main.Size:0;
                    var rgb=new float[main.Size]; var shadows=E27Mode(sample);
                    using var table=Open("histogram-trials.csv","arm,window,bins,stride,rgb_weight,models,cameras,start_f,end_f,best_proxy_f,stop,frozen_range");
                    int mark=result.cameras; double f0=bestLoss;
                    bool Allowed(double[] x)=>Legal(Expand(x,origin));
                    var cfg=new Lm.TrustSettings { Layout=layout, Iterations=3, Budget=(E28Left - E28Min - 12)/3, FixedProbeScale=true,
                        ReserveRemainingModels=true, StallModelLimit=3, ProbeAllowed=Allowed, CandidateAllowed=Allowed, FinalAllowed=Allowed,
                        NormalMode=Lm.TrustNormalMode.LampScaledDense, Timing=timing, Jacobian=_=>++result.models,
                        Query=(q,phase,x,f,j,step)=>Query(phase,shadows,Expand(x,origin),E27Views,branch:f,axis:j<0?-1:indices[j],step:step),
                        Trial=t=>{ if(t.Accepted) { ++result.accepted; Full(Expand(t.Theta,origin),"cdf_accept_full"); } } };
                    var run=Lm.RunTrust(Local(origin),offset+hist.Size,(x,phase,residual)=>{
                        Capture(Expand(x,origin),shadows,E27Views,rgb);
                        long begin=Stopwatch.GetTimestamp();
                        double f=(mixed ? .5*main.Evaluate(rgb,residual,factor:factor) : 0)+hist.Evaluate(rgb,residual,offset,factor);
                        mapSeconds+=Seconds(begin);return f;
                    },cfg);
                    Full(Expand(run.Best,origin),"cdf_end_full");
                    table.WriteLine(string.Join(",",arm.id,arm.e28Window,arm.e28Bins,arm.e28Window/2,mixed?"0.5":"0",run.Jacobians,result.cameras-mark,F(f0),F(bestLoss),F(run.BestLoss),run.Stop,T(hist.FrozenRange)));
                    if(run.Jacobians!=3) { incomplete=true;result.reason="CDF branch did not build three complete models"; }
                    E28Refine(best);
                }
            }
        }
    }
}
