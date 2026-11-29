using System;
using System.Collections.Generic;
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
                private sealed class ProbeRgb
                {
                    internal LightShadows shadows;
                    internal double step;
                    internal float[] rgb;
                }

                private Action<int, LightShadows, double, float[]> e30ResponseCapture;
                private E23AtlasObserver e30ResponseAtlas;
                private StreamWriter e30ResponseAtlasLog;

                private void E30VisualRefine()
                {
                    var first = RunLm(sample.initial, arm.method, arm.cap, "visual_practical", stopping: true);
                    result.stop = first?.Stop ?? "insufficient_model_budget";
                    if (!e29Practical || e29Strict || best == null) return;
                    arm.e29Visual = "refine";
                    int start = result.cameras;
                    int allowed = Math.Min(arm.cap / 10, E28Left);
                    double oldF = bestLoss;
                    var refined = RunLm(best, arm.method, allowed, "visual_refine", stopping: true);
                    result.stop = refined == null ? "refine_unaffordable" : "refine_" + refined.Stop;
                    using var csv = Open("visual-refinement.csv", "arm,trigger,budget,actual_images,before_f,after_f,strict,stop");
                    csv.WriteLine(string.Join(",", arm.id, start, allowed, result.cameras - start, F(oldF), F(bestLoss), Flag(e29Strict), result.stop));
                }

                private void E30Response()
                {
                    var first = sample.initial;
                    var second = arm.e30ResponseNext;
                    if (second == null || second.Length != first.Length || !Legal(second))
                        throw new InvalidDataException("A fixed accepted-state pair is required.");
                    int dim = layout.Count;
                    var spots = sample.e28Spots ?? Array.Empty<int>();
                    using var columns = Open("response-columns.csv",
                        "arm,scheme,axis,lamp,coordinate,refresh,stencil,fd_step,reference_l2,absolute_l2,relative_l2,cosine,raw_response_absolute_l2,raw_response_relative_l2");
                    using var summary = Open("response-normal.csv",
                        "arm,scheme,refreshed,total,gram_relative,gradient_relative,proposal_cosine,proposal,f_before,f_after,actual_reduction,predicted_reduction,legal");
                    using var output = new BinaryWriter(File.Create(Path.Combine(dir, "response-probes-v1.bin")));
                    using var atlasObserver = new E23AtlasObserver(h.lights, true);
                    using var atlasLog = Open("response-atlas.csv", "arm,cameras,state,view,shadows,signature");
                    e30ResponseAtlas = atlasObserver;
                    e30ResponseAtlasLog = atlasLog;
                    var buffer = new byte[sizeof(float) * main.Size];
                    output.Write("e30-response-v1"); output.Write(target.hash); output.Write(main.Size);
                    output.Write(target.scale); foreach (double w in main.weights) output.Write(w);
                    (FixedModel, List<ProbeRgb>[]) CaptureModel(double[] rig, string name)
                    {
                        var probes = Enumerable.Range(0, dim+2).Select(_ => new List<ProbeRgb>()).ToArray();
                        output.Write(name);
                        e30ResponseCapture = (axis, shadows, step, rgb) =>
                        {
                            int key = axis < 0 ? dim + (shadows == LightShadows.None ? 1 : 0) : axis;
                            output.Write(axis); output.Write((int)shadows); output.Write(step);
                            Buffer.BlockCopy(rgb, 0, buffer, 0, buffer.Length);
                            output.Write(buffer);
                            probes[key].Add(new ProbeRgb { shadows = shadows, step = step, rgb = (float[])rgb.Clone() });
                        };
                        RunLm(rig, "C3", arm.cap, name, modelOnly: true, limit: 1);
                        output.Write(int.MinValue);
                        var residual = fixedModel.auditResidual;
                        Buffer.BlockCopy(residual, 0, buffer, 0, buffer.Length);
                        output.Write(buffer);
                        e30ResponseCapture = null;
                        return (fixedModel, probes);
                    }
                    var (old, oldProbe) = CaptureModel(first, "old");
                    var (fresh, newProbe) = CaptureModel(second, "fresh");
                    e30ResponseAtlas = null; e30ResponseAtlasLog = null;
                    var angle = spots.Length == 0 ? Array.Empty<double>() : E29DirectionChange(first, second);
                    using (var states = Open("response-state.csv", "arm,stage,theta,physical_fd_step,stencil,position_m,relative_intensity,spot_angle_deg"))
                    {
                        states.WriteLine(string.Join(",", arm.id, "old", T(first), T(old.jac.PhysicalSteps), string.Join(";", old.jac.Stencils), "", "", ""));
                        states.WriteLine(string.Join(",", arm.id, "new", T(second), T(fresh.jac.PhysicalSteps), string.Join(";", fresh.jac.Stencils),
                            T(sample.active.Select(l => (double)Vector3.Distance(h.room.PositionOf(first,l), h.room.PositionOf(second,l))).ToArray()),
                            T(sample.active.Select(l => h.room.PowerOf(second,l)/h.room.PowerOf(first,l)-1).ToArray()), T(angle)));
                    }
                    var thresholds = Enumerable.Range(0, layout.Lamps).Select(owner =>
                    {
                        int lamp = sample.active[owner], i = Array.IndexOf(spots, lamp);
                        bool LooksDifferent(int j)
                        {
                            var axis = layout.Axis(j);
                            return axis.Coordinate is (Lm.TrustCoordinate.LogRedGreen or Lm.TrustCoordinate.LogBlueGreen) &&
                                Math.Abs(second[indices[j]]-first[indices[j]])*axis.Unit > .03;
                        }
                        return Vector3.Distance(h.room.PositionOf(first,lamp),h.room.PositionOf(second,lamp)) > .03 ||
                            Math.Abs(Math.Log(h.room.PowerOf(second,lamp)/h.room.PowerOf(first,lamp))) > .03 ||
                            i >= 0 && angle[i] > 1 || Enumerable.Range(layout.Start(owner),layout.Width(owner)).Any(LooksDifferent);
                    }).ToArray();
                    var frame = new float[main.Size];
                    var rebuild = new bool[dim];
                    var remapped = new float[dim][];
                    var original = fresh.auditColumns;
                    var rawDiff = new (double absolute, double norm)[dim];
                    for (int j=0; j<dim; ++j)
                    {
                        var past = oldProbe[j]; var now = newProbe[j];
                        int lamp = sample.active[layout.Owner(j)], spot = Array.IndexOf(spots,lamp);
                        bool movedChart = spot >= 0 && angle[spot] > 1e-5;
                        bool same = !movedChart && past.Count > 0 && now.Count == past.Count &&
                            past.Zip(now,(a,b)=>a.shadows==b.shadows && a.step==b.step).All(x=>x) &&
                            fresh.jac.Stencils[j]==old.jac.Stencils[j];
                        rebuild[j] = !same;
                        if (!same)
                        {
                            remapped[j] = original[j];
                            rawDiff[j] = (double.NaN, double.NaN);
                            continue;
                        }
                        int stencil = past.Count == 1 ? 1 : Math.Sign(past[0].step) != Math.Sign(past[1].step) ? 3 : 2;
                        double d = past[0].step / layout.Axis(j).Unit;
                        var (a,b) = E24Weights(d, stencil);
                        var anchor = oldProbe[dim + (past[0].shadows == LightShadows.None ? 1 : 0)][0].rgb;
                        var newAnchor = newProbe[dim + (past[0].shadows == LightShadows.None ? 1 : 0)][0].rgb;
                        var newHard = newProbe[dim][0].rgb;
                        remapped[j] = new float[frame.Length];
                        double e = 0, q = 0;
                        for (int k=0; k<frame.Length; ++k)
                        {
                            float p = past[0].rgb[k], m = stencil==1 ? 0 : past[1].rgb[k];
                            remapped[j][k] = (float)(main.weights[k/E23ChannelsPerView] *
                                E30ColumnValue(newHard[k], anchor[k], p, m, 1, a, b, stencil, target.scale));
                            double previous = a*((double)p-anchor[k]) + (stencil==1 ? 0 : b*((double)m-anchor[k]));
                            double observed = a*((double)now[0].rgb[k]-newAnchor[k]) + (stencil==1 ? 0 : b*((double)now[1].rgb[k]-newAnchor[k]));
                            e += (previous-observed)*(previous-observed); q += observed*observed;
                        }
                        rawDiff[j] = (Math.Sqrt(e),Math.Sqrt(q));
                    }

                    double[] baselineStep = null;
                    for(int scheme=0; scheme<4; ++scheme)
                    {
                        var updated = new float[dim][];
                        int refreshed=0;
                        for(int j=0;j<dim;++j)
                        {
                            bool replace = scheme==0 || rebuild[j] || scheme==3 && thresholds[layout.Owner(j)];
                            if (replace) ++refreshed;
                            updated[j] = replace ? original[j] : scheme==1 ? old.auditColumns[j] : remapped[j];
                            double norm=E21Dot(original[j],original[j],0,frame.Length), other=E21Dot(updated[j],updated[j],0,frame.Length);
                            double both=E21Dot(original[j],updated[j],0,frame.Length);
                            double abs=Math.Sqrt(Math.Max(0,norm+other-2*both));
                            columns.WriteLine(string.Join(",",arm.id,scheme,j,sample.active[layout.Owner(j)]+1,layout.Axis(j).Coordinate,Flag(replace),
                                fresh.jac.Stencils[j], F(fresh.jac.PhysicalSteps[j]),F(Math.Sqrt(norm)),F(abs),F(abs/Math.Max(1e-30,Math.Sqrt(norm))),
                                F(both/Math.Max(1e-30,Math.Sqrt(norm*other))),F(rawDiff[j].absolute),F(rawDiff[j].absolute/Math.Max(1e-30,rawDiff[j].norm))));
                        }
                        var (normal, gradient) = scheme == 0 ? (fresh.jac.Gram, fresh.jac.Gradient) : E25Normal(updated,fresh.auditResidual,0,frame.Length);
                        var matrix = (double[,])normal.Clone();
                        var diagonal = Enumerable.Range(0,layout.Lamps).Select(l=>Enumerable.Range(layout.Start(l),layout.Width(l)).Max(j=>matrix[j,j])).ToArray();
                        double floor=Math.Max(1e-10,1e-6*diagonal.Max());
                        for(int j=0;j<dim;++j) matrix[j,j]+=.002*Math.Max(floor,diagonal[layout.Owner(j)]);
                        var step=E27Solve(matrix,gradient.Select(x=>-x).ToArray());
                        var scale=TrustScale();
                        double fraction = 1 / Math.Max(1,Math.Sqrt(step.Select((d,j)=>(d/scale[j])*(d/scale[j])).Sum()));
                        var (local, rig, feasible) = E30CommonStep(second,step,fraction,true);
                        for(int i=0; !feasible && i<8; ++i)
                        {
                            fraction *= .5;
                            (local,rig,feasible) = E30CommonStep(second,step,fraction,true);
                        }
                        var used=local.Zip(Local(second),(a,b)=>a-b).ToArray();
                        var physical=used.Select((d,j)=>d/scale[j]).ToArray();
                        if (scheme==0) baselineStep = physical;
                        double f=double.NaN;
                        if(feasible)
                        {
                            Capture(rig,E27Mode(sample),E27Views,frame);
                            f=main.Evaluate(frame); Query("response_proposal",E27Mode(sample),rig,E27Views,f);
                        }
                        double Rel(IEnumerable<double> a,IEnumerable<double> b)
                        {
                            var reference=b.ToArray();
                            return Math.Sqrt(a.Zip(reference,(x,y)=>(x-y)*(x-y)).Sum()/Math.Max(1e-30,reference.Sum(x=>x*x)));
                        }
                        summary.WriteLine(string.Join(",",arm.id,scheme,refreshed,dim, F(Rel(normal.Cast<double>(),fresh.jac.Gram.Cast<double>())),
                            F(Rel(gradient,fresh.jac.Gradient)), F(Dot(physical,baselineStep)/Math.Max(1e-30,Math.Sqrt(Dot(physical,physical)*Dot(baselineStep,baselineStep)))),
                            T(physical),F(fresh.fullLoss),F(f),F(fresh.fullLoss-f),F(Lm.TrustPredicted(normal,gradient,used)),Flag(feasible)));
                    }
                    result.stop = "fixed_response_audit";
                }
            }
        }
    }
}
