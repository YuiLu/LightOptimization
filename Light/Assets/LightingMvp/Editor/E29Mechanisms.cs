using System;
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
                private double[] e29AuditSteps;
                private StreamWriter e29LadderGram;

                private void E29LadderGram(string label, Lm.TrustJacobian jac, double[] chart, double[] state, int[] views)
                {
                    e29LadderGram ??= Open("mixed-online-gram.csv", "arm,cameras,segment,local_model,views,dimension,trust_scale,normalized_gram,normalized_gradient,chart,theta");
                    e29LadderGram.WriteLine(string.Join(",",arm.id,result.cameras,label,jac.Iteration,string.Join(";",views),layout.Count,
                        T(TrustScale()),T(jac.Gram.Cast<double>().ToArray()),T(jac.Gradient),T(chart),T(state)));
                    e29LadderGram.Flush();
                }

                private void E29MechanismViews(FixedModel model, double[] s)
                {
                    int n=layout.Count;
                    var physicalGradient=model.jac.Gradient.Select((g,j)=>g*s[j]).ToArray();
                    double denom=Math.Sqrt(physicalGradient.Sum(g=>g*g));
                    using var views=Open("spot-view-normal.csv", "arm,state,view,dimension,f,trust_scale,normalized_gram,normalized_gradient,gradient_norm_over_full");
                    using var sensitivity=Open("spot-lamp-sensitivity.csv", "arm,state,view,lamp,axis,per_log_intensity_l2,relative_pixel_threshold,covered_pixels,pixels");
                    for(int v=0;v<model.views.Length;++v)
                    {
                        var m=model.views[v]; var sg=m.gradient.Select((g,j)=>g*s[j]).ToArray();
                        views.WriteLine(string.Join(",",arm.id,arm.e29State,v,n,F(model.losses[v]),T(s),T(m.gram.Cast<double>().ToArray()),T(m.gradient),F(denom>0?Math.Sqrt(sg.Sum(g=>g*g))/denom:0)));
                        for(int j=0;j<n;++j)
                        {
                            if(layout.Axis(j).Coordinate!=Lm.TrustCoordinate.LogIntensity) continue;
                            var col=model.auditColumns[j]; int start=v*E23ChannelsPerView, end=start+E23ChannelsPerView;
                            double peak=0;for(int k=start;k<end;++k) peak=Math.Max(peak,Math.Abs(col[k]));
                            double threshold=Math.Max(1e-12,.001*peak); int covered=0;
                            for(int k=start;k<end;k+=3)
                                if(Math.Max(Math.Abs(col[k]),Math.Max(Math.Abs(col[k+1]),Math.Abs(col[k+2])))>threshold) ++covered;
                            sensitivity.WriteLine(string.Join(",",arm.id,arm.e29State,v,sample.active[layout.Owner(j)]+1,j,
                                F(Math.Sqrt(Math.Max(0,m.gram[j,j]))/layout.Axis(j).Unit),F(threshold),covered,E23ChannelsPerView/3));
                        }
                    }
                }

                private void E29SpotAudit()
                {
                    var pose = sample.initial;
                    var x0 = Local(pose);
                    var s = TrustScale();
                    int start = result.auditCameras;
                    var run = RunLm(pose, arm.method, arm.cap, "mechanism_fd", limit:1, modelOnly:true);
                    if (run == null || fixedModel == null) throw new InvalidDataException("Missing fixed-state model.");
                    var model = fixedModel;
                    int n = layout.Count;
                    var gram = model.jac.Gram;
                    var scaled = new double[n,n];
                    for (int j=0;j<n;++j) for (int k=0;k<n;++k) scaled[j,k] = gram[j,k]*s[j]*s[k];
                    var eig = E28Eigen(scaled);
                    double minimum = Math.Max(1e-30, eig.values.Last()*1e-9);
                    using var summary = Open("spot-normal.csv", "arm,state,dimension,f,trust_scale,normalized_gram,normalized_gradient,physical_steps,stencils,blocked,model_cameras,theta");
                    summary.WriteLine(string.Join(",",arm.id,arm.e29State,n,F(model.fullLoss),T(s),T(gram.Cast<double>().ToArray()),T(model.jac.Gradient),
                        T(model.jac.PhysicalSteps),string.Join(";",model.jac.Stencils),model.jac.Blocked,result.auditCameras-start,T(pose)));
                    E29MechanismViews(model,s);
                    if (arm.e29Scan)
                    {
                        using var scan = Open("weak-direction-scan.csv", "arm,state,mode,index,eigenvalue,scale,legal,measured_f,predicted_f,held_raw,held_log,held_display,train_raw_by_view,train_log_by_view,train_display_by_view,absolute_cm,relative_intensity,direction_deg,outer_deg,inner_deg,encoded_direction,requested_physical_step,actual_physical_step,theta,audit_cameras");
                        var training = new float[main.Size];
                        int[] nonzero = Enumerable.Range(0,n).Where(j=>eig.values[j]>minimum).ToArray();
                        if (nonzero.Length != 0)
                        {
                            bool hard = arm.method == "H1";
                            int[] dirs = hard && arm.e29State == "final" ? nonzero.Take(2).Append(nonzero.Last()).Distinct().ToArray() : new[]{nonzero[0]};
                            foreach (int axis in dirs)
                                foreach (double multiple in new[]{-2d,-1d,-.5,-.25,.25,.5,1d,2d})
                                {
                                    var delta = eig.vectors[axis].Select((v,j)=>v*s[j]*multiple).ToArray();
                                    var proposal = x0.Zip(delta,(x,z)=>x+z).ToArray();
                                    var rig = Expand(proposal, pose);
                                    bool legal = proposal.All(q=>q>=0 && q<=1) && Legal(rig);
                                    var desired = delta.Select((d,j)=>d*layout.Axis(j).Unit).ToArray();
                                    var replayAngles = legal ? E29DirectionChange(pose,rig) : null;
                                    double f = double.NaN, pred = double.NaN;
                                    double[] held = null, cm = null, intensity = null, outer = null, inner = null;
                                    double[] trainRaw=null,trainLog=null,trainDisplay=null;
                                    if (legal)
                                    {
                                        Capture(rig,E27Mode(sample),E27Views,training); f=main.Evaluate(training);
                                        Query("weak_scan",E27Mode(sample),rig,E27Views,f);
                                        var tr=E27Views.Select(v=>
                                        {
                                            var colors=new Color[E23ChannelsPerView/3];
                                            for(int i=0,k=v*E23ChannelsPerView;i<colors.Length;++i,k+=3)
                                                colors[i]=new Color(training[k],training[k+1],training[k+2],1);
                                            return E25FrameScores(NativeRenderBackend.Frame.FromPixels(colors),target.low[v],target.scale);
                                        }).ToArray();
                                        trainRaw=tr.Select(x=>x[0]).ToArray();trainLog=tr.Select(x=>x[1]).ToArray();trainDisplay=tr.Select(x=>x[2]).ToArray();
                                        var retakes = new[]{3,4}.Select(v=>E25FrameScores(h.high.Capture(v),target.high[v],target.scale)).ToArray();
                                        result.auditCameras += 2;
                                        Query("weak_scan_held", E27Mode(sample), rig, new[]{3,4});
                                        held = Enumerable.Range(0,3).Select(j=>Math.Sqrt(retakes.Average(a=>a[j]*a[j]))).ToArray();
                                        pred = model.fullLoss-Lm.TrustPredicted(gram,model.jac.Gradient,delta);
                                        cm = sample.active.Select(l=>100d*Vector3.Distance(h.room.PositionOf(pose,l),h.room.PositionOf(rig,l))).ToArray();
                                        intensity = sample.active.Select(l=>h.room.PowerOf(rig,l)/h.room.PowerOf(pose,l)-1).ToArray();
                                        outer = sample.e28Spots.Select(l=>(rig[E28SpotIndex(sample,l)+3]-pose[E28SpotIndex(sample,l)+3])*80).ToArray();
                                        inner = sample.e28Spots.Select(l=>(rig[E28SpotIndex(sample,l)+4]-pose[E28SpotIndex(sample,l)+4])*98).ToArray();
                                    }
                                    scan.WriteLine(string.Join(",",arm.id,arm.e29State,arm.method,axis,F(eig.values[axis]),F(multiple),Flag(legal),F(f),F(pred),
                                        F(held?[0]??double.NaN),F(held?[1]??double.NaN),F(held?[2]??double.NaN),T(trainRaw),T(trainLog),T(trainDisplay),T(cm),T(intensity),T(replayAngles),T(outer),T(inner),
                                        T(eig.vectors[axis]),T(desired),legal?T(desired):"",T(rig),result.auditCameras));
                                }
                        }
                    }
                    if (arm.e29State == "final")
                    {
                        // Weakest lamp by scale-normalized column energy. Residual-coupled lamp by
                        // squared J_s^T r projection (diagonal score; no candidate changes the selection).
                        var owners = Enumerable.Range(0,layout.Lamps);
                        double Energy(int l) => Enumerable.Range(layout.Start(l),layout.Width(l)).Sum(j=>scaled[j,j]);
                        double ResidualProjection(int l) => Enumerable.Range(layout.Start(l),layout.Width(l)).Sum(j=>Math.Pow(model.jac.Gradient[j]*s[j],2));
                        int[] representatives = new[]{owners.OrderBy(Energy).First(),owners.OrderByDescending(ResidualProjection).First()}.Distinct().ToArray();
                        using var extra = Open("spot-extra-probes.csv", "arm,lamp,axis,requested_step,actual_step,stencil,column_l2,model_cameras");
                        foreach (double level in new[]{.005,.05,3.0})
                        {
                            e29AuditSteps = Enumerable.Range(0,n).Select(j=>
                            {
                                var a=layout.Axis(j);
                                return representatives.Contains(layout.Owner(j)) && (level<1 ? a.IsPosition : E28IsDirection(a.Coordinate) || a.Coordinate is Lm.TrustCoordinate.InnerAngle or Lm.TrustCoordinate.OuterAngle) ? level : 0;
                            }).ToArray();
                            if (!e29AuditSteps.Any(q=>q>0)) continue;
                            int entry = result.auditCameras;
                            RunLm(pose,arm.method,arm.cap,"mechanism_extra_"+F(level),limit:1,modelOnly:true);
                            for(int j=0;j<n;++j) if (e29AuditSteps[j]>0)
                                extra.WriteLine(string.Join(",",arm.id,sample.active[layout.Owner(j)]+1,j,F(e29AuditSteps[j]),F(fixedModel.jac.PhysicalSteps[j]),
                                    fixedModel.jac.Stencils[j],F(Math.Sqrt(Math.Max(0,fixedModel.jac.Gram[j,j]))),result.auditCameras-entry));
                        }
                        e29AuditSteps=null;
                    }
                    Observe(pose,model.fullLoss);
                    result.stop = "fixed_state_audit";
                }

                private double[] E29DirectionChange(double[] start,double[] end) => sample.e28Spots.Select(l=>
                {
                    int k=E28SpotIndex(sample,l);
                    var a=E28Direction(start,k); var b=E28Direction(end,k);
                    return Math.Atan2(Vector3.Cross(a,b).magnitude,Vector3.Dot(a,b))*180/Math.PI;
                }).ToArray();
            }
        }
    }
}
