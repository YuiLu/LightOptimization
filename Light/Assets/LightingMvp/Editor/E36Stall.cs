using System;
using System.Collections.Generic;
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
                private void E36OrthogonalStall()
                {
                    var rig=sample.initial; var x=Local(rig); var archive=sample.e36Stall;
                    int n=x.Length;
                    if(archive==null || archive.mask?.Length!=n || archive.step?.Length!=n || archive.gram?.Length!=n*n ||
                       archive.dampingScale?.Length!=n || archive.positionRadius<=0 || archive.intensityRadius<=0 || archive.lambda<=0)
                        throw new InvalidDataException("Missing exact terminal trust state");
                    var m=E35Model("J0");
                    var g=archive.gradient?.Length==n?archive.gradient:m.jac.Gradient;
                    var H=new double[n,n]; double err=0, gradErr=0, gramMax=0;
                    for(int i=0;i<n;++i)
                        if(archive.mask[i])
                        {
                            gradErr=Math.Max(gradErr,Math.Abs(g[i]-m.jac.Gradient[i]));
                            for(int j=0;j<n;++j) if(archive.mask[j])
                            {
                                H[i,j]=archive.gram[i*n+j]; gramMax=Math.Max(gramMax,Math.Abs(H[i,j]));
                                err=Math.Max(err,Math.Abs(H[i,j]-m.jac.Gram[i,j]));
                            }
                        }
                    // A historical gradient unavailable in E35 is reconstructed only if the archived Gram and center agree.
                    // The mixed state already carries the exact online Gram and gradient. Its diagnostic re-render is a
                    // cross-process float32 check, not a substitute for the archived matrix used below.
                    double gramTolerance=archive.gradient?.Length==n?Math.Max(1e-8,gramMax/4194304.0):1e-8;
                    bool replay=err<=gramTolerance && gradErr<=1e-8 && Math.Abs(m.fullLoss-archive.centerF)<=Math.Max(1e-11,1e-8*archive.centerF);
                    using(var state=Open("e36-stall-model.csv","arm,origin,center_F,replayed_F,gram_error,gram_tolerance,gradient_error,parity,gradient_source,lambda,position_radius,intensity_radius,mask,damping_scale,gradient,gram,rejected_chart_step,rejected_theta"))
                        state.WriteLine(string.Join(",",arm.id,archive.origin,F(archive.centerF),F(m.fullLoss),F(err),F(gramTolerance),F(gradErr),Flag(replay),
                            archive.gradient?.Length==n?"archived":"deterministic_replay",F(archive.lambda),F(archive.positionRadius),F(archive.intensityRadius),
                            string.Join(";",archive.mask.Select(Flag)),T(archive.dampingScale),T(g),T(archive.gram),T(archive.step),T(archive.endpoint)));
                    if(!replay) throw new InvalidDataException("Terminal state does not replay the archived native model: "+archive.origin);
                    var scales=Enumerable.Range(0,n).Select(i=>
                    {
                        var a=layout.Axis(i);
                        double span=a.IsPosition?archive.positionRadius*a.Radius/.24:Math.Min(a.MaximumRadius,a.Radius*archive.intensityRadius/.28);
                        return Math.Max(1e-15,span/a.Unit/Math.Sqrt(Math.Max(1e-12,archive.dampingScale[i])));
                    }).ToArray();
                    string Block(int i)=>layout.Axis(i).IsPosition?"P":E28IsDirection(layout.Axis(i).Coordinate)?"D":layout.Axis(i).IsIntensity?"I":"C";
                    var lm=archive.step.Select((v,i)=>archive.mask[i]?v/scales[i]:0).ToArray();
                    double lmNorm=E32Norm(lm);
                    if(lmNorm<=1e-15) throw new InvalidDataException("Zero rejected LM step");
                    for(int i=0;i<n;++i) lm[i]/=lmNorm;
                    var center=E36Repeat(rig,"t_center");
                    var tested=new Dictionary<string,double>(); var proposals=new List<(string name,double[] d,double[] pose,double f)>();
                    using var log=Open("e36-stall-probes.csv","arm,origin,kind,sign,trust_fraction,status,F,center_F,actual,predicted,rho,normalized_lm_dot,applied_ray_scale,step,theta,repeat_F,held_v5_raw,held_v6_raw,images");
                    log.WriteLine(string.Join(",",arm.id,archive.origin,"center",0,0,"repeated",F(center.Average(z=>z.f)),F(center.Average(z=>z.f)),0,"","","","","",T(rig),T(center.Select(z=>z.f).ToArray()),"","",3*TrainingViews.Length));
                    double[] q1=null;
                    foreach(var name in new[]{"P","D","I","C","Q1","Q2"})
                    {
                        bool q=name.StartsWith("Q",StringComparison.Ordinal);
                        var u=Enumerable.Range(0,n).Select(i=>!archive.mask[i]?0:q?
                            (name=="Q1"?Math.Sin((i+1)*2.718281828):Math.Cos((i+1)*1.414213562)):
                            Block(i)==name?-g[i]*scales[i]:0).ToArray();
                        if(q) { Project(u,lm); if(q1!=null) Project(u,q1); Project(u,lm); }
                        if(!q&&E32Norm(u)<=1e-30)
                            for(int i=0;i<n;++i) if(archive.mask[i]&&Block(i)==name) u[i]=Math.Sin((i+1)*2.718281828);
                        double norm=E32Norm(u);
                        if(norm>1e-30) for(int i=0;i<n;++i) u[i]/=norm;
                        if(name=="Q1") q1=u;
                        var ray=u.Select((v,i)=>v*scales[i]).ToArray();
                        foreach(int sign in new[]{-1,1})
                            foreach(double frac in new[]{.5,1})
                            {
                                double cap=0;
                                if(norm>1e-30)
                                {
                                    double hi=1;
                                    while(hi<1e5&&Allowed(hi)) hi*=2;
                                    double lo=0;
                                    for(int k=0;k<42;++k) { double mid=.5*(lo+hi); if(Allowed(mid)) lo=mid; else hi=mid; }
                                    cap=lo*frac;
                                }
                                var z=E35Offset(x,ray,sign*cap); var step=z.Select((v,i)=>v-x[i]).ToArray(); var pose=Expand(z,rig); string key=T(pose);
                                bool legal=Allowed(cap)&&cap>1e-12&&key!=T(rig)&&key!=T(archive.endpoint);
                                string status=legal?"legal":norm<=1e-30?"no_active_direction":"collapsed_or_infeasible";
                                double f=double.NaN; int images=0;
                                if(legal)
                                {
                                    if(!tested.TryGetValue(key,out f)) { f=E35Measure(pose,"t_"+name).f; tested.Add(key,f); images=TrainingViews.Length; }
                                    proposals.Add((name,step,pose,f));
                                }
                                double dn=E32Norm(step.Select((v,i)=>v/scales[i]).ToArray());
                                double orth=dn==0?double.NaN:E32Dot(step.Select((v,i)=>v/scales[i]).ToArray(),lm)/dn;
                                if(q&&legal&&Math.Abs(orth)>1e-6) throw new InvalidDataException("Retraction lost orthogonality");
                                double avg=center.Average(y=>y.f),pred=Lm.TrustPredicted(H,g,step);
                                log.WriteLine(string.Join(",",arm.id,archive.origin,name,sign,F(frac),status,F(f),F(avg),F(avg-f),F(pred),F((avg-f)/pred),F(orth),F(cap),T(step),key,"","","",images));

                                bool Allowed(double mult)
                                {
                                    var local=E35Offset(x,ray,sign*mult);
                                    return local.All(v=>v>=0&&v<=1)&&Lm.TrustAuditInsideRadius(ray.Select(v=>sign*mult*v).ToArray(),layout,
                                        archive.positionRadius,archive.intensityRadius)&&Legal(Expand(local,rig))&&E30WorldAngleAllowed(rig,Expand(local,rig),archive.intensityRadius);
                                }
                            }
                    }
                    if(proposals.Count>0)
                    {
                        var best=proposals.OrderBy(v=>v.f).First();
                        // Keep the first scan as repeat 1: three total native captures per best endpoint.
                        var scores=new[]{best.f,E35Measure(best.pose,"t_best_1").f,E35Measure(best.pose,"t_best_2").f};
                        var held=E36HeldRaw(best.pose); var held0=E36HeldRaw(rig); double avg=center.Average(z=>z.f);
                        log.WriteLine(string.Join(",",arm.id,archive.origin,"center_held",0,0,"held_repeated",F(avg),F(avg),0,"","","","","",T(rig),"",T(held0[0]),T(held0[1]),6));
                        double p=Lm.TrustPredicted(H,g,best.d);
                        log.WriteLine(string.Join(",",arm.id,archive.origin,"best_"+best.name,0,0,"repeated",F(scores.Average()),F(avg),F(avg-scores.Average()),F(p),F((avg-scores.Average())/p),"","",T(best.d),T(best.pose),T(scores),T(held[0]),T(held[1]),2*TrainingViews.Length+6));
                    }
                    result.stop="e36_stall_probed";
                    static void Project(double[] u,double[] e) { double s=E32Dot(u,e); for(int i=0;i<e.Length;++i) u[i]-=s*e[i]; }
                }
            }

        }
        [Serializable]
        private sealed class E36StallState
        {
            public string origin;
            public bool[] mask;
            public double centerF, lambda, positionRadius, intensityRadius;
            public double[] step, endpoint, gram, gradient, dampingScale;
        }
    }
}
