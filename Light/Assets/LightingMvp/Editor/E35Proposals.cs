using System;
using System.Collections.Generic;
using System.Globalization;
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
                private static readonly double[] E35Fractions = {1,.5,.25};
                private FixedModel E35Model(string model)
                {
                    e35AuditColumns=model == "J0" || model == "H1" ? null : model;
                    try { RunLm(sample.initial,model == "H1" ? "H1" : "C3",10000,"fd_"+model,limit:1,modelOnly:true); }
                    finally { e35AuditColumns=null; }
                    return fixedModel ?? throw new InvalidDataException("Missing full E35 model: "+model);
                }

                private void E35Shadow()
                {
                    var rig=sample.initial; var x=Local(rig);
                    int imageStart=result.auditCameras;
                    var c3=E35Model("J0"); var hard=E35Model("H1");
                    int dim=x.Length;
                    if(!hard.auditResidual.SequenceEqual(c3.auditResidual) || !hard.jac.Stencils.SequenceEqual(c3.jac.Stencils) ||
                        !hard.jac.PhysicalSteps.SequenceEqual(c3.jac.PhysicalSteps))
                        throw new InvalidDataException("E35 Hard/C3 center or stencil mismatch.");
                    var baseDamping=Lm.TrustLampDampingScales(c3.jac.Gram,layout);
                    using var parity=Open("e35-shadow-parity.csv","arm,model,axis,lamp,coordinate,stencil,physical_step,source,norm,max_abs_error,center_F,model_images");
                    using var grams=Open("e35-shadow-grams.csv","arm,model,view,gram");
                    using var log=Open("e35-shadow-proposals.csv","arm,model,damping,fraction,status,F0,predicted,actual,rho,error_l2,view_error_share,top1_share,top1pct_share,shrinks,constraint,step,theta,images,repeat_range,repeat_F");
                    var evaluated = new Dictionary<string,(double f,float[] r,double[] repeats)>();
                    foreach(string name in new[]{"J0","JD","JP","JPD","H1"})
                    {
                        int old=result.auditCameras;
                        var m=name switch {"J0"=>c3,"H1"=>hard,_=>E35Model(name)};
                        int modelImages=name=="J0" || name=="H1" ? 0 : result.auditCameras-old;
                        bool sameAsHard=true;
                        for(int j=0;j<dim;++j)
                        {
                            var a=layout.Axis(j); int lamp=sample.active[layout.Owner(j)];
                            bool useHard=name=="H1" || !a.IsPosition && !E28IsDirection(a.Coordinate) || sample.e28Spots.Contains(lamp) &&
                                (a.IsPosition && name is ("JP" or "JPD") || E28IsDirection(a.Coordinate) && name is ("JD" or "JPD"));
                            var expected=(useHard?hard:c3).auditColumns[j];
                            float[] col=m.auditColumns[j]; double max=0,norm=0;
                            for(int i=0;i<col.Length;++i) { max=Math.Max(max,Math.Abs((double)col[i]-expected[i])); norm+=(double)col[i]*col[i]; }
                            sameAsHard &= col.SequenceEqual(hard.auditColumns[j]);
                            parity.WriteLine(string.Join(",",arm.id,name,j,lamp+1,a.Coordinate,m.jac.Stencils[j],F(m.jac.PhysicalSteps[j]),useHard?"Hard":"anchored_Off",F(Math.Sqrt(norm)),F(max),F(m.fullLoss),j==0?modelImages:0));
                            if(max>1e-7 || m.jac.Stencils[j]!=c3.jac.Stencils[j] || m.jac.PhysicalSteps[j]!=c3.jac.PhysicalSteps[j] || m.fullLoss!=c3.fullLoss)
                                throw new InvalidDataException("Hybrid column or center mismatch: "+name+"/"+j);
                        }
                        grams.WriteLine(string.Join(",",arm.id,name,"all",T(m.jac.Gram.Cast<double>().ToArray())));
                        for(int v=0;v<m.views.Length;++v) grams.WriteLine(string.Join(",",arm.id,name,v,T(m.views[v].gram.Cast<double>().ToArray())));
                        if(name=="H1" && sameAsHard && sample.active.All(sample.e28Spots.Contains) &&
                            JpdEqualsHard(dim,c3,hard))
                        { log.WriteLine(string.Join(",",arm.id,name,"",0,"alias_JPD")); continue; }
                        var nativeDamping=Lm.TrustLampDampingScales(m.jac.Gram,layout);
                        Test("fixed",baseDamping,E35Fractions);
                        if(!baseDamping.SequenceEqual(nativeDamping)) Test("native",nativeDamping,new[]{1d});

                        void Test(string damping,double[] ds,double[] fractions)
                        {
                            var seen=new HashSet<string>();
                            foreach(double fraction in fractions)
                            {
                                var dx=Proposal(m.jac.Gram,m.jac.Gradient,ds,fraction,out int shrinks,out string constraint);
                                var p=Expand(E35Offset(x,dx,1),rig); string key=T(p);
                                bool allowed=E35Allowed(rig,p); string status=!allowed?"infeasible":key==T(rig)?"zero":!seen.Add(key)?"duplicate":"legal";
                                double pred=Lm.TrustPredicted(m.jac.Gram,m.jac.Gradient,dx);
                                int n=result.auditCameras;
                                double actual=double.NaN,error=double.NaN,top1=double.NaN,top1pct=double.NaN,range=double.NaN;
                                double[] views=null,repeats=null;
                                if(status=="legal")
                                {
                                    if(!evaluated.TryGetValue(key,out var a))
                                    {
                                        var first=E35Measure(p,"shadow_"+name+"_"+damping); var vals=new[]{first.f,
                                            E35Measure(p,"shadow_repeat").f,E35Measure(p,"shadow_repeat").f};
                                        a=(first.f,first.r,vals); evaluated.Add(key,a);
                                    }
                                    repeats=a.repeats; range=repeats.Max()-repeats.Min(); actual=m.fullLoss-a.f;
                                    var diff=E35Error(m.auditColumns,m.auditResidual,a.r,dx,null,null);
                                    (error,views,top1,top1pct)=E35Spatial(diff);
                                }
                                log.WriteLine(string.Join(",",arm.id,name,damping,F(fraction),status,F(m.fullLoss),F(pred),F(actual),F(actual/pred),F(error),
                                    views==null?"":T(views),F(top1),F(top1pct),shrinks,constraint,T(dx),key,result.auditCameras-n,F(range),repeats==null?"":T(repeats)));
                            }
                        }
                    }
                    File.WriteAllText(Path.Combine(dir,"e35-shadow-cost.txt"),(result.auditCameras-imageStart).ToString(CultureInfo.InvariantCulture));
                    result.stop="fixed_native_shadow_proposals";
                    double[] Proposal(double[,] g,double[] grad,double[] ds,double f,out int sh,out string c)=>
                        Lm.FixedTrustProposal(g,grad,x,layout,ds,z=>E35Allowed(rig,Expand(z,rig)),f,out sh,out c);
                    bool JpdEqualsHard(int count,FixedModel off,FixedModel on)
                    {
                        // A pure-Spot layout has no remaining Off geometry columns under JPD.
                        return Enumerable.Range(0,count).Where(j=>!layout.Axis(j).IsPosition && !E28IsDirection(layout.Axis(j).Coordinate))
                            .All(j=>off.auditColumns[j].SequenceEqual(on.auditColumns[j]));
                    }
                }

                private void E35Stall()
                {
                    var labels=sample.e35RetakeLabels; var rigs=sample.e35RetakeRigs;
                    if(labels==null || labels.Length==0 || rigs==null || rigs.Length!=labels.Length)
                        throw new InvalidDataException("Missing E35 stall trial replay inputs.");
                    using var log=Open("e35-stall-retakes.csv","arm,endpoint,repeat,legal,F,off_to_hard_residual_norm,images,theta");
                    for(int i=0;i<labels.Length;++i)
                    {
                        var p=rigs[i].Split(';').Select(z=>double.Parse(z,CultureInfo.InvariantCulture)).ToArray();
                        if(!Legal(p)) throw new InvalidDataException("Archived plateau endpoint is not legal: "+labels[i]);
                        var off=new float[main.Size]; Capture(p,LightShadows.None,TrainingViews,off);
                        Query("stall_off_comparison",LightShadows.None,p,TrainingViews);
                        var rOff=new float[main.Size]; main.Evaluate(off,rOff);
                        for(int j=0;j<3;++j)
                        {
                            var a=E35Measure(p,"stall_"+labels[i]);
                            double norm=0; for(int t=0;t<a.r.Length;++t) { double q=(double)a.r[t]-rOff[t]; norm+=q*q; }
                            log.WriteLine(string.Join(",",arm.id,labels[i],j,1,F(a.f),F(Math.Sqrt(norm)),TrainingViews.Length+(j==0?TrainingViews.Length:0),T(p)));
                        }
                    }
                    result.stop="stall_archived_endpoints_retake";
                }

                private void E35StallRebuild()
                {
                    RunLm(sample.initial,"C3",10000,"stall_rebuilt",limit:1);
                    result.stop="stall_terminal_model_rebuilt";
                }

                private static double[] E35Error(float[][] j,float[] r0,float[] truth,double[] dx,List<double[]> W,List<double[]> E)
                {
                    var z=truth.Select((v,i)=>(double)v-r0[i]).ToArray();
                    for(int k=0;k<j.Length;++k)
                        for(int t=0;t<z.Length;++t) z[t]-=dx[k]*j[k][t];
                    if(W!=null)
                        for(int a=0;a<W.Count;++a)
                        {
                            double w=E32Dot(W[a],dx);
                            for(int t=0;t<z.Length;++t) z[t]-=w*E[a][t];
                        }
                    return z;
                }

                private static (double norm,double[] views,double top1,double top1pct) E35Spatial(double[] error)
                {
                    var perView=new double[error.Length/E23ChannelsPerView];
                    var perPixel=new double[error.Length/3];
                    for(int t=0;t<error.Length;++t)
                    {
                        double e=error[t]*error[t]; perView[t/E23ChannelsPerView]+=e; perPixel[t/3]+=e;
                    }
                    double n=perView.Sum();
                    Array.Sort(perPixel);
                    return (Math.Sqrt(n),perView.Select(v=>n>0?v/n:0).ToArray(),n>0?perPixel.Last()/n:0,
                        n>0?perPixel.Skip(perPixel.Length-(int)Math.Ceiling(perPixel.Length*.01)).Sum()/n:0);
                }
            }
        }
    }
}
