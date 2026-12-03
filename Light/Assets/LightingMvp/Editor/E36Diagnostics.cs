using System;
using System.Collections.Generic;
using System.IO;
using System.Globalization;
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
                private (double f, float[] r)[] E36Repeat(double[] rig, string tag) =>
                    Enumerable.Range(0,3).Select(i=>E35Measure(rig,tag+"_"+i)).ToArray();

                private static double[] E36Mean((double f,float[] r)[] reps) =>
                    reps[0].r.Select((_,i)=>reps.Average(y=>(double)y.r[i])).ToArray();

                private static double E36Noise((double f,float[] r)[] reps)
                {
                    double noise=0;
                    for(int i=0;i<reps.Length;++i) for(int j=0;j<i;++j)
                        noise=Math.Max(noise,E32Norm(reps[i].r.Select((z,k)=>(double)z-reps[j].r[k]).ToArray()));
                    return noise;
                }

                private void E36Shadow()
                {
                    var rig=sample.initial; var x=Local(rig);
                    var m0=E35Model("J0"); var jd=E35Model("JD"); var hard=E35Model("H1");
                    var ds=Lm.TrustLampDampingScales(m0.jac.Gram,layout);
                    bool centers=m0.auditResidual.SequenceEqual(jd.auditResidual)&&m0.auditResidual.SequenceEqual(hard.auditResidual);
                    using var fixedLog=Open("e36-jd-fixed.csv","arm,kind,axis,lamp,coordinate,stencil,physical_step,j0_source,jd_source,max_abs_expected,center_equal,center_F,held_v5_raw,held_v6_raw,repeat_F");
                    for(int j=0;j<x.Length;++j)
                    {
                        var a=layout.Axis(j); int lamp=sample.active[layout.Owner(j)];
                        bool change=sample.e28Spots.Contains(lamp)&&E28IsDirection(a.Coordinate);
                        var expected=(change?hard:m0).auditColumns[j];
                        double error=jd.auditColumns[j].Select((t,i)=>Math.Abs((double)t-expected[i])).Max();
                        if(!centers || error>1e-7 || m0.jac.Stencils[j]!=jd.jac.Stencils[j] || m0.jac.Stencils[j]!=hard.jac.Stencils[j] ||
                           m0.jac.PhysicalSteps[j]!=jd.jac.PhysicalSteps[j] || m0.jac.PhysicalSteps[j]!=hard.jac.PhysicalSteps[j])
                            throw new InvalidDataException("JD fixed state parity failed for axis "+j);
                        string src=a.IsPosition||change?"Off_anchored":"Hard";
                        fixedLog.WriteLine(string.Join(",",arm.id,"axis",j,lamp+1,a.Coordinate,m0.jac.Stencils[j],F(m0.jac.PhysicalSteps[j]),src,change?"Hard":src,F(error),Flag(centers),F(m0.fullLoss),"","",""));
                    }
                    var center=E36Repeat(rig,"s3_center");
                    var hold=E36HeldRaw(rig);
                    fixedLog.WriteLine(string.Join(",",arm.id,"repeat_noise","","","","","","","","",Flag(centers),F(m0.fullLoss),T(hold[0]),T(hold[1]),T(center.Select(z=>z.f).ToArray())));
                    using var prop=Open("e36-jd-proposals.csv","arm,model,fraction,status,F0,F,predicted,actual,rho,view_F,error_view_share,error_norm,top1_share,top1pct_share,shrinks,constraint,step,theta,repeat_F,unique_images");
                    var evaluated=new Dictionary<string,(double f,float[] r)[]>();
                    foreach(var pair in new[]{(name:"J0",m:m0),(name:"JD",m:jd)})
                        foreach(double fraction in E35Fractions)
                        {
                            var m=pair.m;
                            var dx=Lm.FixedTrustProposal(m.jac.Gram,m.jac.Gradient,x,layout,ds,z=>E35Allowed(rig,Expand(z,rig)),fraction,out int shrinks,out string constraint);
                            var p=Expand(E35Offset(x,dx,1),rig); string key=T(p);
                            bool legal=E35Allowed(rig,p); string state=!legal?"infeasible":key==T(rig)?"zero":"legal";
                            int cost=0; double f=double.NaN,err=double.NaN,t1=double.NaN,tp=double.NaN; double[] views=null,losses=null,reps=null;
                            if(state=="legal")
                            {
                                if(!evaluated.TryGetValue(key,out var retakes))
                                {
                                    retakes=E36Repeat(p,"s3_proposal"); evaluated[key]=retakes; cost=3*TrainingViews.Length;
                                }
                                reps=retakes.Select(y=>y.f).ToArray(); f=reps.Average();
                                var (norm,spatial,top1,topPct)=E35Spatial(E35Error(m.auditColumns,m.auditResidual,retakes[0].r,dx,null,null));
                                err=norm; views=spatial; t1=top1; tp=topPct;
                                losses=ViewLoss(retakes[0].r);
                            }
                            double predicted=Lm.TrustPredicted(m.jac.Gram,m.jac.Gradient,dx), actual=center.Average(z=>z.f)-f;
                            prop.WriteLine(string.Join(",",arm.id,pair.name,F(fraction),state,F(center.Average(z=>z.f)),F(f),F(predicted),F(actual),F(actual/predicted),T(losses),T(views),F(err),F(t1),F(tp),shrinks,constraint,T(dx),key,T(reps),cost));
                        }
                    result.stop="e36_jd_fixed";
                }

                private double[][] E36HeldRaw(double[] pose)
                {
                    h.E27Apply(pose,sample,E27Mode(sample));
                    var held=new[]{new double[3],new double[3]};
                    for(int v=0;v<2;++v) for(int rep=0;rep<3;++rep)
                    {
                        var capture=e30Held.Capture(v); ++result.auditCameras;
                        held[v][rep]=E25FrameScores(capture,e30ObservedHeld[v],E32Scale)[0];
                    }
                    return held;
                }

                // Offline matched-budget poses are selected from the completed native online ledger, never by held-out score.
                private void E36CheckpointViews()
                {
                    var labels=sample.e35RetakeLabels;
                    var rigs=sample.e35RetakeRigs;
                    if(labels==null || rigs?.Length!=labels.Length) throw new InvalidDataException("Missing checkpoint states");
                    using var csv=Open("e36-checkpoint-views.csv","arm,pose_id,view,repeat,target_sha256,frame_sha256,raw,log,display");
                    for(int i=0;i<labels.Length;++i)
                    {
                        var pose=rigs[i].Split(';').Select(z=>double.Parse(z,CultureInfo.InvariantCulture)).ToArray();
                        if(!Legal(pose)) throw new InvalidDataException("Nonlegal checkpoint pose: "+labels[i]);
                        h.E27Apply(pose,sample,E27Mode(sample));
                        for(int v=0;v<7;++v)
                        {
                            if(v is 3 or 4) continue;
                            for(int k=0;k<(labels[i].StartsWith("repeat_",StringComparison.Ordinal)&&v>=5?3:1);++k)
                            {
                                var frame=v<3?h.low.Capture(v):e30Held.Capture(v-5); ++result.auditCameras;
                                var target=v<3?e30ObservedLow[v]:e30ObservedHeld[v-5];
                                var scores=E25FrameScores(frame,target,E32Scale);
                                csv.WriteLine(string.Join(",",arm.id,labels[i],v,k,E30FrameHash(target),E30FrameHash(frame),F(scores[0]),F(scores[1]),F(scores[2])));
                            }
                        }
                    }
                    result.stop="e36_checkpoint_views";
                }

                private void E36ScaleSweep()
                {
                    var rig=sample.initial; var x=Local(rig); var m=E35Model("J0");
                    int modelImages=result.auditCameras;
                    var cols=m.auditColumns; var j=m.jac;
                    int n=x.Length;
                    var scales=Enumerable.Range(0,n).Select(i=>Math.Max(1e-12,Math.Abs(j.PhysicalSteps[i]/layout.Axis(i).Unit))).ToArray();
                    bool Allowed(double[] z)=>z.All(v=>v>=0&&v<=1)&&E35Allowed(rig,Expand(z,rig));
                    var ds=Lm.TrustLampDampingScales(j.Gram,layout);
                    var lm=Lm.SolveTrustActiveSubset(j.Gram,j.Gradient,x,.002,ds,null);
                    var basis=new List<(string name,double[] u)>();
                    Add("LM",lm.Select((v,i)=>v/scales[i]).ToArray());
                    Add("P_orth",Enumerable.Range(0,n).Select(i=>layout.Axis(i).IsPosition?Math.Sin((i+1)*2.71828):0).ToArray());
                    Add("D_orth",Enumerable.Range(0,n).Select(i=>E28IsDirection(layout.Axis(i).Coordinate)?Math.Cos((i+1)*1.41421):0).ToArray());
                    var rc=E36Repeat(rig,"c_center"); var r0=E36Mean(rc);
                    double f0=rc.Average(z=>z.f), fNoise=rc.Max(z=>z.f)-rc.Min(z=>z.f), rNoise=E36Noise(rc);
                    var W=new List<double[]>(); var E=new List<double[]>();
                    (double f, double[] repeats, double[] pose) shared=(f0,rc.Select(z=>z.f).ToArray(),rig);
                    using var tab=Open("e36-scale-sweep.csv","arm,direction,scale,h,status,plus_F,minus_F,center_F,plus_repeats,minus_repeats,center_repeats,residual_noise,F_noise,odd_norm,even_curvature_norm,correction_norm,odd_snr,correction_snr,adjacent_cos,adjacent_change_ratio,odd_closure,even_closure,view_share,top1_share,top1pct_share,plus_theta,minus_theta,chart_direction,plus_view_F,minus_view_F,closure_tolerance,images");
                    foreach(var b in basis)
                    {
                        var v=b.u.Select((z,i)=>z*scales[i]).ToArray();
                        var indices=Enumerable.Range(0,n).Where(i=>Math.Abs(v[i])>1e-14&&j.PhysicalSteps[i]!=0).ToArray();
                        if(indices.Length==0) { tab.WriteLine(string.Join(",",arm.id,b.name,0,0,"zero_fd_support")); continue; }
                        double h=Math.Min(1,indices.Min(i=>Math.Abs(j.PhysicalSteps[i]/(v[i]*layout.Axis(i).Unit))));
                        while(h>=1e-8&&(!Allowed(E35Offset(x,v,h))||!Allowed(E35Offset(x,v,-h)))) h*=.5;
                        if(h<1e-8) { tab.WriteLine(string.Join(",",arm.id,b.name,0,0,"no_symmetric_legal_pair")); continue; }
                        var jv=new double[r0.Length];
                        for(int i=0;i<n;++i) for(int t=0;t<r0.Length;++t) jv[t]+=cols[i][t]*v[i];
                        double[] previous=null; double lastSnr=0,lastCorr=0,lastNorm=0; bool lastClosure=false, added=false;
                        for(int k=0;k<4;++k)
                        {
                            double frac=Math.Pow(.5,k), step=h*frac; var p=Expand(E35Offset(x,v,step),rig); var q=Expand(E35Offset(x,v,-step),rig);
                            if(!Allowed(E35Offset(x,v,step))||!Allowed(E35Offset(x,v,-step))||T(p)==T(q))
                            { tab.WriteLine(string.Join(",",arm.id,b.name,F(frac),F(step),"collapsed_or_illegal")); previous=null; continue; }
                            var rp=E36Repeat(p,"c_"+b.name+"_plus"); var rm=E36Repeat(q,"c_"+b.name+"_minus");
                            var plus=E36Mean(rp); var minus=E36Mean(rm);
                            double fp=rp.Average(z=>z.f),fm=rm.Average(z=>z.f);
                            if(fp<shared.f) shared=(fp,rp.Select(z=>z.f).ToArray(),p);
                            if(fm<shared.f) shared=(fm,rm.Select(z=>z.f).ToArray(),q);
                            var slope=new double[r0.Length]; var correction=new double[r0.Length];
                            double even2=0,oddClosure=0,evenClosure=0;
                            for(int t=0;t<r0.Length;++t)
                            {
                                double odd=.5*(plus[t]-minus[t]), mid=.5*(plus[t]+minus[t]), even=mid-r0[t];
                                slope[t]=odd/step; correction[t]=slope[t]-jv[t]; even2+=even*even;
                                oddClosure+=4*odd*mid; evenClosure+=2*(odd*odd+even*(r0[t]+mid));
                            }
                            oddClosure=fp-fm-oddClosure; evenClosure=fp+fm-2*f0-evenClosure;
                            double noise=Math.Max(1e-12,Math.Max(rNoise,Math.Max(E36Noise(rp),E36Noise(rm))));
                            double fn=Math.Max(fNoise,Math.Max(rp.Max(z=>z.f)-rp.Min(z=>z.f),rm.Max(z=>z.f)-rm.Min(z=>z.f)));
                            double closeTol=Math.Max(1e-12,Math.Max(1e-8*Math.Max(f0,Math.Max(fp,fm)),3*fn));
                            bool closure=Math.Abs(oddClosure)<=closeTol&&Math.Abs(evenClosure)<=closeTol;
                            double norm=E32Norm(slope), cn=E32Norm(correction), snr=step*norm/noise, csnr=step*cn/noise;
                            double cosine=previous==null?double.NaN:E32Dot(previous,slope)/Math.Max(1e-30,E32Norm(previous)*norm);
                            double change=previous==null?double.NaN:E32Norm(previous.Select((z,t)=>z-slope[t]).ToArray())/Math.Max(1e-30,Math.Min(lastNorm,cn));
                            bool stable=closure&&lastClosure&&snr>=3&&csnr>=3&&lastSnr>=3&&lastCorr>=3&&cosine>=.90&&change<=.50;
                            if(stable&&!added) { W.Add(b.u.Select((z,i)=>z/scales[i]).ToArray()); E.Add(correction); added=true; }
                            var spatial=E35Spatial(correction);
                            tab.WriteLine(string.Join(",",arm.id,b.name,F(frac),F(step),stable?"stable_pair":closure?"scanned":"closure_failed",F(fp),F(fm),F(f0),
                                T(rp.Select(z=>z.f).ToArray()),T(rm.Select(z=>z.f).ToArray()),T(rc.Select(z=>z.f).ToArray()),F(noise),F(fn),F(norm),F(2*Math.Sqrt(even2)/(step*step)),F(cn),F(snr),F(csnr),F(cosine),F(change),F(oddClosure),F(evenClosure),T(spatial.views),F(spatial.top1),F(spatial.top1pct),T(p),T(q),T(v),T(ViewLoss(rp[0].r)),T(ViewLoss(rm[0].r)),F(closeTol),6*TrainingViews.Length));
                            previous=slope; lastClosure=closure; lastSnr=snr; lastCorr=csnr; lastNorm=cn;
                        }
                    }
                    using var parity=Open("e36-correction-parity.csv","arm,rank,status,gram_max_error,gradient_max_error,model_images,center_images");
                    if(!arm.e36CompareCorrections || W.Count==0)
                    {
                        parity.WriteLine(string.Join(",",arm.id,W.Count,"scan_only","","",modelImages,3*TrainingViews.Length));
                        result.stop="e36_scale_scan"; return;
                    }
                    var (h1,g1)=E33LowRank(j,cols,m.auditResidual,W,E);
                    var explicitCols=cols.Select((col,i)=>col.Select((z,k)=>(double)z+Enumerable.Range(0,W.Count).Sum(a=>W[a][i]*E[a][k])).ToArray()).ToArray();
                    double eh=0,eg=0;
                    for(int i=0;i<n;++i)
                    {
                        eg=Math.Max(eg,Math.Abs(g1[i]-E32Dot(explicitCols[i],m.auditResidual.Select(z=>(double)z).ToArray())));
                        for(int k=0;k<=i;++k) eh=Math.Max(eh,Math.Abs(h1[i,k]-E32Dot(explicitCols[i],explicitCols[k])));
                    }
                    if(eh>5e-10||eg>5e-10) throw new InvalidDataException("E36 low rank parity failed");
                    parity.WriteLine(string.Join(",",arm.id,W.Count,"explicit_parity",F(eh),F(eg),"",3*TrainingViews.Length));
                    using var compare=Open("e36-correction-compare.csv","arm,variant,status,F0,F,actual,predicted,repeat_F,images,theta,error_baseline,error_corrected,shared_best_F,shared_best_repeat_F,shared_best_theta");
                    foreach(var q in new[]{(tag:"C0",gram:j.Gram,g:j.Gradient,f:1d),(tag:"C1",gram:j.Gram,g:j.Gradient,f:.5),(tag:"C2",gram:h1,g:g1,f:1d)})
                    {
                        var trial=Lm.FixedTrustProposal(q.gram,q.g,x,layout,ds,Allowed,q.f,out _,out _); var z=E35Offset(x,trial,1); var p=Expand(z,rig);
                        if(!Allowed(z)||T(p)==T(rig)) { compare.WriteLine(string.Join(",",arm.id,q.tag,"infeasible_or_zero")); continue; }
                        var end=E36Repeat(p,"c_compare_"+q.tag); double f=end.Average(y=>y.f);
                        compare.WriteLine(string.Join(",",arm.id,q.tag,"legal",F(f0),F(f),F(f0-f),F(Lm.TrustPredicted(q.gram,q.g,trial)),T(end.Select(y=>y.f).ToArray()),3*TrainingViews.Length,T(p),F(E32Norm(E35Error(cols,m.auditResidual,end[0].r,trial,null,null))),F(E32Norm(E35Error(cols,m.auditResidual,end[0].r,trial,W,E))),F(shared.f),T(shared.repeats),T(shared.pose)));
                    }
                    result.stop="e36_scale_compare";
                    void Add(string name,double[] u)
                    {
                        foreach(var b in basis) { double d=E32Dot(b.u,u); for(int i=0;i<n;++i) u[i]-=d*b.u[i]; }
                        double norm=E32Norm(u); if(norm>1e-10) basis.Add((name,u.Select(z=>z/norm).ToArray()));
                    }
                }
            }
        }
    }
}
