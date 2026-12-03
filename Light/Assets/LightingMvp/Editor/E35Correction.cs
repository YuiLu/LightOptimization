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
                private void E35Correction()
                {
                    int start=result.auditCameras;
                    var m=E35Model("J0");
                    int modelImages=result.auditCameras-start;
                    var rig=sample.initial; var x=Local(rig); var s=TrustScale();
                    var cols=m.auditColumns; var center=m.auditResidual; int n=x.Length;
                    var g0=m.jac.Gradient; var h0=m.jac.Gram; double f0=m.fullLoss;
                    var damping=Lm.TrustLampDampingScales(h0,layout);
                    var eigen=E28Eigen(E30ScaleGram(h0,s));
                    var basis=new List<(string name,double[] u)>();
                    var W=new List<double[]>(); var E=new List<double[]>();
                    var liveU=new List<double[]>(); var measuredD=new List<double[]>();
                    var shared=new Dictionary<string,double>();
                    bool Allowed(double[] z)=>z.All(v=>v>=0&&v<=1)&&E35Allowed(rig,Expand(z,rig));
                    double[] Proposal(double[,] h,double[] g,double f,out int sh,out string constraint)=>
                        Lm.FixedTrustProposal(h,g,x,layout,damping,Allowed,f,out sh,out constraint);
                    var baseDx=Proposal(h0,g0,1,out int baseShrinks,out string baseConstraint);
                    Add("lm",baseDx.Select((v,i)=>v/s[i]).ToArray());
                    foreach(int i in Enumerable.Range(0,n).Where(i=>eigen.values[i]>Math.Max(1e-24,1e-9*eigen.values.Last())).Take(2)) Add("weak_"+i,eigen.vectors[i]);
                    var rc=Enumerable.Range(0,3).Select(_=>E35Measure(rig,"correction_center_repeat")).ToArray();
                    double rNoise=rc.Max(a=>E32Norm(a.r.Select((v,i)=>(double)v-center[i]).ToArray()));
                    double fNoise=rc.Select(a=>a.f).Append(f0).Max()-rc.Select(a=>a.f).Append(f0).Min();
                    double scaledFNoise=Math.Max(1e-12,Math.Max(1e-9*f0,3*fNoise));
                    E33SaveVector("correction-center",center);
                    using var slopes=Open("e35-correction-slopes.csv","arm,dir,h,status,primary_plus_F,primary_minus_F,half_plus_F,half_minus_F,noise_r,noise_f,slope_norm,J_u_norm,correction_norm,even_norm,slope_cos,correction_change,orthogonal_basis,chart_dx,plus_theta,minus_theta,probe_images,closure_odd,closure_even");
                    foreach(var (name,u) in basis)
                    {
                        var v=u.Select((z,i)=>z*s[i]).ToArray();
                        var indices=Enumerable.Range(0,n).Where(i=>Math.Abs(v[i])>1e-14 && m.jac.PhysicalSteps[i]!=0).ToArray();
                        if(indices.Length==0) { slopes.WriteLine(string.Join(",",arm.id,name,0,"zero_fd_support")); continue; }
                        double h=Math.Min(1,indices.Min(i=>Math.Abs(m.jac.PhysicalSteps[i]/(v[i]*layout.Axis(i).Unit))));
                        while(h>=1e-8 && (!Allowed(E35Offset(x,v,h))||!Allowed(E35Offset(x,v,-h)))) h*=.5;
                        if(h<1e-8) { slopes.WriteLine(string.Join(",",arm.id,name,0,"no_symmetric_legal_pair")); continue; }
                        var p=Expand(E35Offset(x,v,h),rig); var q=Expand(E35Offset(x,v,-h),rig);
                        var probes=new[]{E35Measure(p,"correction_fit_plus"),E35Measure(q,"correction_fit_minus"),
                            E35Measure(Expand(E35Offset(x,v,.5*h),rig),"correction_half_plus"),
                            E35Measure(Expand(E35Offset(x,v,-.5*h),rig),"correction_half_minus")};
                        shared[T(p)]=probes[0].f; shared[T(q)]=probes[1].f;
                        E33SaveVector("correction-"+name+"-plus",probes[0].r);
                        E33SaveVector("correction-"+name+"-minus",probes[1].r);
                        var d=new double[center.Length]; var dh=new double[center.Length]; var jv=new double[center.Length];
                        var even=new double[center.Length]; double oddClosure=0,evenClosure=0;
                        for(int k=0;k<n;++k)
                            for(int t=0;t<jv.Length;++t) jv[t]+=cols[k][t]*v[k];
                        for(int t=0;t<jv.Length;++t)
                        {
                            d[t]=((double)probes[0].r[t]-probes[1].r[t])/(2*h);
                            dh[t]=((double)probes[2].r[t]-probes[3].r[t])/h;
                            even[t]=.5*((double)probes[0].r[t]+probes[1].r[t])-center[t];
                            double ap=h*d[t], ae=(double)center[t]+even[t];
                            oddClosure+=4*ap*ae; evenClosure+=2*(ap*ap+even[t]*(center[t]+ae));
                        }
                        double dn=E32Norm(d), hn=E32Norm(dh);
                        double cos=E32Dot(d,dh)/Math.Max(1e-30,dn*hn);
                        var e=d.Select((z,i)=>z-jv[i]).ToArray();
                        double enorm=E32Norm(e), delta=E32Norm(d.Select((z,i)=>z-dh[i]).ToArray());
                        bool slope=dn*h>Math.Max(1e-9,3*rNoise) && enorm*h>Math.Max(1e-9,3*rNoise) && cos>=.9 && delta<=.5*enorm;
                        slopes.WriteLine(string.Join(",",arm.id,name,F(h),slope?"stable":"unstable_or_noise",F(probes[0].f),F(probes[1].f),F(probes[2].f),F(probes[3].f),F(rNoise),F(fNoise),F(dn),F(E32Norm(jv)),F(enorm),F(E32Norm(even)),F(cos),F(delta),T(u),T(v.Select(z=>z*h).ToArray()),T(p),T(q),4*TrainingViews.Length,
                            F(probes[0].f-probes[1].f-oddClosure),F(probes[0].f+probes[1].f-2*f0-evenClosure)));
                        if(slope) { liveU.Add(u); measuredD.Add(d); W.Add(u.Select((z,i)=>z/s[i]).ToArray()); E.Add(e); }
                    }
                    int probeImages=(result.auditCameras-start)-modelImages-3*TrainingViews.Length;
                    var (h1,g1)=W.Count==0?(h0,g0):E33LowRank(m.jac,cols,center,W,E);
                    double ortho=0,orthogonal=0,secant=0,eh=0,eg=0;
                    for(int i=0;i<liveU.Count;++i)
                        for(int j=0;j<liveU.Count;++j) ortho=Math.Max(ortho,Math.Abs(E32Dot(liveU[i],liveU[j])-(i==j?1:0)));
                    if(W.Count>0)
                    {
                        var explicitCols=cols.Select(a=>a.Select(z=>(double)z).ToArray()).ToArray();
                        for(int k=0;k<n;++k)
                            for(int a=0;a<W.Count;++a)
                                for(int t=0;t<center.Length;++t) explicitCols[k][t]+=W[a][k]*E[a][t];
                        for(int k=0;k<n;++k)
                        {
                            double v=0; for(int t=0;t<center.Length;++t) v+=explicitCols[k][t]*center[t];
                            eg=Math.Max(eg,Math.Abs(v-g1[k]));
                            for(int j=0;j<=k;++j) eh=Math.Max(eh,Math.Abs(E32Dot(explicitCols[k],explicitCols[j])-h1[k,j]));
                        }
                        for(int a=0;a<W.Count;++a)
                            for(int t=0;t<center.Length;++t)
                            {
                                double value=0;
                                for(int k=0;k<n;++k) value+=explicitCols[k][t]*s[k]*liveU[a][k];
                                secant=Math.Max(secant,Math.Abs(value-measuredD[a][t]));
                            }
                        // Span every coordinate of the orthogonal complement, not a single test vector.
                        for(int k=0;k<n;++k)
                            for(int a=0;a<W.Count;++a)
                            {
                                double value=liveU[a][k];
                                for(int b=0;b<W.Count;++b) value-=E32Dot(liveU[a],liveU[b])*liveU[b][k];
                                orthogonal=Math.Max(orthogonal,Math.Abs(value));
                            }
                    }
                    var spectrum=E28Eigen(E30ScaleGram(h1,s)).values;
                    bool ok=eh<=5e-10 && eg<=5e-10 && ortho<=1e-10 && orthogonal<=1e-10 && secant<=1e-10 && spectrum[0]>=-Math.Max(1e-14,1e-9*spectrum.Last());
                    using(var parity=Open("e35-correction-parity.csv","arm,rank,gram_error,gradient_error,ortho_error,orthogonal_error,secant_error,min_eigen,max_eigen,passed,model_images,noise_images,probe_images,F0,noise_gate"))
                        parity.WriteLine(string.Join(",",arm.id,W.Count,F(eh),F(eg),F(ortho),F(orthogonal),F(secant),F(spectrum[0]),F(spectrum.Last()),Flag(ok),modelImages,3*TrainingViews.Length,probeImages,F(f0),F(scaledFNoise)));
                    if(!ok) { result.stop="low_rank_numeric_parity_failed"; return; }
                    using var candidates=Open("e35-correction-new.csv","arm,variant,status,F0,F,actual,predicted,baseline_error,corrected_error,view_error_share,top1_share,top1pct_share,error_no_top1pct,repeat_F,shrinks,constraint,shared_best,arm_best,images,theta,chart_dx");
                    double common=shared.Values.Append(f0).Min();
                    var seen=new HashSet<string>(shared.Keys){T(rig)};
                    double baseF=f0;
                    baseF=Test("C0",baseDx,baseShrinks,baseConstraint,h0,g0);
                    var direction=Proposal(h0,g0,.5,out int directShrinks,out string directConstraint);
                    Test("C1",direction,directShrinks,directConstraint,h0,g0);
                    if(W.Count>0)
                    {
                        var corrected=Proposal(h1,g1,1,out int sh,out string c);
                        Test("C2",corrected,sh,c,h1,g1);
                    }
                    else candidates.WriteLine(string.Join(",",arm.id,"C2","no_stable_slope"));
                    result.stop="fixed_low_rank_novel_proposals";

                    double Test(string label,double[] step,int sh,string constraint,double[,] h,double[] g)
                    {
                        var z=E35Offset(x,step,1); var p=Expand(z,rig); string key=T(p);
                        string state=!Allowed(z)?"infeasible":!seen.Add(key)?"duplicate_or_zero":"novel";
                        if(state!="novel") { candidates.WriteLine(string.Join(",",arm.id,label,state)); return f0; }
                        int n0=result.auditCameras;
                        var a=E35Measure(p,"correction_new_"+label);
                        var reps=new[]{a.f,E35Measure(p,"correction_new_repeat").f,E35Measure(p,"correction_new_repeat").f};
                        var b=E35Error(cols,center,a.r,step,null,null); var q=E35Error(cols,center,a.r,step,W,E);
                        var (norm,views,t1,tP)=E35Spatial(label=="C2"?q:b);
                        if(label=="C2")
                        {
                            E33SaveVector("correction-C2-native",a.r);
                            E33SaveVector("correction-C2-error",q.Select(v=>(float)v).ToArray());
                            var rgb=new float[main.Size]; Capture(p,E27Mode(sample),TrainingViews,rgb);
                            Query("correction_c2_evidence",E27Mode(sample),p,TrainingViews);
                            E33SaveVector("correction-C2-rgb",rgb);
                        }
                        double armBest=label=="C0"?Math.Min(a.f,f0):Math.Min(Math.Min(a.f,baseF),common);
                        candidates.WriteLine(string.Join(",",arm.id,label,state,F(f0),F(a.f),F(f0-a.f),F(Lm.TrustPredicted(h,g,step)),F(E32Norm(b)),F(E32Norm(q)),T(views),F(t1),F(tP),F(norm*Math.Sqrt(Math.Max(0,1-tP))),T(reps),sh,constraint,F(common),F(armBest),result.auditCameras-n0,T(p),T(step)));
                        return a.f;
                    }
                    void Add(string name,double[] u)
                    {
                        foreach(var p in basis)
                        {
                            double a=E32Dot(p.u,u);
                            for(int i=0;i<u.Length;++i) u[i]-=a*p.u[i];
                        }
                        double norm=E32Norm(u);
                        if(norm>1e-8) basis.Add((name,u.Select(v=>v/norm).ToArray()));
                    }
                }
            }
        }
    }
}
