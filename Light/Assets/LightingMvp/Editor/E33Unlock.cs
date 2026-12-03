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
                private Lm.TrustActiveSet e33Schedule;
                private StreamWriter e33Trace;

                private void E33ModelTrace(string phase,double[] rig,double f,double lambda,double pr,double ir,
                    Lm.TrustJacobian j=null,Lm.TrustTrial t=null)
                {
                    if(e33Trace==null) return;
                    var active=e33Schedule?.Active??Enumerable.Repeat(true,layout.Count).ToArray();
                    var frozen=Enumerable.Range(0,indices.Length).Where(i=>!active[i] && indices[i]>=0).Select(i=>indices[i]).ToList();
                    for(int i=0;i<layout.Count;++i)
                        if(!active[i] && layout.Axis(i).Coordinate==Lm.TrustCoordinate.SpotTangentU)
                        {
                            int k=E28SpotIndex(sample,sample.active[layout.Owner(i)]);
                            frozen.AddRange(new[]{k,k+1,k+2});
                        }
                    string fs=T(frozen.Select(i=>rig[i]).ToArray());
                    string hash=E28Hash(System.Text.Encoding.ASCII.GetBytes(fs));
                    e33Trace.WriteLine(string.Join(",",arm.id,phase,result.models,result.cameras,F(E31Seconds),F(300-E31Seconds),
                        e33Schedule?.Groups??"full",active.Count(v=>v),string.Join(";",active.Select(Flag)),e33Schedule?.FullModels??result.models,
                        F(f),F(lambda),F(pr),F(ir),F(t?.Predicted??double.NaN),F(t?.Actual??double.NaN),F(t?.Ratio??double.NaN),
                        j==null?"":string.Join(";",j.Stencils),j==null?"":T(j.PhysicalSteps),
                        j==null?"":T(Lm.TrustLampDampingScales(j.Gram,layout)),j==null?"":T(j.Gram.Cast<double>().ToArray()),
                        hash,fs,T(rig),e33Schedule?.StageModels??result.models,
                        string.Join(";",(e33Schedule?.NewAxes??new bool[layout.Count]).Select(Flag)),
                        j==null?"":T(j.Gradient),T(t?.Damping),T(t?.PositionRadius),T(t?.IntensityRadius)));
                }

                private void E33UnlockRun()
                {
                    using var log=Open("e33-unfreeze.csv","arm,event,models,images,seconds,remaining_s,groups,dim,mask,full_models,F,lambda,position_radius,intensity_radius,prediction,actual,rho,stencils,steps,damping_scale,gram,frozen_hash,frozen_values,theta,stage_models,new_axis_mask,gradient,trial_damping,trial_position_radius,trial_intensity_radius");
                    e33Trace=log;
                    try
                    {
                        e33Schedule=arm.e33Unlock>0?new Lm.TrustActiveSet(layout,arm.e33Unlock,()=>E31Seconds,arm.e35CurrentNewAxisRadius):null;
                        E33ModelTrace("start",sample.initial,double.NaN,0,.24,.28);
                        E31Refine();
                    }
                    finally
                    {
                        if(e33Schedule!=null && e33Schedule.FullModels==0 && result.stop!="cancelled") result.e33FullUnlockIncomplete=true;
                        E33ModelTrace("stop",best??sample.initial,bestLoss,double.NaN,double.NaN,double.NaN);
                        e33Trace=null;e33Schedule=null;
                    }
                }

                private void E33UnlockParity()
                {
                    var rig=sample.initial; var chart=Local(rig);
                    fixedModel=null;
                    RunLm(rig,"C3",10000,"parity_baseline",limit:1,modelOnly:true);
                    var a=fixedModel?.jac??throw new InvalidDataException("Missing parity baseline.");
                    using var log=Open("e33-unfreeze-parity.csv","arm,dim,mask,gram_max_abs,gradient_max_abs,step_max_abs,proposal_max_abs,damping_same_scale,baseline_actual_F,active_actual_F,baseline_accept,active_accept");
                    for(int variant=0;variant<=3;++variant)
                    {
                        var schedule=new Lm.TrustActiveSet(layout,variant,()=>0);
                        var mask=schedule.Active;
                        var active=Enumerable.Range(0,layout.Count).Where(j=>mask[j]).ToArray();
                        e33Schedule=schedule; fixedModel=null;
                        RunLm(rig,"C3",10000,"parity_mask_"+variant,limit:1,modelOnly:true);
                        var b=fixedModel?.jac??throw new InvalidDataException("Missing native activity parity model.");
                        e33Schedule=null;
                        var sa=Lm.TrustLampDampingScales(a.Gram,layout);
                        var h=new double[chart.Length,chart.Length]; var g=new double[chart.Length];
                        double maxH=0,maxG=0;
                        foreach(int j in active)
                        {
                            g[j]=a.Gradient[j]; maxG=Math.Max(maxG,Math.Abs(g[j]-b.Gradient[j]));
                            foreach(int k in active){h[j,k]=a.Gram[j,k];maxH=Math.Max(maxH,Math.Abs(h[j,k]-b.Gram[j,k]));}
                        }
                        var stepA=Lm.SolveTrustActiveSubset(a.Gram,a.Gradient,chart,.002,sa,active);
                        var stepB=Lm.SolveTrustActiveSubset(b.Gram,b.Gradient,chart,.002,sa,active);
                        var embed=Lm.SolveTrustActiveSubset(h,g,chart,.002,sa,null);
                        double err=stepA.Select((x,j)=>Math.Max(Math.Abs(x-stepB[j]),Math.Abs(x-embed[j]))).Max();
                        bool LegalProposal(double[] x)=>Legal(Expand(x,rig))&&E30WorldAngleAllowed(rig,Expand(x,rig),.28);
                        var p=Lm.LampScaledTrustProposal(h,g,chart,layout,LegalProposal,out _);
                        var q=Lm.LampScaledTrustProposal(b.Gram,b.Gradient,chart,layout,LegalProposal,out _);
                        var view=TrainingViews;
                        double f0=fixedModel.fullLoss;
                        double fp=Score(p), fq=Score(q);
                        double pa=Lm.TrustPredicted(h,g,p), pb=Lm.TrustPredicted(b.Gram,b.Gradient,q);
                        bool aa = f0-fp>Math.Max(1e-14,1e-9*f0) && pa>1e-18 && (f0-fp)/pa>=.02;
                        bool ab = f0-fq>Math.Max(1e-14,1e-9*f0) && pb>1e-18 && (f0-fq)/pb>=.02;
                        log.WriteLine(string.Join(",",arm.id,active.Length,string.Join(";",mask.Select(Flag)),F(maxH),F(maxG),F(err),
                            F(p.Select((x,j)=>Math.Abs(x-q[j])).Max()),Flag(true),F(fp),F(fq),Flag(aa),Flag(ab)));
                        if(err>1e-8 || maxH>1e-8 || maxG>1e-8 || aa!=ab || Math.Abs(fp-fq)>1e-12)
                            throw new InvalidDataException("Active-set parity failed.");
                        double Score(double[] dx)
                        {
                            var move=Expand(chart.Select((x,j)=>x+dx[j]).ToArray(),rig);
                            if(!Legal(move)) return double.NaN;
                            var rgb=new float[main.Size];Capture(move,E27Mode(sample),view,rgb);
                            double f=main.Evaluate(rgb);Query("parity_proposal",E27Mode(sample),move,view,f);return f;
                        }
                    }
                    result.stop="active_set_fixed_state_parity";
                }
            }
        }
    }
}
