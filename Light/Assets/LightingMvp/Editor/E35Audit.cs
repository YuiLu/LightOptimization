using System;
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
                private string e35AuditColumns;

                private bool E35AnchoredAxis(int j)
                {
                    string model=e35AuditColumns ?? arm.e35Columns;
                    var a=layout.Axis(j);
                    bool spot=sample.e28Spots.Contains(sample.active[layout.Owner(j)]);
                    return a.IsPosition && !(spot && model is ("JP" or "JPD")) ||
                        E28IsDirection(a.Coordinate) && model is not ("JD" or "JPD");
                }

                private void E35RoundTrip()
                {
                    var mode=E27Mode(sample);
                    var trip=new[]{sample.initial,sample.truth};
                    h.E27Apply(trip[0],sample,mode);
                    h.E27Apply(trip[1],sample,mode);
                    using var log=Open("e35-round-trip.csv","arm,view,mode,repeat,target_hash,rgb_hash,raw,log,display");
                    for(int v=0;v<7;++v)
                    {
                        if(v is 3 or 4) continue;
                        var frozen=v<3?e30ObservedLow[v]:e30ObservedHeld[v-5];
                        var before=E30FrameHash(frozen);
                        string firstHash=null;
                        for(int i=0;i<2;++i)
                        {
                            var frame=v<3?h.low.Capture(v):e30Held.Capture(v-5); ++result.auditCameras;
                            string hash=E30FrameHash(frame);
                            var scores=E25FrameScores(frame,frozen,E32Scale);
                            log.WriteLine(string.Join(",",arm.id,v,mode,i,before,hash,T(scores).Replace(';',',')));
                            // Preserve the original target bytes. A cross-process native float round-trip
                            // can move the HDR signal by a last bit; independent repeat must be exact.
                            if(scores.Max()>1e-7 || firstHash!=null && firstHash!=hash)
                                throw new InvalidDataException("Exact GT round-trip exceeds native replay tolerance at view "+v);
                            firstHash=hash;
                        }
                        if(v>=3) continue;
                        h.E27Apply(sample.truth,sample,LightShadows.None);
                        var off=h.low.Capture(v); ++result.auditCameras;
                        log.WriteLine(string.Join(",",arm.id,v,"Off",0,before,E30FrameHash(off),T(E25FrameScores(off,frozen,E32Scale)).Replace(';',',')));
                        h.E27Apply(sample.truth,sample,mode);
                    }
                    sample.e32ReplayFinal=sample.initial;
                    E32Evidence();
                    result.stop="exact_gt_round_trip";
                }

                private void E35UnlockParity()
                {
                    var rig=sample.initial;
                    var x=Local(rig);
                    RunLm(rig,"C3",10000,"baseline_parity",limit:1,modelOnly:true);
                    var baseline=fixedModel.jac;
                    var damping=Lm.TrustLampDampingScales(baseline.Gram,layout);
                    using var log=Open("e35-unlock-parity.csv","arm,groups,dim,new_axes,gram_error,gradient_error,native_frozen,legal,baseline_proposal_F,active_proposal_F,cross_gram_norm");
                    foreach(var phase in Lm.TrustActiveSet.AuditDirectionFirst(layout,x))
                    {
                        e33Schedule=phase;
                        try { RunLm(rig,"C3",10000,"parity_"+phase.Groups,limit:1,modelOnly:true); }
                        finally { e33Schedule=null; }
                        var b=fixedModel.jac;
                        var ids=Enumerable.Range(0,x.Length).Where(j=>phase.Active[j]).ToArray();
                        var h0=new double[x.Length,x.Length]; var g0=new double[x.Length];
                        double eg=0,eh=0,cross=0;
                        foreach(int j in ids)
                        {
                            g0[j]=baseline.Gradient[j]; eg=Math.Max(eg,Math.Abs(g0[j]-b.Gradient[j]));
                            foreach(int k in ids)
                            {
                                h0[j,k]=baseline.Gram[j,k]; eh=Math.Max(eh,Math.Abs(h0[j,k]-b.Gram[j,k]));
                                if(phase.NewAxes[j] && !phase.NewAxes[k]) cross+=b.Gram[j,k]*b.Gram[j,k];
                            }
                        }
                        bool Allowed(double[] z)=>E35Allowed(rig,Expand(z,rig));
                        var ds=phase.Full?damping:Lm.TrustLampDampingScales(h0,layout);
                        var p=Lm.FixedTrustProposal(h0,g0,x,layout,ds,Allowed,1,out _,out _);
                        var q=Lm.FixedTrustProposal(b.Gram,b.Gradient,x,layout,ds,Allowed,1,out _,out _);
                        var move=Expand(E35Offset(x,q,1),rig);
                        bool legal=Allowed(E35Offset(x,q,1));
                        var aNative=Native(rig); var bNative=Native(move);
                        bool frozen=true;
                        bool Frozen(int owner, Lm.TrustCoordinate c)=>!ids.Any(j=>layout.Owner(j)==owner&&layout.Axis(j).Coordinate==c);
                        for(int k=0;k<sample.active.Length;++k)
                        {
                            int lamp=sample.active[k];
                            if(Frozen(k,Lm.TrustCoordinate.SpotTangentU)) frozen &= aNative[lamp].forward.Equals(bNative[lamp].forward);
                            if(Frozen(k,Lm.TrustCoordinate.LogIntensity)) frozen &= aNative[lamp].power==bNative[lamp].power;
                            if(Frozen(k,Lm.TrustCoordinate.LogRedGreen)) frozen &= aNative[lamp].color.Equals(bNative[lamp].color);
                            if(Frozen(k,Lm.TrustCoordinate.X)) frozen &= aNative[lamp].position.Equals(bNative[lamp].position);
                        }
                        double fa=E35Measure(Expand(E35Offset(x,p,1),rig),"parity_baseline_proposal").f;
                        double fb=E35Measure(move,"parity_active_proposal").f;
                        log.WriteLine(string.Join(",",arm.id,phase.Groups,ids.Length,phase.NewAxes.Count(y=>y),F(eh),F(eg),Flag(frozen),Flag(legal),F(fa),F(fb),F(Math.Sqrt(cross))));
                        if(eh>1e-8 || eg>1e-8 || !frozen || !legal || Math.Abs(fa-fb)>1e-12 || p.Zip(q,(a,b0)=>Math.Abs(a-b0)).Max()>1e-8)
                            throw new InvalidDataException("E35 U4 active-set parity failed: "+phase.Groups);
                    }
                    result.stop="u4_fixed_state_parity";
                    (Vector3 forward, float power, Color color, Vector3 position)[] Native(double[] pose)
                    {
                        h.E27Apply(pose,sample,E27Mode(sample));
                        return h.lights.Select(l=>(l.transform.forward,l.intensity,l.color,l.transform.position)).ToArray();
                    }
                }

                private static double[] E35Offset(double[] x,double[] step,double a)=>x.Select((v,j)=>v+a*step[j]).ToArray();
                private bool E35Allowed(double[] start,double[] end)=>Legal(end)&&E30WorldAngleAllowed(start,end,.28);
                private (double f,float[] r) E35Measure(double[] rig,string phase)
                {
                    var rgb=new float[main.Size]; var r=new float[main.Size];
                    Capture(rig,E27Mode(sample),TrainingViews,rgb);
                    double f=main.Evaluate(rgb,r);
                    Query(phase,E27Mode(sample),rig,TrainingViews,f);
                    return (f,r);
                }
            }
        }
    }
}
