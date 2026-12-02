using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using Lm = LightingMvp.ImageJacobianLm;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed partial class E21RoomStudy
        {
            private sealed partial class E27Trial
            {
                private StreamWriter e33CorrectionLog;

                private void E33CorrectionRun(bool fixedState)
                {
                    using var log=Open("e33-correction.csv","arm,model,images,mode,columns,attempted,extra_images,parity_h,parity_g,projected_error,orthogonality,psd_min,theta");
                    e33CorrectionLog=log;
                    using var replication = fixedState ? Open("e33-correction-repeat.csv", "arm,repeat,F,images,theta") : null;
                    try
                    {
                        if(!fixedState) { E31Refine();return; }
                        var r=RunLm(sample.initial,arm.method,10000,"e33_correction_proposal",limit:1);
                        if(r==null) throw new InvalidDataException("No fixed correction proposal.");
                        var candidate=best??sample.initial;
                        for(int i=0;i<3;++i)
                        {
                            var rgb=new float[main.Size];Capture(candidate,E27Mode(sample),TrainingViews,rgb);
                            double f=main.Evaluate(rgb);Query("correction_proposal_repeat",E27Mode(sample),candidate,TrainingViews,f);
                            replication.WriteLine(string.Join(",",arm.id,i,F(f),TrainingViews.Length,T(candidate)));
                        }
                        result.stop="fixed_correction_proposal";
                    }
                    finally { e33CorrectionLog=null; }
                }

                private void E33InstallCorrection(Lm.TrustSettings settings,Func<double[],double[]> expand,int views)
                {
                    if(arm.e33Correction<=0) return;
                    settings.NativeCorrection = (j,columns,center,lambda,pr,ir,measure) =>
                    {
                        int n=layout.Count, m=center.Length;
                        var scale=TrustScale();
                        var zGram=E30ScaleGram(j.Gram,scale);
                        var eig=E28Eigen(zGram);
                        var chosen=new List<double[]>();
                        var nominal=Enumerable.Range(0,n).Where(k=>eig.values[k]>Math.Max(1e-24,1e-9*eig.values.Last())).Take(2);
                        foreach(int k in nominal) Add(eig.vectors[k]);
                        double[] ds=Lm.TrustLampDampingScales(j.Gram,layout);
                        var proposal=Lm.SolveTrustActiveSubset(j.Gram,j.Gradient,j.Theta,lambda,ds,null);
                        Add(proposal.Select((d,k)=>d/scale[k]).ToArray());
                        var W=new List<double[]>();
                        var correction=new List<double[]>();
                        int startImages=audit?result.auditCameras:result.cameras;
                        int attempted=0;
                        double maxProjection=0;
                        var baseRig=expand(j.Theta);
                        foreach(var u in chosen)
                        {
                            var delta=u.Select((v,k)=>v*scale[k]).ToArray();
                            var coords=Enumerable.Range(0,n).Where(k=>Math.Abs(delta[k])>1e-14 && j.PhysicalSteps[k]!=0).ToArray();
                            if(coords.Length==0) continue;
                            double h=coords.Min(k=>Math.Abs(j.PhysicalSteps[k])/(Math.Abs(delta[k])*layout.Axis(k).Unit));
                            if(!(h>1e-8 && h<=1)) continue;
                            double[] x1=j.Theta.Select((x,k)=>x+h*delta[k]).ToArray(),x2=j.Theta.Select((x,k)=>x-h*delta[k]).ToArray();
                            var p=expand(x1);var q=expand(x2);
                            if(!x1.All(x=>x>=0&&x<=1)||!x2.All(x=>x>=0&&x<=1)||!Legal(p)||!Legal(q)||!E30WorldAngleAllowed(baseRig,p,ir)||!E30WorldAngleAllowed(baseRig,q,ir)) continue;
                            if(Enumerable.Range(0,n).Any(k=>layout.Axis(k).IsPosition && Math.Abs(h*delta[k]*layout.Axis(k).Unit)>pr)) continue;
                            ++attempted;
                            var plus=measure(x1);var minus=measure(x2);
                            var E=new double[m];double dNorm=0;
                            for(int l=0;l<m;++l)
                            {
                                double D=((double)plus[l]-minus[l])/(2*h),J=0;
                                for(int k=0;k<n;++k) J+=(double)columns[k][l]*delta[k];
                                E[l]=D-J;dNorm+=D*D;
                            }
                            if(2*h*Math.Sqrt(dNorm)<5e-9) continue;
                            maxProjection=Math.Max(maxProjection,E32Norm(E));
                            W.Add(u.Select((v,k)=>v/scale[k]).ToArray());correction.Add(E);
                        }
                        double ortho=0;
                        for(int i=0;i<W.Count;++i) for(int k=0;k<W.Count;++k)
                            ortho=Math.Max(ortho,Math.Abs(Enumerable.Range(0,n).Sum(a=>W[i][a]*W[k][a]*scale[a]*scale[a])-(i==k?1:0)));
                        var model=(audit || arm.e33Correction==2) ? E33LowRank(j,columns,center,W,correction) : (h:j.Gram,g:j.Gradient);
                        double eh=0,eg=0,psd=0;
                        if(audit && W.Count>0)
                        {
                            var explicitCols=new double[n][];
                            for(int i=0;i<n;++i)
                            {
                                explicitCols[i]=new double[m];
                                for(int t=0;t<m;++t)
                                {
                                    double d=columns[i][t];for(int k=0;k<W.Count;++k)d+=W[k][i]*correction[k][t];explicitCols[i][t]=d;
                                }
                            }
                            for(int i=0;i<n;++i)
                            {
                                double g=0;for(int t=0;t<m;++t)g+=explicitCols[i][t]*center[t];
                                eg=Math.Max(eg,Math.Abs(g-model.g[i]));
                                for(int k=0;k<=i;++k)
                                {
                                    double a=0;for(int t=0;t<m;++t)a+=explicitCols[i][t]*explicitCols[k][t];
                                    eh=Math.Max(eh,Math.Abs(a-model.h[i,k]));
                                }
                            }
                            psd=E28Eigen(E30ScaleGram(model.h,scale)).values[0];
                            if(eh>1e-8 || eg>1e-8 || ortho>1e-11 || psd< -1e-10) throw new InvalidDataException("E33 low-rank FP64 parity failed.");
                        }
                        e33CorrectionLog?.WriteLine(string.Join(",",arm.id,j.Iteration,audit?result.auditCameras:result.cameras,arm.e33Correction,W.Count,attempted,
                            (audit?result.auditCameras:result.cameras)-startImages,F(eh),F(eg),F(maxProjection),F(ortho),F(psd),T(baseRig)));
                        return arm.e33Correction==2 && W.Count>0?model:(j.Gram,j.Gradient);

                        void Add(double[] proposalZ)
                        {
                            var u=(double[])proposalZ.Clone();
                            foreach(var prev in chosen)
                            {
                                double a=E32Dot(prev,u);for(int k=0;k<n;++k)u[k]-=a*prev[k];
                            }
                            double len=E32Norm(u);
                            if(len<=1e-8) return;
                            chosen.Add(u.Select(v=>v/len).ToArray());
                        }
                    };
                }

                private static (double[,] h,double[] g) E33LowRank(Lm.TrustJacobian j,float[][] columns,float[] r,List<double[]> W,List<double[]> E)
                {
                    int n=r.Length,d=columns.Length,k=W.Count;
                    var A=new double[k,d];var B=new double[k,k];var v=new double[k];
                    for(int a=0;a<k;++a)
                    {
                        for(int t=0;t<n;++t) v[a]+=E[a][t]*r[t];
                        for(int i=0;i<d;++i) for(int t=0;t<n;++t) A[a,i]+=columns[i][t]*E[a][t];
                        for(int b=0;b<=a;++b) B[a,b]=B[b,a]=E32Dot(E[a],E[b]);
                    }
                    var H=(double[,])j.Gram.Clone();var g=(double[])j.Gradient.Clone();
                    for(int i=0;i<d;++i)
                    {
                        for(int a=0;a<k;++a)g[i]+=W[a][i]*v[a];
                        for(int l=0;l<=i;++l)
                        {
                            double add=0;
                            for(int a=0;a<k;++a)
                            {
                                add+=A[a,i]*W[a][l]+W[a][i]*A[a,l];
                                for(int b=0;b<k;++b)add+=W[a][i]*B[a,b]*W[b][l];
                            }
                            H[i,l]=H[l,i]=H[i,l]+add;
                        }
                    }
                    return (H,g);
                }
            }
        }
    }
}
