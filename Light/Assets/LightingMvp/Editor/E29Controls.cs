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
                private StreamWriter e29VisualLog, e29SecantLog, e29SecantAuditLog, e29Refresh;
                private float[] e29DisplayTarget;
                private double[] e29DisplayEnergy;
                private bool e29Strict, e29Practical;
                private double e29RepeatF;
                private int e29LastSecantAudit;
                private double e29AuditSeconds, e29AuditRender, e29AuditReadback, e29AuditMapping, e29AuditGram, e29AuditSolve;
                private Action<float[][]> e29CompareColumns;

                private bool E29VisualStop() => arm.e29Visual == "practical" && e29Practical;
                private void E29Quality(float[] rgb, float[] residual, double f, double[] rig, string phase)
                {
                    if (!arm.e29MeasureVisual) return;
                    if (e29DisplayTarget == null)
                    {
                        e29DisplayTarget = target.packed.Select(NativeRenderBackend.Display).ToArray();
                        e29DisplayEnergy = ViewLoss(e29DisplayTarget);
                    }
                    var log = ViewLoss(residual).Select(x=>Math.Sqrt(x*3)).ToArray();
                    double[] display = new double[3], absolute = new double[3];
                    for (int k=0;k<rgb.Length;++k)
                    {
                        int v = k/E23ChannelsPerView;
                        double d = (double)NativeRenderBackend.Display(rgb[k])-e29DisplayTarget[k];
                        display[v] += d*d;
                        double raw = (double)rgb[k]-target.packed[k]; absolute[v] += raw*raw;
                    }
                    for(int v=0;v<3;++v)
                    {
                        display[v] = Math.Sqrt(display[v]/Math.Max(1e-12,e29DisplayEnergy[v]));
                        absolute[v] = Math.Sqrt(absolute[v]/E23ChannelsPerView);
                    }
                    bool incumbent = f < bestLoss && Legal(rig);
                    bool strict = log.Max()<=.005 && display.Max()<=.005;
                    bool practical = log.Max()<=.02 && display.Max()<=.01;
                    if (incumbent) { e29Strict = strict; e29Practical = practical; }
                    e29VisualLog ??= Open("visual-stop.csv","arm,cameras,seconds,segment,phase,f,log_by_view,display_by_view,absolute_raw_rmse_by_view,worst_log,worst_display,incumbent,strict,practical,remaining");
                    e29VisualLog.WriteLine(string.Join(",",arm.id,result.cameras,F(watch.Elapsed.TotalSeconds-optimizeStart),segment,phase,F(f),T(log),T(display),T(absolute),
                        F(log.Max()),F(display.Max()),Flag(incumbent),Flag(strict),Flag(practical),E28Left));
                }

                private bool E29Transport(double[] local, double[] proposed, float[][] columns, Func<double[],double[]> expand)
                {
                    var a=expand(local); var b=expand(proposed);
                    for (int j=0;j<layout.Count;++j)
                    {
                        if(layout.Axis(j).Coordinate!=Lm.TrustCoordinate.SpotTangentU) continue;
                        if(j+1>=layout.Count || layout.Axis(j+1).Coordinate!=Lm.TrustCoordinate.SpotTangentV) return false;
                        int lamp=sample.active[layout.Owner(j)], k=E28SpotIndex(sample,lamp);
                        var oldAxis=E28Direction(a,k); var newAxis=E28Direction(b,k);
                        if((oldAxis-newAxis).sqrMagnitude==0) continue;
                        if(Vector3.Dot(oldAxis,newAxis)<.75f) return false;
                        var basis=E28Basis(oldAxis);
                        (double u,double v) LogMap(Vector3 d)
                        {
                            double u=Vector3.Dot(basis.u,d),v=Vector3.Dot(basis.v,d),p=Math.Sqrt(u*u+v*v);
                            double scale=p>1e-10?Math.Atan2(p,Vector3.Dot(oldAxis,d))*180/Math.PI/p:0;
                            return (u*scale,v*scale);
                        }
                        double[] Differential(double h)
                        {
                            var ap=LogMap(E28Rotate(newAxis,h,0)); var am=LogMap(E28Rotate(newAxis,-h,0));
                            var bp=LogMap(E28Rotate(newAxis,0,h)); var bm=LogMap(E28Rotate(newAxis,0,-h));
                            return new[]{(ap.u-am.u)/(2*h),(bp.u-bm.u)/(2*h),(ap.v-am.v)/(2*h),(bp.v-bm.v)/(2*h)};
                        }
                        var m=Differential(.05); var check=Differential(.025);
                        double determinant=m[0]*m[3]-m[1]*m[2];
                        if(!(determinant>.5&&determinant<2) || m.Zip(check,(q,r)=>Math.Abs(q-r)).Max()>.003) return false;
                        var c=columns[j]; var d=columns[j+1];
                        for(int i=0;i<c.Length;++i)
                        {
                            float c0=c[i],d0=d[i]; c[i]=(float)(c0*m[0]+d0*m[2]); d[i]=(float)(c0*m[1]+d0*m[3]);
                        }
                    }
                    return true;
                }

                private void E29SecantSettings(Lm.TrustSettings settings, Func<double[],double[]> expand)
                {
                    settings.SecantLimit = arm.e29Secant==1 ? 1 : 2;
                    settings.AdaptiveSecant = arm.e29Secant==3;
                    settings.SecantChartChanged = (x,p)=>Enumerable.Range(0,layout.Count).Any(j=>E28IsDirection(layout.Axis(j).Coordinate) && x[j]!=p[j]);
                    if(arm.e29Transport) settings.TransportSecantChart=(x,p,c)=>E29Transport(x,p,c,expand);
                    settings.Secant = e=>
                    {
                        e29SecantLog ??= Open("secant-updates.csv","arm,cameras,model,accepted,streak,reason,rho,mismatch,scaled_step_norm,encoded_step,physical_step");
                        e29SecantLog.WriteLine(string.Join(",",arm.id,result.cameras,e.Model,e.Accepted,e.ReuseCount,e.RefreshReason,F(e.Rho),F(e.Mismatch),F(e.ScaledStepNorm),T(e.ActualStep),
                            T(e.ActualStep?.Select((v,j)=>v*layout.Axis(j).Unit).ToArray())));
                    };
                    settings.SecantModelAudit = (jac, secant, residual)=>
                    {
                        int accept = result.accepted;
                        if (e29LastSecantAudit>=2 && accept%5!=0) return;
                        ++e29LastSecantAudit;
                        var origin = expand(jac.Theta);
                        var backupModel=fixedModel; var beforeSegment=segment; var beforeFrame=frameAtCenter;
                        int mark=result.auditCameras;
                        double render=h.low.RenderSeconds, read=h.low.ReadbackSeconds, map=mapSeconds+counters.Map,
                            gram=timing.GramGradientSeconds, solve=timing.DampedSolveSeconds;
                        long start=System.Diagnostics.Stopwatch.GetTimestamp();
                        var columnRel = new double[layout.Count]; var columnCos = new double[layout.Count];
                        e29CompareColumns = fd=>
                        {
                            for (int j=0;j<layout.Count;++j)
                            {
                                double aa=0,bb=0,ab=0,dd=0;
                                for (int k=0;k<fd[j].Length;++k)
                                { double a=fd[j][k],b=secant[j][k]; aa+=a*a;bb+=b*b;ab+=a*b;dd+=(a-b)*(a-b); }
                                columnRel[j]=Math.Sqrt(dd/Math.Max(1e-60,aa));
                                columnCos[j]=ab/Math.Max(1e-30,Math.Sqrt(aa*bb));
                            }
                        };
                        try
                        {
                            audit = true;
                            RunLm(origin,arm.method,arm.cap,"secant_audit_"+jac.Iteration,limit:1,modelOnly:true);
                            if (fixedModel==null || fixedModel==backupModel) throw new InvalidDataException("Secant replay did not build a reference model.");
                            var fd=fixedModel.jac;
                            var x=Local(origin);
                            bool LegalStep(double[] q)=>Legal(Expand(q,origin));
                            var da=Lm.LampScaledTrustProposal(fd.Gram,fd.Gradient,x,layout,LegalStep,out _);
                            var db=Lm.LampScaledTrustProposal(jac.Gram,jac.Gradient,x,layout,LegalStep,out _);
                            double ScoreProposal(double[] d, string name)
                            {
                                var to=Expand(x.Zip(d,(c,z)=>c+z).ToArray(),origin);
                                return Legal(to) ? fixedModel.fullLoss-Full(to,name,observe:false) : double.NaN;
                            }
                            double daActual=ScoreProposal(da,"secant_audit_fd_proposal"), dbActual=ScoreProposal(db,"secant_audit_secant_proposal");
                            double Relative(double[] a,double[] b)=>L2(a.Zip(b,(x1,x2)=>x1-x2))/Math.Max(1e-30,L2(a));
                            e29SecantAuditLog ??= Open("secant-fd-comparison.csv","arm,cameras,model,accepted,audit_cameras,column_relative,column_cosine,gram_relative,gradient_relative,proposal_cosine,fd_prediction,secant_prediction,fd_actual,secant_actual,theta");
                            e29SecantAuditLog.WriteLine(string.Join(",",arm.id,result.cameras,jac.Iteration,accept,result.auditCameras-mark,T(columnRel),T(columnCos),
                                F(Relative(fd.Gram.Cast<double>().ToArray(),jac.Gram.Cast<double>().ToArray())),F(Relative(fd.Gradient,jac.Gradient)),F(Cos(da,db)),
                                F(Lm.TrustPredicted(fd.Gram,fd.Gradient,da)),F(Lm.TrustPredicted(jac.Gram,jac.Gradient,db)),F(daActual),F(dbActual),T(origin)));
                        }
                        finally
                        {
                            e29AuditSeconds+=Seconds(start); e29AuditRender+=h.low.RenderSeconds-render; e29AuditReadback+=h.low.ReadbackSeconds-read;
                            e29AuditMapping+=mapSeconds+counters.Map-map; e29AuditGram+=timing.GramGradientSeconds-gram; e29AuditSolve+=timing.DampedSolveSeconds-solve;
                            audit=false; fixedModel=backupModel; segment=beforeSegment; frameAtCenter=beforeFrame; e29CompareColumns=null;
                        }
                    };
                }
            }
        }
    }
}
