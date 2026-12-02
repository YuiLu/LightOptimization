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
        [Serializable] private sealed class E33Endpoint { public string id; public double[] theta; }

        private sealed partial class E21RoomStudy
        {
            private sealed partial class E27Trial
            {
                private void E33SpotGram()
                {
                    var scale=TrustScale();
                    RunLm(sample.initial,"C3",8000,"e33_spot_blocks",limit:1,modelOnly:true);
                    var j=fixedModel?.jac??throw new InvalidDataException("Incomplete Spot block model.");
                    var gram=E30ScaleGram(j.Gram,scale);
                    using var log=Open("e33-spot-gram.csv","arm,lamp,F,axes,steps,stencils,trust_scale,block_gram,pp,pd,dd,pd_correlations,direction_norm,spectrum");
                    for(int owner=0;owner<layout.Lamps;++owner)
                    {
                        var local=Enumerable.Range(layout.Start(owner),layout.Width(owner)).ToArray();
                        var p=local.Where(i=>layout.Axis(i).IsPosition).ToArray();
                        var d=local.Where(i=>E28IsDirection(layout.Axis(i).Coordinate)).ToArray();
                        if(d.Length==0) continue;
                        double[] Block(int[] a,int[] b)=>a.SelectMany(i=>b.Select(k=>gram[i,k])).ToArray();
                        var sub=new double[local.Length,local.Length];
                        for(int i=0;i<local.Length;++i)for(int k=0;k<local.Length;++k)sub[i,k]=gram[local[i],local[k]];
                        log.WriteLine(string.Join(",",arm.id,sample.active[owner]+1,F(fixedModel.fullLoss),string.Join(";",local.Select(i=>layout.Axis(i).Coordinate)),
                            T(local.Select(i=>j.PhysicalSteps[i]).ToArray()),string.Join(";",local.Select(i=>j.Stencils[i])),T(local.Select(i=>scale[i]).ToArray()),T(Block(local,local)),
                            T(Block(p,p)),T(Block(p,d)),T(Block(d,d)),T(p.SelectMany(i=>d.Select(k=>gram[i,k]/Math.Max(1e-30,Math.Sqrt(gram[i,i]*gram[k,k])))).ToArray()),
                            T(d.Select(i=>Math.Sqrt(gram[i,i])).ToArray()),T(E28Eigen(sub).values)));
                    }
                    result.stop="spot_position_direction_blocks";
                }

                private void E33ResidualAudit()
                {
                    bool e34 = !string.IsNullOrEmpty(arm.e34Residual);
                    var pose = sample.initial;
                    var chart = Local(pose);
                    var scale = TrustScale();
                    var views = TrainingViews;
                    var mode = E27Mode(sample);
                    var gs = new double[2][];
                    var hs = new double[2][,];
                    var cols = new float[2][][];
                    var steps = new double[2][];
                    var dirs = new List<(string name, double[] u, double lmRadius)>();
                    using var models = Open("e33-joint-models.csv", "arm,method,target_mode,anchor_mode,model_images,dims,f_half,physical_steps,stencils,trust_scale,gradient_z,gram_z,view_gradients_z,view_gram_z,eigenvalues,blocked,layout");
                    for (int i=0;i<2;++i)
                    {
                        int before=result.auditCameras;
                        string method=i==0?"H1":"C3";
                        fixedModel=null;
                        RunLm(pose,method,8000,"e33_joint_"+method,limit:1,modelOnly:true);
                        if (fixedModel?.auditColumns==null) throw new InvalidDataException("Incomplete E33 fixed-state model "+method);
                        var j=fixedModel.jac;
                        gs[i]=j.Gradient.Select((v,k)=>v*scale[k]).ToArray();
                        hs[i]=E30ScaleGram(j.Gram,scale);
                        cols[i]=fixedModel.auditColumns;
                        steps[i]=j.PhysicalSteps;
                        var eigen=E28Eigen(hs[i]);
                        var proposal=Lm.LampScaledTrustProposal(j.Gram,j.Gradient,chart,layout,x=>Legal(Expand(x,pose)) &&
                            (!arm.e30WorldTrust || E30WorldAngleAllowed(pose,Expand(x,pose),.28)),out _);
                        var z=proposal.Select((x,k)=>x/scale[k]).ToArray();
                        Add(method+"_LM",z,E32Norm(z));
                        if (i==1)
                        {
                            var good=Enumerable.Range(0,scale.Length).Where(k=>eigen.values[k]>Math.Max(1e-24,1e-9*eigen.values.Last()));
                            foreach(int k in good.Take(2)) Add("C3_weak_"+k,eigen.vectors[k]);
                            for(int owner=0;owner<layout.Lamps;++owner)
                            {
                                var sub=Enumerable.Range(layout.Start(owner),layout.Width(owner)).Where(k=>layout.Axis(k).IsPosition || E28IsDirection(layout.Axis(k).Coordinate)).ToArray();
                                if(sub.Length!=5) continue;
                                var local=new double[5,5];
                                for(int a=0;a<5;++a) for(int b=0;b<5;++b) local[a,b]=hs[i][sub[a],sub[b]];
                                var ev=E28Eigen(local);
                                foreach(int k in Enumerable.Range(0,5))
                                {
                                    var u=ev.vectors[k];
                                    if(ev.values[k]<=Math.Max(1e-24,1e-9*ev.values.Last()) || u.Take(3).Sum(v=>v*v)<.01 || u.Skip(3).Sum(v=>v*v)<.01) continue;
                                    var all=new double[scale.Length];
                                    for(int a=0;a<5;++a) all[sub[a]]=u[a];
                                    Add("spot_joint_L"+(sample.active[owner]+1),all);
                                    Add("spot_position_L"+(sample.active[owner]+1),all.Select((v,a)=>layout.Axis(a).IsPosition?v:0).ToArray());
                                    Add("spot_direction_L"+(sample.active[owner]+1),all.Select((v,a)=>E28IsDirection(layout.Axis(a).Coordinate)?v:0).ToArray());
                                    break;
                                }
                                if(dirs.Any(d=>d.name.StartsWith("spot_joint",StringComparison.Ordinal))) break;
                            }
                        }
                        models.WriteLine(string.Join(",",arm.id,method,mode,i==0?"native":"Hard_anchor_Off_xyz_spot",result.auditCameras-before,scale.Length,
                            F(.5*fixedModel.fullLoss),T(steps[i]),string.Join(";",j.Stencils),T(scale),T(gs[i]),T(hs[i].Cast<double>().ToArray()),
                            string.Join("|",fixedModel.views.Select(v=>T(v.gradient.Select((x,k)=>x*scale[k]).ToArray()))),
                            string.Join("|",fixedModel.views.Select(v=>T(E30ScaleGram(v.gram,scale).Cast<double>().ToArray()))),T(eigen.values),j.Blocked,
                            string.Join(";",Enumerable.Range(0,layout.Count).Select(k=>(sample.active[layout.Owner(k)]+1)+":"+layout.Axis(k).Coordinate))));
                    }
                    var random=new System.Random(32023);
                    var axis=new double[scale.Length]; axis[random.Next(axis.Length)]=1; Add("control_axis",axis);
                    Add("control_joint",scale.Select(_=>2*random.NextDouble()-1).ToArray());
                    if (e34)
                    {
                        dirs.RemoveAll(d => !d.name.EndsWith("_LM",StringComparison.Ordinal) &&
                            !(arm.e34Residual=="spot" ? d.name.StartsWith("spot_joint",StringComparison.Ordinal) :
                              arm.e34Residual=="mixed" ? d.name=="C3_weak_"+Enumerable.Range(0,scale.Length).First(k=>E28Eigen(hs[1]).values[k]>Math.Max(1e-24,1e-9*E28Eigen(hs[1]).values.Last())) :
                              d.name=="C3_weak_1") && d.name!="control_axis" && d.name!="control_joint");
                    }
                    var center=Measure(pose,"joint_center");
                    E33SaveVector("joint-center",center);
                    var centerRep=new[]{Measure(pose,"joint_center_repeat"),Measure(pose,"joint_center_repeat")};
                    if(e34) for(int k=0;k<centerRep.Length;++k) E33SaveVector("joint-center-repeat-"+(k+1),centerRep[k]);
                    using var verification=e34?Open("e34-residual-replications.csv", "arm,direction,scale,model,view,repeat,noise_r,noise_f,du_norm,ju_norm,error_norm,du_cos,f0,fplus,fminus,pred_gain_plus,pred_gain_minus,closure_slope,closure_curv,max_pixel_error_share"):null;
                    using var log=Open("e33-joint.csv", "arm,direction,probe,model,view,scale,h,legal_plus,legal_minus,symmetric,noise_r,noise_f,center_repeat_norm,center_repeat_f,actual_sigma_plus,actual_sigma_minus,f0,fplus,fminus,du_norm,ju_norm,du_minus_ju,du_cos,rt_d,gt_u,energy_odd,rt_q,energy_even,gn_curv,actual_curv,actual_slope,closure_slope,closure_curv,err_plus,err_minus,pred_gain_plus,pred_gain_minus,actual_step_plus,actual_step_minus,trust_direction,plus_theta,minus_theta,repeat_count,unique_images");
                    using var repeats=Open("e33-joint-repeats.csv", "arm,probe,scale,sign,repeat,F,noise_r,residual_key,images,theta");
                    foreach(var (name,u,lmRadius) in dirs)
                    {
                        var delta=u.Select((v,j)=>v*scale[j]).ToArray();
                        var active=Enumerable.Range(0,delta.Length).Where(j=>Math.Abs(delta[j])>1e-14).ToArray();
                        var available=active.Where(j=>Math.Abs(steps[0][j])>0 && Math.Abs(steps[1][j])>0).ToArray();
                        double baseH=available.Length==0?double.NaN:available.Min(j=>Math.Min(Math.Abs(steps[0][j]),Math.Abs(steps[1][j]))/(Math.Abs(delta[j])*layout.Axis(j).Unit));
                        var span=new List<(string tag,double relative,double h)>();
                        if(double.IsFinite(baseH)) foreach(double m in e34 ? new[]{.5,1d,2d} : new[]{.25,.5,1d,2d}) span.Add(("fd",m,baseH*m));
                        if(!e34 && lmRadius>0) foreach(double m in new[]{.25,.5,1d}) span.Add(("lm",m,lmRadius*m));
                        var p0=Project(cols[0],delta); var p1=Project(cols[1],delta);
                        foreach(var (tag,m,step) in span) Pair(name,tag,m,step,u,delta,p0,p1);
                    }
                    foreach(var endpoint in arm.e33Endpoints??Array.Empty<E33Endpoint>())
                    {
                        if(!Legal(endpoint.theta)) throw new InvalidDataException("Archived E32 endpoint is illegal: "+endpoint.id);
                        float[] prev=null;
                        for(int j=0;j<3;++j)
                        {
                            var r=Measure(endpoint.theta,"e32_endpoint_repeat");
                            string key="e32-repro-"+endpoint.id+"-"+j;
                            E33SaveVector(key,r);
                            repeats.WriteLine(string.Join(",",arm.id,endpoint.id,0,0,j,F(ViewLoss(r).Sum()),F(prev==null?0:NormDiff(prev,r,0,r.Length)),key,views.Length,T(endpoint.theta)));
                            prev??=r;
                        }
                    }
                    result.stop="fixed_joint_residual_audit";
                    h.E27Apply(pose,sample,mode);

                    void Add(string name,double[] v,double lmRadius=0)
                    {
                        double norm=E32Norm(v);
                        if(norm>1e-14 && !dirs.Any(d=>Math.Abs(E32Dot(d.u,v)/norm)>1-1e-9 && d.lmRadius==0 && lmRadius==0))
                            dirs.Add((name,v.Select(x=>x/norm).ToArray(),lmRadius));
                    }
                    float[] Measure(double[] rig,string phase)
                    {
                        var buf=new float[main.Size]; var res=new float[buf.Length];
                        Capture(rig,mode,views,buf); double f=main.Evaluate(buf,res); Query(phase,mode,rig,views,f);
                        return res;
                    }
                    double[] Project(float[][] columns,double[] v)
                    {
                        var p=new double[main.Size];
                        for(int j=0;j<v.Length;++j) if(v[j]!=0)
                            for(int k=0;k<p.Length;++k) p[k]+=(double)columns[j][k]*v[j];
                        return p;
                    }
                    void Pair(string name,string tag,double relative,double step,double[] u,double[] direction,double[] p0,double[] p1)
                    {
                        int begin=result.auditCameras;
                        var lp=chart.Select((x,j)=>x+step*direction[j]).ToArray();
                        var lm=chart.Select((x,j)=>x-step*direction[j]).ToArray();
                        var xp=Expand(lp,pose); var xm=Expand(lm,pose);
                        bool lpOk=lp.All(v=>v>=0 && v<=1) && Legal(xp) && E30WorldAngleAllowed(pose,xp,.28);
                        bool lmOk=lm.All(v=>v>=0 && v<=1) && Legal(xm) && E30WorldAngleAllowed(pose,xm,.28);
                        if(tag=="fd" && relative==2 && (step>1 || direction.Select((v,j)=>Math.Abs(step*v/scale[j])).Max()>1)) { lpOk=false; lmOk=false; }
                        var ap=E33Realized(pose,xp,lp,scale); var am=E33Realized(pose,xm,lm,scale);
                        double sp=E32Dot(ap,u),sm=-E32Dot(am,u);
                        bool sym=lpOk && lmOk && E32Norm(ap.Select((v,j)=>v-u[j]*step).ToArray())<.001*step &&
                            E32Norm(am.Select((v,j)=>v+u[j]*step).ToArray())<.001*step;
                        var rp=lpOk?Measure(xp,"joint_plus"):null;
                        var rm=lmOk?Measure(xm,"joint_minus"):null;
                        int nRepeat=e34 || (tag=="fd" && (relative==.5 || relative==1)) ? 3 : 1;
                        var pp=Repeat(rp,xp,1); var mm=Repeat(rm,xm,-1);
                        for(int model=0;model<2;++model)
                        for(int v=-1;v<views.Length;++v)
                        {
                            int a=v<0?0:v*E23ChannelsPerView,b=v<0?center.Length:(v+1)*E23ChannelsPerView;
                            var pred=model==0?p0:p1;
                            double f0=Half(center,a,b),fp=Half(rp,a,b),fm=Half(rm,a,b);
                            double rn=centerRep.Max(x=>NormDiff(center,x,a,b));
                            double fn=centerRep.Max(x=>Math.Abs(f0-Half(x,a,b)));
                            double noiseR=Math.Max(rn,Math.Max(Noise(pp),Noise(mm)));
                            double noiseF=Math.Max(fn,Math.Max(NoiseF(pp),NoiseF(mm)));
                            double du2=0,ju2=0,de2=0,dot=0,rd=0,rj=0,rq=0,ep=0,em=0,pp2=0,mm2=0;
                            for(int i=a;i<b;++i)
                            {
                                double x=center[i],ju=pred[i]; ju2+=ju*ju; rj+=x*ju;
                                if(lpOk){double p=(double)rp[i]-x; ep+=(p-step*ju)*(p-step*ju); pp2+=p*p;}
                                if(lmOk){double m=(double)rm[i]-x; em+=(m+step*ju)*(m+step*ju); mm2+=m*m;}
                                if(sym)
                                {
                                    double du=((double)rp[i]-rm[i])/(2*step),q=((double)rp[i]+rm[i]-2*x)/(step*step);
                                    du2+=du*du; dot+=du*ju; de2+=(du-ju)*(du-ju); rd+=x*du; rq+=x*q;
                                }
                            }
                            double odd=(pp2-mm2)/(4*step),even=(pp2+mm2)/(2*step*step),slope=(fp-fm)/(2*step),curv=(fp+fm-2*f0)/(step*step);
                            string S(double x)=>sym?F(x):"";
                            log.WriteLine(string.Join(",",arm.id,name,tag,model==0?"H1":"C3",v,F(relative),F(step),Flag(lpOk),Flag(lmOk),Flag(sym),F(noiseR),F(noiseF),F(rn),F(fn),F(sp),F(sm),F(f0),F(fp),F(fm),
                                S(Math.Sqrt(du2)),F(Math.Sqrt(ju2)),S(Math.Sqrt(de2)),S(dot/Math.Max(1e-30,Math.Sqrt(du2*ju2))),S(rd),F(rj),S(odd),S(rq),S(even),F(ju2),S(curv),S(slope),S(slope-rd-odd),S(curv-rq-even),
                                lpOk?F(Math.Sqrt(ep)):"",lmOk?F(Math.Sqrt(em)):"",lpOk?F(-step*rj-.5*step*step*ju2):"",lmOk?F(step*rj-.5*step*step*ju2):"",T(ap),T(am),T(u),T(xp),T(xm),nRepeat,v<0&&model==0?result.auditCameras-begin:0));
                            if (e34 && sym) for (int k=0;k<3;++k)
                            {
                                var c=k==0?center:centerRep[k-1];
                                double fc=Half(c,a,b), fP=Half(pp[k],a,b), fM=Half(mm[k],a,b);
                                double d2=0, e2=0, product=0, rDot=0, rQuad=0, p2=0, m2=0, maxPixel=0, pixel=0, rModel=0;
                                for (int i=a;i<b;++i)
                                {
                                    double p=(double)pp[k][i]-c[i], m=(double)mm[k][i]-c[i];
                                    double d=(p-m)/(2*step), error=d-pred[i];
                                    d2+=d*d; e2+=error*error; product+=d*pred[i]; rDot+=c[i]*d; rModel+=c[i]*pred[i];
                                    rQuad+=c[i]*(p+m)/(step*step); p2+=p*p; m2+=m*m;
                                    pixel+=error*error;
                                    if((i-a)%3==2){maxPixel=Math.Max(maxPixel,pixel);pixel=0;}
                                }
                                verification.WriteLine(string.Join(",", arm.id,name,F(relative),model==0?"H1":"C3-A",v,k,F(noiseR),F(noiseF),
                                    F(Math.Sqrt(d2)),F(Math.Sqrt(ju2)),F(Math.Sqrt(e2)),F(product/Math.Max(1e-30,Math.Sqrt(d2*ju2))),F(fc),F(fP),F(fM),
                                    F(-step*rModel-.5*step*step*ju2),F(step*rModel-.5*step*step*ju2),F((fP-fM)/(2*step)-rDot-(p2-m2)/(4*step)),
                                    F((fP+fM-2*fc)/(step*step)-rQuad-(p2+m2)/(2*step*step)),F(maxPixel/Math.Max(1e-30,e2))));
                            }
                            double Noise(float[][] arr)=>arr.Length<2?0:arr.Skip(1).Max(x=>NormDiff(arr[0],x,a,b));
                            double NoiseF(float[][] arr)=>arr.Length<2?0:arr.Skip(1).Max(x=>Math.Abs(Half(arr[0],a,b)-Half(x,a,b)));
                        }
                        float[][] Repeat(float[] first,double[] rig,int sign)
                        {
                            if(first==null) return Array.Empty<float[]>();
                            var arr=new float[nRepeat][]; arr[0]=first;
                            if(nRepeat<2) return arr;
                            for(int k=0;k<nRepeat;++k)
                            {
                                if(k>0) arr[k]=Measure(rig,"joint_endpoint_repeat");
                                string key=$"joint-{name}-{tag}-{relative}-{sign}-{k}";
                                E33SaveVector(key,arr[k]);
                                repeats.WriteLine(string.Join(",",arm.id,name,F(relative),sign,k,F(ViewLoss(arr[k]).Sum()),F(NormDiff(first,arr[k],0,first.Length)),key,views.Length,T(rig)));
                            }
                            return arr;
                        }
                    }
                }

                private double[] E33Realized(double[] origin,double[] rig,double[] local,double[] scale)
                {
                    var center=Local(origin); var delta=local.Select((v,j)=>v-center[j]).ToArray();
                    for(int j=0;j<delta.Length;++j)
                    {
                        var axis=layout.Axis(j); int lamp=sample.active[layout.Owner(j)];
                        if(axis.IsPosition) delta[j]=(h.room.PositionOf(rig,lamp)-h.room.PositionOf(origin,lamp))[(int)axis.Coordinate]/axis.Unit;
                        if(E28IsDirection(axis.Coordinate))
                        {
                            int k=E28SpotIndex(sample,lamp); var a=E28Direction(origin,k);var b=E28Direction(rig,k);
                            var basis=E28Basis(a); var tangent=axis.Coordinate==Lm.TrustCoordinate.SpotTangentU?basis.u:basis.v;
                            var lat=b-Vector3.Dot(a,b)*a;
                            delta[j]=lat.sqrMagnitude<1e-16?0:E30Angle(a,b)*Vector3.Dot(lat.normalized,tangent)/axis.Unit;
                        }
                        delta[j]/=scale[j];
                    }
                    return delta;
                }
                private static double Half(float[] v,int a,int b)
                {
                    if(v==null) return double.NaN;
                    double n=0;for(int i=a;i<b;++i)n+=(double)v[i]*v[i];return .5*n;
                }
                private static double NormDiff(float[] x,float[] y,int a,int b)
                {
                    double n=0;for(int i=a;i<b;++i){double v=(double)x[i]-y[i];n+=v*v;}return Math.Sqrt(n);
                }
            }
        }
    }
}
