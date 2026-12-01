using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using UnityEngine;
using Lm = LightingMvp.ImageJacobianLm;
using Mapping = LightingMvp.NativeRenderBackend.HdrMapping;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed partial class E21RoomStudy
        {
            // Positions are sampled isotropically at the requested physical distance. The actual scene collider
            // predicate, not a box proxy, decides whether the frozen manifest receives a valid pose.
            private void E28BuildFixture(E27Case c, string dir)
            {
                if (c.e28Fixture is "e31-existing" or "e31-neutral" or "e32-point")
                {
                    E31BuildFrozenStart(c, dir);
                    return;
                }
                var original = (double[])room.Truth.Clone(); var gt = (double[])original.Clone();
                var g = new System.Random(c.e28GtSeed); var r = new System.Random(c.e28InputSeed);
                bool independent = c.e28Fixture == "independent";
                using var audit = new StreamWriter(Path.Combine(dir,"pose-sampling.csv"));
                audit.WriteLine("phase,lamp,attempt,legal,distance,x,y,z,theta");
                c.e28Rejected = new int[room.Count]; c.e28Distances = new double[room.Count];
                if (independent)
                    for (int i=0;i<room.Count;++i)
                    {
                        double distance=.18+.24*g.NextDouble();
                        if (!TryPosition(gt,i,distance,g,"gt")) { c.e28Failure="GT collider sampling failed for lamp "+(i+1); return; }
                        gt[LampDofs*i+3] += (g.NextDouble() < .5 ? -.16 : .16) / LogPowerSpan;
                    }
                var initial = (double[])gt.Clone();
                foreach (int i in c.active)
                {
                    if (c.e28Distance>0 && !TryPosition(initial,i,c.e28Distance,r,"initial"))
                    { c.e28Failure="initial collider sampling failed for lamp "+(i+1); return; }
                    c.e28Distances[i]=Vector3.Distance(room.PositionOf(initial,i),room.PositionOf(gt,i));
                    if (c.e28Distance>0 && Math.Abs(c.e28Distances[i]-c.e28Distance) > .05*c.e28Distance)
                    { c.e28Failure="physical displacement outside 5% tier"; return; }
                    if (c.e28IntensityStep>0)
                    {
                        int k=LampDofs*i+3; double x=c.e28IntensityStep/LogPowerSpan * ((i+c.e28InputSeed)%2==0 ? 1 : -1);
                        if (!(initial[k]+x>=0 && initial[k]+x<=1)) x=-x;
                        if (!(initial[k]+x>=0 && initial[k]+x<=1)) { c.e28Failure="intensity tier outside bounds"; return; }
                        initial[k]+=x;
                    }
                }
                if (!room.Contains(gt) || !room.Contains(initial)) { c.e28Failure="joint rig outside collider or bounds"; return; }
                var z=new List<double>(gt); var x0=new List<double>(initial);
                string[] colors = c.e28Colors != null && c.e28Colors.Length>0 ? c.e28Colors : Enumerable.Repeat(c.mode,room.Count).ToArray();
                for(int i=0;i<room.Count;++i)
                {
                    bool active = c.active.Contains(i);
                    double sign=(i+c.e28InputSeed)%2==0 ? 1:-1;
                    if(colors[i]=="white")
                    {
                        double m=independent?135+100*g.NextDouble():175+15*(i%3); z.Add((m-MinMired)/MiredSpan);
                        double init=active ? (independent && c.e28Overlap==1 ? 1e6/6500 : m + sign*c.e28ColorStep) : m;
                        x0.Add((init-MinMired)/MiredSpan);
                    }
                    if(colors[i]=="colored")
                    {
                        var a=(independent?.9:.5)*(2*g.NextDouble()-1); var b=(independent?.9:.5)*(2*g.NextDouble()-1);
                        z.Add((a+3)/6); z.Add((b+3)/6);
                        double u=active ? (independent && c.e28Overlap==1 ? 0 : a+sign*c.e28ColorStep) : a;
                        double v=active ? (independent && c.e28Overlap==1 ? 0 : b-sign*c.e28ColorStep) : b;
                        x0.Add((u+3)/6); x0.Add((v+3)/6);
                    }
                }
                if(c.e28Spots!=null)
                    foreach(int i in c.e28Spots)
                    {
                        int k=Array.IndexOf(c.e28Spots,i);
                        var p=room.PositionOf(gt,i); var center=room.PositionOf(original,0);
                        var look = new Vector3(-.20f + (c.e28Overlap==2 ? (k%2==0 ? 1.8f : -1.8f) : .4f*(k%2)), .12f, c.e28Overlap==2? .7f*(k%2):-.25f);
                        // Room and Complex share a world-space interior centered near the origin.
                        if(independent) look=Vector3.Lerp(center,p,.24f) + Vector3.down*.45f;
                        var d=(look-p).normalized;
                        if (d.sqrMagnitude<.99f) { c.e28Failure="degenerate spot axis"; return; }
                        var phi=2*Math.PI*r.NextDouble(); var d0=c.active.Contains(i) ? E28Rotate(d,c.e28PerturbDegrees*Math.Cos(phi),c.e28PerturbDegrees*Math.Sin(phi)) : d;
                        double outer=c.e28Overlap==2 ? 42:76, inner=outer*.53;
                        bool moveOuter = c.e28Axes[i].Contains("o"), moveInner=c.e28Axes[i].Contains("n");
                        z.AddRange(new double[]{d.x,d.y,d.z,(outer-20)/80,inner/98});
                        x0.AddRange(new double[]{d0.x,d0.y,d0.z,(outer-20+(moveOuter? (c.e28Overlap==2?9:-11):0))/80,
                            (inner+(moveInner? (c.e28Overlap==2?-7:8):0))/98});
                    }
                c.truth=z.ToArray(); c.initial=x0.ToArray();
                if(!c.initial.Take(gt.Length+colors.Sum(E28ColorWidth)).All(t=>t>=0&&t<=1) ||
                    !c.truth.Take(gt.Length+colors.Sum(E28ColorWidth)).All(t=>t>=0&&t<=1)) c.e28Failure="color or base outside bounds";

                bool TryPosition(double[] rig,int lamp,double step,System.Random rng,string phase)
                {
                    int j=LampDofs*lamp; var start=rig.Skip(j).Take(3).ToArray();
                    var p0=room.PositionOf(rig,lamp);
                    for(int a=0;a<1024;++a)
                    {
                        double dy=2*rng.NextDouble()-1, phi=2*Math.PI*rng.NextDouble(), rs=Math.Sqrt(1-dy*dy);
                        rig[j]=start[0]+step*rs*Math.Cos(phi)/units[0]; rig[j+1]=start[1]+step*dy/units[1]; rig[j+2]=start[2]+step*rs*Math.Sin(phi)/units[2];
                        bool ok=room.Contains(rig); var p=room.PositionOf(rig,lamp);
                        audit.WriteLine(string.Join(",",phase,lamp+1,a,Flag(ok),F(Vector3.Distance(p,p0)),F(p.x),F(p.y),F(p.z),Series(rig)));
                        if(ok) return true;
                        ++c.e28Rejected[lamp];
                    }
                    Array.Copy(start,0,rig,j,3); return false;
                }
            }
            private void E28Visibility(E27Case c,string dir)
            {
                using var csv=new StreamWriter(Path.Combine(dir,"visible-contribution.csv"));
                csv.WriteLine("lamp,view,raw_nrmse,cameras");
                E27Apply(c.truth,c,E27Mode(c)); var baseline=E27Views.Select(low.Capture).ToArray(); int count=3;
                for(int i=0;i<lights.Length;++i)
                {
                    var l=lights[i]; l.enabled=false;
                    try { foreach(int v in E27Views) { var p=low.Capture(v); csv.WriteLine(string.Join(",",i+1,v,F(Math.Sqrt(NativeRenderBackend.Compare(p,baseline[v]))),++count)); } }
                    finally { l.enabled=true; }
                }
            }

            private sealed partial class E27Trial
            {
                private void E28SpotAudit()
                {
                    var pose=sample.initial; var x0=Local(pose);
                    using var api=Open("spot-api.csv","arm,state,lamp,view,type,axis,outer,inner,range,bias,normal_bias,inspector_intensity,effective_intensity,visible_color,atlas_w,atlas_h,lamp_faces,direction_error,pass");
                    bool passed=true;
                    foreach(var (name,rig) in new[]{("initial",pose),("truth",sample.truth)})
                    {
                        h.E27Apply(rig,sample,E27Mode(sample));
                        using var observer=new E23AtlasObserver(h.lights, true);
                        for(int v=0;v<3;++v)
                        {
                            var state=observer.Observe(()=>h.low.Capture(v)); ++result.auditCameras;
                            foreach(int i in sample.e28Spots)
                            {
                                var l=h.lights[i]; int j=E28SpotIndex(sample,i); var d=E28Direction(rig,j);
                                double error=Math.Atan2(Vector3.Cross(l.transform.forward,d).magnitude,Vector3.Dot(l.transform.forward,d))*180/Math.PI;
                                var rgb=state.finalColors[i];
                                bool ok=l.type==LightType.Spot && error<.001 && Math.Abs(l.spotAngle-E28Outer(rig[j+3]))<.001 && Math.Abs(l.innerSpotAngle-E28Inner(rig[j+4]))<.001;
                                if(sample.e28Colors[i]=="colored" && !float.IsNaN(rgb.r))
                                {
                                    int k=E28ColorIndex(sample,i); var expected=E27Chroma(6*rig[k]-3,6*rig[k+1]-3)*(float)h.room.PowerOf(rig,i);
                                    ok&=(expected-new Vector3(rgb.r,rgb.g,rgb.b)).magnitude/Math.Max(1e-20,expected.magnitude)<=1e-4;
                                }
                                passed&=ok;
                                var ax=l.transform.forward;
                                api.WriteLine(string.Join(",",arm.id,name,i+1,v,l.type,T(new double[]{ax.x,ax.y,ax.z}),F(l.spotAngle),F(l.innerSpotAngle),F(l.range),F(l.shadowBias),F(l.shadowNormalBias),F(l.intensity),F(h.room.PowerOf(rig,i)),T(new double[]{rgb.r,rgb.g,rgb.b}),state.width,state.height,state.faces.Count(f=>f.lamp==i+1),F(error),Flag(ok)));
                            }
                        }
                    }
                    using var geometry=Open("spot-chart-audit.csv","arm,pole,delta_u_deg,delta_v_deg,unit_error,angular_error,orthogonality,pass");
                    foreach (var (pole,axis0) in new[]{("up",Vector3.up),("down",Vector3.down),("right",Vector3.right),("forward",Vector3.forward)})
                    foreach (var (a0,b0) in new[]{(1d,0d),(0d,-3d),(15d,20d)})
                    {
                        var chart=E28Basis(axis0); var d=E28Rotate(axis0,a0,b0);
                        double unit=Math.Abs(d.magnitude-1), angle=Math.Atan2(Vector3.Cross(d,axis0).magnitude,Vector3.Dot(d,axis0))*180/Math.PI;
                        double e=Math.Abs(angle-Math.Sqrt(a0*a0+b0*b0)), dot=Math.Max(Math.Abs(Vector3.Dot(chart.u,chart.v)),Math.Max(Math.Abs(Vector3.Dot(axis0,chart.u)),Math.Abs(Vector3.Dot(axis0,chart.v))));
                        bool ok=unit<1e-6 && e<1e-4 && dot<1e-6; passed &= ok;
                        geometry.WriteLine(string.Join(",",arm.id,pole,F(a0),F(b0),F(unit),F(e),F(dot),Flag(ok)));
                    }
                    using var spectra=Open("spot-gram-spectra.csv","arm,model,fd_deg,subspace,dimension,rank,eigenvalues");
                    using var acceptance=Open("spot-gpu-acceptance.csv","arm,initial_f,cpu_f,gpu_f,cpu_prediction,gpu_prediction,cpu_ratio,gpu_ratio,cpu_accept,gpu_accept");
                    using var cols=Open("spot-jacobian.csv","arm,model,axis,lamp,fd_requested,fd_actual,l2,cos_1deg_hard,orthogonal_remaining,predicted,actual,physical_step,rank,eigenvalues,axis_at_center,basis_u,basis_v");
                    using var parity=Open("gpu-parity.csv","arm,input,dimension,views,stencil,axis,what,relative_l2,absolute_l2,step_cos,pass");
                    var sh=E27Mode(sample);var hard=new float[main.Size];var off=new float[main.Size]; var buf=new float[main.Size];
                    Capture(pose,sh,E27Views,hard);Query("audit_hard",sh,pose,E27Views);
                    Capture(pose,LightShadows.None,E27Views,off);Query("audit_off",LightShadows.None,pose,E27Views);
                    var gtOff=new float[main.Size]; Capture(sample.truth,LightShadows.None,E27Views,gtOff); Query("audit_off_gt",LightShadows.None,sample.truth,E27Views);
                    var offFit=new E23FrameObjective(gtOff,Mapping.SignedLog,E25Scale(gtOff));
                    var offResidual=new float[main.Size]; double offBaseline=offFit.Evaluate(off,offResidual);
                    var hardMapped=hard.Select(main.Transform).ToArray();
                    using var pixels=arm.e29GpuPixels ? new BinaryWriter(new System.IO.Compression.GZipStream(
                        new FileStream(Path.Combine(dir,"parity-pixels-v1.gz"),FileMode.Create),System.IO.Compression.CompressionLevel.Fastest)) : null;
                    using var errors=arm.e29GpuPixels ? Open("gpu-column-errors.csv","arm,axis,stencil,encoded_step,physical_step,cpu_l2,gpu_l2,absolute_l2,relative_l2,cosine,rmse_by_view,max_by_view,p95_abs_by_view") : null;
                    if(pixels!=null)
                    {
                        pixels.Write("e29-parity-v1"); pixels.Write(target.hash); pixels.Write(main.Size);
                        pixels.Write(target.scale); foreach(var w in main.weights) pixels.Write(w);
                        foreach(var v in hard) pixels.Write(v); foreach(var v in off) pixels.Write(v);
                    }
                    var resid=new float[main.Size];double f0=main.Evaluate(hard,resid);
                    var reference = new float[layout.Count][];
                    foreach(var (mode,hdeg) in new[]{("hard",1),("hard",3),("anchored",1),("anchored",3),("off",1),("off",3)})
                    {
                        var values=new float[layout.Count][];var dev=new float[layout.Count][];var steps=new double[layout.Count];
                        using var gpu = mode=="anchored" && hdeg==1 ? new E25GpuColumns(main, arm.e30StableNumeric) : null;
                        var a=new float[main.Size];var b=new float[main.Size];gpu?.Anchor(hard,off);
                        for(int j=0;j<layout.Count;++j)
                        {
                            var axis=layout.Axis(j); bool angular=E28IsDirection(axis.Coordinate); int owner=layout.Owner(j);
                            double hstep=(angular?hdeg:axis.Step)/axis.Unit; var xp=(double[])x0.Clone(); var xm=(double[])x0.Clone();
                            for(int t=0;t<8;++t,hstep*=.5)
                            {
                                xp[j]=x0[j]+hstep;xm[j]=x0[j]-hstep;
                                if(xp[j]<=1 && xm[j]>=0 && Legal(Expand(xp,pose)) && Legal(Expand(xm,pose))) break;
                            }
                            bool ok=xp[j]<=1 && xm[j]>=0 && Legal(Expand(xp,pose)) && Legal(Expand(xm,pose));
                            values[j]=new float[main.Size]; dev[j]=values[j]; if(!ok) continue;
                            steps[j]=hstep*axis.Unit;
                            bool anchor=mode=="anchored"&&(axis.IsPosition||angular||axis.Coordinate is Lm.TrustCoordinate.InnerAngle or Lm.TrustCoordinate.OuterAngle);
                            var useShadow=anchor||mode=="off"?LightShadows.None:sh;
                            var pa=Expand(xp,pose);var pb=Expand(xm,pose);
                            Capture(pa,useShadow,E27Views,a);Query("spot_audit_plus",useShadow,pa,E27Views,axis:j,step:steps[j]);
                            Capture(pb,useShadow,E27Views,b);Query("spot_audit_minus",useShadow,pb,E27Views,axis:j,step:-steps[j]);
                            if(anchor)
                            {
                                E30ParityHost(main,hard,hardMapped,off,a,b,hstep,3,values[j]);
                                if(gpu!=null)
                                {
                                    dev[j]=new float[main.Size]; gpu.Position(a,b,null,owner,hstep,3,dev[j]);
                                    if(pixels!=null)
                                    {
                                        pixels.Write(j); pixels.Write(3); pixels.Write(hstep); pixels.Write(steps[j]);
                                        foreach(var q in a) pixels.Write(q); foreach(var q in b) pixels.Write(q);
                                        double cc=0,gg=0,dd=0,cg=0;
                                        var rmse=new double[3]; var max=new double[3]; var p95=new double[3];
                                        for(int v=0;v<3;++v)
                                        {
                                            var err=new float[E23ChannelsPerView]; double sum=0;
                                            for(int m=0;m<err.Length;++m)
                                            {
                                                int k=v*err.Length+m; double x=values[j][k],y=dev[j][k],e=x-y;
                                                cc+=x*x; gg+=y*y; cg+=x*y; dd+=e*e;
                                                sum+=e*e; err[m]=(float)Math.Abs(e);
                                            }
                                            Array.Sort(err); rmse[v]=Math.Sqrt(sum/err.Length); max[v]=err[err.Length-1]; p95[v]=err[(int)(.95*(err.Length-1))];
                                        }
                                        errors.WriteLine(string.Join(",",arm.id,j,3,F(hstep),F(steps[j]),F(Math.Sqrt(cc)),F(Math.Sqrt(gg)),F(Math.Sqrt(dd)),
                                            F(Math.Sqrt(dd/Math.Max(1e-60,cc))),F(cg/Math.Max(1e-30,Math.Sqrt(cc*gg))),T(rmse),T(max),T(p95)));
                                    }
                                }
                            }
                            else
                            {
                                var obj=mode=="off"?offFit:main;
                                for(int k=0;k<main.Size;++k) values[j][k]=(float)((obj.Transform(a[k])-obj.Transform(b[k]))*obj.weights[k/E23ChannelsPerView]/(2*hstep));
                            }
                            if(mode=="hard"&&hdeg==1) reference[j]=values[j];
                        }
                        if(gpu!=null) passed&=CompareGpuNormal(parity,"spot_same_pixels",3,3,values,dev,resid,x0,layout,x=>Legal(Expand(x,pose)));
                        var (gram,gradient)=E25Normal(values,mode=="off"?offResidual:resid,0,resid.Length);
                        var eigen=E28Eigen(gram);int rank=eigen.values.Count(x=>x>eigen.values.Last()*1e-9);
                        var prior=Enumerable.Range(0,layout.Count).Where(j=>layout.Axis(j).IsPosition||layout.Axis(j).IsIntensity).ToArray();
                        foreach (var (space,subset) in new[]{("xyz_log_intensity",prior),
                            ("xyz_log_intensity_direction",Enumerable.Range(0,layout.Count).Where(j=>prior.Contains(j)||E28IsDirection(layout.Axis(j).Coordinate)).ToArray()),
                            ("full",Enumerable.Range(0,layout.Count).ToArray())})
                        {
                            if (subset.Length==0) continue;
                            var g=new double[subset.Length,subset.Length];
                            for(int j=0;j<subset.Length;++j) for(int k=0;k<subset.Length;++k) g[j,k]=gram[subset[j],subset[k]];
                            var ev=E28Eigen(g).values;
                            spectra.WriteLine(string.Join(",",arm.id,mode,hdeg,space,subset.Length,ev.Count(x=>x>ev.Last()*1e-9),T(ev)));
                        }
                        var step=Lm.LampScaledTrustProposal(gram,gradient,x0,layout,x=>Legal(Expand(x,pose)),out _);
                        var candidate=Expand(x0.Zip(step,(x,dx)=>x+dx).ToArray(),pose);
                        double pred=Lm.TrustPredicted(gram,gradient,step), actual=double.NaN;
                        if (Legal(candidate))
                        {
                            if (mode=="off") { Capture(candidate,LightShadows.None,E27Views,buf); actual=offBaseline-offFit.Evaluate(buf); Query("audit_off_proposal",LightShadows.None,candidate,E27Views); }
                            else actual=f0-Full(candidate,"audit_proposal",observe:false);
                        }
                        if (gpu!=null)
                        {
                            var (g,grad)=E25Normal(dev,resid,0,resid.Length);
                            var gd=Lm.LampScaledTrustProposal(g,grad,x0,layout,x=>Legal(Expand(x,pose)),out _);
                            var move=Expand(x0.Zip(gd,(x,s)=>x+s).ToArray(),pose);
                            double fg=Legal(move)?Full(move,"gpu_audit_proposal",observe:false):double.NaN;
                            double gp=Lm.TrustPredicted(g,grad,gd), cr=pred>0?actual/pred:double.NaN, gr=gp>0?(f0-fg)/gp:double.NaN;
                            double minimum=Math.Max(1e-14,1e-9*f0);bool ct=actual>minimum && cr>=.02, gt=f0-fg>minimum && gr>=.02;
                            acceptance.WriteLine(string.Join(",",arm.id,F(f0),F(f0-actual),F(fg),F(pred),F(gp),F(cr),F(gr),Flag(ct),Flag(gt)));
                            if (arm.e31Damping == "B2")
                                passed &= E31DampingNumeric(pose, f0, gram, gradient, g, grad);
                        }
                        for(int j=0;j<layout.Count;++j)
                        {
                            var d=E28Direction(pose,E28SpotIndex(sample,sample.active[layout.Owner(j)])); var basis=E28Basis(d);
                            double norm=E21Dot(values[j],values[j],0,main.Size);double remainder=norm;
                            if(!prior.Contains(j)&&prior.Length>0)
                            {
                                double[,] g=new double[prior.Length,prior.Length];var y=prior.Select(i=>gram[i,j]).ToArray();
                                for(int p=0;p<prior.Length;++p) for(int q=0;q<prior.Length;++q) g[p,q]=gram[prior[p],prior[q]];
                                var ev=E28Eigen(g); for(int p=0;p<prior.Length;++p) if(ev.values[p]>ev.values.Last()*1e-9) remainder-=Math.Pow(Dot(ev.vectors[p],y),2)/ev.values[p];
                            }
                            double cosine=reference[j]==null?double.NaN:E21Dot(reference[j],values[j],0,main.Size)/Math.Max(1e-30,Math.Sqrt(norm*E21Dot(reference[j],reference[j],0,main.Size)));
                            cols.WriteLine(string.Join(",",arm.id,mode,layout.Axis(j).Coordinate,sample.active[layout.Owner(j)]+1,hdeg,F(steps[j]),F(Math.Sqrt(norm)),F(cosine),F(Math.Sqrt(Math.Max(0,remainder)/Math.Max(1e-30,norm))),F(pred),F(actual),F(step[j]*layout.Axis(j).Unit),rank,T(eigen.values),V(d),V(basis.u),V(basis.v)));
                        }
                    }
                    result.stop="spot_api_and_jacobian";result.legal=Legal(pose);result.pass=passed&&result.legal;
                    if(!result.pass){result.status="failed";result.reason="native Spot API or GPU parity check failed";}
                    static string V(Vector3 v)=>T(new double[]{v.x,v.y,v.z});
                }
            }
        }
    }
}
