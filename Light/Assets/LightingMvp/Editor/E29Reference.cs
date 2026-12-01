using System;
using System.IO;
using System.Linq;
using UnityEngine;
using Frame = LightingMvp.NativeRenderBackend.Frame;
using Mapping = LightingMvp.NativeRenderBackend.HdrMapping;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed partial class E21RoomStudy
        {
            private static float E29Linear(float x, int channel, string map) => map switch
            {
                "ev+0.5" => x*Mathf.Sqrt(2), "ev-0.5" => x/Mathf.Sqrt(2),
                "wb" => x*(channel==0?1.05f:channel==2?.95f:1),
                _ => x
            };
            private static float E29Display(float x, string map)
            {
                if (map!="display-clip") return E28Display(x);
                x=Mathf.Clamp01(x);
                return x<=.0031308f ? 12.92f*x : 1.055f*Mathf.Pow(x,1/2.4f)-.055f;
            }
            private static E23FrameObjective E29Objective(float[] packed, double scale, E27Case c)
            {
                if (c.e28Transform=="display")
                    return new E23FrameObjective(packed,Mapping.SignedLog,scale,x=>E29Display(x,c.e29RenderMap));
                if (!string.IsNullOrEmpty(c.e29RenderMap))
                    return new E23FrameObjective(packed,Mapping.SignedLog,scale,customRgb:(x,i)=>NativeRenderBackend.Map(E29Linear(x,i%3,c.e29RenderMap),Mapping.SignedLog,scale));
                return new E23FrameObjective(packed,Mapping.SignedLog,scale);
            }
            private static double[] E29FrameMetrics(Frame frame, Frame target, double scale, E27Case c)
            {
                if (string.IsNullOrEmpty(c.e29RenderMap) || c.e29RenderMap=="display") return E28Scores(frame,target,scale,c.e28Transform);
                if (c.e29RenderMap!="display-clip") return E25FrameScores(E28TransformTarget(frame,c.e29RenderMap),target,scale);
                var pixels=Enumerable.Range(0,frame.PixelCount).Select(i=>
                {
                    var p=frame.Pixel(i); return new Color(E29Display(p.r,c.e29RenderMap),E29Display(p.g,c.e29RenderMap),E29Display(p.b,c.e29RenderMap),1);
                }).ToArray();
                return new[]{double.NaN,double.NaN,Math.Sqrt(NativeRenderBackend.Compare(Frame.FromPixels(pixels),target))};
            }

            private sealed partial class E27Trial
            {
                private void E29ReplayTarget()
                {
                    if (!Legal(sample.truth)) throw new InvalidDataException("GT is not a legal native endpoint.");
                    using var csv = Open("gt-replay.csv","arm,resolution,view,role,raw_nrmse,log_nrmse,display_nrmse,repeated_raw_nrmse");
                    using var hashes = arm.e30GtHashes ? Open("gt-replay-hashes.csv",
                        "arm,resolution,view,role,target_sha256,replay_sha256,repeat_sha256,target_bitwise,repeat_bitwise") : null;
                    h.E27Apply(sample.truth,sample,E27Mode(sample));
                    using(var lamps=Open("native-lights.csv","arm,lamp,name,type,shadow,world_xyz,world_forward,color_rgba,temperature,use_temperature,inspector_intensity,effective_intensity,range,inner,outer,bias,normal_bias"))
                    {
                        string V(Vector3 v)=>T(new double[]{v.x,v.y,v.z});
                        for(int l=0;l<h.lights.Length;++l)
                        {
                            var v=h.lights[l]; var c=v.color;
                            lamps.WriteLine(string.Join(",",arm.id,l+1,v.name.Replace(',', ' '),v.type,v.shadows,V(v.transform.position),V(v.transform.forward),
                                T(new double[]{c.r,c.g,c.b,c.a}),F(v.colorTemperature),Flag(v.useColorTemperature),F(v.intensity),F(h.room.PowerOf(sample.truth,l)),
                                F(v.range),F(v.innerSpotAngle),F(v.spotAngle),F(v.shadowBias),F(v.shadowNormalBias)));
                        }
                    }
                    using var cameras=Open("camera-matrices.csv","arm,width,height,view,role,near,far,vfov,world_to_camera_row_major,projection_row_major,gpu_projection_row_major");
                    string Matrix(Matrix4x4 m)=>T(Enumerable.Range(0,16).Select(i=>(double)m[i/4,i%4]).ToArray());
                    for(int type=0;type<2;++type)
                    {
                        var frames=type==0?target.low:target.high;
                        var renderer=type==0?h.low:h.high;
                        for(int v=0;v<frames.Length;++v)
                        {
                            var first=renderer.Capture(v); var second=renderer.Capture(v); result.auditCameras+=2;
                            var geometry=renderer.CaptureCameraGeometry(v);
                            var projection=geometry.projection;
                            cameras.WriteLine(string.Join(",",arm.id,type==0?448:896,type==0?256:512,v,type==0?"train":v<3?"same_view":"held",
                                F(geometry.near),F(geometry.far),F(geometry.verticalFov),Matrix(geometry.view),Matrix(projection),Matrix(GL.GetGPUProjectionMatrix(projection,true))));
                            var x=E28TransformTarget(first,sample.e28Transform);
                            if (hashes != null)
                            {
                                string frozen = E30FrameHash(frames[v]), actual = E30FrameHash(x);
                                string repeated = E30FrameHash(E28TransformTarget(second,sample.e28Transform));
                                hashes.WriteLine(string.Join(",",arm.id,type==0?448:896,v,type==0?"train":v<3?"same_view":"held",
                                    frozen,actual,repeated,Flag(frozen==actual),Flag(actual==repeated)));
                            }
                            double[] m = sample.e28Transform=="display"
                                ? new[]{double.NaN,double.NaN,Math.Sqrt(NativeRenderBackend.Compare(x,frames[v]))}
                                : E25FrameScores(x,frames[v],target.scale);
                            csv.WriteLine(string.Join(",",arm.id,type==0?448:896,v,type==0?"train":v<3?"same_view":"held",
                                F(m[0]),F(m[1]),F(m[2]),F(Math.Sqrt(NativeRenderBackend.Compare(first,second)))));
                        }
                    }
                    result.stop="target_replay_audit";
                }

                private void E29Gauge()
                {
                    using var table=Open("reference-gauge.csv","arm,kind,ev,legal,native_f,compensated_f,theta,audit_cameras");
                    var rgb=new float[main.Size];
                    foreach(double ev in new[]{-1d,-.5,0,.5,1d})
                    {
                        var rig=(double[])sample.truth.Clone();
                        // Every power axis shares the encoded log-intensity range.
                        foreach(int l in sample.active)
                        {
                            double p=rig[4*l+3]; var q=(double[])rig.Clone(); q[4*l+3]=p+.001;
                            double unit=Math.Log(h.room.PowerOf(q,l)/h.room.PowerOf(rig,l))/.001;
                            rig[4*l+3]+=ev*Math.Log(2)/unit;
                        }
                        Gauge("exposure",ev,rig,(x,k)=>x*(float)Math.Pow(2,-ev));
                    }
                    if(sample.mode=="colored")
                    {
                        var rig=(double[])sample.truth.Clone();
                        foreach(int l in sample.active)
                        {
                            var chroma=E27Chroma(6*rig[28+2*l]-3,6*rig[28+2*l+1]-3);
                            double factor=.2126*chroma.x*1.05+.7152*chroma.y+.0722*chroma.z*.95;
                            var q=(double[])rig.Clone(); q[4*l+3]+=.001;
                            double unit=Math.Log(h.room.PowerOf(q,l)/h.room.PowerOf(rig,l))/.001;
                            rig[4*l+3]+=Math.Log(factor)/unit;
                            rig[28+2*l]+=Math.Log(1.05)/6; rig[28+2*l+1]+=Math.Log(.95)/6;
                        }
                        Gauge("white_balance",0,rig,(x,k)=>x/(k%3==0?1.05f:k%3==2?.95f:1));
                    }
                    result.stop="reference_gauge_audit";
                    void Gauge(string kind,double ev,double[] rig, Func<float,int,float> compensate)
                    {
                        bool ok=Legal(rig);double uncalibrated=double.NaN, calibrated=double.NaN;
                        if(ok)
                        {
                            Capture(rig,E27Mode(sample),E27Views,rgb); uncalibrated=main.Evaluate(rgb);
                            Query("gauge_"+kind,E27Mode(sample),rig,E27Views,uncalibrated);
                            for(int k=0;k<rgb.Length;++k) rgb[k]=compensate(rgb[k],k);
                            calibrated=main.Evaluate(rgb);
                        }
                        table.WriteLine(string.Join(",",arm.id,kind,F(ev),Flag(ok),F(uncalibrated),F(calibrated),T(rig),result.auditCameras));
                    }
                }
            }
        }
    }
}
