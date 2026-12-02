using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using UnityEngine;
using UnityEngine.Rendering;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed partial class E21RoomStudy
        {
            // A single matte receiver; keep the calibrated Room camera, coordinate map and
            // strict collider domain. No authored mesh participates in the render of this fixture.
            private IDisposable E33SimpleScope(E27Case sample) => sample.e33Simple ? new E33MatteReceiver() : null;

            private sealed class E33MatteReceiver : IDisposable
            {
                private readonly Renderer[] hidden;
                private readonly GameObject receiver;
                private readonly Material material;
                public E33MatteReceiver()
                {
                    var shader = Shader.Find("Universal Render Pipeline/Lit");
                    if (!shader) throw new InvalidOperationException("Missing native URP Lit shader.");
                    hidden = UnityEngine.Object.FindObjectsOfType<Renderer>().Where(r => r.enabled).ToArray();
                    foreach (var r in hidden) r.enabled = false;
                    receiver = GameObject.CreatePrimitive(PrimitiveType.Plane);
                    receiver.name = "E33 independent matte receiver";
                    receiver.transform.position = new Vector3(0, .055f, 0);
                    receiver.transform.localScale = new Vector3(.72f, 1, .72f);
                    UnityEngine.Object.DestroyImmediate(receiver.GetComponent<Collider>());
                    material = new Material(shader);
                    material.SetColor("_BaseColor", new Color(.58f, .58f, .58f));
                    material.SetFloat("_Metallic", 0);
                    material.SetFloat("_Smoothness", 0);
                    material.SetFloat("_SpecularHighlights", 0);
                    material.SetFloat("_EnvironmentReflections", 0);
                    material.EnableKeyword("_SPECULARHIGHLIGHTS_OFF");
                    material.EnableKeyword("_ENVIRONMENTREFLECTIONS_OFF");
                    receiver.GetComponent<Renderer>().sharedMaterial = material;
                    receiver.GetComponent<Renderer>().shadowCastingMode = ShadowCastingMode.Off;
                }
                public void Dispose()
                {
                    UnityEngine.Object.DestroyImmediate(receiver);
                    UnityEngine.Object.DestroyImmediate(material);
                    foreach (var r in hidden) if (r) r.enabled = true;
                }
            }

            private sealed partial class E27Trial
            {
                private void E33SaveVector(string name, float[] vector)
                {
                    var bytes = new byte[vector.Length * sizeof(float)];
                    Buffer.BlockCopy(vector, 0, bytes, 0, bytes.Length);
                    using var zip = new GZipStream(File.Create(Path.Combine(dir, name + ".f32.gz")), System.IO.Compression.CompressionLevel.Fastest);
                    zip.Write(bytes, 0, bytes.Length);
                }

                private void E33SpotScan()
                {
                    var pose = sample.initial;
                    int lamp = arm.e33Lamp, k = E28SpotIndex(sample, lamp);
                    if (sample.e28Spots?.Contains(lamp) != true) throw new InvalidDataException("E33 direction scan requires a Spot.");
                    var d = E28Direction(pose, k).normalized;
                    var basis = E28Basis(d);
                    var views = TrainingViews;
                    var mode = E27Mode(sample);
                    var obj = arm.e32SingleView ? E32Primary() : main;
                    double outer = E28Outer(pose[k + 3]), inner = E28Inner(pose[k + 4]);
                    var radii = new[] { .1, .25, .5, 1, 2, 5, 10 }.Concat(new[]{ .025,.05,.1,.2 }
                        .SelectMany(s => new[] { s * outer * .5, s * Math.Max(1, (outer - inner) * .5) })
                        .Select(x => Math.Max(.1, Math.Min(5, x)))).Select(x => Math.Round(x, 8)).Distinct().OrderBy(x => x);
                    using var log = Open("e33-scan.csv", "arm,lamp,mode,kind,sector,u_deg,v_deg,repeat,legal,actual_deg,F,per_view_F,residual,rendered_images,forward_x,forward_y,forward_z,quaternion_x,quaternion_y,quaternion_z,quaternion_w,theta");
                    using var config = Open("e33-spot-config.csv", "arm,lamp,outer_deg,inner_deg,scale,basis_u,basis_v,axis,views");
                    config.WriteLine(string.Join(",", arm.id, lamp+1, F(outer), F(inner), F(obj.scale), V(basis.u), V(basis.v), V(d), string.Join(";", views)));
                    int serial = 0;
                    if (!arm.e33Finite)
                    {
                        for (int r = 0; r < 3; ++r) Eval("center", 0, 0, 0, r);
                        Eval("lamp_off", 0, 0, 0, 0, true);
                        var axes = new[] {(1d,0d),(0d,1d),(Math.Sqrt(.5),Math.Sqrt(.5))};
                        foreach (double a in radii)
                            for (int s = 0; s < axes.Length; ++s)
                                foreach (int sign in new[] {-1,1})
                                    for (int r = 0; r < ((a == .1 || a == 1 || a == 5) ? 3 : 1); ++r)
                                        Eval("axis", s, sign*a*axes[s].Item1, sign*a*axes[s].Item2, r);
                        if (arm.e33Grid)
                            for (int u = -4; u <= 4; ++u)
                                for (int v = -4; v <= 4; ++v) Eval("grid", 0, 2.5*u, 2.5*v, 0);
                    }
                    else
                    {
                        for (int r = 0; r < 3; ++r) Eval("center", 0, 0, 0, r);
                        foreach (double r in new[]{ outer*.25, outer*.5 })
                            for (int j=0; j<8; ++j) Eval("finite_angle", j, r*Math.Cos(j*Math.PI/4), r*Math.Sin(j*Math.PI/4), 0);
                        // Cost-matched deterministic directions in the full physical L0 layout.
                        var random = new System.Random(33239);
                        var scale = TrustScale();
                        var center = Local(pose);
                        for (int j=0; j<16; ++j)
                        {
                            var dir = scale.Select(_ => 2*random.NextDouble()-1).ToArray();
                            double norm = E32Norm(dir);
                            var rig = Expand(center.Select((x,i) => x + .5*scale[i]*dir[i]/norm).ToArray(), pose);
                            Eval("joint_control", j, 0, 0, 0, explicitRig:rig);
                        }
                    }
                    result.stop = arm.e33Finite ? "fixed_cost_finite_angle" : "fixed_angle_scan";
                    h.E27Apply(pose, sample, mode);

                    string V(Vector3 v) => T(new double[]{v.x,v.y,v.z});
                    void Eval(string kind, int sector, double u, double v, int repeat, bool lampOff = false, double[] explicitRig = null)
                    {
                        var rig = explicitRig ?? (double[])pose.Clone();
                        if (explicitRig == null && (u != 0 || v != 0))
                        {
                            var axis = E28Rotate(d, u, v);
                            rig[k] = axis.x; rig[k+1] = axis.y; rig[k+2] = axis.z;
                        }
                        if (!Legal(rig))
                        {
                            log.WriteLine(string.Join(",", arm.id,lamp+1,mode,kind,sector,F(u),F(v),repeat,0,"","","","",0,"","","","","","","",T(rig)));
                            return;
                        }
                        var rgb = new float[obj.Size]; var residual = new float[obj.Size];
                        if (lampOff)
                        {
                            h.E27Apply(rig, sample, mode);
                            h.lights[lamp].enabled = false;
                            for (int j=0; j<views.Length; ++j) h.low.CaptureRgb(views[j], rgb, j*E23ChannelsPerView);
                            result.auditCameras += views.Length;
                        }
                        else Capture(rig, mode, views, rgb);
                        var axisNative = h.lights[lamp].transform.forward;
                        var rotation = h.lights[lamp].transform.rotation;
                        double f = obj.Evaluate(rgb, residual);
                        Query("spot_"+kind, mode, rig, views, f);
                        string key = "spot-"+(serial++).ToString("D4");
                        E33SaveVector(key, residual);
                        log.WriteLine(string.Join(",", arm.id,lamp+1,mode,kind,sector,F(u),F(v),repeat,1,F(E30Angle(d,axisNative)),F(f),
                            T(ViewLoss(residual)),key,views.Length,F(axisNative.x),F(axisNative.y),F(axisNative.z),F(rotation.x),F(rotation.y),F(rotation.z),F(rotation.w),T(rig)));
                    }
                }
            }
        }
    }
}
