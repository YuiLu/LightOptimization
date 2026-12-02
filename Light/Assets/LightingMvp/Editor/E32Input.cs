using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;
using Mapping = LightingMvp.NativeRenderBackend.HdrMapping;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed partial class E21RoomStudy
        {
            private sealed partial class E27Trial
            {
                private static readonly int[] E32MainView = { 0 };
                private int[] TrainingViews => arm.e32SingleView ? E32MainView : arm.e30FitViews == 5 ? E30Views : E27Views;
                private E23FrameObjective e32Primary;
                private double E32Scale => arm.e32SingleView ? E32Primary().scale : main.scale;
                private E23FrameObjective E32Primary()
                {
                    if (e32Primary != null) return e32Primary;
                    var packed = target.packed.Take(E23ChannelsPerView).ToArray();
                    return e32Primary = new E23FrameObjective(new[] { target.low[0] }, Mapping.SignedLog, E25Scale(packed));
                }

                private void E32CheckInput()
                {
                    using var views = Open("e32-target-repeat.csv", "arm,view,scale,frozen_hash,first_hash,second_hash,first_raw,repeat_raw,captured_scale");
                    if (!Legal(sample.truth) || !Legal(sample.initial))
                        throw new InvalidDataException("E32 GT and initial must both satisfy the frozen collider predicate.");
                    h.E27Apply(sample.truth, sample, E27Mode(sample));
                    var lights = h.lights;
                    for (int i = 0; i < lights.Length; ++i)
                    {
                        bool spot = sample.e28Spots?.Contains(i) == true;
                        if (lights[i].type != (spot ? LightType.Spot : LightType.Point) ||
                            lights[i].enabled != (sample.e33Only?.Length > 0 ? sample.e33Only.Contains(i) : !sample.e32PointOnly || sample.active.Contains(i)))
                            throw new InvalidDataException("E32 native lamp serialization mismatch: " + i);
                    }
                    var captured = TrainingViews.Select(v => (a:h.low.Capture(v), b:h.low.Capture(v))).ToArray();
                    result.auditCameras += 2 * captured.Length;
                    var rgb = new float[captured.Length * E23ChannelsPerView];
                    for (int i = 0, k = 0; i < captured.Length; ++i)
                        for (int j = 0; j < captured[i].a.PixelCount; ++j)
                        {
                            var pix = captured[i].a.Pixel(j); rgb[k++] = pix.r; rgb[k++] = pix.g; rgb[k++] = pix.b;
                        }
                    double captureScale = E25Scale(arm.e32SharedScale ? rgb.Take(E23ChannelsPerView).ToArray() : rgb);
                    bool matteTargetMismatch = false;
                    for (int i = 0; i < TrainingViews.Length; ++i)
                    {
                        int v = TrainingViews[i]; var (a,b) = captured[i];
                        var f = target.low[v];
                        string frozenHash = E30FrameHash(f), firstHash = E30FrameHash(a), secondHash = E30FrameHash(b);
                        matteTargetMismatch |= sample.e33Simple && (frozenHash != firstHash || firstHash != secondHash);
                        views.WriteLine(string.Join(",", arm.id, v, F(E32Scale), frozenHash, firstHash, secondHash,
                            F(NativeRenderBackend.Compare(a, f)), F(NativeRenderBackend.Compare(a, b)), F(captureScale)));
                    }
                    if (matteTargetMismatch) throw new InvalidDataException("Matte receiver GT capture differs from the frozen target.");
                    using var initial = Open("e32-initial-errors.csv", "arm,lamp,type,position_cm,direction_deg,abs_log_i,chroma,legal,truth_i,initial_i");
                    var e = Errors(sample.initial);
                    var angles = E28Angles(sample.initial);
                    for (int j = 0; j < sample.active.Length; ++j)
                    {
                        int i = sample.active[j];
                        double a = h.room.PowerOf(sample.truth, i), b = h.room.PowerOf(sample.initial, i);
                        initial.WriteLine(string.Join(",", arm.id, i + 1, sample.e28Spots?.Contains(i) == true ? "Spot" : "Point",
                            F(e.cm[j]), F(angles.direction[j]), F(Math.Abs(Math.Log(b / a))), F(e.chroma[j]), Flag(e.legal), F(a), F(b)));
                    }
                    h.E27Apply(sample.initial, sample, E27Mode(sample));
                }

                [Serializable] private sealed class E32NativeLamp
                {
                    public int slot;
                    public bool enabled, useColorTemperature;
                    public string name, type, shadows;
                    public Vector3 worldPosition, worldForward;
                    public Color unityColor;
                    public float intensity, range, kelvin, innerSpotAngle, spotAngle;
                }
                [Serializable] private sealed class E32NativeRig
                {
                    public string state;
                    public bool legal;
                    public double[] theta;
                    public E32NativeLamp[] lamps;
                }
                [Serializable] private sealed class E32NativeRigs { public E32NativeRig[] rigs; }
                private void E32Evidence()
                {
                    if (sample.e32ReplayFinal == null || sample.e32ReplayFinal.Length != sample.initial.Length)
                        throw new InvalidDataException("E32 export needs the previously scored final rig.");
                    var mode = E27Mode(sample);
                    var snapshots = new List<E32NativeRig>();
                    foreach (var (label, rig) in new[] { ("initial",sample.initial), ("final",sample.e32ReplayFinal), ("gt",sample.truth) })
                    {
                        if (!Legal(rig)) throw new InvalidDataException("Illegal E32 display rig: " + label);
                        h.E27Apply(rig,sample,mode);
                        snapshots.Add(new E32NativeRig { state=label, theta=rig, legal=true,
                            lamps=h.lights.Select((l,i) => new E32NativeLamp { slot=i+1, name=l.name, enabled=l.enabled, type=l.type.ToString(),
                                shadows=l.shadows.ToString(), worldPosition=l.transform.position, worldForward=l.transform.forward,
                                unityColor=l.color, intensity=l.intensity, range=l.range, useColorTemperature=l.useColorTemperature,
                                kelvin=l.colorTemperature, innerSpotAngle=l.innerSpotAngle, spotAngle=l.spotAngle }).ToArray() });
                    }
                    WriteJson(dir,"e32-native-rigs.json",new E32NativeRigs { rigs=snapshots.ToArray() });
                    // The marginal response at the fixed GT is an offline observability statistic. It
                    // includes actual URP shadow/atlas response and never ranks an online candidate.
                    var views = TrainingViews;
                    var center = views.Select(h.low.Capture).ToArray();
                    result.auditCameras += views.Length;
                    Query("response_center",mode,sample.truth,views);
                    using var log=Open("e32-response.csv","arm,lamp,type,view,marginal_raw_delta,marginal_log_delta,marginal_display_delta");
                    foreach(int lamp in sample.active)
                    {
                        h.E27Apply(sample.truth,sample,mode);
                        h.lights[lamp].enabled=false;
                        for (int j=0;j<views.Length;++j)
                        {
                            var m=E25FrameScores(h.low.Capture(views[j]),center[j],E32Scale);
                            ++result.auditCameras;
                            log.WriteLine(string.Join(",",arm.id,lamp+1,h.lights[lamp].type,views[j],T(m).Replace(';',',')));
                        }
                        Query("response_lamp_off_"+(lamp+1),mode,sample.truth,views);
                    }
                    h.E27Apply(sample.initial,sample,mode);
                    result.stop="native_evidence";
                }

            }
        }
    }
}
