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
                // Keep the native Hard target/objective intact when changing renderer shadows.
                private void E34SameTarget()
                {
                    if (E27Mode(sample) != LightShadows.Hard) throw new InvalidDataException("Expected frozen Hard target.");
                    var origin = sample.initial;
                    var chart = Local(origin);
                    var views = TrainingViews;
                    using var log = Open("e34-shadow-captures.csv", "arm,mode,lamp,axis,step,sign,repeat,legal,F,view_F,rgb_sha256,residual_sha256,key,images,theta");
                    foreach (var mode in new[] {LightShadows.Hard, LightShadows.None})
                    {
                        for (int r=0; r<3; ++r) Measure(mode, 0, "center", 0, 0, r, origin, true);
                        for (int j=0; j<layout.Count; ++j)
                        {
                            var a = layout.Axis(j);
                            int lamp = sample.active[layout.Owner(j)];
                            if (!sample.e28Spots.Contains(lamp)) continue;
                            if (!a.IsPosition && !E28IsDirection(a.Coordinate)) continue;
                            // Position in metres, tangent in degrees. No clipped or one-sided substitution.
                            foreach (var step in a.IsPosition ? new[]{.01} : new[]{.5, 1d, 2d})
                                foreach (int sign in new[]{-1, 1})
                                {
                                    var local = (double[])chart.Clone();
                                    local[j] += sign * step / a.Unit;
                                    var rig = Expand(local, origin);
                                    bool legal = local.All(x => x >= 0 && x <= 1) && Legal(rig) && E30WorldAngleAllowed(origin, rig, .28);
                                    if (!legal) Measure(mode,lamp+1,a.Coordinate.ToString(),step,sign,0,rig,false);
                                    else for (int r=0; r<3; ++r) Measure(mode,lamp+1,a.Coordinate.ToString(),step,sign,r,rig,true);
                                }
                        }
                    }
                    h.E27Apply(origin, sample, LightShadows.Hard);
                    result.stop = "fixed_same_hard_target_shadow_contrast";

                    void Measure(LightShadows mode, int lamp, string axis, double step, int sign, int repeat, double[] rig, bool legal)
                    {
                        string key = $"shadow-{mode}-{lamp}-{axis}-{F(step)}-{sign}-{repeat}";
                        string head = string.Join(",",arm.id,mode,lamp,axis,F(step),sign,repeat,Flag(legal));
                        if (!legal) { log.WriteLine(head + ",,,,,,0," + T(rig)); return; }
                        var rgb = new float[main.Size];
                        var residual = new float[rgb.Length];
                        Capture(rig,mode,views,rgb);
                        double f = main.Evaluate(rgb,residual);
                        Query("same_hard_target",mode,rig,views,f);
                        E33SaveVector(key,residual);
                        if (axis=="center" && repeat==0) E33SaveVector(key+"-rgb",rgb);
                        log.WriteLine(head + "," + string.Join(",",F(f),T(ViewLoss(residual)),Hash(rgb),Hash(residual),key,views.Length,T(rig)));
                    }
                    string Hash(float[] v)
                    {
                        var bytes = new byte[v.Length * sizeof(float)];
                        Buffer.BlockCopy(v,0,bytes,0,bytes.Length);
                        return E28Hash(bytes);
                    }
                }

                private void E34HeldOut()
                {
                    if (sample.e32ReplayFinal == null || !Legal(sample.e32ReplayFinal))
                        throw new InvalidDataException("Missing legal previously evaluated endpoint.");
                    using var log=Open("e34-heldout.csv","arm,state,width,role,view,raw_nrmse,log_nrmse,display_nrmse");
                    foreach (var (name,rig) in new[]{("initial",sample.initial),("final",sample.e32ReplayFinal)})
                    {
                        h.E27Apply(rig,sample,E27Mode(sample));
                        for (int v=0;v<2;++v)
                        {
                            var image=e30Held.Capture(v);
                            ++result.auditCameras;
                            var scores=E25FrameScores(image,e30ObservedHeld[v],E32Scale);
                            log.WriteLine(string.Join(",",arm.id,name,E19HighW,"independent_held",5+v,T(scores).Replace(';',',')));
                        }
                    }
                    result.stop="frozen_e33_heldout_retake";
                }
            }
        }
    }
}
