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
                private sealed class E31ResponseCache : IDisposable
                {
                    private sealed class Column
                    {
                        internal double step;
                        internal int stencil;
                        internal LightShadows shadows;
                        internal float[] plus, minus;
                    }

                    private sealed class Model
                    {
                        internal double[] pose;
                        internal string[] atlas;
                        internal string geometry;
                        internal float[] hard, off;
                        internal Column[] columns;
                        internal int reused;
                    }

                    private readonly E27Trial trial;
                    private readonly E23FrameObjective fit;
                    private readonly StreamWriter log;
                    private readonly bool onlyOnce;
                    private readonly int views;
                    private Model previous, current;
                    private bool observedReuse, invalid, accepted;
                    private double rho = double.NaN;
                    private string reason;
                    internal readonly E23AtlasObserver Atlas;
                    internal bool Collecting => !onlyOnce || !observedReuse;

                    internal E31ResponseCache(E27Trial trial, string method, E23FrameObjective fit, int views, string mode)
                    {
                        if (method != "C3" || trial.arm.gpu || views != 3)
                            throw new InvalidDataException("E31 native response caching requires the CPU anchored C3 three-view model.");
                        this.trial = trial; this.fit = fit; this.views = views;
                        onlyOnce = mode == "once";
                        Atlas = new E23AtlasObserver(trial.h.lights);
                        log = trial.Open("response-cache.csv",
                            "arm,model,cameras,event,axis,lamp,stencil,h,rho,reason,atlas_match,position_m,log_power,color,direction_deg,reused_columns");
                    }

                    internal void Begin(double[] pose)
                    {
                        string geometry = string.Join(";", trial.h.lights.Select(l => string.Join("|", l.name, l.type, F(l.range),
                            F(l.spotAngle), F(l.innerSpotAngle), F(l.shadowBias), F(l.shadowNormalBias))));
                        reason = previous == null ? "initial_model" : onlyOnce && observedReuse ? "once_completed" :
                            previous.reused > 0 ? "forced_full_after_reuse" : invalid ? "invalid_trial" :
                            !accepted || !(rho >= .25 && rho <= 2) ? "rho_or_no_acceptance" :
                            geometry != previous.geometry ? "light_geometry" : "";
                        current = new Model { pose = pose, atlas = new string[views], geometry = geometry, columns = new Column[trial.layout.Count] };
                        accepted = invalid = false;
                    }

                    internal void RecordAtlas(int view, string signature) => current.atlas[view] = signature;

                    internal void Capture(int axis, LightShadows shadows, float[] frame)
                    {
                        if (!Collecting) return;
                        if (axis < 0)
                        {
                            if (shadows == LightShadows.Hard) current.hard = (float[])frame.Clone();
                            else current.off = (float[])frame.Clone();
                            return;
                        }
                        var column = current.columns[axis];
                        if (column == null) throw new InvalidOperationException("A fresh HDR probe has no declared stencil.");
                        column.shadows = shadows;
                        if (column.plus == null) column.plus = (float[])frame.Clone();
                        else column.minus = (float[])frame.Clone();
                    }

                    internal bool Reuse(int axis, double step, int stencil, float[] destination)
                    {
                        string status = reason;
                        int owner = trial.layout.Owner(axis), lamp = trial.sample.active[owner];
                        var old = previous?.columns[axis];
                        bool sameAtlas = previous != null && current.atlas.All(x => x != null) && current.atlas.SequenceEqual(previous.atlas);
                        double p = 0, i = 0, chroma = 0, angle = 0;
                        if (status.Length == 0 && !sameAtlas) status = "atlas_layout";
                        if (status.Length == 0)
                        {
                            var first = previous.pose; var second = current.pose;
                            p = Vector3.Distance(trial.h.room.PositionOf(first, lamp), trial.h.room.PositionOf(second, lamp));
                            i = Math.Abs(Math.Log(trial.h.room.PowerOf(second, lamp) / trial.h.room.PowerOf(first, lamp)));
                            double colorLimit = .015;
                            int from = trial.layout.Start(owner), end = from + trial.layout.Width(owner);
                            for (int j = from; j < end; ++j)
                            {
                                var coordinate = trial.layout.Axis(j);
                                if (coordinate.Coordinate is not (Lm.TrustCoordinate.Mired or Lm.TrustCoordinate.LogRedGreen or Lm.TrustCoordinate.LogBlueGreen))
                                    continue;
                                if (coordinate.Coordinate == Lm.TrustCoordinate.Mired) colorLimit = 2;
                                int k = trial.indices[j];
                                chroma = Math.Max(chroma, Math.Abs(second[k] - first[k]) * coordinate.Unit);
                            }
                            bool spot = trial.sample.e28Spots?.Contains(lamp) == true;
                            if (spot)
                            {
                                int j = E28SpotIndex(trial.sample, lamp);
                                angle = E30Angle(E28Direction(first, j), E28Direction(second, j));
                            }
                            if (p > .01 || i > .02 || chroma > colorLimit || angle > .5) status = "physical_change";
                            else if (spot && angle > 1e-5 && E28IsDirection(trial.layout.Axis(axis).Coordinate)) status = "tangent_basis";
                            else if (old?.plus == null || old.step != step || old.stencil != stencil || stencil != 1 && old.minus == null) status = "stencil";
                        }
                        bool use = status.Length == 0;
                        if (use)
                        {
                            var anchor = old.shadows == LightShadows.None ? previous.off : previous.hard;
                            var (a, b) = E24Weights(step, stencil);
                            for (int k = 0; k < destination.Length; ++k)
                                destination[k] = (float)(fit.weights[k / E23ChannelsPerView] *
                                    E30ColumnValue(current.hard[k], anchor[k], old.plus[k], stencil == 1 ? 0 : old.minus[k], 1,
                                        a, b, stencil, fit.scale));
                            ++current.reused;
                            ++trial.result.e31ReusedColumns;
                            trial.result.e31SavedImages += (stencil == 1 ? 1 : 2) * views;
                        }
                        else if (Collecting) current.columns[axis] = new Column { step = step, stencil = stencil };
                        log.WriteLine(string.Join(",", trial.arm.id, trial.result.models + 1, trial.result.cameras,
                            use ? "reused" : "fresh", axis, lamp + 1, stencil, F(step), F(rho), use ? "matched" : status,
                            Flag(sameAtlas), F(p), F(i), F(chroma), F(angle), current.reused));
                        return use;
                    }

                    internal void Finished()
                    {
                        previous = current;
                        if (current.reused <= 0) return;
                        observedReuse = true;
                        ++trial.result.e31ReusedModels;
                    }

                    internal void Trial(Lm.TrustTrial item)
                    {
                        if (!item.Legal || item.Status is "infeasible" or "nonpositive_prediction") invalid = true;
                        if (!item.Accepted) return;
                        rho = item.Ratio;
                        accepted = true;
                    }

                    internal bool ForceFullAfterFailure()
                    {
                        if (current.reused <= 0) return false;
                        invalid = true;
                        log.WriteLine(string.Join(",", trial.arm.id, trial.result.models, trial.result.cameras,
                            "force_full", -1, -1, 0, "", F(rho), "reuse_without_accepted_step", "", "", "", "", "", current.reused));
                        return true;
                    }

                    public void Dispose() { log.Dispose(); Atlas.Dispose(); }
                }
            }
        }
    }
}
