using System;
using System.Collections.Generic;
using System.Diagnostics;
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
            private sealed partial class E32Candidate
            {
                private sealed class AuditEntry
                {
                    internal string Label;
                    internal Lamp[] Rig;
                    internal int[] IDs;
                }

                private static void WriteAudit(Snapshot scene, E32Task task, string dir, Stopwatch watch)
                {
                    var candidates = BuildPool(scene, null, task.seed, 12, watch, watch.Elapsed.TotalSeconds);
                    SavePool(dir, "audit-pool.csv", candidates);
                    var empty = Array.Empty<Lamp>();
                    scene.Capture(empty, LightShadows.Hard);
                    var dark = scene.Capture(empty, LightShadows.Hard);
                    var packs = new List<AuditEntry>();
                    Lamp[] Row(int[] ids, float multiplier) => ids.Select((id, i) => new Lamp {
                        p = candidates[id].Position, intensity = (float)Reference * multiplier * (1 + .25f * i)
                    }).ToArray();
                    foreach (float a in new[] { .5f, 1f, 1.5f })
                        packs.Add(new AuditEntry { Label = "single-" + Num(a), IDs = new[] { 0 }, Rig = Row(new[] { 0 }, a) });
                    packs.Add(new AuditEntry { Label = "double", IDs = new[] { 0, 1 }, Rig = Row(new[] { 0, 1 }, 1) });
                    for (int i = 0; i < 8; ++i)
                    {
                        var ids = Enumerable.Range(0, task.k).Select(j => (i + 4 * j) % candidates.Length).ToArray();
                        packs.Add(new AuditEntry { Label = "rank-" + i, IDs = ids, Rig = Row(ids, .85f + .05f * i) });
                    }

                    // The rank target is an independently sampled non-GT Hard rig and is not in the ranked set.
                    var hardReference = scene.Capture(Row(Enumerable.Range(9, task.k).ToArray(), 1.06f), LightShadows.Hard);
                    double scale = E25Scale(hardReference);
                    var fits = Enumerable.Range(-1, task.views.Length + 1).Select(v => new E23FrameObjective(View(hardReference, v), Mapping.SignedLog, scale)).ToArray();
                    var draws = new Dictionary<string, float[]>();
                    using var atlas = new E23AtlasObserver(scene.Lights);
                    using var csv = new StreamWriter(Path.Combine(dir, "olat.csv"));
                    csv.WriteLine("shadow,combination,k,view,actual_hash,proxy_relative_l2,band,signed_log_proxy_vs_native_F,native_hard_target_F,proxy_hard_target_F,visible_slots,shadow_faces,atlas_signature,olats_max_cosine,slot_ids,native_intensity");
                    foreach (var mode in new[] { LightShadows.Hard, LightShadows.None })
                    {
                        var columns = new float[candidates.Length][];
                        for (int i = 0; i < columns.Length; ++i)
                        {
                            var rgb = scene.Capture(new[] { Nominal(candidates[i].Position) }, mode);
                            columns[i] = rgb.Select((x, j) => (float)((double)x - dark[j])).ToArray();
                        }
                        foreach (var set in packs)
                        {
                            var prediction = (float[])dark.Clone();
                            for (int i = 0; i < set.IDs.Length; ++i)
                            {
                                var col = columns[set.IDs[i]];
                                float a = set.Rig[i].intensity / (float)Reference;
                                for (int j = 0; j < col.Length; ++j) prediction[j] += a * col[j];
                            }
                            var signature = new string[task.views.Length];
                            var rgb = scene.Capture(set.Rig, mode, atlas: atlas, signatures: signature);
                            if (mode == LightShadows.Hard) draws.Add(set.Label, rgb);
                            var hard = draws[set.Label];
                            string idList = string.Join(";", set.IDs), intensity = string.Join(";", set.Rig.Select(l => Num(l.intensity)));
                            for (int v = -1; v < task.views.Length; ++v)
                            {
                                var actualView = View(rgb, v); var predView = View(prediction, v); var darkView = View(dark, v);
                                double relative = Math.Sqrt(actualView.Select((x, i) => Square((double)x - predView[i])).Sum() /
                                    Math.Max(1e-30, actualView.Select((x, i) => Square((double)x - darkView[i])).Sum()));
                                var overlapCols = set.IDs.Select(id => View(columns[id], v)).ToArray();
                                double overlap = 0;
                                for (int i = 0; i < overlapCols.Length; ++i)
                                    for (int j = 0; j < i; ++j)
                                        overlap = Math.Max(overlap, Dot(overlapCols[i], overlapCols[j]) /
                                            Math.Sqrt(Math.Max(1e-30, Dot(overlapCols[i], overlapCols[i]) * Dot(overlapCols[j], overlapCols[j]))));
                                string sig = v < 0 ? "" : signature[v].Replace(",", ";");
                                string[] fields = sig.Split('|');
                                int Count(string s) => s.Length == 0 ? 0 : s.Split(';').Length;
                                double signedDeviation = new E23FrameObjective(actualView, Mapping.SignedLog, scale).Evaluate(predView);
                                csv.WriteLine(Fields(mode == LightShadows.None ? "Off" : "Hard", set.Label, set.Rig.Length, v < 0 ? "all" : task.views[v].ToString(),
                                    Sha(Pack(actualView)), relative, relative <= .01 ? "le_1pct" : relative <= .05 ? "le_5pct" : relative <= .10 ? "le_10pct" : "gt_10pct",
                                    signedDeviation, fits[v + 1].Evaluate(View(hard, v)), fits[v + 1].Evaluate(predView),
                                    v < 0 ? "" : Count(fields[1]).ToString(), v < 0 ? "" : Count(fields[2]).ToString(), sig, overlap, idList, intensity));
                            }
                        }
                    }
                    File.WriteAllText(Path.Combine(dir, "timing.csv"), "seconds,cameras,rank_target_scale,rank_target_sha256\n" +
                        Fields(watch.Elapsed.TotalSeconds, scene.Backend.RenderCount, scale, Sha(Pack(hardReference))) + "\n");
                    File.WriteAllBytes(Path.Combine(dir, "rank-target.rgb"), Pack(hardReference));
                }

                private static float[] View(float[] all, int v)
                {
                    if (v < 0) return all;
                    var slice = new float[E23ChannelsPerView];
                    Array.Copy(all, v * slice.Length, slice, 0, slice.Length);
                    return slice;
                }

                private static double Square(double x) => x * x;

                private static void WriteSpot(Snapshot scene, E32Task task, string dir, Stopwatch watch)
                {
                    var positions = BuildPool(scene, null, task.seed, 1, watch, watch.Elapsed.TotalSeconds);
                    var rig = new[] { Nominal(positions[0].Position) };
                    var dark = scene.Capture(Array.Empty<Lamp>(), LightShadows.Hard);
                    var light = scene.Lights[0];
                    light.type = LightType.Spot;
                    light.spotAngle = 48;
                    light.innerSpotAngle = 32;
                    var directions = new[] { Vector3.down, Vector3.up, Vector3.left, Vector3.right, Vector3.forward, Vector3.back };
                    using var observer = new E23AtlasObserver(scene.Lights);
                    using var csv = new StreamWriter(Path.Combine(dir, "spot.csv"));
                    csv.WriteLine("direction_index,x,y,z,dx,dy,dz,inner_deg,outer_deg,increment_l2,atlas_signature,pixels_sha256");
                    double largest = 0;
                    int chosen = -1;
                    for (int i = 0; i < directions.Length; ++i)
                    {
                        var d = directions[i];
                        light.transform.rotation = Quaternion.LookRotation(d, Mathf.Abs(d.y) > .99f ? Vector3.forward : Vector3.up);
                        var signatures = new string[task.views.Length];
                        var rgb = scene.Capture(rig, LightShadows.Hard, atlas: observer, signatures: signatures);
                        double response = Math.Sqrt(rgb.Select((x, p) => Square((double)x - dark[p])).Sum());
                        csv.WriteLine(Fields(i, rig[0].p.x, rig[0].p.y, rig[0].p.z, d.x, d.y, d.z, 32, 48, response,
                            string.Join("/", signatures), Sha(Pack(rgb))));
                        if (response > largest) { largest = response; chosen = i; }
                    }
                    if (chosen < 0) throw new InvalidDataException("No fixed Spot direction yielded native response.");
                    File.WriteAllText(Path.Combine(dir, "choice.txt"), chosen + "\n");
                    File.WriteAllText(Path.Combine(dir, "timing.csv"), "seconds,cameras\n" + Fields(watch.Elapsed.TotalSeconds, scene.Backend.RenderCount) + "\n");
                }
            }
        }
    }
}
