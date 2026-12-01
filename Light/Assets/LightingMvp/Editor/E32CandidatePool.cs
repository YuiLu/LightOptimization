using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using UnityEngine;
using Mapping = LightingMvp.NativeRenderBackend.HdrMapping;
using Object = UnityEngine.Object;
using Random = System.Random;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed partial class E21RoomStudy
        {
            private sealed partial class E32Candidate
            {
                private const float Separation = .05f, FreeSpacing = .42f, MinPlaneArea = .5f;
                private const double ColumnFloor = 1e-6;
                private static readonly float[] Offsets = { .1f, .3f, .5f };

                private sealed class Geometry
                {
                    internal readonly List<List<PlaneTriangle>> Planes = new();
                    internal int Renderers, Unreadable, NoDirectCollider, ColliderCount, Triangles, Groups;
                    internal double Area, EligibleArea;
                }

                private readonly struct PlaneTriangle
                {
                    internal readonly Vector3 A, B, C, Normal;
                    internal readonly float Area;
                    internal PlaneTriangle(Vector3 a, Vector3 b, Vector3 c, Vector3 normal, float area)
                    { A = a; B = b; C = c; Normal = normal; Area = area; }

                    internal Vector3 Sample(Random rng)
                    {
                        float u = (float)Math.Sqrt(rng.NextDouble()), v = (float)rng.NextDouble();
                        return (1 - u) * A + u * (1 - v) * B + u * v * C;
                    }
                }

                private static Geometry ReadGeometry()
                {
                    var info = new Geometry();
                    info.ColliderCount = Object.FindObjectsOfType<Collider>().Count(c => c.enabled && !c.isTrigger);
                    var groups = new SortedDictionary<(int, int, int, int), List<PlaneTriangle>>();
                    foreach (var filter in Object.FindObjectsOfType<MeshFilter>())
                    {
                        var renderer = filter.GetComponent<MeshRenderer>();
                        if (!renderer || !renderer.enabled || !filter.sharedMesh) continue;
                        ++info.Renderers;
                        if (!filter.GetComponents<Collider>().Any(c => c.enabled && !c.isTrigger)) ++info.NoDirectCollider;
                        var mesh = filter.sharedMesh;
                        if (!mesh.isReadable) { ++info.Unreadable; continue; }
                        var transform = filter.transform.localToWorldMatrix;
                        var vertices = mesh.vertices.Select(transform.MultiplyPoint3x4).ToArray();
                        for (int sub = 0; sub < mesh.subMeshCount; ++sub)
                        {
                            if (mesh.GetTopology(sub) != MeshTopology.Triangles) continue;
                            var triangles = mesh.GetTriangles(sub);
                            for (int i = 0; i < triangles.Length; i += 3)
                            {
                                var a = vertices[triangles[i]]; var b = vertices[triangles[i+1]]; var c = vertices[triangles[i+2]];
                                var cross = Vector3.Cross(b - a, c - a);
                                float length = cross.magnitude;
                                if (length < 1e-8f) continue;
                                var n = cross / length;
                                int dominant = Mathf.Abs(n.x) >= Mathf.Abs(n.y) && Mathf.Abs(n.x) >= Mathf.Abs(n.z) ? 0 : Mathf.Abs(n.y) >= Mathf.Abs(n.z) ? 1 : 2;
                                if (n[dominant] < 0) n = -n;
                                var key = (Mathf.RoundToInt(n.x * 100), Mathf.RoundToInt(n.y * 100), Mathf.RoundToInt(n.z * 100),
                                    Mathf.RoundToInt(Vector3.Dot(n, a) / .035f));
                                if (!groups.TryGetValue(key, out var group)) groups[key] = group = new List<PlaneTriangle>();
                                group.Add(new PlaneTriangle(a, b, c, n, length * .5f));
                                ++info.Triangles;
                                info.Area += length * .5f;
                            }
                        }
                    }
                    info.Groups = groups.Count;
                    // Vertex order is geometric so Unity's instance IDs cannot reorder a seeded pool.
                    foreach (var group in groups.Values)
                    {
                        double area = group.Sum(tri => (double)tri.Area);
                        if (area < MinPlaneArea) continue;
                        info.EligibleArea += area;
                        info.Planes.Add(group.OrderBy(t => t.A.x).ThenBy(t => t.A.y).ThenBy(t => t.A.z)
                            .ThenBy(t => t.B.x).ThenBy(t => t.B.y).ThenBy(t => t.B.z)
                            .ThenBy(t => t.C.x).ThenBy(t => t.C.y).ThenBy(t => t.C.z).ToList());
                    }
                    return info;
                }

                private static void WriteGeometry(string dir, Geometry geometry)
                {
                    File.WriteAllText(Path.Combine(dir, "geometry.csv"),
                        "mesh_renderers,unreadable,no_direct_enabled_collider,enabled_colliders,triangles,plane_groups,eligible_groups,mesh_area_m2,eligible_area_m2\n" +
                        Fields(geometry.Renderers, geometry.Unreadable, geometry.NoDirectCollider, geometry.ColliderCount,
                            geometry.Triangles, geometry.Groups, geometry.Planes.Count, geometry.Area, geometry.EligibleArea) + "\n");
                    File.WriteAllLines(Path.Combine(dir, "planes.csv"), new[] { "group,normal_x,normal_y,normal_z,plane_distance_m,area_m2,triangles" }
                        .Concat(geometry.Planes.Select((g, i) => Fields(i, g[0].Normal.x, g[0].Normal.y, g[0].Normal.z,
                            Vector3.Dot(g[0].Normal, g[0].A), g.Sum(t => (double)t.Area), g.Count))));
                }

                private sealed class PoolEntry
                {
                    internal Vector3 Position;
                    internal string Source;
                    internal int Attempts, BoundOrCollider, Duplicate, Spacing, Fallbacks, Plane;
                    internal float Offset;
                    internal double Seconds;
                }

                private static bool TooClose(Vector3 a, Vector3 b, float distance) => (a - b).sqrMagnitude < distance * distance;

                private static PoolEntry[] BuildPool(Snapshot scene, Geometry geometry, int seed, int count, Stopwatch watch, double start)
                {
                    var rng = new Random(seed);
                    var pool = new List<PoolEntry>(count);
                    (PlaneTriangle t, int group)[] triangles = geometry == null ? Array.Empty<(PlaneTriangle t, int group)>() :
                        geometry.Planes.SelectMany((g, i) => g.Select(t => (t, i))).ToArray();
                    var cumulative = new double[triangles.Length];
                    double area = 0;
                    for (int i = 0; i < cumulative.Length; ++i) cumulative[i] = area += triangles[i].t.Area;
                    int attempts = 0, collision = 0, duplicate = 0, spacing = 0, fallbacks = 0;
                    for (int i = 0; i < count; ++i)
                    {
                        bool planeSlot = geometry != null && i % 2 == 1;
                        int tries = 0;
                        while (true)
                        {
                            if (++tries > 4096) throw new InvalidDataException($"Frozen pool exhausted after {attempts} proposals at index {i}.");
                            bool surface = planeSlot && area > 0 && tries <= 128;
                            int group = -1;
                            float offset = 0;
                            Vector3 p;
                            if (surface)
                            {
                                int j = Array.BinarySearch(cumulative, rng.NextDouble() * area);
                                if (j < 0) j = ~j;
                                var tri = triangles[j];
                                offset = Offsets[rng.Next(Offsets.Length)] * (rng.Next(2) == 0 ? 1 : -1);
                                p = tri.t.Sample(rng) + offset * tri.t.Normal;
                                group = tri.group;
                            }
                            else
                            {
                                var box = scene.Max - scene.Min;
                                p = scene.Min + Vector3.Scale(box, new Vector3((float)rng.NextDouble(), (float)rng.NextDouble(), (float)rng.NextDouble()));
                            }
                            ++attempts;
                            if (!scene.Free(p)) { ++collision; continue; }
                            if (pool.Any(q => TooClose(p, q.Position, Separation))) { ++duplicate; continue; }
                            if (!surface && geometry != null && pool.Any(q => q.Source != "plane" && TooClose(p, q.Position, FreeSpacing)))
                            { ++spacing; continue; }
                            if (planeSlot && !surface) ++fallbacks;
                            pool.Add(new PoolEntry { Position = p, Source = surface ? "plane" : planeSlot ? "free_fallback" : "free",
                                Plane = group, Offset = offset, Attempts = attempts, BoundOrCollider = collision, Duplicate = duplicate,
                                Spacing = spacing, Fallbacks = fallbacks, Seconds = watch.Elapsed.TotalSeconds - start });
                            break;
                        }
                    }
                    return pool.ToArray();
                }

                private static void SavePool(string dir, string file, PoolEntry[] pool)
                {
                    File.WriteAllLines(Path.Combine(dir, file), new[] { "index,source,x,y,z,plane_group,signed_offset_m,cumulative_proposals,cumulative_bound_or_collider,cumulative_duplicate,cumulative_spacing,cumulative_fallbacks,cumulative_seconds" }
                        .Concat(pool.Select((p, i) => Fields(i, p.Source, Num(p.Position.x), Num(p.Position.y), Num(p.Position.z), p.Plane, p.Offset,
                            p.Attempts, p.BoundOrCollider, p.Duplicate, p.Spacing, p.Fallbacks, p.Seconds))));
                }

                private static void WritePools(Snapshot scene, E32Task task, string dir, Stopwatch watch)
                {
                    double start = watch.Elapsed.TotalSeconds;
                    SavePool(dir, "U.csv", BuildPool(scene, null, task.seed, 128, watch, start));
                    start = watch.Elapsed.TotalSeconds;
                    var geometry = ReadGeometry();
                    SavePool(dir, "G.csv", BuildPool(scene, geometry, task.seed, 128, watch, start));
                    WriteGeometry(dir, geometry);
                }

                private static Lamp Nominal(Vector3 p) => new Lamp { p = p, intensity = (float)Reference };
                private static double Dot(float[] a, float[] b)
                {
                    double sum = 0;
                    for (int i = 0; i < a.Length; ++i) sum += (double)a[i] * b[i];
                    return sum;
                }

                private static void Residual(float[] target, float[][] columns, int[] active, double[] amplitude, float[] residual)
                {
                    Array.Copy(target, residual, target.Length);
                    for (int i = 0; i < active.Length; ++i)
                    {
                        var column = columns[active[i]];
                        float a = (float)amplitude[i];
                        for (int j = 0; j < residual.Length; ++j) residual[j] -= a * column[j];
                    }
                }

                private static (double[] amplitude, bool converged) Fit(float[][] columns, float[] y, int[] active, double[] previous)
                {
                    double lower = PowerMin / Reference, upper = PowerMax / Reference;
                    int n = active.Length;
                    var a = Enumerable.Range(0, n).Select(i => i < previous.Length ? previous[i] : lower).ToArray();
                    var b = new double[n]; var gram = new double[n, n];
                    for (int i = 0; i < n; ++i)
                    {
                        b[i] = Dot(y, columns[active[i]]);
                        for (int j = 0; j <= i; ++j) gram[j, i] = gram[i, j] = Dot(columns[active[i]], columns[active[j]]);
                    }
                    for (int iteration = 0; iteration < 1500; ++iteration)
                    {
                        double maxUpdate = 0;
                        for (int i = 0; i < n; ++i)
                        {
                            if (gram[i, i] <= ColumnFloor * ColumnFloor) { a[i] = lower; continue; }
                            double residual = b[i];
                            for (int j = 0; j < n; ++j) if (j != i) residual -= gram[i, j] * a[j];
                            double next = Math.Max(lower, Math.Min(upper, residual / gram[i, i]));
                            maxUpdate = Math.Max(maxUpdate, Math.Abs(a[i] - next));
                            a[i] = next;
                        }
                        if (maxUpdate <= 1e-9) return (a, true);
                    }
                    return (a, false);
                }

                private static Lamp[] Choose(Arm arm, PoolEntry[] pool, float[] dark, string dir, bool shortlist)
                {
                    var target = arm.Target;
                    var raw = new E23FrameObjective(target, Mapping.Raw, arm.Scale);
                    var y = WeightedDifference(target, dark, raw.weights);
                    var columns = new float[pool.Length][];
                    var energy = new double[pool.Length];
                    var facts = new string[pool.Length];
                    var capture = new float[target.Length];
                    for (int i = 0; i < pool.Length; ++i)
                    {
                        arm.Capture(new[] { Nominal(pool[i].Position) }, LightShadows.Hard, "dictionary", capture);
                        facts[i] = Sha(Pack(capture));
                        columns[i] = WeightedDifference(capture, dark, raw.weights);
                        energy[i] = Math.Sqrt(Dot(columns[i], columns[i]));
                    }

                    var active = Array.Empty<int>();
                    var amplitude = Array.Empty<double>();
                    var residual = (float[])y.Clone();
                    using var journal = new StreamWriter(Path.Combine(dir, "choice.csv"));
                    journal.WriteLine("insertion,index,column_l2,positive_normalized_correlation,shortlisted,chosen,nnls_converged,amplitude_I_over_Iref,proxy_residual_sq,hard_F,selection_rule,column_hash");
                    for (int s = 0; s < arm.Task.k; ++s)
                    {
                        arm.Check();
                        var eligible = Enumerable.Range(0, pool.Length).Where(i => !active.Contains(i)).ToArray();
                        var rank = eligible.Select(i => (i, score: energy[i] >= ColumnFloor ? Dot(residual, columns[i]) / energy[i] : 0))
                            .OrderByDescending(x => x.score > 0).ThenByDescending(x => x.score > 0 ? x.score : energy[x.i]).ThenBy(x => x.i).ToArray();
                        var evaluated = new List<(int i, int[] set, double[] a, bool converged, double proxy, double hard)>();
                        foreach (var item in rank.Take(shortlist ? 4 : 1))
                        {
                            var set = active.Append(item.i).ToArray();
                            var fit = Fit(columns, y, set, amplitude);
                            Residual(y, columns, set, fit.amplitude, residual);
                            double hard = double.NaN;
                            if (shortlist)
                            {
                                var rig = Assemble(set, fit.amplitude);
                                arm.Capture(rig, LightShadows.Hard, "shortlist", capture);
                                hard = arm.Log.Evaluate(capture);
                                if (rig.Length == arm.Task.k) arm.Record("shortlist_complete", rig, hard);
                            }
                            evaluated.Add((item.i, set, fit.amplitude, fit.converged, Dot(residual, residual), hard));
                        }
                        var chosen = shortlist ? evaluated.OrderBy(x => x.hard).First() : evaluated[0];
                        active = chosen.set; amplitude = chosen.a;
                        Residual(y, columns, active, amplitude, residual);
                        foreach (var item in rank)
                        {
                            bool tested = evaluated.Any(x => x.i == item.i);
                            var e = tested ? evaluated.First(x => x.i == item.i) : default;
                            string rule = energy[item.i] < ColumnFloor ? "below_energy" : item.score > 0 ? "positive" : "nonpositive_fallback";
                            journal.WriteLine(Fields(s + 1, item.i, energy[item.i], Math.Max(0, item.score), tested ? 1 : 0,
                                item.i == chosen.i ? 1 : 0, tested ? (e.converged ? "1" : "0") : "", tested ? Num(e.a.Last()) : "",
                                tested ? Num(e.proxy) : "", tested && shortlist ? Num(e.hard) : "", rule, facts[item.i]));
                        }
                    }
                    var initial = Assemble(active, amplitude);
                    arm.ProxyLoss = Dot(residual, residual);
                    File.WriteAllLines(Path.Combine(dir, "selected.csv"), new[] { "slot,index,intensity,bound,column_l2" }.Concat(
                        active.Select((id, i) => Fields(i, id, initial[i].intensity,
                            amplitude[i] <= PowerMin / Reference + 1e-8 ? "lower" : amplitude[i] >= PowerMax / Reference - 1e-8 ? "upper" : "interior", energy[id]))));
                    return initial;

                    Lamp[] Assemble(int[] set, double[] a) => set.Select((id, i) =>
                        new Lamp { p = pool[id].Position, intensity = (float)(a[i] * Reference) }).ToArray();
                }

                private static float[] WeightedDifference(float[] a, float[] b, double[] weights)
                {
                    var result = new float[a.Length];
                    for (int v = 0, i = 0; v < weights.Length; ++v)
                    {
                        int end = i + E23ChannelsPerView;
                        for (; i < end; ++i) result[i] = (float)(weights[v] * ((double)a[i] - b[i]));
                    }
                    return result;
                }
            }
        }
    }
}
