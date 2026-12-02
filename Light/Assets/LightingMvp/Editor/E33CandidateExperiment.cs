using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using UnityEngine;
using UnityEngine.Profiling;
using Mapping = LightingMvp.NativeRenderBackend.HdrMapping;
using Random = System.Random;
using static LightingMvp.Editor.NativeExperimentRendering;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed partial class E32Candidate
        {
            private static Vector3 BoxPoint(Snapshot scene, double x, double y, double z) =>
                scene.Min + Vector3.Scale(scene.Max - scene.Min, new Vector3((float)x, (float)y, (float)z));

            private sealed class FreeSequence
            {
                private readonly Snapshot scene;
                private readonly Random random;
                private readonly double[] shift;
                private readonly Stopwatch watch;
                private readonly Func<Vector3, bool> positionFilter;
                private readonly List<PoolEntry> points = new();
                private int attempts, collisions, duplicates;
                internal FreeSequence(Snapshot scene, int seed, bool halton, Stopwatch watch, Func<Vector3, bool> positionFilter = null)
                {
                    this.scene = scene; this.watch = watch;
                    this.positionFilter = positionFilter;
                    random = new Random(seed);
                    if (halton) shift = new[] { random.NextDouble(), random.NextDouble(), random.NextDouble() };
                }

                private double Quasi(int radix, int axis)
                {
                    double value = shift[axis], factor = 1.0 / radix;
                    for (int n = attempts; n > 0; n /= radix, factor /= radix) value += (n % radix) * factor;
                    return value - Math.Floor(value);
                }

                internal PoolEntry Next()
                {
                    for (int i = 0; i < 4096; ++i)
                    {
                        ++attempts;
                        var p = shift == null ? BoxPoint(scene, random.NextDouble(), random.NextDouble(), random.NextDouble()) :
                            BoxPoint(scene, Quasi(2, 0), Quasi(3, 1), Quasi(5, 2));
                        if (!scene.Free(p)) { ++collisions; continue; }
                        if (positionFilter != null && !positionFilter(p)) continue;
                        if (points.Any(q => TooClose(p, q.Position, Separation))) { ++duplicates; continue; }
                        var result = new PoolEntry { Position = p, Source = shift == null ? "free" : "halton", Plane = -1,
                            Attempts = attempts, BoundOrCollider = collisions, Duplicate = duplicates, Seconds = watch.Elapsed.TotalSeconds };
                        points.Add(result);
                        return result;
                    }
                    throw new InvalidDataException("E33 sampling exhausted the frozen rejection limit.");
                }
            }

            private static void E33Density(Snapshot scene, E32Task task, string dir, Stopwatch watch)
            {
                foreach (bool halton in new[] { false, true })
                {
                    var stream = new FreeSequence(scene, task.seed, halton, watch);
                    SavePool(dir, halton ? "H.csv" : "U.csv", Enumerable.Range(0, 2048).Select(_ => stream.Next()).ToArray());
                }
                if (task.method != "volume") return;
                var rng = new Random(330879);
                int free = 0;
                const int samples = 32768;
                var start = watch.Elapsed.TotalSeconds;
                for (int i = 0; i < samples; ++i)
                    if (scene.Free(BoxPoint(scene, rng.NextDouble(), rng.NextDouble(), rng.NextDouble()))) ++free;
                var box = scene.Max - scene.Min;
                double volume = (double)box.x * box.y * box.z, fraction = (double)free / samples;
                File.WriteAllLines(Path.Combine(dir, "volume.csv"), new[] { "samples,legal,fraction,aabb_m3,legal_m3,binomial_se_m3,seconds",
                    Fields(samples, free, fraction, volume, volume * fraction, volume * Math.Sqrt(fraction * (1 - fraction) / samples),
                        watch.Elapsed.TotalSeconds - start) });
                WriteGeometry(dir, ReadGeometry());
                var colliders = UnityEngine.Object.FindObjectsOfType<Collider>().Where(c => c.enabled && c.gameObject.activeInHierarchy && !c.isTrigger).ToArray();
                using var csv = new StreamWriter(Path.Combine(dir, "mesh-colliders.csv"));
                csv.WriteLine("renderer,direct_enabled,same_hierarchy,aabb_overlap,aabb_contains_center");
                foreach (var renderer in UnityEngine.Object.FindObjectsOfType<MeshRenderer>())
                {
                    var bounds = renderer.bounds;
                    string name = renderer.name.Replace(',', '_').Replace('"', '_').Replace('\n', '_');
                    csv.WriteLine(Fields(name, colliders.Count(c => c.transform == renderer.transform),
                        colliders.Count(c => c.transform.IsChildOf(renderer.transform) || renderer.transform.IsChildOf(c.transform)),
                        colliders.Count(c => c.bounds.Intersects(bounds)), colliders.Count(c => c.bounds.Contains(bounds.center))));
                }
            }

            private static void RunE33(Snapshot scene, string root, E32Task task, string dir, Stopwatch watch, bool e34Oracle = false)
            {
                if (e34Oracle) ValidateE34Oracle(task);
                else if (task.rig?.Length > 0 || task.pool_override?.Length > 0 || task.rig_options?.Length > 0 ||
                    task.pool_size is < 64 or > 512 || task.generator is not ("G0" or "G1" or "G2" or "G3" or "G4") ||
                    task.selector is not ("S0" or "S1" or "S2" or "Braw" or "Bpath") ||
                    ((task.generator is "G2" or "G3" or "G4") && task.pool_size != 256))
                    throw new InvalidDataException("Invalid blind E33 task or hidden data presented to the candidate method.");
                using var stats = new E33Telemetry(dir, watch);
                E33Search search = null;
                E34Meshes geometry = null;
                double meshBuildSeconds = 0;
                try
                {
                    RunArm(scene, root, task, dir, watch, (arm, dark) =>
                    {
                        arm.Observer = stats.Sample;
                        if (e34Oracle && task.method == "K7-A") return task.rig;
                        if (task.mesh_free)
                        {
                            double before = watch.Elapsed.TotalSeconds;
                            geometry = new E34Meshes();
                            meshBuildSeconds = watch.Elapsed.TotalSeconds - before;
                        }
                        var oracle = e34Oracle ? task.pool_override : null;
                        search = new E33Search(arm, root, dark, dir, stats, geometry, oracle);
                        return search.Run(oracle, e34Oracle && task.method == "K7-B");
                    });
                    stats.Sample("complete");
                    search?.Audit();
                }
                catch (TimeLimit)
                {
                    stats.Sample("wall_clock");
                    File.WriteAllLines(Path.Combine(dir, "limited.csv"), new[] { "stop,elapsed_s,cameras,queried",
                        Fields("wall_clock_before_l0", watch.Elapsed.TotalSeconds, scene.Backend.RenderCount, search?.Count ?? 0) });
                }
                finally
                {
                    search?.Dispose();
                    if (geometry != null)
                        File.WriteAllLines(Path.Combine(dir, "mesh-filter.csv"), new[] { "queries,rejected,build_seconds,test_seconds",
                            Fields(geometry.Queries, geometry.Rejected, meshBuildSeconds, geometry.Seconds) });
                }
            }

            private sealed class E33Telemetry : IDisposable
            {
                private readonly Process process = Process.GetCurrentProcess();
                private readonly StreamWriter writer;
                private readonly Stopwatch watch;
                private double last = -1;
#if UNITY_EDITOR_WIN
                [StructLayout(LayoutKind.Sequential)]
                private struct MemoryCounters
                {
                    internal uint Size, Faults;
                    internal UIntPtr PeakWorking, Working, PeakPaged, Paged, PeakNonPaged, NonPaged, Pagefile, PeakPagefile, Private;
                }
                [DllImport("kernel32.dll")]
                private static extern IntPtr GetCurrentProcess();
                [DllImport("psapi.dll")]
                private static extern bool GetProcessMemoryInfo(IntPtr process, ref MemoryCounters counters, uint size);
#endif
                internal E33Telemetry(string dir, Stopwatch watch)
                {
                    this.watch = watch;
                    writer = new StreamWriter(Path.Combine(dir, "memory.csv"));
                    writer.WriteLine("stage,seconds,utc_ticks,cpu_working_bytes,cpu_private_bytes,managed_bytes,unity_allocated_bytes,unity_graphics_driver_bytes,thread_allocated_bytes,gc0,gc1,gc2");
                    Sample("start");
                }

                internal void Sample(string phase)
                {
                    double t = watch.Elapsed.TotalSeconds;
                    if (phase == "capture" && t - last < .25) return;
                    last = t;
                    process.Refresh();
                    long allocated = -1;
                    try { allocated = GC.GetAllocatedBytesForCurrentThread(); }
                    catch (NotImplementedException) { }
                    long working = process.WorkingSet64, committed = process.PrivateMemorySize64;
#if UNITY_EDITOR_WIN
                    var counters = new MemoryCounters { Size = (uint)Marshal.SizeOf<MemoryCounters>() };
                    if (GetProcessMemoryInfo(GetCurrentProcess(), ref counters, counters.Size))
                    {
                        working = (long)counters.Working.ToUInt64();
                        committed = (long)counters.Private.ToUInt64();
                    }
#endif
                    writer.WriteLine(Fields(phase, t, DateTime.UtcNow.Ticks, working, committed,
                        GC.GetTotalMemory(false), Profiler.GetTotalAllocatedMemoryLong(), Profiler.GetAllocatedMemoryForGraphicsDriver(),
                        allocated > 0 ? allocated : -1, GC.CollectionCount(0), GC.CollectionCount(1), GC.CollectionCount(2)));
                }

                public void Dispose() { writer.Dispose(); process.Dispose(); }
            }

            // Hash full-resolution evidence without putting the managed SHA implementation on the render path.
            private sealed class DictionaryDigest : IDisposable
            {
#if UNITY_EDITOR_WIN
                [DllImport("bcrypt.dll", CharSet = CharSet.Unicode, ExactSpelling = true)]
                private static extern int BCryptOpenAlgorithmProvider(out IntPtr handle, string id, string implementation, uint flags);
                [DllImport("bcrypt.dll")]
                private static extern int BCryptHash(IntPtr handle, IntPtr secret, uint secretSize, byte[] input, uint inputSize, [Out] byte[] output, uint outputSize);
                [DllImport("bcrypt.dll")]
                private static extern int BCryptCloseAlgorithmProvider(IntPtr handle, uint flags);
                private readonly IntPtr handle;
                private readonly byte[] digest = new byte[32];

                internal DictionaryDigest() { BCryptOpenAlgorithmProvider(out handle, "SHA256", null, 0); }
#endif
                internal string Hash(byte[] input)
                {
#if UNITY_EDITOR_WIN
                    if (handle != IntPtr.Zero && BCryptHash(handle, IntPtr.Zero, 0, input, (uint)input.Length, digest, (uint)digest.Length) == 0)
                        return BitConverter.ToString(digest).Replace("-", "").ToLowerInvariant();
#endif
                    return Sha(input);
                }

                public void Dispose()
                {
#if UNITY_EDITOR_WIN
                    if (handle != IntPtr.Zero) BCryptCloseAlgorithmProvider(handle, 0);
#endif
                }
            }

            private sealed partial class E33Search : IDisposable
            {
                private readonly Arm arm;
                private readonly string dir;
                private readonly E33Telemetry telemetry;
                private readonly StreamWriter points, proposals;
                private readonly float[] dark, target, y, capture, residual, mapped;
                private readonly byte[] bytes;
                private readonly DictionaryDigest digest;
                private readonly float[][] columns;
                private readonly FrameObjective raw, log;
                private readonly int[] views;
                private readonly List<Vector3> positions = new();
                private readonly List<double> energies = new();
                private readonly List<double> guideScore = new();
                private readonly List<Vector3> reserved = new();
                private readonly FreeSequence global;
                private GraphSearch graph;
                private OctreeSearch octree;
                private int round, attempts, blocked, duplicate, globals, fallback, guided;
                private double geometrySeconds, generationSeconds, olatSeconds, dictionarySeconds, scoringSeconds, selectorSeconds;
                private State final;
                internal int Count => positions.Count;

                internal E33Search(Arm arm, string root, float[] lmDark, string dir, E33Telemetry telemetry,
                    E34Meshes mesh = null, Vector3[] oracle = null)
                {
                    this.arm = arm; this.dir = dir; this.telemetry = telemetry;
                    var task = arm.Task;
                    var cameraIds = task.candidate_views?.Length > 0 ? task.candidate_views : task.views;
                    views = Arm.CaptureIndices(arm.Scene, cameraIds);
                    target = cameraIds.SequenceEqual(task.views) ? arm.Target :
                        Arm.LoadTarget(root, task.candidate_target_id, task.candidate_target_hash, views.Length * ChannelsPerView);
                    dark = cameraIds.SequenceEqual(task.views) ? lmDark : arm.Capture(Array.Empty<Lamp>(), LightShadows.Hard, "candidate_dark", views: views);
                    raw = new FrameObjective(target, Mapping.Raw, arm.Scale);
                    log = target == arm.Target ? arm.Log : new FrameObjective(target, Mapping.SignedLog, arm.Scale);
                    y = WeightedDifference(target, dark, raw.Weights);
                    capture = new float[y.Length]; residual = new float[y.Length]; mapped = new float[y.Length];
                    bytes = new byte[y.Length * sizeof(float)];
                    columns = new float[task.pool_size][];
                    bool LegalProposal(Vector3 p) => (mesh == null || mesh.Free(p)) && (oracle == null || !oracle.Any(q => TooClose(p, q, Separation)));
                    global = new FreeSequence(arm.Scene, task.seed, task.generator == "G1", arm.Watch,
                        mesh != null || oracle != null ? (Func<Vector3, bool>)LegalProposal : null);
                    points = new StreamWriter(Path.Combine(dir, "online-pool.csv"));
                    points.WriteLine("index,source,x,y,z,round,seconds,cameras,column_l2,guide_score,render_s,readback_s,column_sha256,proposals,collider_or_bounds,duplicates,global_stream_proposals,global_stream_blocked,global_stream_duplicates");
                    proposals = new StreamWriter(Path.Combine(dir, "proposal-trace.csv"));
                    proposals.WriteLine("round,attempt,source,parent,x,y,z,outcome,id,parent_score,child_score,seconds,cameras");
                    digest = new DictionaryDigest();
                }

                private double Now => arm.Watch.Elapsed.TotalSeconds;

                private void Trace(string source, int parent, Vector3 p, string outcome, int id = -1) =>
                    proposals.WriteLine(Fields(round, attempts, source, parent, Num(p.x), Num(p.y), Num(p.z), outcome, id,
                        parent >= 0 && parent < guideScore.Count ? Num(guideScore[parent]) : "", id >= 0 ? Num(guideScore[id]) : "",
                        Now, arm.Scene.Backend.RenderCount));

                private bool Free(Vector3 p)
                {
                    double start = Now;
                    bool legal = arm.Scene.Free(p);
                    geometrySeconds += Now - start;
                    return legal;
                }

                private bool Probe(Vector3 p, string source, int parent = -1, bool prevalidated = false, PoolEntry sample = null)
                {
                    arm.Check();
                    ++attempts;
                    if (!prevalidated && !Free(p)) { ++blocked; Trace(source, parent, p, "blocked"); return false; }
                    if (positions.Any(q => TooClose(p, q, Separation)) || (sample == null && reserved.Any(q => TooClose(p, q, Separation))))
                    { ++duplicate; Trace(source, parent, p, "duplicate_or_reserved"); return false; }
                    int id = Count;
                    double render = arm.Scene.Backend.RenderSeconds, readback = arm.Scene.Backend.ReadbackSeconds, start = Now;
                    if (e35Frames?.NeedsFrame == true && !e35Frames.Writing)
                    {
                        e35Frames.Transfer(p, bytes);
                        Buffer.BlockCopy(bytes, 0, capture, 0, bytes.Length);
                        e35ReuseSeconds += Now - start;
                    }
                    else
                    {
                        arm.Capture(new[] { Nominal(p) }, LightShadows.Hard, "dictionary", capture, views);
                        olatSeconds += Now - start;
                    }
                    start = Now;
                    var col = columns[id] = WeightedDifference(capture, dark, raw.Weights);
                    energies.Add(Math.Sqrt(Dot(col, col)));
                    Buffer.BlockCopy(capture, 0, bytes, 0, bytes.Length);
                    if (e35Frames?.NeedsFrame == true && e35Frames.Writing) e35Frames.Transfer(p, bytes);
                    string hash = digest.Hash(bytes);
                    positions.Add(p);
                    dictionarySeconds += Now - start;
                    start = Now;
                    guideScore.Add(GuideScore(id, residual));
                    scoringSeconds += Now - start;
                    points.WriteLine(Fields(id, source, Num(p.x), Num(p.y), Num(p.z), round, Now, arm.Scene.Backend.RenderCount,
                        energies[id], guideScore[id], arm.Scene.Backend.RenderSeconds - render, arm.Scene.Backend.ReadbackSeconds - readback,
                        hash, attempts, blocked, duplicate, sample?.Attempts, sample?.BoundOrCollider, sample?.Duplicate));
                    Trace(source, parent, p, "queried", id);
                    return true;
                }

                private PoolEntry NextGlobal()
                {
                    double start = Now;
                    var result = global.Next();
                    geometrySeconds += Now - start;
                    return result;
                }

                private bool AddGlobal(PoolEntry point, string reason)
                {
                    if (!Probe(point.Position, reason, prevalidated: true, sample: point)) return false;
                    ++globals;
                    if (reason == "fallback") ++fallback;
                    graph?.AddGlobal(Count - 1);
                    octree?.Add(Count - 1);
                    return true;
                }

                internal Lamp[] Run(Vector3[] oracle = null, bool fitAll = false)
                {
                    double start = Now, scoringStart = scoringSeconds;
                    Array.Copy(y, residual, y.Length);
                    if (oracle != null)
                    {
                        while (Count < columns.Length - oracle.Length) AddGlobal(NextGlobal(), "uniform");
                        foreach (var p in oracle)
                            if (!Probe(p, fitAll ? "fixed_position" : "oracle_injection"))
                                throw new InvalidDataException("Oracle position is illegal or not unique.");
                    }
                    else if (arm.Task.generator is "G0" or "G1")
                    {
                        while (Count < columns.Length) AddGlobal(NextGlobal(), arm.Task.generator == "G1" ? "halton" : "uniform");
                    }
                    else GenerateGuided();
                    generationSeconds = Now - start - geometrySeconds - olatSeconds - dictionarySeconds - (scoringSeconds - scoringStart);
                    telemetry.Sample("dictionary_complete");
                    start = Now;
                    using (var decisions = new StreamWriter(Path.Combine(dir, "selection-branches.csv")))
                    {
                        decisions.WriteLine("method,depth,ids,added,correlation,column_l2,converged,powers,raw_proxy,mapped_proxy_F,hard_F,kept,fallback");
                        final = fitAll ? FitOracle(decisions) : Select(Count, arm.Task.k, arm.Task.selector, decisions);
                    }
                    var initial = Assemble(final);
                    arm.ProxyLoss = final.Raw;
                    File.WriteAllLines(Path.Combine(dir, "selected.csv"), new[] { "slot,index,intensity,bound,column_l2" }.Concat(
                        final.Ids.Select((id, i) => Fields(i, id, initial[i].intensity, Bound(final.A[i]), energies[id]))));
                    selectorSeconds = Now - start;
                    telemetry.Sample("selector_complete");
                    return initial;
                }

                private void GenerateGuided()
                {
                    if (arm.Task.generator == "G3") graph = new GraphSearch(this);
                    if (arm.Task.generator == "G4") octree = new OctreeSearch(this);
                    for (int i = 0; i < 64; ++i) AddGlobal(NextGlobal(), "common_seed");
                    var common = Enumerable.Range(0, 48).Select(_ => NextGlobal()).ToArray();
                    reserved.AddRange(common.Select(p => p.Position));
                    using var rounds = new StreamWriter(Path.Combine(dir, "rounds.csv"));
                    rounds.WriteLine("round,provisional_ids,residual_sq,weak_columns,positive_scores,global_quota,guide_quota,guided,fallback,start_query,end_query,seconds,cameras");
                    int independent = 0;
                    for (int k = 0; k < arm.Task.k; ++k)
                    {
                        arm.Check(); round = k + 1;
                        int globalQuota = 48 * round / arm.Task.k - independent;
                        int localQuota = 144 * round / arm.Task.k - 144 * k / arm.Task.k;
                        int first = Count;
                        var part = Select(Count, k, "S0");
                        Residual(y, columns, part.Ids, part.A, residual);
                        var rss = Dot(residual, residual);
                        double start = Now;
                        for (int i = 0; i < Count; ++i) guideScore[i] = GuideScore(i, residual);
                        scoringSeconds += Now - start;
                        for (int i = 0; i < globalQuota; ++i) AddGlobal(common[independent++], "global_reserve");
                        int positive = guideScore.Count(s => s > 0);
                        int goal = Count + localQuota, prevGuided = guided, prevFallback = fallback;
                        if (positive > 0)
                        {
                            if (graph != null) graph.Expand(goal);
                            else if (octree != null) octree.Expand(goal);
                            else ExpandLocal(goal, part);
                        }
                        guided += Count - (goal - localQuota);
                        if (Count < goal) Trace("fallback", -1, Vector3.zero, positive == 0 ? "no_positive_scores" : "frontier_exhausted");
                        while (Count < goal) AddGlobal(NextGlobal(), "fallback");
                        rounds.WriteLine(Fields(round, Ids(part), rss, energies.Count(e => e < ColumnFloor), positive, globalQuota,
                            localQuota, guided - prevGuided, fallback - prevFallback, first, Count, Now, arm.Scene.Backend.RenderCount));
                    }
                    if (Count != columns.Length) throw new InvalidDataException("Adaptive count differs from the frozen query budget.");
                }

                private double GuideScore(int id, float[] r) => energies[id] < ColumnFloor ? 0 :
                    Math.Max(0, Dot(r, columns[id])) / energies[id];

                public void Dispose()
                {
                    graph?.Dispose(); octree?.Dispose(); points.Dispose(); proposals.Dispose(); digest.Dispose();
                    File.WriteAllLines(Path.Combine(dir, "candidate-timing.csv"), new[] {
                        "queried,global,guided,fallback,probe_attempts,blocked,duplicate_or_reserved,weak_columns,geometry_s,generation_other_s,olat_s,dictionary_compute_s,scoring_s,selection_s,columns_bytes",
                        Fields(Count, globals, guided, fallback, attempts, blocked, duplicate, energies.Count(e => e < ColumnFloor), geometrySeconds,
                            generationSeconds, olatSeconds, dictionarySeconds, scoringSeconds, selectorSeconds, (long)Count * y.Length * sizeof(float)) });
                }
            }
        }
    }
}
