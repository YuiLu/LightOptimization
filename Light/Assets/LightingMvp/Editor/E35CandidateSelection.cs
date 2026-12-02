using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using UnityEngine;
using Random = System.Random;
using static LightingMvp.Editor.NativeExperimentRendering;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed partial class E32Candidate
        {
            private static void RunE35(Snapshot scene, string root, E32Task task, string dir, Stopwatch watch, bool oracle = false)
            {
                if (task.rig?.Length > 0 || task.rig_options?.Length > 0 || task.mesh_free || task.views.Length != 1 ||
                    task.candidate_views?.Length > 0 || task.generator != "G0" || task.pool_size is not (64 or 256 or 512 or 1024) ||
                    task.selector is not ("S0" or "S-B16" or "S-Swap" or "S-HardTop8") ||
                    (oracle ? task.k != 7 || task.pool_size != 256 || task.pool_override?.Length != 7 : task.pool_override?.Length > 0))
                    throw new InvalidDataException("Invalid E35 task or implicit Oracle data.");
                var injected = oracle ? task.pool_override : null;
                task.pool_override = null;
                using var stats = new E33Telemetry(dir, watch);
                E33Search search = null;
                try
                {
                    RunArm(scene, root, task, dir, watch, (arm, dark) =>
                    {
                        arm.Observer = stats.Sample;
                        int prime = 0;
                        if (task.write_shared_columns || task.scene is "e35-museum" or "e35-alchemist")
                        {
                            var a = arm.Capture(Array.Empty<Lamp>(), LightShadows.Hard, "dictionary_dark_prime");
                            dark = arm.Capture(Array.Empty<Lamp>(), LightShadows.Hard, "dictionary_dark_prime");
                            if (!a.SequenceEqual(dark)) throw new InvalidDataException("Shared dictionary dark radiance did not repeat.");
                            prime = 2;
                        }
                        using var shared = string.IsNullOrEmpty(task.shared_columns) ? null : new E35PoolFrames(root, task, scene, dark);
                        search = new E33Search(arm, root, dark, dir, stats);
                        return search.RunE35(injected, shared, prime);
                    });
                    stats.Sample("complete");
                }
                catch (TimeLimit)
                {
                    File.WriteAllLines(Path.Combine(dir, "limited.csv"), new[] { "stop,elapsed_s,cameras,queried",
                        Fields("wall_clock_before_l0", watch.Elapsed.TotalSeconds, scene.Backend.RenderCount, search?.Count ?? 0) });
                }
                finally { search?.Dispose(); }
            }

            private sealed class E35PoolFrames : IDisposable
            {
                private readonly BinaryWriter writer;
                private readonly BinaryReader reader;
                private readonly int points;
                private int processed;
                internal bool Writing => writer != null;
                internal int Prefix => points;
                internal bool NeedsFrame => processed < points;

                internal E35PoolFrames(string root, E32Task task, Snapshot scene, float[] dark)
                {
                    bool natural = task.scene == "inside-stage" && task.pool_size == 256 && task.shared_prefix == 0;
                    bool geometry = (task.scene is "e35-museum" or "e35-alchemist") && task.shared_prefix == 64 &&
                        task.pool_size == (task.write_shared_columns ? 64 : 256);
                    if (task.shared_columns.Any(c => !char.IsLetterOrDigit(c) && c != '-') || !natural && !geometry)
                        throw new InvalidDataException("Unexpected shared native dictionary key.");
                    points = natural ? task.pool_size : task.shared_prefix;
                    string scope = task.target_hash + ":" + task.scene_hash + ":" + task.seed + ":" + points + ":" +
                        Sha(System.Text.Encoding.UTF8.GetBytes(JsonUtility.ToJson(scene.Receipt.camera_ids[0])));
                    var cache = Path.Combine(root, "dictionaries");
                    Directory.CreateDirectory(cache);
                    string path = Path.Combine(cache, task.shared_columns + ".f32");
                    if (task.write_shared_columns)
                    {
                        writer = new BinaryWriter(File.Create(path));
                        writer.Write(scope);
                        writer.Write(Pack(dark));
                    }
                    else
                    {
                        reader = new BinaryReader(File.OpenRead(path));
                        if (reader.ReadString() != scope)
                            throw new InvalidDataException("Shared native dictionary camera, scene, seed or target changed.");
                        var bytes = new byte[dark.Length * sizeof(float)];
                        Read(bytes);
                        Buffer.BlockCopy(bytes, 0, dark, 0, bytes.Length);
                    }
                }

                private void Read(byte[] bytes)
                {
                    int filled = 0;
                    while (filled < bytes.Length)
                    {
                        int count = reader.Read(bytes, filled, bytes.Length - filled);
                        if (count == 0) throw new EndOfStreamException("Truncated shared native OLAT capture.");
                        filled += count;
                    }
                }

                internal void Transfer(Vector3 p, byte[] bytes)
                {
                    if (Writing)
                    {
                        writer.Write(p.x); writer.Write(p.y); writer.Write(p.z);
                        writer.Write(bytes);
                    }
                    else
                    {
                        if (p.x != reader.ReadSingle() || p.y != reader.ReadSingle() || p.z != reader.ReadSingle())
                            throw new InvalidDataException("Shared native OLAT position changed.");
                        Read(bytes);
                    }
                    ++processed;
                }

                internal void VerifyComplete()
                {
                    if (processed != points || reader != null && reader.BaseStream.Position != reader.BaseStream.Length)
                        throw new InvalidDataException("Shared native dictionary length changed.");
                    writer?.Flush();
                }

                public void Dispose() { writer?.Dispose(); reader?.Dispose(); }
            }

            private sealed partial class E33Search
            {
                private const int E35Expansions = 8, E35BeamWidth = 16, E35HardLimit = 8;
                private Dictionary<(int, int), double> e35Gram;
                private Dictionary<string, State> e35Fits;
                private double[] e35Products;
                private double e35TargetEnergy;
                private int e35ProxyEvaluations;
                private E35PoolFrames e35Frames;
                private double e35ReuseSeconds;

                internal Lamp[] RunE35(Vector3[] injected, E35PoolFrames shared, int prime)
                {
                    e35Frames = shared;
                    Array.Copy(y, residual, y.Length);
                    double positionsStart = Now;
                    var hypotheses = Enumerable.Range(0, columns.Length - (injected?.Length ?? 0)).Select(_ => NextGlobal()).ToList();
                    if (injected != null)
                    {
                        foreach (var p in injected)
                        {
                            if (!Free(p) || hypotheses.Any(x => TooClose(x.Position, p, Separation)))
                                throw new InvalidDataException("Frozen Oracle set would change the first 249 uniform positions.");
                            hypotheses.Add(new PoolEntry { Position = p, Source = "uniform" });
                        }
                        var rng = new Random(arm.Task.seed ^ 0x35C8129);
                        for (int i = hypotheses.Count - 1; i > 0; --i)
                        {
                            int j = rng.Next(i + 1);
                            (hypotheses[i], hypotheses[j]) = (hypotheses[j], hypotheses[i]);
                        }
                    }
                    double positionSeconds = Now - positionsStart;
                    foreach (var p in hypotheses)
                        if (!AddGlobal(p, "uniform")) throw new InvalidDataException("Frozen candidate pool contains duplicate centers.");
                    shared?.VerifyComplete();
                    telemetry.Sample("dictionary_complete");
                    double selectionStart = Now;
                    var greedy = Select(Count, arm.Task.k, "S0");
                    greedy.Mapped = Mapped(greedy);
                    IEnumerable<State> proposals = new[] { greedy };
                    if (arm.Task.selector != "S0")
                    {
                        e35Gram = new Dictionary<(int, int), double>();
                        e35Fits = new Dictionary<string, State>();
                        e35Products = columns.Select(c => Dot(y, c)).ToArray();
                        e35TargetEnergy = Dot(y, y);
                        proposals = arm.Task.selector switch {
                            "S-B16" => Beam35(),
                            "S-Swap" => Swap35(greedy),
                            "S-HardTop8" => proposals.Concat(Beam35()).Concat(Swap35(greedy)),
                            _ => throw new InvalidDataException("Unknown E35 selector.")
                        };
                    }
                    var finalists = proposals.GroupBy(Canonical).Select(g => g.OrderBy(x => x.Mapped).First())
                        .OrderBy(x => x.Mapped).ThenBy(Canonical, StringComparer.Ordinal).Take(E35HardLimit).ToArray();
                    selectorSeconds = Now - selectionStart;
                    double hardStart = Now;
                    State best = null;
                    foreach (var state in finalists)
                    {
                        NativeScore(state, "support_hard_rerank");
                        if (best == null || state.Hard < best.Hard)
                        {
                            best = state;
                            arm.CandidateInitialRgb = (float[])capture.Clone();
                        }
                    }
                    double hardSeconds = Now - hardStart;
                    final = best;
                    var chosen = Assemble(final);
                    arm.ProxyLoss = final.Raw;
                    int reused = shared != null && !shared.Writing ? shared.Prefix : 0;
                    File.WriteAllLines(Path.Combine(dir, "e35-budget.csv"), new[] {
                        "position_generation_s,dictionary_capture_s,dictionary_compute_s,selection_s,hard_rerank_s,olat_images,hard_rerank_images,proxy_evaluations,dictionary_prime_images,reused_olat_columns",
                        Fields(positionSeconds, olatSeconds, dictionarySeconds + e35ReuseSeconds,
                            selectorSeconds, hardSeconds, Count - reused, finalists.Length,
                            e35ProxyEvaluations + 1, prime, reused) });
                    using (var log = new StreamWriter(Path.Combine(dir, "support-rerank.csv")))
                    {
                        log.WriteLine("proxy_order,ids,powers,raw_proxy_F,log_proxy_F,hard_F,nnls_converged,nnls_kkt,lower,upper,chosen");
                        for (int i = 0; i < finalists.Length; ++i)
                        {
                            var state = finalists[i];
                            log.WriteLine(Fields(i + 1, Ids(state), Powers(state), state.Raw, state.Mapped, state.Hard, state.Converged, Kkt(state),
                                state.A.Count(x => Bound(x) == "lower"), state.A.Count(x => Bound(x) == "upper"), state == final));
                        }
                    }
                    File.WriteAllLines(Path.Combine(dir, "selected.csv"), new[] { "slot,index,intensity,bound,column_l2" }.Concat(
                        final.Ids.Select((id, i) => Fields(i, id, chosen[i].intensity, Bound(final.A[i]), energies[id]))));
                    telemetry.Sample("selector_complete");
                    return chosen;
                }

                private double Pair35(int a, int b)
                {
                    var key = a <= b ? (a, b) : (b, a);
                    if (!e35Gram.TryGetValue(key, out var value)) e35Gram.Add(key, value = Dot(columns[a], columns[b]));
                    return value;
                }

                private State Fit35(IEnumerable<int> support)
                {
                    arm.Check();
                    var ids = support.OrderBy(x => x).ToArray();
                    string key = string.Join(";", ids);
                    if (e35Fits.TryGetValue(key, out var found)) return found;
                    var b = ids.Select(i => e35Products[i]).ToArray();
                    var gram = new double[ids.Length, ids.Length];
                    for (int i = 0; i < ids.Length; ++i)
                        for (int j = 0; j <= i; ++j) gram[i, j] = gram[j, i] = Pair35(ids[i], ids[j]);
                    var fit = FitCoordinates(b, gram, Array.Empty<double>());
                    double rawF = e35TargetEnergy;
                    for (int i = 0; i < ids.Length; ++i)
                    {
                        rawF -= 2 * fit.amplitude[i] * b[i];
                        for (int j = 0; j < ids.Length; ++j) rawF += fit.amplitude[i] * gram[i, j] * fit.amplitude[j];
                    }
                    var state = new State { Ids = ids, A = fit.amplitude, Converged = fit.converged, Raw = Math.Max(0, rawF) };
                    state.Mapped = Mapped(state);
                    ++e35ProxyEvaluations;
                    return e35Fits[key] = state;
                }

                // A signed-log tangent supplies their proposal order. Full bounded-refit signed-log scores decide the support.
                private int[] Propose35(State state, int count, int[] excluded = null)
                {
                    ComposeProxy(state);
                    log.Evaluate(mapped, residual);
                    for (int i = 0; i < residual.Length; ++i)
                        residual[i] = (float)(-residual[i] * (log.Weights[0] / raw.Weights[0]) / (log.Scale + Math.Abs(mapped[i])));
                    var rows = new List<(int Id, double Score)>();
                    for (int i = 0; i < Count; ++i)
                    {
                        if (i % 32 == 0) arm.Check();
                        if (state.Ids.Contains(i) || (excluded != null && excluded.Contains(i))) continue;
                        rows.Add((i, energies[i] < ColumnFloor ? 0 : Dot(residual, columns[i]) / energies[i]));
                    }
                    return rows.OrderByDescending(x => x.Score).ThenBy(x => x.Id).Take(count).Select(x => x.Id).ToArray();
                }

                private static State[] Best35(IEnumerable<State> states, int count) => states.Distinct().OrderBy(x => x.Mapped)
                    .ThenBy(Canonical, StringComparer.Ordinal).Take(count).ToArray();

                private State[] Beam35()
                {
                    var beam = new[] { Fit35(Array.Empty<int>()) };
                    for (int k = 0; k < arm.Task.k; ++k)
                    {
                        var children = new List<State>();
                        foreach (var state in beam)
                            foreach (int id in Propose35(state, E35Expansions)) children.Add(Fit35(state.Ids.Append(id)));
                        beam = Best35(children, E35BeamWidth);
                    }
                    return beam;
                }

                private State[] Swap35(State start)
                {
                    var current = start;
                    var visited = new List<State> { start };
                    for (int sweep = 0; sweep < 2; ++sweep)
                    {
                        var moves = new List<State> { current };
                        foreach (int first in current.Ids)
                        {
                            var reduced = Fit35(current.Ids.Where(i => i != first));
                            foreach (int id in Propose35(reduced, E35Expansions, current.Ids))
                                moves.Add(Fit35(reduced.Ids.Append(id)));
                            foreach (int second in reduced.Ids.Where(i => i > first))
                            {
                                var twoOut = Fit35(reduced.Ids.Where(i => i != second));
                                // A 2-for-1 move inserts a new position, then refills the last slot to keep K fixed.
                                foreach (int id in Propose35(twoOut, 2, current.Ids))
                                {
                                    var partial = Fit35(twoOut.Ids.Append(id));
                                    foreach (int refill in Propose35(partial, 1)) moves.Add(Fit35(partial.Ids.Append(refill)));
                                }
                            }
                        }
                        var best = Best35(moves, E35HardLimit);
                        visited.AddRange(best);
                        if (!(best[0].Mapped < current.Mapped - 1e-10)) break;
                        current = best[0];
                    }
                    return Best35(visited, E35HardLimit);
                }
            }
        }
    }
}
