using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;
using static LightingMvp.Editor.NativeExperimentRendering;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed partial class E32Candidate
        {
            private sealed partial class E33Search
            {
                private sealed class State
                {
                    internal int[] Ids = Array.Empty<int>();
                    internal double[] A = Array.Empty<double>();
                    internal double Correlation, Raw, Mapped = double.NaN, Hard = double.NaN;
                    internal bool Converged = true;
                    internal int Added => Ids[Ids.Length - 1];
                }

                private (int Id, double Score)[] Rank(State current, int count, bool timed)
                {
                    double start = Now;
                    Residual(y, columns, current.Ids, current.A, residual);
                    var result = new List<(int, double)>(count - current.Ids.Length);
                    for (int i = 0; i < count; ++i)
                    {
                        if (timed && i % 16 == 0) arm.Check();
                        if (!current.Ids.Contains(i))
                            result.Add((i, energies[i] >= ColumnFloor ? Dot(residual, columns[i]) / energies[i] : 0));
                    }
                    var rank = result.OrderByDescending(x => x.Item2 > 0)
                        .ThenByDescending(x => x.Item2 > 0 ? x.Item2 : energies[x.Item1]).ThenBy(x => x.Item1).ToArray();
                    if (timed) scoringSeconds += Now - start;
                    return rank;
                }

                private State Extend(State parent, int id, double correlation)
                {
                    var set = parent.Ids.Append(id).ToArray();
                    var fit = Fit(columns, y, set, parent.A);
                    Residual(y, columns, set, fit.amplitude, residual);
                    return new State { Ids = set, A = fit.amplitude, Converged = fit.converged,
                        Raw = Dot(residual, residual), Correlation = correlation };
                }

                private double Mapped(State state)
                {
                    ComposeProxy(state);
                    return log.Evaluate(mapped);
                }

                private void ComposeProxy(State state)
                {
                    Array.Copy(dark, mapped, dark.Length);
                    for (int a = 0; a < state.Ids.Length; ++a)
                    {
                        var col = columns[state.Ids[a]];
                        for (int v = 0, i = 0; v < raw.Weights.Length; ++v)
                        {
                            double scale = state.A[a] / raw.Weights[v];
                            int end = i + ChannelsPerView;
                            for (; i < end; ++i) mapped[i] += (float)(scale * col[i]);
                        }
                    }
                }

                private Lamp[] Assemble(State state) => state.Ids.Select((id, i) => new Lamp {
                    p = positions[id], intensity = (float)(state.A[i] * Reference) }).ToArray();

                private static string Ids(State state) => string.Join(";", state.Ids);
                private static string Canonical(State state) => string.Join(";", state.Ids.OrderBy(x => x).Select(i => i.ToString("D4")));
                private static string Powers(State state) => string.Join(";", state.A.Select(a => Num(a * Reference)));
                private static string Bound(double a) => a <= PowerMin / Reference + 1e-8 ? "lower" :
                    a >= PowerMax / Reference - 1e-8 ? "upper" : "interior";

                private void NativeScore(State state, string stage)
                {
                    var rig = Assemble(state);
                    arm.Capture(rig, LightShadows.Hard, stage, capture, views);
                    state.Hard = log.Evaluate(capture);
                    if (rig.Length == arm.Task.k && arm.Task.views.SequenceEqual(arm.Task.candidate_views ?? arm.Task.views))
                        arm.Record(stage, rig, state.Hard);
                }

                private void Branch(StreamWriter output, string method, int depth, State state, bool kept)
                {
                    output?.WriteLine(Fields(method, depth, Ids(state), state.Added, state.Correlation, energies[state.Added],
                        state.Converged, Powers(state), state.Raw, state.Mapped, state.Hard, kept, state.Correlation <= 0));
                }

                private State Select(int count, int k, string method, StreamWriter decisions = null, bool timed = true)
                {
                    bool beam = method is "S2" or "Braw";
                    var active = new List<State> { new State { Raw = Dot(y, y) } };
                    for (int depth = 1; depth <= k; ++depth)
                    {
                        var next = new List<State>();
                        foreach (var parent in active)
                        {
                            var rank = Rank(parent, count, timed);
                            foreach (var (id, corr) in rank.Take(method == "S0" ? 1 : 4))
                            {
                                if (timed) arm.Check();
                                var state = Extend(parent, id, corr);
                                if (method is "S2" or "Bpath" || decisions != null) state.Mapped = Mapped(state);
                                if (method == "S1") NativeScore(state, "shortlist_hard");
                                next.Add(state);
                            }
                        }
                        if (method == "S1") active = next.OrderBy(s => s.Hard).ThenBy(s => Canonical(s), StringComparer.Ordinal).Take(1).ToList();
                        else if (method == "S0") active = next;
                        else
                        {
                            active = next.OrderBy(s => method == "Braw" ? s.Raw : s.Mapped)
                                .ThenBy(Canonical, StringComparer.Ordinal).GroupBy(Canonical).Select(g => g.First())
                                .Take(beam ? 4 : 1).ToList();
                        }
                        foreach (var state in next) Branch(decisions, method, depth, state, active.Contains(state));
                    }
                    if (beam)
                    {
                        foreach (var state in active) NativeScore(state, "beam_final_hard");
                        var best = active.OrderBy(s => s.Hard).ThenBy(Canonical, StringComparer.Ordinal).First();
                        foreach (var state in active) Branch(decisions, method + "-finalist", k, state, state == best);
                        return best;
                    }
                    return active.Single();
                }

                private double Kkt(State state)
                {
                    double maximum = 0;
                    for (int i = 0; i < state.Ids.Length; ++i)
                    {
                        var col = columns[state.Ids[i]];
                        double gradient = -Dot(col, y);
                        for (int j = 0; j < state.Ids.Length; ++j) gradient += Dot(col, columns[state.Ids[j]]) * state.A[j];
                        string bound = Bound(state.A[i]);
                        double violation = bound == "lower" ? Math.Max(0, -gradient) : bound == "upper" ? Math.Max(0, gradient) : Math.Abs(gradient);
                        maximum = Math.Max(maximum, violation);
                    }
                    return maximum;
                }

                private double Cosine(int a, int b) => energies[a] * energies[b] < ColumnFloor * ColumnFloor ? 0 :
                    Dot(columns[a], columns[b]) / (energies[a] * energies[b]);

                private void AuditGreedy(int count, StreamWriter writer)
                {
                    var part = new State();
                    for (int depth = 1; depth <= arm.Task.k; ++depth)
                    {
                        var rank = Rank(part, count, false);
                        var top = rank[0];
                        var next = Extend(part, top.Id, top.Score);
                        double start = Now;
                        int images = arm.Scene.Backend.RenderCount;
                        var image = arm.Scene.Capture(Assemble(next), LightShadows.Hard, capture, indices: views);
                        next.Hard = log.Evaluate(image);
                        next.Mapped = Mapped(next);
                        double auditSeconds = Now - start;
                        images = arm.Scene.Backend.RenderCount - images;
                        double kkt = Kkt(next);
                        foreach (var (id, score) in rank)
                        {
                            double alignment = part.Ids.Length > 0 ? part.Ids.Max(j => Cosine(id, j)) : 0;
                            bool selected = id == top.Id;
                            writer.WriteLine(Fields(depth, id, selected, score, Math.Max(0, score), energies[id], alignment,
                                selected ? Ids(next) : "", selected ? Powers(next) : "", selected ? string.Join(";", next.A.Select(Bound)) : "",
                                selected ? next.Converged.ToString() : "", selected ? Num(kkt) : "", selected ? Num(next.Raw) : "",
                                selected ? Num(next.Mapped) : "", selected ? Num(next.Hard) : "", selected && score <= 0,
                                selected ? images : 0, selected ? auditSeconds : 0));
                        }
                        part = next;
                    }
                }

                internal void Audit()
                {
                    double start = Now;
                    int before = arm.Scene.Backend.RenderCount;
                    using (var w = new StreamWriter(Path.Combine(dir, "query-checkpoints.csv")))
                    {
                        w.WriteLine("query,available,ids,rig_xyzI,raw_proxy,mapped_proxy_F,converged,max_selected_cosine");
                        foreach (int n in new[] { 64, 128, 192, 256, 512 }.Where(n => n <= arm.Task.pool_size))
                        {
                            if (n > Count) { w.WriteLine(Fields(n, false)); continue; }
                            var state = n == Count && arm.Task.selector == "S0" ? final : Select(n, arm.Task.k, "S0", timed: false);
                            double cos = state.Ids.SelectMany((a, i) => state.Ids.Take(i).Select(b => Cosine(a, b))).DefaultIfEmpty(0).Max();
                            var rig = Assemble(state);
                            w.WriteLine(Fields(n, true, Ids(state), string.Join(";", rig.SelectMany(l => new[] { l.p.x, l.p.y, l.p.z, l.intensity }).Select(v => Num(v))),
                                state.Raw, double.IsNaN(state.Mapped) ? Mapped(state) : state.Mapped, state.Converged, cos));
                        }
                    }
                    if (arm.Task.audit)
                    {
                        using var w = new StreamWriter(Path.Combine(dir, "selection-audit.csv"));
                        w.WriteLine("insertion,index,chosen,correlation,positive_corr,column_l2,max_cosine_to_active,active_ids,powers,bounds,converged,kkt,raw_proxy,mapped_proxy_F,native_partial_F,fallback,audit_cameras,audit_seconds");
                        AuditGreedy(Count, w);
                    }
                    if (arm.Task.export_dictionary)
                    {
                        using var stream = File.Create(Path.Combine(dir, "dictionary.f32"));
                        for (int i = 0; i < Count; ++i)
                        {
                            Buffer.BlockCopy(columns[i], 0, bytes, 0, bytes.Length);
                            stream.Write(bytes, 0, bytes.Length);
                        }
                        File.WriteAllBytes(Path.Combine(dir, "dark.rgb"), Pack(dark));
                        File.WriteAllText(Path.Combine(dir, "raw-weights.csv"), string.Join(",", raw.Weights.Select(Num)) + "\n");
                    }
                    File.WriteAllLines(Path.Combine(dir, "offline-timing.csv"), new[] { "seconds,cameras",
                        Fields(Now - start, arm.Scene.Backend.RenderCount - before) });
                }
            }
        }
    }
}
