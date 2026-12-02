using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed partial class E32Candidate
        {
            private sealed partial class E33Search
            {
                private static readonly Vector3Int[] Directions = (from x in Enumerable.Range(-1, 3)
                    from y in Enumerable.Range(-1, 3) from z in Enumerable.Range(-1, 3)
                    where x != 0 || y != 0 || z != 0 select new Vector3Int(x, y, z)).ToArray();

                private void ExpandLocal(int goal, State part)
                {
                    var centers = new List<int>();
                    foreach (int id in Enumerable.Range(0, Count).Where(i => !part.Ids.Contains(i) && guideScore[i] > 0)
                        .OrderByDescending(i => guideScore[i]).ThenBy(i => i))
                    {
                        if (centers.Any(i => TooClose(positions[i], positions[id], .5f))) continue;
                        centers.Add(id);
                        Trace("local_center", id, positions[id], "chosen_center");
                        if (centers.Count == 4) break;
                    }
                    foreach (float step in new[] { .5f, .25f })
                        foreach (var direction in Directions)
                            foreach (int center in centers)
                            {
                                if (Count >= goal) return;
                                Probe(positions[center] + step * (Vector3)direction, step == .5f ? "local_050" : "local_025", center);
                            }
                }

                private sealed class GraphSearch : IDisposable
                {
                    private const float Step = .25f;
                    private static readonly Vector3Int[] Adjacency = Directions.OrderBy(v => v.sqrMagnitude).ToArray();
                    private readonly E33Search search;
                    private readonly StreamWriter journal;
                    private readonly Vector3Int last;
                    private readonly Dictionary<Vector3Int, bool> legal = new();
                    private readonly Dictionary<Vector3Int, int> queried = new();
                    private readonly Dictionary<int, Vertex> vertices = new();
                    private readonly HashSet<Vector3Int> suppressed = new();
                    private int edges, pops, tests, observedEdges;
                    private double elapsed;

                    private sealed class Vertex
                    {
                        internal Vector3Int Grid;
                        internal bool Global;
                        internal int Cursor;
                    }

                    internal GraphSearch(E33Search search)
                    {
                        this.search = search;
                        var span = search.arm.Scene.Max - search.arm.Scene.Min;
                        last = Vector3Int.FloorToInt(span / Step);
                        journal = new StreamWriter(Path.Combine(search.dir, "graph-frontier.csv"));
                        journal.WriteLine("round,event,parent,child,gx,gy,gz,px,py,pz,parent_score,child_score,edge_length_m,queue_depth,seconds,cameras");
                    }

                    private Vector3 Point(Vector3Int node) => search.arm.Scene.Min + (Vector3)node * Step;

                    private bool Legal(Vector3Int node)
                    {
                        if (node.x < 0 || node.y < 0 || node.z < 0 || node.x > last.x || node.y > last.y || node.z > last.z) return false;
                        if (legal.TryGetValue(node, out bool result)) return result;
                        ++tests;
                        return legal[node] = search.Free(Point(node));
                    }

                    private Vector3Int Closest(Vector3 point)
                    {
                        var scaled = (point - search.arm.Scene.Min) / Step;
                        var home = Vector3Int.RoundToInt(scaled);
                        var delta = scaled - (Vector3)home;
                        float extra = Mathf.Max(Mathf.Abs(delta.x), Mathf.Abs(delta.y), Mathf.Abs(delta.z));
                        var best = new Vector3Int(-1, -1, -1);
                        float distance = float.PositiveInfinity;
                        int maxShell = Mathf.Max(last.x + 1, last.y + 1, last.z + 1);
                        for (int shell = 0; shell <= maxShell; ++shell)
                        {
                            search.arm.Check();
                            for (int x = -shell; x <= shell; ++x)
                                for (int y = -shell; y <= shell; ++y)
                                    for (int z = -shell; z <= shell; ++z)
                                    {
                                        if (Mathf.Max(Mathf.Abs(x), Mathf.Abs(y), Mathf.Abs(z)) != shell) continue;
                                        var next = home + new Vector3Int(x, y, z);
                                        float d = (Point(next) - point).sqrMagnitude;
                                        if (d < distance && Legal(next)) { distance = d; best = next; }
                                    }
                            float lower = (shell + 1 - extra) * Step;
                            if (distance <= lower * lower) break;
                        }
                        return best;
                    }

                    private void Event(string action, int parent, Vector3Int grid, int child, int queue)
                    {
                        var p = Point(grid);
                        var from = search.positions[parent];
                        journal.WriteLine(Fields(search.round, action, parent, child, grid.x, grid.y, grid.z, Num(p.x), Num(p.y), Num(p.z),
                            search.guideScore[parent], child >= 0 ? Num(search.guideScore[child]) : "",
                            Vector3.Distance(from, p), queue, search.Now, search.arm.Scene.Backend.RenderCount));
                    }

                    internal void AddGlobal(int id)
                    {
                        double start = search.Now;
                        var grid = Closest(search.positions[id]);
                        if (grid.x >= 0)
                        {
                            vertices[id] = new Vertex { Global = true, Grid = grid };
                            ++edges;
                            if (queried.TryGetValue(grid, out int neighbor)) ++observedEdges;
                            else neighbor = -1;
                            Event("global_attachment", id, grid, neighbor, 0);
                        }
                        else Event("no_legal_attachment", id, grid, -1, 0);
                        elapsed += search.Now - start;
                    }

                    private static bool HasNext(Vertex v) => v.Cursor < (v.Global ? 1 : Adjacency.Length);

                    internal void Expand(int goal)
                    {
                        double start = search.Now, olat = search.olatSeconds, geometry = search.geometrySeconds,
                            dictionary = search.dictionarySeconds, scoring = search.scoringSeconds;
                        var queue = new SortedSet<(double Neg, int Id)>();
                        void Enqueue(int id)
                        {
                            if (!HasNext(vertices[id]) || search.guideScore[id] <= 0) return;
                            queue.Add((-search.guideScore[id], id));
                        }
                        foreach (int id in vertices.Keys) Enqueue(id);
                        while (search.Count < goal && queue.Count > 0)
                        {
                            search.arm.Check();
                            var item = queue.Min;
                            queue.Remove(item);
                            int parent = item.Id;
                            var v = vertices[parent];
                            ++pops;
                            Event("pop", parent, v.Grid, -1, queue.Count);
                            int rendered = 0;
                            while (rendered < 2 && search.Count < goal && HasNext(v))
                            {
                                var neighbor = v.Global ? v.Grid : v.Grid + Adjacency[v.Cursor];
                                ++v.Cursor;
                                if (!Legal(neighbor)) { Event("blocked_node", parent, neighbor, -1, queue.Count); continue; }
                                if (!v.Global) ++edges;
                                if (queried.TryGetValue(neighbor, out int seen))
                                { ++observedEdges; Event("already_queried", parent, neighbor, seen, queue.Count); continue; }
                                if (suppressed.Contains(neighbor)) { Event("previously_suppressed", parent, neighbor, -1, queue.Count); continue; }
                                if (!search.Probe(Point(neighbor), "grid", parent, true))
                                { suppressed.Add(neighbor); Event("duplicate_or_reserved", parent, neighbor, -1, queue.Count); continue; }
                                int child = search.Count - 1;
                                queried.Add(neighbor, child);
                                vertices.Add(child, new Vertex { Grid = neighbor });
                                ++rendered;
                                ++observedEdges;
                                Event("queried", parent, neighbor, child, queue.Count);
                                Enqueue(child);
                            }
                            Enqueue(parent);
                        }
                        elapsed += search.Now - start - (search.olatSeconds - olat) - (search.dictionarySeconds - dictionary) -
                            (search.geometrySeconds - geometry) - (search.scoringSeconds - scoring);
                    }

                    public void Dispose()
                    {
                        journal.Dispose();
                        File.WriteAllLines(Path.Combine(search.dir, "graph-stats.csv"), new[] {
                            "geometric_tests,known_legal_nodes,queried_grid,extra_vertices,legal_edge_visits,observed_edge_visits,pops,suppressed,frontier_s",
                            Fields(tests, legal.Values.Count(x => x), queried.Count, vertices.Count - queried.Count, edges, observedEdges, pops, suppressed.Count, elapsed) });
                    }
                }

                private sealed class OctreeSearch : IDisposable
                {
                    private const float Side = 1.6f;
                    private const int MaxDepth = 4;
                    private readonly E33Search search;
                    private readonly Dictionary<Vector3Int, Cell> roots = new();
                    private readonly List<Cell> cells = new();
                    private readonly StreamWriter journal;
                    private readonly Vector3Int rootCount;
                    private double elapsed;
                    private int splits, unknown;

                    private sealed class Cell
                    {
                        internal int Id, Depth, Parent, Morton, Cursor;
                        internal Vector3 Lo, Hi;
                        internal Cell[] Children;
                        internal readonly List<int> Reps = new();
                        internal Vector3 Center => (Lo + Hi) * .5f;
                    }

                    internal OctreeSearch(E33Search search)
                    {
                        this.search = search;
                        double start = search.Now;
                        journal = new StreamWriter(Path.Combine(search.dir, "octree-cells.csv"));
                        journal.WriteLine("round,event,cell,parent,morton,depth,next_child,min_x,min_y,min_z,max_x,max_y,max_z,representative,reps,score,parent_score,seconds,cameras");
                        var lo = search.arm.Scene.Min; var hi = search.arm.Scene.Max;
                        rootCount = Vector3Int.CeilToInt((hi - lo) / Side);
                        for (int x = 0; x < rootCount.x; ++x)
                            for (int y = 0; y < rootCount.y; ++y)
                                for (int z = 0; z < rootCount.z; ++z)
                                {
                                    var coord = new Vector3Int(x, y, z);
                                    var a = lo + Side * (Vector3)coord;
                                    var cell = Create(a, Vector3.Min(a + Side * Vector3.one, hi), -1, 0, -1);
                                    roots.Add(coord, cell);
                                }
                        elapsed += search.Now - start;
                    }

                    private Cell Create(Vector3 lo, Vector3 hi, int parent, int depth, int morton)
                    {
                        var cell = new Cell { Id = cells.Count, Depth = depth, Parent = parent, Lo = lo, Hi = hi, Morton = morton };
                        cells.Add(cell);
                        Event("created_unknown", cell);
                        return cell;
                    }

                    private int Best(Cell cell) => cell.Reps.Count == 0 ? -1 :
                        cell.Reps.OrderByDescending(i => search.guideScore[i]).ThenBy(i => i).First();

                    private void Event(string kind, Cell cell, int representative = -1)
                    {
                        int best = Best(cell);
                        int parent = cell.Parent >= 0 ? Best(cells[cell.Parent]) : -1;
                        journal.WriteLine(Fields(search.round, kind, cell.Id, cell.Parent, cell.Morton, cell.Depth, cell.Cursor,
                            Num(cell.Lo.x), Num(cell.Lo.y), Num(cell.Lo.z), Num(cell.Hi.x), Num(cell.Hi.y), Num(cell.Hi.z),
                            representative >= 0 ? representative : best, cell.Reps.Count, best >= 0 ? Num(search.guideScore[best]) : "",
                            parent >= 0 ? Num(search.guideScore[parent]) : "", search.Now, search.arm.Scene.Backend.RenderCount));
                    }

                    private static int Child(Vector3 p, Vector3 center) => (p.x >= center.x ? 1 : 0) |
                        (p.y >= center.y ? 2 : 0) | (p.z >= center.z ? 4 : 0);

                    internal void Add(int id)
                    {
                        var p = search.positions[id];
                        var g = Vector3Int.FloorToInt((p - search.arm.Scene.Min) / Side);
                        var coord = new Vector3Int(Mathf.Clamp(g.x, 0, rootCount.x - 1), Mathf.Clamp(g.y, 0, rootCount.y - 1),
                            Mathf.Clamp(g.z, 0, rootCount.z - 1));
                        Cell cell = roots[coord];
                        cell.Reps.Add(id);
                        while (cell.Children != null)
                        {
                            cell = cell.Children[Child(p, cell.Center)];
                            cell.Reps.Add(id);
                        }
                        Event("observation", cell, id);
                    }

                    private static Vector3 Corner(int i) => new Vector3((i & 1) == 0 ? 0 : 1, (i & 2) == 0 ? 0 : 1, (i & 4) == 0 ? 0 : 1);

                    private void Split(Cell cell)
                    {
                        var span = (cell.Hi - cell.Lo) * .5f;
                        cell.Children = Enumerable.Range(0, 8).Select(i =>
                        {
                            var lo = cell.Lo + Vector3.Scale(span, Corner(i));
                            return Create(lo, lo + span, cell.Id, cell.Depth + 1, i);
                        }).ToArray();
                        foreach (int id in cell.Reps)
                        {
                            var child = cell.Children[Child(search.positions[id], cell.Center)];
                            child.Reps.Add(id);
                            Event("inherited_sample", child, id);
                        }
                        ++splits;
                        Event("split_started", cell);
                    }

                    internal void Expand(int goal)
                    {
                        double start = search.Now, olat = search.olatSeconds, geometry = search.geometrySeconds,
                            dictionary = search.dictionarySeconds, scoring = search.scoringSeconds;
                        foreach (var cell in cells.Where(c => c.Depth < MaxDepth && c.Cursor < 8 && c.Reps.Count > 0))
                            Event("round_rescore", cell);
                        while (search.Count < goal)
                        {
                            search.arm.Check();
                            var top = cells.Where(c => c.Depth < MaxDepth && c.Cursor < 8 && c.Reps.Count > 0)
                                .Select(c => (Cell: c, Rep: Best(c))).Where(x => search.guideScore[x.Rep] > 0)
                                .OrderByDescending(x => search.guideScore[x.Rep]).ThenBy(x => x.Cell.Id).FirstOrDefault();
                            if (top.Cell == null) break;
                            var parent = top.Cell;
                            if (parent.Children == null) Split(parent);
                            while (parent.Cursor < 8 && search.Count < goal)
                            {
                                var child = parent.Children[parent.Cursor++];
                                if (child.Reps.Count > 0) continue;
                                var span = child.Hi - child.Lo;
                                bool found = false;
                                for (int i = -1; i < 8; ++i)
                                {
                                    var p = i < 0 ? child.Center : child.Lo + Vector3.Scale(span, .25f * Vector3.one + .5f * Corner(i));
                                    if (!search.Probe(p, "octree", top.Rep)) continue;
                                    Add(search.Count - 1);
                                    Event("child_queried", child, search.Count - 1);
                                    found = true;
                                    break;
                                }
                                if (!found) { ++unknown; Event("center_and_offsets_unobserved", child); }
                            }
                            Event(parent.Cursor < 8 ? "split_paused" : "split_completed", parent);
                        }
                        elapsed += search.Now - start - (search.olatSeconds - olat) - (search.dictionarySeconds - dictionary) -
                            (search.geometrySeconds - geometry) - (search.scoringSeconds - scoring);
                    }

                    public void Dispose()
                    {
                        foreach (var cell in cells) Event(cell.Reps.Count == 0 ? "final_unknown" : "final_observed", cell);
                        journal.Dispose();
                        File.WriteAllLines(Path.Combine(search.dir, "octree-stats.csv"), new[] {
                            "roots,cells,observed_cells,split_started,split_paused,unobserved_probe_sets,frontier_s",
                            Fields(roots.Count, cells.Count, cells.Count(c => c.Reps.Count > 0), splits,
                                cells.Count(c => c.Children != null && c.Cursor < 8), unknown, elapsed) });
                    }
                }
            }
        }
    }
}
