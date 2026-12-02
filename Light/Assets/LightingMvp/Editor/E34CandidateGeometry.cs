using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using Unity.Collections;
using UnityEditor;
using UnityEngine;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed partial class E32Candidate
        {
            private sealed class E34Meshes
            {
                internal readonly E34Surface[] Surfaces;
                internal readonly Collider[] Colliders;
                internal int Queries, Rejected;
                internal double Seconds;

                internal E34Meshes(bool editorMeshAccess = false)
                {
                    Colliders = UnityEngine.Object.FindObjectsOfType<Collider>()
                        .Where(c => c.enabled && !c.isTrigger && c.gameObject.activeInHierarchy).ToArray();
                    var result = new List<E34Surface>();
                    foreach (var renderer in UnityEngine.Object.FindObjectsOfType<MeshRenderer>().Where(r => r.enabled)
                        .OrderBy(r => Hierarchy(r.transform), StringComparer.Ordinal))
                    {
                        var filter = renderer.GetComponent<MeshFilter>();
                        var mesh = filter ? filter.sharedMesh : null;
                        var surface = new E34Surface { Id = result.Count, Name = Hierarchy(renderer.transform), Bounds = renderer.bounds,
                            Direct = Colliders.Count(c => c.transform == renderer.transform),
                            Related = Colliders.Count(c => c.transform.IsChildOf(renderer.transform) || renderer.transform.IsChildOf(c.transform)),
                            Overlap = Colliders.Count(c => c.bounds.Intersects(renderer.bounds)) };
                        result.Add(surface);
                        if (!mesh || !mesh.isReadable && !editorMeshAccess) continue;
                        Vector3[] local;
                        int[] triangles;
                        if (mesh.isReadable) { local = mesh.vertices; triangles = mesh.triangles; }
                        else (local, triangles) = ReadImportedMesh(mesh);
                        var vertices = local.Select(renderer.transform.TransformPoint).ToArray();
                        var indices = new Dictionary<Vector3Int, int>();
                        var edges = new Dictionary<(int, int), (int Count, int Direction)>();
                        int Vertex(Vector3 point)
                        {
                            var key = Vector3Int.RoundToInt(point * 100000f);
                            if (!indices.TryGetValue(key, out int id)) indices.Add(key, id = indices.Count);
                            return id;
                        }
                        void Edge(int a, int b)
                        {
                            var key = (Math.Min(a, b), Math.Max(a, b));
                            edges.TryGetValue(key, out var previous);
                            edges[key] = (previous.Count + 1, previous.Direction + (a < b ? 1 : -1));
                        }
                        var faces = new List<E34Face>();
                        for (int t = 0; t < triangles.Length; t += 3)
                        {
                            var a = vertices[triangles[t]]; var b = vertices[triangles[t + 1]]; var c = vertices[triangles[t + 2]];
                            if (Vector3.Cross(b - a, c - a).sqrMagnitude < 1e-18f) continue;
                            int va = Vertex(a), vb = Vertex(b), vc = Vertex(c);
                            if (va == vb || vb == vc || va == vc) continue;
                            faces.Add(new E34Face(a, b, c));
                            Edge(va, vb); Edge(vb, vc); Edge(vc, va);
                        }
                        surface.Faces = faces.ToArray();
                        surface.Closed = faces.Count > 0 && edges.Values.All(e => e.Count == 2 && e.Direction == 0);
                    }
                    Surfaces = result.ToArray();
                }

                internal bool Free(Vector3 p)
                {
                    long start = Stopwatch.GetTimestamp();
                    ++Queries;
                    bool free = !Surfaces.Any(m => m.Direct == 0 && m.Faces != null && m.Bounds.SqrDistance(p) <= Radius * Radius &&
                        (m.DistanceSquared(p, Radius * Radius) <= Radius * Radius || m.Contains(p)));
                    if (!free) ++Rejected;
                    Seconds += (double)(Stopwatch.GetTimestamp() - start) / Stopwatch.Frequency;
                    return free;
                }

                private static string Hierarchy(Transform t) => t.parent == null ? t.name : Hierarchy(t.parent) + "/" + t.name;

                private static (Vector3[], int[]) ReadImportedMesh(Mesh mesh)
                {
                    using var arrays = MeshUtility.AcquireReadOnlyMeshData(mesh);
                    var data = arrays[0];
                    using var vertices = new NativeArray<Vector3>(data.vertexCount, Allocator.Temp);
                    data.GetVertices(vertices);
                    var triangles = new List<int>();
                    for (int i = 0; i < data.subMeshCount; ++i)
                    {
                        var subMesh = data.GetSubMesh(i);
                        if (subMesh.topology != MeshTopology.Triangles) continue;
                        using var indices = new NativeArray<int>(subMesh.indexCount, Allocator.Temp);
                        data.GetIndices(indices, i);
                        triangles.AddRange(indices);
                    }
                    return (vertices.ToArray(), triangles.ToArray());
                }
            }

            private sealed class E34Surface
            {
                internal int Id, Direct, Related, Overlap;
                internal string Name;
                internal Bounds Bounds;
                internal bool Closed;
                internal E34Face[] Faces;

                internal float DistanceSquared(Vector3 p, float stopAt = -1)
                {
                    float best = float.PositiveInfinity;
                    foreach (var face in Faces)
                    {
                        best = Mathf.Min(best, face.DistanceSquared(p));
                        if (best <= stopAt) break;
                    }
                    return best;
                }

                internal bool Contains(Vector3 p)
                {
                    if (!Closed || !Bounds.Contains(p)) return false;
                    double angle = 0;
                    foreach (var f in Faces)
                    {
                        var a = f.A - p; var b = f.B - p; var c = f.C - p;
                        double ma = a.magnitude, mb = b.magnitude, mc = c.magnitude;
                        double bottom = ma * mb * mc + Vector3.Dot(a, b) * mc + Vector3.Dot(b, c) * ma + Vector3.Dot(c, a) * mb;
                        angle += Math.Atan2(Vector3.Dot(a, Vector3.Cross(b, c)), bottom);
                    }
                    return Math.Abs(angle) > Math.PI;
                }
            }

            private readonly struct E34Face
            {
                internal readonly Vector3 A, B, C;
                internal E34Face(Vector3 a, Vector3 b, Vector3 c) { A = a; B = b; C = c; }

                // Distance to the orthogonal projection when it is inside the triangle, otherwise to its edges.
                internal float DistanceSquared(Vector3 p)
                {
                    var ab = B - A; var ac = C - A;
                    var normal = Vector3.Cross(ab, ac);
                    float height = Vector3.Dot(p - A, normal), norm = normal.sqrMagnitude;
                    var q = p - height / norm * normal;
                    if (Vector3.Dot(Vector3.Cross(ab, q - A), normal) >= 0 &&
                        Vector3.Dot(Vector3.Cross(C - B, q - B), normal) >= 0 &&
                        Vector3.Dot(Vector3.Cross(A - C, q - C), normal) >= 0)
                        return height * height / norm;
                    return Mathf.Min(EdgeDistance(p, A, B), EdgeDistance(p, B, C), EdgeDistance(p, C, A));
                }

                private static float EdgeDistance(Vector3 p, Vector3 a, Vector3 b)
                {
                    var direction = b - a;
                    var q = a + Mathf.Clamp01(Vector3.Dot(p - a, direction) / direction.sqrMagnitude) * direction;
                    return (p - q).sqrMagnitude;
                }
            }

            private static void E34AuditMeshes(Snapshot scene, E32Task task, string dir, Stopwatch watch)
            {
                var geometry = new E34Meshes(task.scene is "e35-museum" or "e35-alchemist");
                using (var w = new StreamWriter(Path.Combine(dir, "mesh-renderers.csv")))
                {
                    w.WriteLine("renderer_id,renderer,direct_colliders,hierarchy_colliders,aabb_overlaps,readable,oriented_closed,triangles,min_x,min_y,min_z,max_x,max_y,max_z");
                    foreach (var m in geometry.Surfaces)
                    {
                        var a = m.Bounds.min; var b = m.Bounds.max;
                        string name = m.Name.Replace('"', '\'').Replace(',', ' ').Replace('\n', ' ').Replace('\r', ' ');
                        w.WriteLine(Fields(m.Id, name, m.Direct, m.Related, m.Overlap, m.Faces != null, m.Closed,
                            m.Faces?.Length ?? 0, a.x, a.y, a.z, b.x, b.y, b.z));
                    }
                }
                var subset = geometry.Surfaces.Where(m => m.Faces?.Length > 0 && (m.Direct == 0 || task.method == "all_meshes")).ToArray();
                using var points = new StreamWriter(Path.Combine(dir, "mesh-points.csv"));
                using var hits = new StreamWriter(Path.Combine(dir, "mesh-hits.csv"));
                points.WriteLine("point,x,y,z,collider_legal,nearest_m,nearest_renderer_id,inside_count,intersecting_count");
                hits.WriteLine("point,renderer_id,inside_closed_mesh,intersects_sphere,distance_m");
                var input = task.pool_override ?? Array.Empty<Vector3>();
                for (int i = 0; i < input.Length; ++i)
                {
                    var p = input[i];
                    int nearest = -1, inside = 0, intersects = 0;
                    float best = float.PositiveInfinity;
                    foreach (var mesh in subset)
                    {
                        if (mesh.Bounds.SqrDistance(p) > Mathf.Max(Radius * Radius, best)) continue;
                        var min = mesh.DistanceSquared(p);
                        if (min < best) { best = min; nearest = mesh.Id; }
                        bool enclosed = min > 1e-12f && mesh.Contains(p);
                        bool close = min <= Radius * Radius;
                        if (!(enclosed || close)) continue;
                        if (enclosed) ++inside;
                        if (close) ++intersects;
                        hits.WriteLine(Fields(i, mesh.Id, enclosed, close, Math.Sqrt(min)));
                    }
                    points.WriteLine(Fields(i, Num(p.x), Num(p.y), Num(p.z), scene.Free(p),
                        nearest >= 0 ? Num(Math.Sqrt(best)) : "", nearest, inside, intersects));
                }
                File.WriteAllLines(Path.Combine(dir, "mesh-run.csv"), new[] { "colliders,mesh_renderers,audited_renderers,points,seconds,cameras",
                    Fields(geometry.Colliders.Length, geometry.Surfaces.Length, subset.Length, input.Length,
                        watch.Elapsed.TotalSeconds, scene.Backend.RenderCount) });
            }
        }
    }
}
