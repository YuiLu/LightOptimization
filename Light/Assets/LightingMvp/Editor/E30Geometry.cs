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
                private StreamWriter e30Motion, e30Probes;
                private int e30AngleRejects;

                private static double E30Angle(Vector3 a, Vector3 b) =>
                    Math.Atan2(Vector3.Cross(a, b).magnitude, Vector3.Dot(a, b)) * 180 / Math.PI;

                private bool E30WorldAngleAllowed(double[] start, double[] end, double radius)
                {
                    double limit = Math.Min(30, 10 * radius / .28);
                    for (int owner = 0; owner < layout.Lamps; ++owner)
                    {
                        int j = layout.Start(owner), width = layout.Width(owner);
                        if (!Enumerable.Range(j, width).Any(i => E28IsDirection(layout.Axis(i).Coordinate))) continue;
                        int index = E28SpotIndex(sample, sample.active[owner]);
                        if (E30Angle(E28Direction(start, index), E28Direction(end, index)) > limit + 1e-5)
                        {
                            ++e30AngleRejects;
                            return false;
                        }
                    }
                    return true;
                }

                private void E30RecordMotion(string label, string source, double[] start, double[] rig, double[] requested,
                    double[] step, int shrinks, bool legal, bool accepted)
                {
                    e30Motion ??= Open("physical-motion.csv",
                        "arm,cameras,segment,source,lamp,plane_m,requested_position_m,actual_position_m,world_direction_deg,requested_tangent_deg,actual_plane_offset_m,shrinks,legal,accepted,world_angle_rejections");
                    for (int owner = 0; owner < layout.Lamps; ++owner)
                    {
                        int lamp = sample.active[owner];
                        var p = Enumerable.Range(layout.Start(owner), layout.Width(owner)).ToArray();
                        var u = p.Where(i => E28IsDirection(layout.Axis(i).Coordinate)).ToArray();
                        if (u.Length == 0) continue;
                        double Norm(double[] x, int[] indices) => x == null ? double.NaN : Math.Sqrt(indices.Sum(i => Math.Pow(x[i] * layout.Axis(i).Unit, 2)));
                        double distance = E30PlaneDistance(owner);
                        double staged = Norm(step, u);
                        int k = E28SpotIndex(sample, lamp);
                        var direction = E28Direction(rig, k);
                        e30Motion.WriteLine(string.Join(",", arm.id, result.cameras, label, source, lamp + 1, F(distance),
                            F(Norm(requested, p.Where(i => layout.Axis(i).IsPosition).ToArray())),
                            F(Vector3.Distance(h.room.PositionOf(start, lamp), h.room.PositionOf(rig, lamp))),
                            F(direction.sqrMagnitude < .99 ? double.NaN : E30Angle(E28Direction(start, k), direction)), F(Norm(requested, u)),
                            F(distance * Math.Tan(staged * Math.PI / 180)), shrinks, Flag(legal), Flag(accepted), e30AngleRejects));
                    }
                }

                private void E30RecordProbe(string label, string phase, double[] origin, double[] rig, int axis, double delta)
                {
                    int owner = layout.Owner(axis), lamp = sample.active[owner];
                    if (sample.e28Spots?.Contains(lamp) != true) return;
                    int index = E28SpotIndex(sample, lamp);
                    double distance = E30PlaneDistance(owner);
                    double offset = E28IsDirection(layout.Axis(axis).Coordinate) ? distance * Math.Tan(Math.Abs(delta) * Math.PI / 180) : 0;
                    e30Probes ??= Open("physical-probes.csv", "arm,cameras,segment,phase,lamp,axis,coordinate,plane_m,requested_physical_step,actual_position_m,world_direction_deg,plane_offset_m");
                    e30Probes.WriteLine(string.Join(",", arm.id, result.auditCameras + result.cameras, label, phase, lamp + 1, axis,
                        layout.Axis(axis).Coordinate, F(distance), F(delta),
                        F(Vector3.Distance(h.room.PositionOf(origin, lamp), h.room.PositionOf(rig, lamp))),
                        F(E30Angle(E28Direction(origin, index), E28Direction(rig, index))), F(offset)));
                }

                // Express a spherical world proposal in this model's fixed chart without changing the physical proposal.
                private (double[] local, double[] rig, bool legal) E30CommonStep(double[] pose, double[] direction, double multiple,
                    bool useWorldRadius)
                {
                    var center = Local(pose);
                    var x = center.Zip(direction, (p, d) => p + multiple * d).ToArray();
                    for (int j = 0; j < layout.Count; ++j)
                    {
                        if (layout.Axis(j).Coordinate != Lm.TrustCoordinate.SpotTangentU) continue;
                        x[j] = x[j + 1] = .5;
                    }
                    var positionRig = Expand(x, pose);
                    for (int j = 0; j < layout.Count; ++j)
                    {
                        if (layout.Axis(j).Coordinate != Lm.TrustCoordinate.SpotTangentU) continue;
                        int owner = layout.Owner(j), lamp = sample.active[owner], index = E28SpotIndex(sample, lamp);
                        double u = direction[j] * multiple * layout.Axis(j).Unit, v = direction[j + 1] * multiple * layout.Axis(j + 1).Unit;
                        float l = E30PlaneDistance(owner);
                        if (l > 0)
                        {
                            var axis = E28Direction(pose, index); var next = E28Rotate(axis, u, v); var basis = E28Basis(axis);
                            var travel = h.room.PositionOf(positionRig, lamp) - h.room.PositionOf(pose, lamp);
                            float denom = Vector3.Dot(next, axis);
                            float t = (l - Vector3.Dot(travel, axis)) / denom;
                            if (denom <= 0 || t < .1f) return (x, positionRig, false);
                            var offset = travel + t * next - l * axis;
                            double a = Vector3.Dot(offset, basis.u), b = Vector3.Dot(offset, basis.v);
                            double mag = Math.Sqrt(a * a + b * b);
                            double angle = mag == 0 ? 0 : Math.Atan2(mag, l) * 180 / (Math.PI * mag);
                            u = a * angle; v = b * angle;
                        }
                        x[j] = .5 + u / layout.Axis(j).Unit;
                        x[j + 1] = .5 + v / layout.Axis(j + 1).Unit;
                    }
                    var rig = Expand(x, pose);
                    return (x, rig, x.All(t => t >= 0 && t <= 1) && Legal(rig) && (!useWorldRadius || E30WorldAngleAllowed(pose, rig, .28)));
                }

                private void E30PlaneAudit()
                {
                    var pose = sample.initial;
                    var run = RunLm(pose, arm.method, arm.cap, "plane_fd", limit: 1, modelOnly: true);
                    if (run == null || fixedModel == null) throw new InvalidDataException("Missing plane FD model.");
                    var model = fixedModel;
                    if (arm.e31Ledger && arm.e30Distance == 0)
                    {
                        var prior = e31PlaneOverride;
                        e31PlaneOverride = new double[layout.Lamps];
                        try { E31SelectChart(pose, model.jac, new double[layout.Lamps]); }
                        finally { e31PlaneOverride = prior; }
                    }
                    var s = TrustScale();
                    var gram = model.jac.Gram;
                    var eigen = E28Eigen(E30ScaleGram(gram, s));
                    using var summary = Open("plane-normal.csv",
                        "arm,state,plane_m,f,dimensions,rank_1e8,rank_1e9,rank_1e10,spectrum,trust_scale,gram,gradient,physical_steps,stencils,blocked,theta");
                    int Rank(double cutoff) => eigen.values.Count(v => v > cutoff * eigen.values.Last());
                    summary.WriteLine(string.Join(",", arm.id, arm.e29State, F(arm.e30Distance), F(model.fullLoss), layout.Count,
                        Rank(1e-8), Rank(1e-9), Rank(1e-10), T(eigen.values), T(s), T(gram.Cast<double>().ToArray()),
                        T(model.jac.Gradient), T(model.jac.PhysicalSteps), string.Join(";", model.jac.Stencils), model.jac.Blocked, T(pose)));

                    // Use a directions-independent physical ray for every chart of a state and method.
                    var common = s.Select((scale, j) => layout.Axis(j).IsPosition || E28IsDirection(layout.Axis(j).Coordinate)
                        ? scale * Math.Cos((j + 1) * 1.61803398875) / Math.Sqrt(layout.Lamps * 3.0) : 0).ToArray();
                    using var scores = Open("plane-replay.csv",
                        "arm,state,plane_m,multiple,legal,center_f,proposal_f,predicted_reduction,actual_reduction,theta,chart_delta");
                    var center = Local(pose);
                    var frame = new float[main.Size];
                    foreach (double factor in new[] { -1d, -.5, -.25, .25, .5, 1d })
                    {
                        var (local, rig, legal) = E30CommonStep(pose, common, factor, true);
                        var delta = local.Zip(center, (a, b) => a - b).ToArray();
                        double f = double.NaN;
                        if (legal)
                        {
                            Capture(rig, E27Mode(sample), E27Views, frame);
                            f = main.Evaluate(frame);
                            Query("plane_common_step", E27Mode(sample), rig, E27Views, f);
                        }
                        scores.WriteLine(string.Join(",", arm.id, arm.e29State, F(arm.e30Distance), F(factor), Flag(legal),
                            F(model.fullLoss), F(f), F(Lm.TrustPredicted(gram, model.jac.Gradient, delta)), F(model.fullLoss - f), T(rig), T(delta)));
                        E30RecordMotion("common_step", "diagnostic", pose, rig, null, delta, 0, legal, false);
                    }
                    E30GeometryReceipt();
                    result.stop = "fixed_plane_audit";
                }

                private static double[,] E30ScaleGram(double[,] gram, double[] s)
                {
                    var scaled = new double[s.Length, s.Length];
                    for (int i = 0; i < s.Length; ++i)
                    for (int j = 0; j < s.Length; ++j) scaled[i, j] = gram[i, j] * s[i] * s[j];
                    return scaled;
                }

                private void E30GeometryReceipt()
                {
                    using var csv = Open("plane-geometry.csv", "arm,distance_m,case,unit_error,world_angle_deg,analytical_error_deg,pass");
                    var p = new Vector3(-.2f, 1, -.7f);
                    var d = Vector3.forward;
                    foreach (float l in new[] { .5f, 1, 2, 4 })
                    foreach (var (tag, travel, u, v, expectedLegal) in new[]
                    {
                        ("zero",Vector3.zero,0d,0d,true), ("lateral",.24f * Vector3.right,0d,0d,true),
                        ("axial",.15f * d,0d,0d,true), ("positive",Vector3.zero,3d,4d,true),
                        ("negative",Vector3.zero,-3d,-4d,true), ("combined",.23f * Vector3.right,7d,-4d,true),
                        ("tangent_boundary",Vector3.zero,80d,0d,false), ("backwards", (l + .2f) * d,0d,0d,false),
                        ("short_ray", (l - .03f) * d,0d,0d,false)
                    })
                    {
                        var answer = E29PlaneRetract(p, p + travel, d, u, v, l);
                        double actual = E30Angle(d, answer);
                        var basis = E28Basis(d); double radius = Math.Sqrt(u * u + v * v);
                        double tangent = radius == 0 ? 0 : l * Math.Tan(radius * Math.PI / 180) / radius;
                        double a = tangent * u - Vector3.Dot(travel, basis.u), b = tangent * v - Vector3.Dot(travel, basis.v);
                        double exact = Math.Atan2(Math.Sqrt(a * a + b * b), l - Vector3.Dot(travel, d)) * 180 / Math.PI;
                        double unit = Math.Abs(answer.magnitude - 1);
                        bool ok = expectedLegal ? unit < 1e-6 && Math.Abs(exact - actual) < 1e-4 : answer == Vector3.zero;
                        if (l == 2) ok &= E29PlaneRetract(p, p + travel, d, u, v) == answer;
                        csv.WriteLine(string.Join(",", arm.id, F(l), tag, F(unit), F(actual), F(Math.Abs(exact - actual)), Flag(ok)));
                        if (!ok) throw new InvalidDataException("Fixed plane geometry failed: " + tag);
                    }
                }

                private void E30ViewBranch()
                {
                    int reserve = arm.cap / 4;
                    if (arm.selected is "forced" or "forced-pairs")
                    {
                        Full(sample.initial, "frozen_branch_origin");
                        E28ViewBranch(sample.initial, E28Left, 0, arm.selected == "forced-pairs");
                        result.triggered = true;
                        result.stop = "forced_view_branch";
                        return;
                    }
                    var start = RunLm(sample.initial, arm.method, arm.cap - reserve, "joint_before_branch", stopping: true);
                    result.stop = start?.Stop ?? "insufficient_remaining_model_budget";
                    if (best == null || !E29IsStall(result.stop)) return;
                    E28ViewBranch(best, Math.Min(reserve, E28Left), 0, arm.selected == "pairs");
                    result.triggered = true;
                }
            }
        }
    }
}
