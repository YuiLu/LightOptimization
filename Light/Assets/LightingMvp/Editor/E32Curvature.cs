using System;
using System.Collections.Generic;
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
                private static double E32Dot(double[] x, double[] y) => x.Zip(y, (a,b) => a*b).Sum();
                private static double E32Norm(double[] x) => Math.Sqrt(E32Dot(x, x));
                private static double E32Cos(double[] x, double[] y) => E32Dot(x, y) / Math.Max(1e-30, E32Norm(x) * E32Norm(y));
                private static double E32Quad(double[,] gram, double[] step)
                {
                    double value = 0;
                    for (int j = 0; j < step.Length; ++j)
                        for (int i = 0; i < step.Length; ++i) value += step[j] * gram[j,i] * step[i];
                    return value;
                }

                private void E32Curvature()
                {
                    // Every state gets both complete models and the same direction/scale rule. Radii
                    // are the frozen E31 initial trust radii, Euclidean-normalized.
                    // No clipping across colliders.
                    var pose = sample.initial;
                    var scale = TrustScale();
                    int n = scale.Length, begin = result.auditCameras;
                    var g = new double[2][];
                    var gram = new double[2][,];
                    var dirs = new List<(string group, string source, double[] d)>();
                    var perViewG = new double[2][][];
                    using var models = Open("e32-models.csv", "arm,method,model_images,dims,rank,f_half,gradient_norm,gradient,gram,eigenvalues,trust_scale,view_f_half,view_gradients,blocked,stencils");
                    for (int i = 0; i < 2; ++i)
                    {
                        int before = result.auditCameras;
                        string method = i == 0 ? "H1" : "C3";
                        fixedModel = null;
                        if (RunLm(pose, method, 5000, "e32_model_" + method, limit: 1, modelOnly: true) == null || fixedModel == null)
                            throw new InvalidDataException("E32 audit requires a complete fixed-state model: " + method);
                        var j = fixedModel.jac;
                        g[i] = j.Gradient.Select((v,k) => v * scale[k]).ToArray();
                        gram[i] = E30ScaleGram(j.Gram, scale);
                        perViewG[i] = fixedModel.views.Select(v => v.gradient.Select((x,k) => x * scale[k]).ToArray()).ToArray();
                        var eigen = E28Eigen(gram[i]);
                        var nonzero = Enumerable.Range(0, n).Where(k => eigen.values[k] > Math.Max(1e-24, 1e-9 * eigen.values.Last())).ToArray();
                        models.WriteLine(string.Join(",", arm.id, method, result.auditCameras-before, n, nonzero.Length,
                            F(fixedModel.fullLoss*.5), F(E32Norm(g[i])), T(g[i]), T(gram[i].Cast<double>().ToArray()), T(eigen.values), T(scale),
                            T(fixedModel.losses.Select(f => .5*f).ToArray()), string.Join("|", perViewG[i].Select(T)),
                            j.Blocked, string.Join(";", j.Stencils)));
                        foreach (int k in nonzero.Take(2)) Add("model", method + "_weak_" + k, eigen.vectors[k]);
                        if (i == 1)
                        {
                            var damped = new Lm.TrustDampingModel(j.Gram, layout, Lm.TrustDampingMode.LampScaled);
                            Add("direct", "C3_LM", damped.Solve(j.Gradient, Local(pose), .002).Select((v,k) => v/scale[k]).ToArray());
                            Add("direct", "C3_Cauchy", g[i].Select(v => -v).ToArray());
                        }
                    }
                    // View-gradient contrasts against the other training views reveal visibility/observation conflict.
                    foreach (int v in Enumerable.Range(0, perViewG[0].Length)
                        .OrderByDescending(k => E32Norm(perViewG[0][k])).ThenBy(k => k).Take(2))
                    {
                        int k = v;
                        Add("model", "H1_view_contrast_" + v, Enumerable.Range(0,n).Select(j =>
                            perViewG[0][k][j] - perViewG[0].Where((_,w) => w != k).Average(other => other[j])).ToArray());
                    }
                    // Equal cap: use direct LM/Cauchy plus deterministic orthogonal physical controls
                    // up to the number of model directions. Duplicates/zero models keep their own ledger.
                    int count = dirs.Count(d => d.group == "model");
                    var rng = new System.Random(32023);
                    var coord = Enumerable.Range(0,n).Select(k => (k, perm:rng.Next())).OrderBy(a => a.perm).ThenBy(a => a.k);
                    foreach (var (k, _) in coord.Take(Math.Max(0, count - dirs.Count(d => d.group == "direct"))))
                    {
                        var e = new double[n]; e[k] = 1; Add("direct", "coordinate_" + k, e);
                    }
                    segment = "e32_scan";
                    var f0 = Evaluate(pose, "curve_center");
                    var repeat = Enumerable.Range(0, 3).Select(_ => Evaluate(pose, "curve_center_repeat")).ToArray();
                    double noise = Math.Max(1e-14, repeat.Select(r => r.f).Append(f0.f).Max() - repeat.Select(r => r.f).Append(f0.f).Min());
                    using var relation = Open("e32-model-relation.csv", "arm,target_mode,f0_half,repeat_f_half,noise,gradient_cos,view_gradient_cos_01,view_gradient_cos_02,view_gradient_cos_12,model_and_center_images,n_direct,n_model,theta");
                    relation.WriteLine(string.Join(",", arm.id, E27Mode(sample), F(f0.f), T(repeat.Select(r => r.f).ToArray()), F(noise),
                        F(E32Cos(g[0], g[1])), F(E32Cos(perViewG[0][0], perViewG[0][1])), F(E32Cos(perViewG[0][0], perViewG[0][2])),
                        F(E32Cos(perViewG[0][1], perViewG[0][2])), result.auditCameras-begin, dirs.Count(d => d.group == "direct"), count, T(pose)));
                    using var log = Open("e32-curve.csv", "arm,group,direction,scale,plus_legal,minus_legal,symmetric,plus_length,minus_length,f0_half,f_plus_half,f_minus_half,slope,curvature,gn_h1,gn_c3,gradient_h1,gradient_c3,pred_h1_plus,pred_h1_minus,pred_c3_plus,pred_c3_minus,noise,view_f0_half,view_plus_half,view_minus_half,cam_images,trust_direction,max_plus_cm,max_minus_cm,max_plus_deg,max_minus_deg,plus_theta,minus_theta");
                    foreach (var (group, name, d) in dirs)
                    {
                        var chart = d.Select((v,j) => v*scale[j]).ToArray();
                        foreach (double m in new[] { .25, .5, 1d })
                        {
                            int images = result.auditCameras;
                            var a = E30CommonStep(pose, chart, m, false);
                            var b = E30CommonStep(pose, chart, -m, false);
                            var ap = Realized(pose, a.rig, a.local); var bp = Realized(pose, b.rig, b.local);
                            double ha = E32Dot(ap, d), hb = -E32Dot(bp, d);
                            bool sym = a.legal && b.legal && Math.Abs(ha-m) < 1e-3*m && Math.Abs(hb-m) < 1e-3*m
                                && E32Norm(ap.Zip(bp, (x,y) => x+y).ToArray()) < 1e-3*m
                                && E32Norm(ap.Zip(d, (x,y) => x-ha*y).ToArray()) < 1e-3*m
                                && E32Norm(bp.Zip(d, (x,y) => x+hb*y).ToArray()) < 1e-3*m;
                            var pa = a.legal ? Evaluate(a.rig, "curve_plus") : (double.NaN, Array.Empty<double>());
                            var pb = b.legal ? Evaluate(b.rig, "curve_minus") : (double.NaN, Array.Empty<double>());
                            double denom = (ha+hb)*.5;
                            double slope = sym ? (pa.Item1 - pb.Item1) / (ha+hb) : double.NaN;
                            double curvature = sym ? (pa.Item1 + pb.Item1 - 2*f0.f) / (denom*denom) : double.NaN;
                            double Pred(int k, double[] delta, bool legal) => legal ? -E32Dot(g[k],delta) - .5*E32Quad(gram[k],delta) : double.NaN;
                            log.WriteLine(string.Join(",", arm.id, group, name, F(m), Flag(a.legal), Flag(b.legal), Flag(sym), F(ha), F(hb),
                                F(f0.f), F(pa.Item1), F(pb.Item1), F(slope), F(curvature), F(E32Quad(gram[0],d)), F(E32Quad(gram[1],d)),
                                F(E32Dot(g[0],d)), F(E32Dot(g[1],d)), F(Pred(0,ap,a.legal)), F(Pred(0,bp,b.legal)), F(Pred(1,ap,a.legal)), F(Pred(1,bp,b.legal)),
                                F(noise), T(f0.views), T(pa.Item2), T(pb.Item2), result.auditCameras-images, T(d),
                                F(MaxCm(a.rig)), F(MaxCm(b.rig)), F(MaxAngle(a.rig)), F(MaxAngle(b.rig)), T(a.rig), T(b.rig)));
                        }
                    }
                    result.stop = "fixed_state_scan";
                    h.E27Apply(pose, sample, E27Mode(sample));

                    void Add(string group, string name, double[] d)
                    {
                        double norm = E32Norm(d);
                        if (norm > 1e-14 && !double.IsInfinity(norm)) dirs.Add((group, name, d.Select(v => v/norm).ToArray()));
                    }
                    (double f, double[] views) Evaluate(double[] rig, string phase)
                    {
                        var rgb = new float[main.Size]; var r = new float[rgb.Length];
                        var mode = E27Mode(sample);
                        Capture(rig, mode, TrainingViews, rgb);
                        double f = .5 * main.Evaluate(rgb, r);
                        Query(phase, mode, rig, TrainingViews, f);
                        return (f, ViewLoss(r).Select(v => .5*v).ToArray());
                    }
                    double MaxCm(double[] rig) => sample.active.Max(i => 100d * Vector3.Distance(h.room.PositionOf(pose,i),h.room.PositionOf(rig,i)));
                    double MaxAngle(double[] rig) => (sample.e28Spots ?? Array.Empty<int>()).Select(i =>
                    {
                        int k = E28SpotIndex(sample,i); return E30Angle(E28Direction(pose,k), E28Direction(rig,k));
                    }).DefaultIfEmpty(0).Max();
                    double[] Realized(double[] oldRig, double[] newRig, double[] local)
                    {
                        var origin = Local(oldRig);
                        var delta = local.Zip(origin, (a,b) => a-b).ToArray();
                        for (int j = 0; j < n; ++j)
                        {
                            var axis = layout.Axis(j);
                            int lamp = sample.active[layout.Owner(j)];
                            if (axis.IsPosition)
                            {
                                var move = h.room.PositionOf(newRig,lamp)-h.room.PositionOf(oldRig,lamp);
                                delta[j] = move[(int)axis.Coordinate] / axis.Unit;
                            }
                            if (E28IsDirection(axis.Coordinate))
                            {
                                int k = E28SpotIndex(sample,lamp);
                                var d0 = E28Direction(oldRig,k); var d1 = E28Direction(newRig,k);
                                if (Vector3.Distance(d0,d1) < 1e-8f) { delta[j] = 0; continue; }
                                var basis = E28Basis(d0);
                                var tangent = axis.Coordinate == Lm.TrustCoordinate.SpotTangentU ? basis.u : basis.v;
                                var lateral = d1 - Vector3.Dot(d0,d1)*d0;
                                delta[j] = lateral.sqrMagnitude < 1e-16 ? 0 : E30Angle(d0,d1) * Vector3.Dot(lateral.normalized,tangent)/axis.Unit;
                            }
                            delta[j] /= scale[j];
                        }
                        return delta;
                    }
                }
            }
        }
    }
}
