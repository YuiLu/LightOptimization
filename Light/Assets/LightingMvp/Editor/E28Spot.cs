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
            // Prefix preserves the portable E27 XYZ/log(power) encoding. Appended blocks are described per lamp.
            private static int E28ColorWidth(string color) => color == "white" ? 1 : color == "colored" ? 2 : 0;
            private static int E28ColorIndex(E27Case c, int lamp) => LampDofs * c.e28Colors.Length + c.e28Colors.Take(lamp).Sum(E28ColorWidth);
            private static int E28SpotIndex(E27Case c, int lamp) => LampDofs * c.e28Colors.Length + c.e28Colors.Sum(E28ColorWidth) + 5 * Array.IndexOf(c.e28Spots, lamp);
            private static Vector3 E28Direction(double[] rig, int index) => new Vector3((float)rig[index], (float)rig[index+1], (float)rig[index+2]);
            private static (Vector3 u, Vector3 v) E28Basis(Vector3 d)
            {
                Vector3 u = Vector3.Cross(Mathf.Abs(d.y) < .9f ? Vector3.up : Vector3.right, d).normalized;
                return (u, Vector3.Cross(d, u).normalized);
            }
            private static Vector3 E28Rotate(Vector3 d, double u, double v)
            {
                if (u == 0 && v == 0) return d;
                var basis = E28Basis(d); double length = Math.Sqrt(u*u + v*v);
                var tangent = basis.u * (float)(u / length) + basis.v * (float)(v / length);
                var radians = Math.PI * length / 180;
                return ((float)Math.Cos(radians) * d + (float)Math.Sin(radians) * tangent).normalized;
            }
            private static double E28Outer(double encoded) => 20 + 80 * encoded;
            private static double E28Inner(double encoded) => 98 * encoded;
            private static bool E28IsDirection(Lm.TrustCoordinate coordinate) => coordinate is Lm.TrustCoordinate.SpotTangentU or Lm.TrustCoordinate.SpotTangentV;
            private void E28ApplyRig(double[] rig, E27Case c, LightShadows mode)
            {
                Apply(rig, mode != LightShadows.None, mode);
                for (int i = 0; i < lights.Length; ++i)
                {
                    var light = lights[i];
                    if (c.e28Spots.Contains(i))
                    {
                        int j = E28SpotIndex(c, i); var d = E28Direction(rig, j).normalized;
                        if (light.type != LightType.Spot) light.type = LightType.Spot;
                        var look = Quaternion.LookRotation(d, Mathf.Abs(d.y) < .9f ? Vector3.up : Vector3.right);
                        light.transform.rotation = look;
                        light.spotAngle = (float)E28Outer(rig[j+3]); light.innerSpotAngle = (float)E28Inner(rig[j+4]);
                    }
                    else if (light.type != LightType.Point) light.type = LightType.Point;
                    int k = E28ColorIndex(c, i);
                    if (c.e28Colors[i] == "white")
                    { light.color = Color.white; light.useColorTemperature = true; light.colorTemperature = (float)Kelvin(rig[k]); }
                    else if (c.e28Colors[i] == "colored")
                    {
                        var chroma = E27Chroma(6 * rig[k] - 3, 6 * rig[k+1] - 3);
                        float maximum = Mathf.Max(chroma.x, Mathf.Max(chroma.y, chroma.z));
                        light.useColorTemperature = false;
                        light.color = new Color(chroma.x / maximum, chroma.y / maximum, chroma.z / maximum, 1).gamma;
                        light.intensity = (float)(room.PowerOf(rig, i) * maximum);
                    }
                }
            }

            private sealed partial class E27Trial
            {
                private bool E28DirectionActive => indices?.Any(i => i < 0) ?? false;
                private void E28MakeLayout(double step, double chromaStep)
                {
                    var baseAxes = h.E26Axes(step);
                    var map = new System.Collections.Generic.List<int>();
                    Lm.TrustAxis[] Lamp(int lamp)
                    {
                        int color = E28ColorIndex(sample, lamp), spot = E28SpotIndex(sample, lamp);
                        return sample.e28Axes[lamp].Select(x =>
                        {
                            map.Add(x switch { 't' or 'u' => color, 'v' => color+1, 'a' or 'b' => -1, 'o' => spot+3, 'n' => spot+4,
                                _ => LampDofs * lamp + "xyzi".IndexOf(x) });
                            return x switch {
                                'x' => baseAxes[0], 'y' => baseAxes[1], 'z' => baseAxes[2], 'i' => baseAxes[3],
                                't' => new Lm.TrustAxis(Lm.TrustCoordinate.Mired, MiredSpan, 5, 20, 50, MinMired),
                                'u' => new Lm.TrustAxis(Lm.TrustCoordinate.LogRedGreen, 6, chromaStep, .25, .75, -3),
                                'v' => new Lm.TrustAxis(Lm.TrustCoordinate.LogBlueGreen, 6, chromaStep, .25, .75, -3),
                                'a' => new Lm.TrustAxis(Lm.TrustCoordinate.SpotTangentU, 180, Math.Max(1, arm.e28AngleStep), 10, 30, -90),
                                'b' => new Lm.TrustAxis(Lm.TrustCoordinate.SpotTangentV, 180, Math.Max(1, arm.e28AngleStep), 10, 30, -90),
                                'o' => new Lm.TrustAxis(Lm.TrustCoordinate.OuterAngle, 80, 1, 5, 15, 20),
                                'n' => new Lm.TrustAxis(Lm.TrustCoordinate.InnerAngle, arm.e29ConeRatio ? E28Outer(sample.initial[spot+3])-2 : 98, 1, 5, 15, 0),
                                _ => throw new InvalidDataException("Unknown E28 axis: " + x) };
                        }).ToArray();
                    }
                    layout = new Lm.TrustLayout(sample.active.Select(Lamp).ToArray()); indices = map.ToArray();
                }
                private void E28Retract(double[] rig, double[] coords, double[] origin)
                {
                    for (int owner = 0; owner < layout.Lamps; ++owner)
                    {
                        int first = layout.Start(owner), end = first + layout.Width(owner); double u = 0, v = 0; bool hasDirection=false;
                        for (int j = first; j < end; ++j)
                        {
                            var axis = layout.Axis(j); var d = (coords[j] - .5) * axis.Unit;
                            if (axis.Coordinate == Lm.TrustCoordinate.SpotTangentU) { u=d; hasDirection=true; }
                            if (axis.Coordinate == Lm.TrustCoordinate.SpotTangentV) { v=d; hasDirection=true; }
                        }
                        int lamp=sample.active[owner];
                        float distance = E30PlaneDistance(owner);
                        if (!hasDirection || u == 0 && v == 0 && distance == 0) continue;
                        int k=E28SpotIndex(sample,lamp);
                        var d0=E28Direction(origin,k);
                        var d1 = distance > 0 ? E29PlaneRetract(h.room.PositionOf(origin,lamp),h.room.PositionOf(rig,lamp),d0,u,v,distance) : E28Rotate(d0,u,v);
                        rig[k] = d1.x; rig[k+1] = d1.y; rig[k+2] = d1.z;
                    }
                }
                private float E30PlaneDistance(int owner)
                {
                    if (e30InCma) return 0;
                    if (e31PlaneOverride != null) return (float)e31PlaneOverride[owner];
                    if (arm.e30Distances != null && arm.e30Distances.Length > 0) return (float)arm.e30Distances[owner];
                    return arm.e30Distance > 0 ? (float)arm.e30Distance : arm.e29Plane ? 2 : 0;
                }
                private bool e30InCma;

                private static Vector3 E29PlaneRetract(Vector3 oldPosition, Vector3 newPosition, Vector3 d, double u, double v, float referenceDistance = 2)
                {
                    double radius=Math.Sqrt(u*u+v*v);
                    if(radius>=80) return Vector3.zero;
                    if(radius==0 && (oldPosition-newPosition).sqrMagnitude==0) return d;
                    var b=E28Basis(d);
                    var offset=radius==0 ? Vector3.zero : (b.u*(float)(u/radius)+b.v*(float)(v/radius))*(referenceDistance*(float)Math.Tan(radius*Math.PI/180));
                    var ray=oldPosition+referenceDistance*d+offset-newPosition;
                    if(Vector3.Dot(ray,d)<.1f || ray.sqrMagnitude<.01f) return Vector3.zero;
                    return ray.normalized;
                }
                private bool E28Legal(double[] rig)
                {
                    int offset = E28ColorIndex(sample, h.lights.Length);
                    if (rig.Length != offset + 5 * sample.e28Spots.Length || !rig.Take(offset).All(x => x >= 0 && x <= 1) ||
                        !h.room.Contains(rig.Take(h.room.Count * LampDofs).ToArray())) return false;
                    foreach (int i in sample.e28Spots)
                    {
                        int j = E28SpotIndex(sample, i); var d = E28Direction(rig, j);
                        if (!(Math.Abs(d.sqrMagnitude - 1) <= 2e-5 &&
                            rig[j+3] >= 0 && rig[j+3] <= 1 && rig[j+4] >= 0 && E28Inner(rig[j+4]) + 2 <= E28Outer(rig[j+3]) + 1e-9)) return false;
                    }
                    return true;
                }
                private (double[] cm, double[] intensity, double[] chroma, bool legal, bool pass) E28Errors(double[] rig, double[] pos, double[] power, bool legal)
                {
                    var gt = sample.truth; var color = new double[sample.active.Length]; bool pass = legal && pos.Max() <= 5 && power.Max() <= .05;
                    var errors = E28Angles(rig);
                    for (int i = 0; i < sample.active.Length; ++i)
                    {
                        int lamp = sample.active[i], j = E28ColorIndex(sample, lamp);
                        string c = sample.e28Colors[lamp];
                        if (c == "white") { color[i] = MiredSpan * Math.Abs(rig[j] - gt[j]); pass &= color[i] <= 10; }
                        if (c == "colored") { color[i] = 6 * Math.Max(Math.Abs(rig[j] - gt[j]), Math.Abs(rig[j+1] - gt[j+1])); pass &= color[i] <= .05; }
                        pass &= errors.direction[i] <= 3 && errors.outer[i] <= 3 && errors.inner[i] <= 3;
                    }
                    return (pos, power, color, legal, pass);
                }
                private (double[] direction, double[] outer, double[] inner) E28Angles(double[] rig)
                {
                    var d = new double[sample.active.Length]; var o = new double[d.Length]; var n = new double[d.Length];
                    for (int i = 0; i < d.Length; ++i)
                    {
                        var lamp = sample.active[i]; if (sample.e28Spots == null || !sample.e28Spots.Contains(lamp)) continue;
                        int j = E28SpotIndex(sample, lamp); var gt = sample.truth;
                        var a = E28Direction(rig, j); var b = E28Direction(gt, j);
                        d[i] = Math.Atan2(Vector3.Cross(a, b).magnitude, Vector3.Dot(a,b)) * (180 / Math.PI);
                        o[i] = 80 * Math.Abs(rig[j+3] - gt[j+3]); n[i] = 98 * Math.Abs(rig[j+4] - gt[j+4]);
                    }
                    return (d, o, n);
                }
                private void E28SaveRigErrors(double[] rig)
                { (result.directionDegrees, result.outerDegrees, result.innerDegrees) = E28Angles(rig); }
                private void E28LayoutReceipt()
                {
                    using var csv = Open("layout-audit.csv", "arm,index,lamp,coordinate,encoding_index,minimum,maximum,fd,initial_radius,max_radius");
                    for (int i = 0; i < layout.Count; ++i)
                    {
                        var a = layout.Axis(i); csv.WriteLine(string.Join(",", arm.id, i, sample.active[layout.Owner(i)]+1,
                            a.Coordinate, indices[i], F(a.Minimum), F(a.Minimum+a.Unit), F(a.Step), F(a.Radius), F(a.MaximumRadius)));
                    }
                }
            }
        }
    }
}
