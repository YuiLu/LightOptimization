using System;
using System.IO;
using System.Linq;
using UnityEngine;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed partial class E21RoomStudy
        {
            private void E31BuildFrozenStart(E27Case c, string dir)
            {
                bool point = c.e28Fixture == "e32-point";
                bool neutral = c.e28Fixture == "e31-neutral";
                var start = (double[])(neutral ? c.initial : c.truth).Clone();
                var baseTruth = c.truth.Take(room.Count * LampDofs).ToArray();
                var test = (double[])baseTruth.Clone();
                c.e28Distances = new double[room.Count];
                c.e28Rejected = new int[room.Count];
                using var log = new StreamWriter(Path.Combine(dir, "pose-sampling.csv"));
                log.WriteLine("phase,lamp,attempt,legal,distance,x,y,z,theta");
                foreach (int lamp in c.active)
                {
                    int k = LampDofs * lamp;
                    if (!neutral)
                    {
                        // A seed selects the first direction admissible at all three distances.
                        // Each lamp has its own stream so rejection in one stream cannot shift another.
                        var rng = new System.Random(unchecked(131 * c.e28InputSeed + 17 * (lamp + 1)));
                        bool accepted = false;
                        for (int attempt = 0; attempt < 1024 && !accepted; ++attempt)
                        {
                            double y = 2 * rng.NextDouble() - 1, phi = 2 * Math.PI * rng.NextDouble();
                            double radial = Math.Sqrt(1 - y * y);
                            var offset = new[] { radial * Math.Cos(phi) / units[0], y / units[1], radial * Math.Sin(phi) / units[2] };
                            accepted = true;
                            foreach (double tier in point ? new[] { .05, .1, .2 } : new[] { .1, .2, .3 })
                            {
                                for (int axis = 0; axis < 3; ++axis) test[k + axis] = baseTruth[k + axis] + tier * offset[axis];
                                bool legal = room.Contains(test);
                                var p = room.PositionOf(test, lamp);
                                log.WriteLine(string.Join(",", "tier_" + F(tier), lamp + 1, attempt, Flag(legal), F(tier),
                                    F(p.x), F(p.y), F(p.z), Series(test)));
                                accepted &= legal;
                            }
                            if (!accepted) { ++c.e28Rejected[lamp]; continue; }
                            for (int axis = 0; axis < 3; ++axis) start[k + axis] = baseTruth[k + axis] + c.e28Distance * offset[axis];
                        }
                        Array.Copy(baseTruth, k, test, k, 3);
                        if (!accepted) { c.e28Failure = "E31 common-direction collider sampling failed for lamp " + (lamp + 1); return; }
                        c.e28Distances[lamp] = Vector3.Distance(room.PositionOf(start, lamp), room.PositionOf(c.truth, lamp));
                        if (Math.Abs(c.e28Distances[lamp] - c.e28Distance) > .05 * c.e28Distance)
                        { c.e28Failure = "E31 actual displacement outside the frozen tier for lamp " + (lamp + 1); return; }
                        double sign = (lamp + c.e28InputSeed) % 2 == 0 ? 1 : -1;
                        double power = sign * c.e28IntensityStep / LogPowerSpan;
                        if (!(start[k + 3] + power >= 0 && start[k + 3] + power <= 1))
                        { c.e28Failure = "E31 frozen power perturbation outside bounds for lamp " + (lamp + 1); return; }
                        start[k + 3] = point ? room.Truth[k + 3] : start[k + 3] + power;
                        int color = E28ColorIndex(c, lamp);
                        if (c.e28Colors[lamp] == "white") start[color] += sign * c.e28ColorStep / MiredSpan;
                        else if (c.e28Colors[lamp] == "colored")
                        {
                            start[color] = point ? .5 : start[color] + sign * c.e28ColorStep / 6;
                            start[color + 1] = point ? .5 : start[color + 1] - sign * c.e28ColorStep / 6;
                        }
                        if (c.e28Spots.Contains(lamp))
                        {
                            int spot = E28SpotIndex(c, lamp);
                            double phi = 2 * Math.PI * new System.Random(unchecked(137 * c.e28InputSeed + 19 * (lamp + 1))).NextDouble();
                            var d = E28Rotate(E28Direction(c.truth, spot), c.e28PerturbDegrees * Math.Cos(phi), c.e28PerturbDegrees * Math.Sin(phi));
                            start[spot] = d.x; start[spot + 1] = d.y; start[spot + 2] = d.z;
                        }
                    }
                    else
                    {
                        start[k + 3] = room.Truth[k + 3];
                        int color = E28ColorIndex(c, lamp);
                        if (c.e28Colors[lamp] == "white") start[color] = (1e6 / 6500 - MinMired) / MiredSpan;
                        else if (c.e28Colors[lamp] == "colored") start[color] = start[color + 1] = .5;
                    }
                }
                int directionStart = E28ColorIndex(c, room.Count);
                if (!start.Take(directionStart).All(x => x >= 0 && x <= 1) ||
                    !room.Contains(start.Take(room.Count * LampDofs).ToArray()))
                { c.e28Failure = "E31 frozen initial rig outside native constraints"; return; }
                c.initial = start;
            }
        }
    }
}
