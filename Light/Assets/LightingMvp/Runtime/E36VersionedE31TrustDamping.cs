using System;
using System.Linq;

namespace LightingMvp.E36Versioned
{
    public static partial class ImageJacobianLm
    {
        public enum TrustDampingMode { LampScaled, Covariant, Decoupled, Diagonal }

        // The factorization changes only damping. Local retraction, trust and candidate acceptance
        // always consume a step in the original model coordinates.
        public sealed class TrustDampingModel
        {
            public readonly TrustDampingMode Mode;
            public readonly double[,] Transform, PhysicalDamping, PhysicalTrustDamping, ChartDamping;
            public readonly (double low, double high, double norm, string status)[] Blocks;
            private readonly double[,] gram, transformedGram;
            private readonly double[] units, baseDamping, freeCoordinates;

            public TrustDampingModel(double[,] gram, TrustLayout layout, TrustDampingMode mode)
            {
                Mode = mode;
                this.gram = gram;
                int n = layout.Count;
                units = layout.Axes.Select(a => a.Radius / a.Unit).ToArray();
                baseDamping = LampDampingScale(gram, layout);
                freeCoordinates = Enumerable.Repeat(.5, n).ToArray();
                Transform = new double[n, n];
                var inverse = new double[n, n];
                Blocks = new (double, double, double, string)[layout.Lamps];
                var normalized = new double[n, n];
                for (int i = 0; i < n; ++i)
                {
                    Transform[i, i] = inverse[i, i] = 1;
                    for (int j = 0; j < n; ++j) normalized[i, j] = gram[i, j] * units[i] * units[j];
                }
                for (int lamp = 0; lamp < layout.Lamps; ++lamp)
                {
                    Blocks[lamp] = (0, 0, 0, "untransformed");
                    if (mode is not (TrustDampingMode.Covariant or TrustDampingMode.Decoupled)) continue;
                    var indices = Enumerable.Range(layout.Start(lamp), layout.Width(lamp)).ToArray();
                    var position = indices.Where(i => layout.Axis(i).IsPosition).ToArray();
                    var direction = indices.Where(i => layout.Axis(i).Coordinate is TrustCoordinate.SpotTangentU or TrustCoordinate.SpotTangentV).ToArray();
                    if (position.Length == 0 || direction.Length != 2) continue;
                    int u = direction[0], v = direction[1];
                    double a = normalized[u, u], b = normalized[u, v], c = normalized[v, v];
                    var spectrum = EigenPair(a, b, c);
                    if (!(spectrum.high > 0 && spectrum.low > 1e-9 * spectrum.high) || double.IsInfinity(spectrum.high))
                    {
                        Blocks[lamp] = (spectrum.low, spectrum.high, 0, "rank_or_finite");
                        continue;
                    }
                    double ridge = 1e-4 * Math.Max(a, c);
                    a += ridge;
                    c += ridge;
                    double determinant = a * c - b * b;
                    var bu = new double[position.Length];
                    var bv = new double[position.Length];
                    for (int k = 0; k < position.Length; ++k)
                    {
                        int p = position[k];
                        bu[k] = (b * normalized[v, p] - c * normalized[u, p]) / determinant;
                        bv[k] = (b * normalized[u, p] - a * normalized[v, p]) / determinant;
                    }
                    double norm = Math.Sqrt(EigenPair(bu.Sum(x => x * x), bu.Zip(bv, (x, y) => x * y).Sum(), bv.Sum(x => x * x)).high);
                    if (double.IsNaN(norm) || double.IsInfinity(norm))
                    {
                        Blocks[lamp] = (spectrum.low, spectrum.high, 0, "nonfinite");
                        continue;
                    }
                    double scale = Math.Min(1, 2 / Math.Max(1e-30, norm));
                    for (int k = 0; k < position.Length; ++k)
                    {
                        int p = position[k];
                        Transform[u, p] = bu[k] * scale;
                        Transform[v, p] = bv[k] * scale;
                        inverse[u, p] = -Transform[u, p];
                        inverse[v, p] = -Transform[v, p];
                    }
                    Blocks[lamp] = (spectrum.low, spectrum.high, norm * scale, norm > 2 ? "clamped" : "full_rank");
                }
                transformedGram = Congruence(normalized, Transform);
                var diagonal = new double[n];
                for (int i = 0; i < n; ++i) diagonal[i] = normalized[i, i];
                double floor = Math.Max(1e-10, 1e-6 * diagonal.Max());
                var damping = new double[n, n];
                var newScale = mode == TrustDampingMode.Decoupled ? LampDampingScale(transformedGram, layout) : null;
                for (int i = 0; i < n; ++i)
                {
                    damping[i, i] = mode switch {
                        TrustDampingMode.Decoupled => newScale[i],
                        TrustDampingMode.Diagonal => Math.Max(floor, diagonal[i]),
                        _ => baseDamping[i] * units[i] * units[i]
                    };
                }
                ChartDamping = mode == TrustDampingMode.Covariant ? Congruence(damping, Transform) : damping;
                PhysicalTrustDamping = mode == TrustDampingMode.Decoupled ? Congruence(damping, inverse) : damping;
                PhysicalDamping = new double[n, n];
                for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) PhysicalDamping[i, j] = PhysicalTrustDamping[i, j] / (units[i] * units[j]);
            }

            public double[] Solve(double[] gradient, double[] state, double lambda)
            {
                if (Mode == TrustDampingMode.LampScaled)
                    return SolveDamped(gram, gradient, state, lambda, 0, baseDamping);
                int n = state.Length;
                bool bounded = Enumerable.Range(0, n).Any(i => state[i] == 0 && gradient[i] > 0 || state[i] == 1 && gradient[i] < 0);
                if (bounded || Mode == TrustDampingMode.Diagonal)
                    return SolveDamped(gram, gradient, state, lambda, 0, fullDamping: PhysicalDamping);
                var g = new double[n];
                for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) g[i] += Transform[j, i] * units[j] * gradient[j];
                var z = SolveDamped(transformedGram, g, freeCoordinates, lambda, 0, fullDamping: ChartDamping);
                var step = new double[n];
                for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j) step[i] += units[i] * Transform[i, j] * z[j];
                return step;
            }

            public (double[] delta, double[] candidate, int shrinks, bool feasible) Clip(double[] theta, double[] step,
                TrustLayout layout, Func<double[], bool> allowed, bool physicalDirections)
            {
                step = (double[])step.Clone();
                for (int lamp = 0; lamp < layout.Lamps; ++lamp) LimitLampStep(step, layout, lamp, .24, .28, !physicalDirections);
                var candidate = new double[step.Length];
                int shrinks = BuildCandidate(theta, step, candidate, layout, allowed, null, null, out _);
                return (step, candidate, shrinks, Allowed(candidate, allowed));
            }

            private static (double low, double high) EigenPair(double a, double b, double c)
            {
                double span = Math.Sqrt((a - c) * (a - c) + 4 * b * b);
                return (.5 * (a + c - span), .5 * (a + c + span));
            }

            private static double[,] Congruence(double[,] h, double[,] t)
            {
                int n = h.GetLength(0);
                var ht = new double[n, n];
                var result = new double[n, n];
                for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                for (int k = 0; k < n; ++k) ht[i, j] += h[i, k] * t[k, j];
                for (int i = 0; i < n; ++i)
                for (int j = 0; j <= i; ++j)
                {
                    double value = 0;
                    for (int k = 0; k < n; ++k) value += t[k, i] * ht[k, j];
                    result[i, j] = result[j, i] = value;
                }
                return result;
            }
        }
    }
}
