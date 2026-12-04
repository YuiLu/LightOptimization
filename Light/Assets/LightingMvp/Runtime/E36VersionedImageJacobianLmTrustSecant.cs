using System;

namespace LightingMvp.E36Versioned
{
    public static partial class ImageJacobianLm
    {
        public sealed class TrustSecantEvent
        {
            public int Model, Query, Accepted, ReuseCount;
            public string RefreshReason;
            public double Rho, Mismatch, ScaledStepNorm;
            public double[] ActualStep;
        }

        // columns represent J_x (solver encoding), while the least-change correction is
        // defined in z = S^-1 x. Apply J_x <- J_x + (y-J_x dx) (dx/S)/(||dx/S||² S).
        private static bool TryTrustSecant(float[][] columns, float[] before, float[] after, double[] step,
            double[] scale, float[] correction, bool adaptive, out double norm, out double mismatch, out string reason)
        {
            double denominator = 0, y2 = 0, e2 = 0;
            for (int j = 0; j < step.Length; ++j) denominator += Math.Pow(step[j] / scale[j], 2);
            norm = Math.Sqrt(denominator); mismatch = double.NaN;
            reason = "small_or_nonfinite_step";
            if (!(norm > 1e-8) || double.IsInfinity(norm)) return false;
            for (int i = 0; i < before.Length; ++i)
            {
                double y = (double)after[i] - before[i], predict = 0;
                for (int j = 0; j < step.Length; ++j) predict += columns[j][i] * step[j];
                double err = y - predict;
                correction[i] = (float)err;
                y2 += y*y; e2 += err*err;
            }
            mismatch = Math.Sqrt(e2) / Math.Max(1e-20, Math.Sqrt(y2));
            reason = "nonfinite_secant";
            if (double.IsNaN(mismatch) || double.IsInfinity(mismatch)) return false;
            reason = "mismatch_outside_gate";
            if (adaptive && mismatch > .5) return false;
            for (int j = 0; j < step.Length; ++j)
            {
                double k = step[j] / (scale[j] * scale[j] * denominator);
                for (int i = 0; i < before.Length; ++i)
                {
                    float v = (float)(columns[j][i] + k * correction[i]);
                    if (float.IsNaN(v) || float.IsInfinity(v)) { reason = "nonfinite_column"; return false; }
                    columns[j][i] = v;
                }
            }
            reason = "reuse";
            return true;
        }
    }
}
