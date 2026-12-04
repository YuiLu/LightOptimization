using System;

namespace LightingMvp.E36Versioned
{
    public static partial class ImageJacobianLm
    {
        /// <summary>Versioned full-FD boundary. No probe, model or unaccepted candidate is live here.</summary>
        [Serializable]
        public sealed class TrustBoundary
        {
            public int version = 1, budget, iterations, evaluations, objectiveQueries, jacobians, accepted, rejected, blocked, zeroColumns;
            public int consecutiveRejects, stalledModels;
            public double initialLoss, bestLoss, currentLoss, probeScale;
            public double[] current, best, damping, positionRadius, intensityRadius;
            [NonSerialized] public float[] residual;
        }
    }
}
