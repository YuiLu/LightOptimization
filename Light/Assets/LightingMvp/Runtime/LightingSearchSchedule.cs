using System;

namespace LightingMvp
{
    /// <summary>Budget and stop rules shared by online research search policies. Units are actual camera images.</summary>
    public sealed class LightingSearchSchedule
    {
        private readonly int limit, maxRounds;
        private int spent, rounds;
        public LightingSearchSchedule(int totalImages, double fraction = .4, int maximumRounds = 2)
        {
            if (totalImages < 1 || !(fraction >= 0 && fraction <= 1) || maximumRounds < 0)
                throw new ArgumentException("Invalid search budget.");
            limit = (int)Math.Floor(totalImages * fraction); maxRounds = maximumRounds;
        }
        public int Offer(string jointStop, int remaining, int jointModel, int minimumTrial)
        {
            if (rounds == maxRounds || jointStop is not ("stalled_models" or "small_improvements" or "no_decreasing_step" or "zero_jacobian")) return 0;
            int available = Math.Min(limit - spent, Math.Min(remaining / 2, remaining - jointModel));
            return available >= minimumTrial ? available : 0;
        }
        public void Charge(int reserved, int actual)
        {
            if (actual < 0 || actual > reserved || spent + actual > limit || rounds >= maxRounds)
                throw new InvalidOperationException("Exploration used an unreserved camera image.");
            ++rounds; spent += actual;
        }
        public static bool Improved(double before, double after) => after < before - Math.Max(1e-14, 1e-9 * before);
    }
}
