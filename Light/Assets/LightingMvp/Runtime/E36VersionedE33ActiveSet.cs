using System;
using System.Linq;

namespace LightingMvp.E36Versioned
{
    public static partial class ImageJacobianLm
    {
        // Frozen E33 schedules and the E34 direction-first schedule. No objective/GT information enters the schedule, other than an
        // ordinary solver stop at a completed model boundary (elapsed time is total online time).
        public sealed class TrustActiveSet
        {
            private const int P = 1, I = 2, C = 4, D = 8, G = P | D;
            private readonly int[] stages, modelLimits, group;
            private readonly Func<double> seconds;
            private int stage, completed;
            private bool[] previous;
            public bool[] Active { get; private set; }
            public bool[] NewAxes { get; private set; }
            public bool Full => stage == stages.Length - 1;
            public bool CurrentNewAxisRadius { get; }
            public int FullModels { get; private set; }
            private readonly bool directionFirst, positionFirst;
            public int StageModels => completed;
            public string Groups => (directionFirst
                ? ((stages[stage]&D)!=0 ? "D" : "") + ((stages[stage]&P)!=0 ? "P" : "")
                : positionFirst ? ((stages[stage]&P)!=0 ? "P" : "") + ((stages[stage]&D)!=0 ? "D" : "")
                : ((stages[stage]&G)!=0 ? "G" : "")) +
                ((stages[stage]&I)!=0 ? "I" : "") + ((stages[stage]&C)!=0 ? "C" : "");
            public Action<string, double[], double, double, double, double> Trace;

            public TrustActiveSet(TrustLayout layout, int arm, Func<double> seconds, bool currentNewAxisRadius = false)
            {
                if (arm < 0 || arm > 5) throw new ArgumentOutOfRangeException(nameof(arm));
                this.seconds=seconds;
                CurrentNewAxisRadius=currentNewAxisRadius;
                directionFirst=arm==4;
                positionFirst=arm==5;
                group=layout.Axes.Select(a => a.Coordinate switch
                {
                    TrustCoordinate.X or TrustCoordinate.Y or TrustCoordinate.Z => P,
                    TrustCoordinate.SpotTangentU or TrustCoordinate.SpotTangentV => D,
                    TrustCoordinate.LogIntensity => I,
                    TrustCoordinate.Mired or TrustCoordinate.LogRedGreen or TrustCoordinate.LogBlueGreen => C,
                    _ => throw new ArgumentException("E33 keeps both cone angles fixed.")
                }).ToArray();
                if (!group.Any(g=>(g&G)!=0) || !group.Contains(I)) throw new ArgumentException("Unlock schedules require geometry and intensity.");
                if ((directionFirst || positionFirst) && (!group.Contains(D) || !group.Contains(P)))
                    throw new ArgumentException("U4/U5 require Spot direction and position axes.");
                bool color=group.Contains(C);
                int full=G|I|(color?C:0);
                stages=arm switch
                {
                    0 => new[]{ full },
                    1 => color ? new[]{ G, G|I, full } : new[]{ G,full },
                    2 => color ? new[]{ G|I,full } : new[]{ full },
                    3 => color ? new[]{ I,G|I,full } : new[]{ I,full },
                    4 => color ? new[]{ D,G,G|I,full } : new[]{ D,G,full },
                    _ => color ? new[]{ P,G,G|I,full } : new[]{ P,G,full }
                };
                modelLimits=arm>=4?new[]{ 2,2,2 }:arm==2?new[]{ 6 }:new[]{ 3,3 };
                Active=group.Select(g => (g&stages[0])!=0).ToArray();
                NewAxes=new bool[group.Length];
            }

            private void Advance(string reason, double[] x, double f, double lambda, double pr, double ir)
            {
                previous ??= Active;
                ++stage;
                completed=0;
                Active=group.Select(g => (g&stages[stage])!=0).ToArray();
                NewAxes=group.Select((_,j) => Active[j]&&!previous[j]).ToArray();
                Trace?.Invoke(reason,x,f,lambda,pr,ir);
            }

            internal void AtBoundary(double[] x, double f, double lambda, double pr, double ir)
            {
                while (!Full && seconds() >= 75) Advance("deadline_full",x,f,lambda,pr,ir);
                if (!directionFirst && !positionFirst && !Full && stages.Length==3 && stage==0 && seconds()>=37.5) Advance("deadline_first",x,f,lambda,pr,ir);
                if (!Full && completed>=modelLimits[stage]) Advance("model_limit",x,f,lambda,pr,ir);
                while (!Full && f<1e-12) Advance("near_zero_residual",x,f,lambda,pr,ir);
            }

            internal bool EarlyStop(string reason, double[] x, double f, double lambda, double pr, double ir)
            {
                if (Full) return false;
                Advance(reason,x,f,lambda,pr,ir);
                return true;
            }

            internal void ModelCompleted()
            {
                ++completed;
                if (Full) ++FullModels;
                previous=null;
            }

            // Read-only fixed-state diagnostics exercise the exact production transitions, without a solver clock or GT.
            public static TrustActiveSet[] AuditDirectionFirst(TrustLayout layout, double[] x) => AuditSchedule(layout,x,4);

            public static TrustActiveSet[] AuditSchedule(TrustLayout layout, double[] x, int arm)
            {
                var expected = arm switch
                {
                    0 => new[]{ "GIC" }, 1 => new[]{ "G","GI","GIC" },
                    4 => new[]{ "D","DP","DPI","DPIC" }, 5 => new[]{ "P","PD","PDI","PDIC" },
                    _ => throw new ArgumentOutOfRangeException(nameof(arm))
                };
                int cap=arm==1?3:2;
                var phases=new TrustActiveSet[expected.Length];
                for(int k=0;k<phases.Length;++k)
                {
                    var a=phases[k]=new TrustActiveSet(layout,arm,()=>0);
                    for(int j=0;j<k;++j)
                    {
                        var before=a.Active;
                        for(int n=1;n<=cap;++n)
                        {
                            a.ModelCompleted(); a.AtBoundary(x,1,.002,.24,.28);
                            if ((a.Active==before)!=(n<cap)) throw new InvalidOperationException("Unlock model cap parity failed.");
                        }
                        if(before.Where((b,i)=>b&&!a.Active[i]).Any() ||
                            !a.NewAxes.SequenceEqual(before.Select((b,i)=>a.Active[i]&&!b)))
                            throw new InvalidOperationException("Unlock mask parity failed.");
                    }
                    if(a.Groups!=expected[k]) throw new InvalidOperationException("Unlock stage order parity failed.");
                }
                if(arm is 4 or 5)
                {
                    double seconds=74.999;
                    var due=new TrustActiveSet(layout,arm,()=>seconds);
                    var early=new TrustActiveSet(layout,arm,()=>0);
                    due.AtBoundary(x,1,.002,.24,.28);
                    if(due.Groups!=expected[0] || early.CurrentNewAxisRadius ||
                       !early.EarlyStop("stall",x,1,.002,.24,.28) || early.Groups!=expected[1])
                        throw new InvalidOperationException("Unlock early stop/radius parity failed.");
                    seconds=75;
                    due.AtBoundary(x,1,.002,.24,.28);
                    if(!due.Full || due.Active.Any(b=>!b) || early.Full)
                        throw new InvalidOperationException("Unlock deadline parity failed.");
                }
                return phases;
            }

            internal void EndModel() => Array.Clear(NewAxes,0,NewAxes.Length);
        }

        // Solve the actual principal system; expanding the resulting step never mutates a frozen axis.
        // gram is in the baseline solver chart, with unused rows/columns left at zero.
        public static double[] SolveTrustActiveSubset(double[,] gram, double[] gradient, double[] theta,
            double lambda, double[] dampingScale, int[] active)
        {
            if (active == null || active.Length == theta.Length)
                return SolveDamped(gram,gradient,theta,lambda,0,dampingScale);
            var sub=new double[active.Length,active.Length];
            for (int i=0;i<active.Length;++i)
                for (int j=0;j<active.Length;++j) sub[i,j]=gram[active[i],active[j]];
            var local=SolveDamped(sub,active.Select(i=>gradient[i]).ToArray(),active.Select(i=>theta[i]).ToArray(),
                lambda,0,active.Select(i=>dampingScale[i]).ToArray());
            var step=new double[theta.Length];
            for (int i=0;i<active.Length;++i) step[active[i]]=local[i];
            return step;
        }

        public static double[] TrustLampDampingScales(double[,] gram, TrustLayout layout) => LampDampingScale(gram,layout);
    }
}
