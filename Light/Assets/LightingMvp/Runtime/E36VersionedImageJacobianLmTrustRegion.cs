using System;
using System.Linq;
using System.Collections.Generic;
using System.Threading.Tasks;

namespace LightingMvp.E36Versioned
{
    public static partial class ImageJacobianLm
    {
        public enum TrustNormalMode { Shared, LampDiagonal, LampScaledDense, ParameterScaledDense }

        public sealed class TrustSettings
        {
            public int Budget, Iterations = int.MaxValue;
            public int MaxConsecutiveCandidateRejects; // 0 preserves the default trust-region schedule.
            public double[] Units, PhysicalSteps;
            public int[] ResidualBlocks;
            public TrustLayout Layout;
            public TrustFallback Fallback;
            public int[] ViewBlocks;
            public bool FixedProbeScale;
            public bool ReserveRemainingModels; // Opt-in for predetermined short branch comparisons.
            // Optional physical, per-lamp position test. The original whole-rig check still runs.
            public Func<double[], int, bool> LampPositionAllowed;
            public bool IndependentLampDamping;
            public TrustNormalMode NormalMode;
            public double PositionRadius = .24, IntensityRadius = .28;
            // Research-only rescue: one candidate on the first trial, under ordinary legality, prediction and acceptance.
            public double[] InitialResearchStep;
            public double InitialDamping = .002;
            public Func<double[], bool> ProbeAllowed, CandidateAllowed, FinalAllowed;
            public Func<double[], double[], double, bool> PhysicalStepAllowed;
            public Func<double[], double> NativeAcceptance;
            public Action<double[], int, float[]> LogIntensityJacobian;
            public TrustPositionModel PositionModel;
            public Func<int, bool> AnchoredAxis; // Defaults to XYZ; optional extra native anchored columns.
            public Action<double[]> RecenterAccepted; // Reparameterize an accepted state without a new evaluation.
            public Func<bool> CancelRequested;
            public Func<bool> DeadlineReached;
            public Func<double[], int, int> PrepareModel;
            public TrustDampingMode DampingMode;
            public Action<TrustDampingModel> DampingAudit;
            public Action<float[][], float[], double[,], double[]> NormalEquations;
            public Action<double[]> BeginColumnModel;
            public Func<int, double, int, float[], bool> ReuseColumn;
            public Func<bool> RefreshAfterFailedReuse;
            public Action<int, string, double[], double, int, double> Query;
            public Action<TrustJacobian> Jacobian;
            // Diagnostic observer receives borrowed columns, valid only during the callback.
            public Action<int, float[][]> AuditColumns;
            public Action<TrustTrial> Trial;
            public Func<TrustJacobian, bool> FinishAfterModel;
            public Func<TrustJacobian, float[][], float[], double[]> ProposalGradient;
            public int StallModelLimit;
            public Func<bool> StopAfterIteration;
            public bool BuildModelAtZero;
            // Fixed-state diagnostic only; a zero step omits the column entirely.
            public double[] DiagnosticProbeSteps;
            public TrustBoundary ResumeBoundary;
            public Func<TrustBoundary, bool> PauseAtBoundary;
            public int SecantLimit;
            public bool AdaptiveSecant;
            public Func<double[], double[], bool> SecantChartChanged;
            public Func<double[], double[], float[][], bool> TransportSecantChart;
            public Action<TrustSecantEvent> Secant;
            public Action<TrustJacobian, float[][], float[]> SecantModelAudit;
            public Func<bool> StopOnRealIncumbent;
            public string IncumbentStopReason = "visual_incumbent";
            public TrustTiming Timing;
            public TrustActiveSet ActiveSet;
            // Optional current-state research correction; probes are scored by the same native ledger.
            public Func<TrustJacobian,float[][],float[],double,double,double,Func<double[],float[]>,
                (double[,] gram,double[] gradient)> NativeCorrection;
            public bool TraceProposalClipping;
        }

        public sealed class TrustTiming
        {
            internal long normalTicks, solveTicks;
            public double GramGradientSeconds => (double)normalTicks / System.Diagnostics.Stopwatch.Frequency;
            public double DampedSolveSeconds => (double)solveTicks / System.Diagnostics.Stopwatch.Frequency;
        }

        /// <summary>Supplies XYZ columns on the solver's legal stencil. Costs are in objective evaluation equivalents.</summary>
        public sealed class TrustPositionModel
        {
            public readonly int AnchorCost, ProbeCost, IntensityProbeCost;
            internal readonly Action<int, double[]> Anchor;
            internal readonly Action<int, double[], int, double, int, float[]> Column;

            internal readonly Action<int, double[], int, double, int, float[]> IntensityColumn;

            public TrustPositionModel(int anchorCost, int probeCost, Action<int, double[]> anchor,
                Action<int, double[], int, double, int, float[]> column, int intensityProbeCost = 1,
                Action<int, double[], int, double, int, float[]> intensityColumn = null)
            {
                if (anchorCost < 0 || probeCost < 1 || intensityProbeCost < 1 || (intensityColumn == null && intensityProbeCost != 1)) throw new ArgumentException("Invalid position model costs.");
                AnchorCost = anchorCost;
                ProbeCost = probeCost;
                IntensityProbeCost = intensityProbeCost; IntensityColumn = intensityColumn;
                Anchor = anchor ?? throw new ArgumentNullException(nameof(anchor));
                Column = column ?? throw new ArgumentNullException(nameof(column));
            }
        }

        public sealed class TrustJacobian
        {
            public int Iteration, Query, Blocked;
            public bool IsSecant;
            public double[] PhysicalSteps, Gradient, Theta;
            public int[] Stencils;
            public double[,] Gram;
        }

        public sealed class TrustTrial
        {
            public int Iteration, Query, Shrinks;
            public double Predicted, Actual, NativeActual, Ratio;
            public double[] Damping, PositionRadius, IntensityRadius, Step, PredictedByLamp, ActualByLamp;
            public double[] DampingScale, Theta, UnclippedStep, RadiusLimitedStep;
            public bool Accepted, Legal;
            public string Status, Source, Constraint;
            public int[] LampShrinks;
            public double CurrentLoss, ReferenceLoss, ReferenceRatio, BestLoss;
            public double UnclippedPrediction = double.NaN;
        }

        public sealed class TrustResult
        {
            public double[] Best;
            public double InitialLoss, BestLoss, LastLoss;
            public int Evaluations, ObjectiveQueries, NativeChecks, Jacobians, Accepted, Rejected, IllegalAccepted, Blocked, ZeroColumns, SecantModels;
            public string Stop = "budget";
        }

        /// <summary>Candidate and probe policies are separate. Only accepted, final-legal poses can become the return value.</summary>
        public static TrustResult RunTrust(double[] initial, int residualSize, ResidualQuery query, TrustSettings settings)
        {
            int n = initial.Length;
            var layout = settings.Layout ?? TrustLayout.Legacy(settings.Units, settings.PhysicalSteps);
            if (n != layout.Count || residualSize < 1 || settings.Budget < 2)
                throw new ArgumentException("Parameter layout, residual size and budget must agree.");
            if (settings.DiagnosticProbeSteps != null && (settings.DiagnosticProbeSteps.Length != n || settings.FinishAfterModel == null ||
                settings.DiagnosticProbeSteps.Any(step => double.IsNaN(step) || double.IsInfinity(step) || step < 0)))
                throw new ArgumentException("Custom diagnostic stencils require a fixed-state model.");
            var units = layout.Axes.Select(a => a.Unit).ToArray();
            int lamps = layout.Lamps;
            if (settings.RecenterAccepted != null && settings.Fallback != TrustFallback.None)
                throw new ArgumentException("Recentered charts require the ordinary trust path.");
            bool viewPool = settings.Fallback is TrustFallback.ViewPool or TrustFallback.ViewPairPool;
            if (settings.Fallback != TrustFallback.None && (settings.IndependentLampDamping || settings.NativeAcceptance != null))
                throw new ArgumentException("Recovery proposals require the single native objective.");
            if (viewPool && (settings.ViewBlocks == null || settings.ViewBlocks.Length != 3 ||
                settings.ViewBlocks.Any(v => v <= 0) || settings.ViewBlocks.Sum() != residualSize))
                throw new ArgumentException("The view pool requires three contiguous view blocks.");
            if (settings.ResidualBlocks != null && (settings.ResidualBlocks.Length != lamps || settings.ResidualBlocks.Any(x => x <= 0) ||
                settings.ResidualBlocks.Sum() != residualSize))
                throw new ArgumentException("Residual blocks must match the active lamps and residual size.");
            if (!Allowed(initial, settings.FinalAllowed)) throw new ArgumentException("Initial rig must be legal.");
            if (settings.IndependentLampDamping && settings.ResidualBlocks == null)
                throw new ArgumentException("Independent damping requires one independent residual block per lamp.");
            if (settings.IndependentLampDamping && settings.NormalMode != TrustNormalMode.Shared)
                throw new ArgumentException("Mixed RGB damping uses a global reduction test.");
            if (settings.DampingMode != TrustDampingMode.LampScaled && settings.NormalMode != TrustNormalMode.LampScaledDense)
                throw new ArgumentException("Transformed damping requires the dense joint model.");

            var activeSet = settings.ActiveSet;
            if (settings.NativeCorrection != null && (activeSet != null || settings.Fallback != TrustFallback.None ||
                settings.NormalMode != TrustNormalMode.LampScaledDense || settings.DampingMode != TrustDampingMode.LampScaled ||
                settings.SecantLimit > 0 || settings.ProposalGradient != null || settings.ResumeBoundary != null ||
                settings.PauseAtBoundary != null || settings.IndependentLampDamping))
                throw new ArgumentException("Native correction requires the unmasked current-state dense FD path.");
            if (activeSet != null && (settings.Fallback != TrustFallback.None || settings.IndependentLampDamping ||
                settings.NormalMode != TrustNormalMode.LampScaledDense || settings.DampingMode != TrustDampingMode.LampScaled ||
                settings.NativeAcceptance != null || settings.SecantLimit > 0 || settings.PrepareModel != null ||
                settings.ResumeBoundary != null || settings.PauseAtBoundary != null || settings.NormalEquations != null ||
                settings.ProposalGradient != null || settings.ReserveRemainingModels))
                throw new ArgumentException("Active sets require full native monotone FD, CPU Gram and lamp-scaled dense LM.");
            bool secants = settings.SecantLimit > 0;
            if (secants && (settings.SecantLimit > 2 || settings.Fallback != TrustFallback.None || settings.NativeAcceptance != null ||
                settings.FinishAfterModel != null || settings.ReserveRemainingModels || settings.NormalMode != TrustNormalMode.LampScaledDense))
                throw new ArgumentException("Secant reuse requires the monotonic full joint dense trust path.");
            var secantScale = secants ? layout.Axes.Select(a=>a.Radius/a.Unit).ToArray() : null;
            var correction = secants ? new float[residualSize] : null;
            bool reuse = false;
            int streak = 0;
            var result = new TrustResult { Best = (double[])initial.Clone() };
            var x = (double[])initial.Clone();
            var probe = new double[n];
            var center = new float[residualSize];
            var temporary = new float[residualSize];
            var trialResidual = new float[residualSize];
            var columns = Enumerable.Range(0, n).Select(_ => new float[residualSize]).ToArray();
            int groups = settings.IndependentLampDamping ? lamps : 1;
            var positionRadius = Enumerable.Repeat(settings.PositionRadius, groups).ToArray();
            var intensityRadius = Enumerable.Repeat(settings.IntensityRadius, groups).ToArray();
            var damping = new double[groups];
            var offsets = new int[lamps + 1];
            if (settings.ResidualBlocks != null)
                for (int i = 0; i < lamps; ++i) offsets[i + 1] = offsets[i] + settings.ResidualBlocks[i];
            if ((settings.ResumeBoundary != null || settings.PauseAtBoundary != null) &&
                (secants || settings.Fallback != TrustFallback.None || settings.NativeAcceptance != null ||
                 settings.FinishAfterModel != null || settings.ProposalGradient != null || settings.IndependentLampDamping))
                throw new ArgumentException("Checkpoint requires a complete monotonic FD model boundary.");
            double f, probeScale = 1;
            int consecutiveCandidateRejects = 0, stalledModels = 0;
            if (settings.ResumeBoundary is TrustBoundary state)
            {
                bool Finite(double v) => !double.IsNaN(v) && !double.IsInfinity(v);
                if (state.version != 1 || state.budget != settings.Budget || state.iterations != settings.Iterations ||
                    state.objectiveQueries<1 || state.objectiveQueries>state.evaluations || state.evaluations<1 || state.evaluations>settings.Budget ||
                    state.jacobians<1 || state.jacobians>settings.Iterations || state.current?.Length!=n || state.best?.Length!=n ||
                    state.residual?.Length!=residualSize || state.damping?.Length!=groups || state.positionRadius?.Length!=groups ||
                    state.intensityRadius?.Length!=groups || !Finite(state.currentLoss) || !Finite(state.bestLoss) ||
                    !Finite(state.initialLoss) || !Finite(state.probeScale) || state.probeScale<=0 ||
                    !state.current.Concat(state.best).Concat(state.damping).Concat(state.positionRadius).Concat(state.intensityRadius).All(Finite) ||
                    !state.residual.All(v=>!float.IsNaN(v)&&!float.IsInfinity(v)) || !Allowed(state.current,settings.FinalAllowed))
                    throw new ArgumentException("Invalid trust boundary resume.");
                x=(double[])state.current.Clone(); result.Best=(double[])state.best.Clone();
                Array.Copy(state.residual,center,residualSize);
                Array.Copy(state.damping,damping,groups); Array.Copy(state.positionRadius,positionRadius,groups); Array.Copy(state.intensityRadius,intensityRadius,groups);
                f=state.currentLoss; result.InitialLoss=state.initialLoss; result.BestLoss=state.bestLoss; probeScale=state.probeScale;
                result.Evaluations=state.evaluations; result.ObjectiveQueries=state.objectiveQueries; result.Jacobians=state.jacobians;
                result.Accepted=state.accepted; result.Rejected=state.rejected; result.Blocked=state.blocked; result.ZeroColumns=state.zeroColumns;
                consecutiveCandidateRejects=state.consecutiveRejects; stalledModels=state.stalledModels;
            }
            else f = result.InitialLoss = result.BestLoss = Evaluate(x, "initial", center);
            double native = settings.NativeAcceptance == null ? f : CheckNative(x, "initial_native");
            int checkCost = settings.NativeAcceptance == null ? 0 : 1;
            var history = new Queue<double>();
            history.Enqueue(f);
            int uphillInARow = 0, firstUphillModel = 0;
            int maxProbes = 2 * (n - (settings.LogIntensityJacobian == null ? 0 : layout.Axes.Count(a => a.IsIntensity)));
            var positionModel = settings.PositionModel;
            bool modelIntensity = positionModel?.IntensityColumn != null;
            if (modelIntensity && settings.LogIntensityJacobian != null)
                throw new ArgumentException("Only one intensity Jacobian provider may be used.");
            bool Anchored(int j) => settings.AnchoredAxis?.Invoke(j) ?? layout.Axes[j].IsPosition;
            if (positionModel != null)
                maxProbes += positionModel.AnchorCost + 2 * Enumerable.Range(0, n).Count(Anchored) * (positionModel.ProbeCost - 1) +
                    2 * layout.Axes.Count(a => a.IsIntensity) * (positionModel.IntensityProbeCost - 1);
            // Paired intensity captures are shared with the position model before building XYZ columns.
            var columnOrder = Enumerable.Range(0, n).ToArray();
            if (modelIntensity) columnOrder = columnOrder.OrderBy(j => !layout.Axes[j].IsIntensity).ToArray();

            while (result.Jacobians < settings.Iterations)
            {
                if (activeSet == null && result.Evaluations + (reuse ? 0 : maxProbes) + 1 + checkCost > settings.Budget) break;
                if (settings.DeadlineReached?.Invoke() == true) { result.Stop = "wall_clock"; break; }
                if (settings.StopOnRealIncumbent?.Invoke() == true) { result.Stop = settings.IncumbentStopReason; break; }
                if (settings.CancelRequested?.Invoke() == true) { result.Stop = "cancelled"; break; }
                activeSet?.AtBoundary(x,f,damping[0],positionRadius[0],intensityRadius[0]);
                var mask=activeSet?.Active;
                var active=activeSet == null || activeSet.Full ? null : columnOrder.Where(j=>mask[j]).ToArray();
                if (activeSet != null && result.Evaluations + (active == null ? maxProbes : 2*active.Length +
                    (active.Any(Anchored) ? positionModel?.AnchorCost ?? 0 : 0)) + 1 + checkCost > settings.Budget) break;
                if (f < 1e-12 && !settings.BuildModelAtZero && (activeSet == null || activeSet.FullModels > 0))
                { result.Stop = "near_zero_residual"; break; }
                if (settings.PauseAtBoundary != null && result.Jacobians>0 && settings.PauseAtBoundary(new TrustBoundary
                {
                    budget=settings.Budget, iterations=settings.Iterations, evaluations=result.Evaluations, objectiveQueries=result.ObjectiveQueries,
                    jacobians=result.Jacobians, accepted=result.Accepted, rejected=result.Rejected, blocked=result.Blocked, zeroColumns=result.ZeroColumns,
                    consecutiveRejects=consecutiveCandidateRejects, stalledModels=stalledModels, initialLoss=result.InitialLoss, bestLoss=result.BestLoss,
                    currentLoss=f, probeScale=probeScale, current=x, best=result.Best, damping=damping, positionRadius=positionRadius,
                    intensityRadius=intensityRadius, residual=center
                })) { result.Stop = "checkpoint_paused"; break; }
                if (settings.PrepareModel != null)
                {
                    int surveyBudget = settings.Budget - result.Evaluations - maxProbes - 1 - checkCost;
                    int cost = settings.PrepareModel(x, surveyBudget);
                    if (cost < 0) { result.Stop = "insufficient_remaining_model_budget"; break; }
                    if (cost > surveyBudget) throw new InvalidOperationException("Model preparation exceeded the remaining query budget.");
                    result.Evaluations += cost;
                    if (settings.DeadlineReached?.Invoke() == true) { result.Stop = "wall_clock"; break; }
                }
                ++result.Jacobians;
                bool usedSecant = reuse; reuse = false;
                if (usedSecant) ++result.SecantModels; else streak = 0;
                int blockedBefore = result.Blocked;
                var steps = new double[n];
                var stencils = new int[n];
                if (!usedSecant)
                {
                settings.BeginColumnModel?.Invoke(x);
                Array.Copy(x, probe, n);
                if (positionModel != null && (active == null || active.Any(Anchored)))
                {
                    positionModel.Anchor(result.Evaluations + 1, x);
                    result.Evaluations += positionModel.AnchorCost;
                }
                foreach (int j in active ?? columnOrder)
                {
                    if (settings.DiagnosticProbeSteps?[j] == 0) continue;
                    var col = columns[j];
                    if (settings.LogIntensityJacobian != null && layout.Axes[j].IsIntensity)
                    {
                        settings.LogIntensityJacobian(x, layout.Owners[j], col);
                        stencils[j] = 4;
                        continue;
                    }
                    double h = (settings.DiagnosticProbeSteps?[j] ?? layout.Axes[j].Step) * probeScale / units[j];
                    for (int shrink = 0; shrink < 8; ++shrink, h *= .5)
                    {
                        probe[j] = x[j] + h; bool plus = CanProbe();
                        probe[j] = x[j] - h; bool minus = CanProbe();
                        if (!plus && !minus) continue;
                        bool central = plus && minus;
                        double d = plus ? h : -h;
                        bool second = false;
                        if (!central)
                        {
                            probe[j] = x[j] + 2 * d;
                            second = CanProbe();
                        }
                        int actualStencil = central ? 3 : second ? 2 : 1;
                        if (settings.ReuseColumn?.Invoke(j, d, actualStencil, col) == true)
                        {
                            steps[j] = d * units[j]; stencils[j] = actualStencil;
                            break;
                        }
                        bool intensity = layout.Axes[j].IsIntensity;
                        if (positionModel != null && (Anchored(j) || (intensity && modelIntensity)))
                        {
                            int stencil = central ? 3 : second ? 2 : 1;
                            var build = intensity ? positionModel.IntensityColumn : positionModel.Column;
                            build(result.Evaluations + 1, x, j, d, stencil, col);
                            result.Evaluations += (stencil == 1 ? 1 : 2) * (intensity ? positionModel.IntensityProbeCost : positionModel.ProbeCost);
                            steps[j] = d * units[j]; stencils[j] = stencil;
                        }
                        else if (central)
                        {
                            probe[j] = x[j] + h; Evaluate(probe, "fd_plus", col, j, h);
                            probe[j] = x[j] - h; Evaluate(probe, "fd_minus", temporary, j, -h);
                            float scale = (float)(.5 / h);
                            for (int i = 0; i < residualSize; ++i) col[i] = (col[i] - temporary[i]) * scale;
                            steps[j] = h * units[j]; stencils[j] = 3;
                        }
                        else
                        {
                            probe[j] = x[j] + d; Evaluate(probe, "fd_one_sided", col, j, d);
                            if (second)
                            {
                                probe[j] = x[j] + 2 * d; Evaluate(probe, "fd_one_sided", temporary, j, 2 * d);
                                float scale = (float)(.5 / d);
                                for (int i = 0; i < residualSize; ++i) col[i] = (4 * col[i] - temporary[i] - 3 * center[i]) * scale;
                            }
                            else
                            {
                                float scale = (float)(1 / d);
                                for (int i = 0; i < residualSize; ++i) col[i] = (col[i] - center[i]) * scale;
                            }
                            steps[j] = d * units[j]; stencils[j] = second ? 2 : 1;
                        }
                        break;
                    }
                    if (stencils[j] == 0) Array.Clear(col, 0, col.Length);
                    probe[j] = x[j];
                }
                }
                settings.AuditColumns?.Invoke(result.Jacobians, columns);
                long normalStart = settings.Timing == null ? 0 : System.Diagnostics.Stopwatch.GetTimestamp();
                var gradient = new double[n];
                var gram = new double[n, n];
                if (settings.NormalEquations != null) settings.NormalEquations(columns, center, gram, gradient);
                else if (residualSize >= 300000 && (active?.Length ?? n) >= 8)
                    Parallel.For(0, active?.Length ?? n, new ParallelOptions { MaxDegreeOfParallelism = Math.Min(Environment.ProcessorCount, 8) }, NormalRow);
                else for (int j = 0; j < (active?.Length ?? n); ++j) NormalRow(j);
                if (settings.Timing != null) settings.Timing.normalTicks += System.Diagnostics.Stopwatch.GetTimestamp() - normalStart;
                int zeros = 0;
                foreach (int j in active ?? columnOrder) if (!(gram[j, j] > 1e-18)) ++zeros;
                result.ZeroColumns += zeros;
                TrustJacobian snapshot = null;
                if (settings.Jacobian != null || settings.FinishAfterModel != null || settings.ProposalGradient != null || settings.SecantModelAudit != null || settings.NativeCorrection != null)
                    snapshot = new TrustJacobian { Iteration = result.Jacobians, Query = result.Evaluations, Theta = x,
                        PhysicalSteps = steps, Stencils = stencils, Gram = gram, Gradient = gradient, Blocked = result.Blocked - blockedBefore, IsSecant = usedSecant };
                settings.Jacobian?.Invoke(snapshot);
                if (settings.FinishAfterModel?.Invoke(snapshot) == true) { result.Stop = "audit_model"; break; }
                if (usedSecant) settings.SecantModelAudit?.Invoke(snapshot, columns, center);
                activeSet?.ModelCompleted();
                if (f < 1e-12 && activeSet != null) { result.Stop="near_zero_residual"; break; }
                if (zeros == (active?.Length ?? n))
                {
                    if (usedSecant) { NoteRefresh("zero_secant_jacobian"); continue; }
                    activeSet?.EndModel();
                    if (activeSet?.EarlyStop("zero_jacobian",x,f,damping[0],positionRadius[0],intensityRadius[0]) == true) continue;
                    result.Stop = "zero_jacobian"; break;
                }
                var directionGradient = settings.ProposalGradient?.Invoke(snapshot, columns, center) ?? gradient;
                var model = gram;
                double[] dampingScale = null;
                if (settings.NormalMode == TrustNormalMode.LampDiagonal)
                {
                    model = new double[n, n];
                    for (int i = 0; i < n; ++i)
                    for (int j = layout.Starts[layout.Owners[i]]; j < layout.Starts[layout.Owners[i]] + layout.Widths[layout.Owners[i]]; ++j)
                        model[i, j] = gram[i, j];
                }
                else if (settings.NormalMode == TrustNormalMode.LampScaledDense)
                    dampingScale = LampDampingScale(gram, layout);
                else if (settings.NormalMode == TrustNormalMode.ParameterScaledDense)
                {
                    var diag = Enumerable.Range(0, n).Select(i => gram[i, i]).ToArray();
                    double floor = Math.Max(1e-10, 1e-6 * diag.Max());
                    dampingScale = diag.Select(x => Math.Max(floor, x)).ToArray();
                }
                var transformed = settings.DampingMode == TrustDampingMode.LampScaled ? null :
                    new TrustDampingModel(gram, layout, settings.DampingMode);
                if (transformed != null) settings.DampingAudit?.Invoke(transformed);
                for (int group = 0; group < groups; ++group)
                {
                    double maxDiagonal = 0;
                    for (int j = groups == 1 ? 0 : layout.Starts[group]; j < (groups == 1 ? n : layout.Starts[group] + layout.Widths[group]); ++j)
                        maxDiagonal = Math.Max(maxDiagonal, gram[j, j]);
                    if (damping[group] == 0) damping[group] = dampingScale == null ? Math.Max(1e-10, settings.InitialDamping * maxDiagonal) : settings.InitialDamping;
                }
                double modelRadius = positionRadius[0], modelIntensityRadius = intensityRadius[0], modelLambda = damping[0];
                if(settings.NativeCorrection!=null && result.Evaluations+6+1+checkCost<=settings.Budget)
                {
                    (gram,gradient)=settings.NativeCorrection(snapshot,columns,center,modelLambda,modelRadius,modelIntensityRadius,local=>
                    {
                        var residual=new float[residualSize];
                        Evaluate(local,"correction_native_endpoint",residual);
                        return residual;
                    });
                    model=gram; directionGradient=gradient;
                }
                bool poolUsed = false, refreshSecant = false;
                var uphill = new List<(double[] theta, double[] delta, double predicted, double next, int shrinks)>();
                bool acceptedIteration = false;
                long reserved = settings.ReserveRemainingModels ?
                    (long)(settings.Iterations - result.Jacobians) * (maxProbes + 1 + checkCost) : 0;
                for (int attempt = 0; attempt < 7 && result.Evaluations + 1 + checkCost + reserved <= settings.Budget; ++attempt)
                {
                    if (settings.DeadlineReached?.Invoke() == true) { result.Stop = "wall_clock"; break; }
                    double[] delta;
                    if (transformed != null)
                    {
                        long solveStart = System.Diagnostics.Stopwatch.GetTimestamp();
                        delta = transformed.Solve(directionGradient, x, damping[0]);
                        if (settings.Timing != null) settings.Timing.solveTicks += System.Diagnostics.Stopwatch.GetTimestamp() - solveStart;
                    }
                    else if (active != null)
                    {
                        long solveStart=settings.Timing==null?0:System.Diagnostics.Stopwatch.GetTimestamp();
                        delta=SolveTrustActiveSubset(model,directionGradient,x,damping[0],dampingScale,active);
                        if (settings.Timing!=null) settings.Timing.solveTicks+=System.Diagnostics.Stopwatch.GetTimestamp()-solveStart;
                    }
                    else delta = groups == 1 ? TimedSolve(model, directionGradient, x, damping[0], dampingScale) : new double[n];
                    bool researchTrial=settings.InitialResearchStep!=null && result.Jacobians==1 && result.Rejected==0 && result.Accepted==0;
                    if(researchTrial)
                    {
                        if(settings.InitialResearchStep.Length!=n || groups!=1 || activeSet!=null || settings.Fallback!=TrustFallback.None ||
                            !settings.InitialResearchStep.All(v=>!double.IsNaN(v)&&!double.IsInfinity(v)))
                            throw new ArgumentException("Research rescue requires the full monotone trust path.");
                        delta=(double[])settings.InitialResearchStep.Clone();
                    }
                    var newly=activeSet?.CurrentNewAxisRadius == true ? null : activeSet?.NewAxes;
                    var fresh=newly?.Any(v=>v)==true?delta.Select((v,j)=>newly[j]?v:0).ToArray():null;
                    bool newAngle = fresh!=null && Enumerable.Range(0,n).Any(j=>newly[j] &&
                        layout.Axis(j).Coordinate is (TrustCoordinate.SpotTangentU or TrustCoordinate.SpotTangentV));
                    var unclipped = settings.TraceProposalClipping ? new double[n] : null;
                    for (int lamp = 0; lamp < lamps; ++lamp)
                    {
                        int group = groups == 1 ? 0 : lamp;
                        int k = layout.Starts[lamp], width = layout.Widths[lamp];
                        if (groups > 1)
                        {
                            var block = new double[width, width];
                            for (int i = 0; i < width; ++i)
                            for (int j = 0; j < width; ++j) block[i, j] = gram[k + i, k + j];
                            Array.Copy(TimedSolve(block, gradient.Skip(k).Take(width).ToArray(), x.Skip(k).Take(width).ToArray(),
                                damping[group], null), 0, delta, k, width);
                        }
                        if (unclipped != null) Array.Copy(delta, k, unclipped, k, width);
                        LimitLampStep(delta, layout, lamp, positionRadius[group], intensityRadius[group], settings.PhysicalStepAllowed == null);
                        if (fresh!=null)
                        {
                            LimitLampStep(fresh,layout,lamp,settings.PositionRadius,settings.IntensityRadius,settings.PhysicalStepAllowed==null);
                            for(int j=k;j<k+width;++j) if(newly[j]) delta[j]=fresh[j];
                        }
                    }
                    var radiusLimited = settings.TraceProposalClipping ? (double[])delta.Clone() : null;
                    int[] lampShrinks = settings.LampPositionAllowed == null ? null : new int[lamps];
                    string constraint = "none";
                    bool TrialAllowed(double[] candidate) => Allowed(candidate, settings.CandidateAllowed) &&
                        (settings.PhysicalStepAllowed == null || settings.PhysicalStepAllowed(x, candidate, newAngle ? settings.IntensityRadius : modelIntensityRadius));
                    Func<double[], bool> trialPredicate = settings.PhysicalStepAllowed == null ? settings.CandidateAllowed : TrialAllowed;
                    int shrinks = BuildCandidate(x, delta, probe, layout, trialPredicate, settings.LampPositionAllowed, lampShrinks, out constraint);
                    bool legal = Allowed(probe, settings.FinalAllowed);
                    bool trialAllowed = Allowed(probe, trialPredicate);
                    if (active != null && Enumerable.Range(0,n).Any(j=>!mask[j] && probe[j]!=x[j]))
                        throw new InvalidOperationException("Inactive coordinate changed in a joint candidate.");
                    var predictedByLamp = new double[lamps];
                    var actualByLamp = Enumerable.Repeat(double.NaN, lamps).ToArray();
                    for (int i = 0; i < n; ++i)
                    {
                        double p = -2 * gradient[i] * delta[i];
                        for (int j = 0; j < n; ++j) p -= delta[i] * gram[i, j] * delta[j];
                        predictedByLamp[layout.Owners[i]] += p;
                    }
                    double predicted = predictedByLamp.Sum();
                    double actual = double.NaN, ratio = double.NaN, nativeActual = double.NaN, next = f;
                    bool accepted = false;
                    string status = !trialAllowed ? "infeasible" : "nonpositive_prediction";
                    if (trialAllowed && predicted > 1e-18)
                    {
                        next = Evaluate(probe, "trial", trialResidual);
                        actual = f - next;
                        ratio = actual / predicted;
                        if (settings.ResidualBlocks != null)
                            for (int lamp = 0; lamp < lamps; ++lamp)
                                actualByLamp[lamp] = SliceNorm(center, offsets[lamp], offsets[lamp + 1]) -
                                    SliceNorm(trialResidual, offsets[lamp], offsets[lamp + 1]);
                        accepted = actual > Math.Max(1e-14, 1e-9 * f) && ratio >= .02;
                        status = accepted ? "accepted" : "objective_rejected";
                        if (accepted && settings.NativeAcceptance != null)
                        {
                            nativeActual = native - CheckNative(probe, "native_acceptance");
                            accepted = nativeActual > Math.Max(1e-12, 1e-8 * native);
                            if (!accepted) status = "native_rejected";
                        }
                    }
                    if (settings.Fallback == TrustFallback.Nonmonotone && legal && !accepted && actual <= 0 && predicted > 0)
                        uphill.Add(((double[])probe.Clone(), delta, predicted, next, shrinks));
                    settings.Trial?.Invoke(new TrustTrial { Iteration = result.Jacobians, Query = result.Evaluations, Shrinks = shrinks, Status = status,
                        Accepted = accepted, Legal = legal, Source = researchTrial?"rescue":"full", Constraint = constraint, LampShrinks = lampShrinks, CurrentLoss = f, BestLoss = result.BestLoss, Predicted = predicted, Actual = actual, Ratio = ratio, NativeActual = nativeActual,
                        PositionRadius = positionRadius, IntensityRadius = intensityRadius, Damping = damping, Step = delta,
                        DampingScale = dampingScale, Theta = probe, UnclippedStep = unclipped, RadiusLimitedStep = radiusLimited,
                        UnclippedPrediction = unclipped == null ? double.NaN : TrustPredicted(gram, gradient, unclipped),
                        PredictedByLamp = predictedByLamp, ActualByLamp = actualByLamp });
                    for (int group = 0; group < groups; ++group)
                    {
                        double localRatio = groups == 1 ? ratio : predictedByLamp[group] > 0 ? actualByLamp[group] / predictedByLamp[group] : double.NaN;
                        if (!accepted || !(localRatio >= .23))
                        {
                            positionRadius[group] *= .62; intensityRadius[group] *= .62;
                            damping[group] *= 4;
                        }
                        else if (localRatio > .72)
                        {
                            positionRadius[group] = Math.Min(.70, positionRadius[group] * 1.38);
                            intensityRadius[group] = Math.Min(.75, intensityRadius[group] * 1.38);
                            damping[group] = Math.Max(1e-12, damping[group] * .40);
                        }
                    }
                    consecutiveCandidateRejects = status is "objective_rejected" or "native_rejected"
                        ? consecutiveCandidateRejects + 1 : 0;
                    if (!accepted)
                    {
                        ++result.Rejected;
                        if (usedSecant && (settings.AdaptiveSecant || status == "nonpositive_prediction" || status == "infeasible"))
                        { NoteRefresh(status); refreshSecant = true; break; }
                        if (settings.StopOnRealIncumbent?.Invoke() == true) { result.Stop = settings.IncumbentStopReason; break; }
                        if (settings.MaxConsecutiveCandidateRejects > 0 &&
                            consecutiveCandidateRejects >= settings.MaxConsecutiveCandidateRejects)
                        {
                            result.Stop = "consecutive_candidate_rejects_shrunk";
                            break;
                        }
                        if (viewPool && consecutiveCandidateRejects >= 2 && !poolUsed && TryFallback())
                        { acceptedIteration = true; break; }
                        continue;
                    }
                    ++result.Accepted;
                    if (!legal) ++result.IllegalAccepted;
                    if (secants)
                    {
                        var actualStep = probe.Zip(x,(p,c)=>p-c).ToArray();
                        string reason;
                        double norm = double.NaN, mismatch = double.NaN;
                        bool recenter=settings.SecantChartChanged?.Invoke(x,probe)==true;
                        if (streak >= settings.SecantLimit) reason = "reuse_limit";
                        else if (recenter && settings.TransportSecantChart==null) reason = "chart_recenter";
                        else if (settings.AdaptiveSecant && !(ratio >= .25 && ratio <= 2)) reason = "rho_outside_gate";
                        else reuse = TryTrustSecant(columns, center, trialResidual, actualStep, secantScale, correction,
                            settings.AdaptiveSecant, out norm, out mismatch, out reason);
                        if (reuse && recenter)
                        {
                            reuse=settings.TransportSecantChart(x,probe,columns);
                            reason=reuse?"reuse_transported":"chart_transport_invalid";
                        }
                        if (reuse) ++streak;
                        settings.Secant?.Invoke(new TrustSecantEvent { Model=result.Jacobians, Query=result.Evaluations, Accepted=result.Accepted,
                            ReuseCount=streak, RefreshReason=reason, Rho=ratio, Mismatch=mismatch, ScaledStepNorm=norm, ActualStep=actualStep });
                    }
                    Array.Copy(probe, x, n);
                    (center, trialResidual) = (trialResidual, center);
                    f = next;
                    if (settings.NativeAcceptance != null) native -= nativeActual;
                    settings.RecenterAccepted?.Invoke(x);
                    if (legal && f < result.BestLoss)
                    {
                        firstUphillModel = 0;
                        result.BestLoss = f;
                        result.Best = (double[])x.Clone();
                    }
                    Remember(f, uphillStep: false);
                    acceptedIteration = true;
                    break;
                }
                if (settings.StopOnRealIncumbent?.Invoke() == true) { result.Stop = settings.IncumbentStopReason; break; }
                activeSet?.EndModel();
                if (refreshSecant) continue;
                if (result.Stop is "consecutive_candidate_rejects_shrunk" or "wall_clock") break;
                if (!acceptedIteration && !poolUsed && settings.Fallback != TrustFallback.None &&
                    (!viewPool || settings.FixedProbeScale || probeScale <= .125)) acceptedIteration = TryFallback();
                if (firstUphillModel > 0 && result.Jacobians - firstUphillModel >= 3)
                { result.Stop = "nonmonotone_rollback"; f = result.BestLoss; break; }
                if (settings.StopAfterIteration?.Invoke() == true)
                {
                    if (activeSet?.EarlyStop("small_improvements",x,f,damping[0],positionRadius[0],intensityRadius[0]) == true) { stalledModels=0; continue; }
                    result.Stop = "small_improvements"; break;
                }
                if (acceptedIteration) stalledModels = 0;
                if (!acceptedIteration)
                {
                    if (usedSecant) { NoteRefresh("secant_no_accepted_step"); continue; }
                    if (settings.RefreshAfterFailedReuse?.Invoke() == true)
                    {
                        positionRadius[0] = modelRadius;
                        intensityRadius[0] = modelIntensityRadius;
                        damping[0] = modelLambda;
                        continue;
                    }
                    if (settings.StallModelLimit > 0 && ++stalledModels >= settings.StallModelLimit)
                    {
                        if (activeSet?.EarlyStop("stalled_models",x,f,damping[0],positionRadius[0],intensityRadius[0]) == true) { stalledModels=0; continue; }
                        result.Stop = "stalled_models"; break;
                    }
                    if (settings.StallModelLimit > 0 && settings.FixedProbeScale) continue;
                    if (result.Evaluations + maxProbes + 1 + checkCost > settings.Budget) break;
                    if (settings.FixedProbeScale || probeScale <= .125)
                    {
                        if (activeSet?.EarlyStop("no_decreasing_step",x,f,damping[0],positionRadius[0],intensityRadius[0]) == true) { stalledModels=0; continue; }
                        result.Stop = "no_decreasing_step"; break;
                    }
                    probeScale *= .5;
                    for (int group = 0; group < groups; ++group)
                    {
                        positionRadius[group] = Math.Max(.012, positionRadius[group]);
                        intensityRadius[group] = Math.Max(.03, intensityRadius[group]);
                        damping[group] = 0;
                    }
                }

                bool TryFallback()
                {
                    poolUsed = true;
                    var proposals = new List<(string source, double[] theta, double[] delta, double predicted, int shrinks)>();
                    if (viewPool)
                    {
                        int[] masks = settings.Fallback == TrustFallback.ViewPairPool ? new[] { 1, 2, 4, 3, 5, 6 } : new[] { 1, 2, 4 };
                        foreach (int mask in masks)
                        {
                            var (h, g) = SubsetNormal(columns, center, settings.ViewBlocks, mask);
                            Add("views_" + mask, TimedSolve(h, g, x, modelLambda, LampDampingScale(h, layout)), 1);
                        }
                        proposals = proposals.OrderByDescending(p => p.predicted).ToList();
                        if (proposals.Count > 0 && proposals[0].predicted <= 0) proposals = proposals.Take(1).ToList();
                    }
                    else if (settings.Fallback == TrustFallback.Cauchy)
                    {
                        var d = gradient.Select((g, j) => -g / (dampingScale == null ? 1 : dampingScale[j])).ToArray();
                        double slope = d.Select((v, i) => -v * gradient[i]).Sum();
                        double curvature = d.Select((v, i) => v * d.Select((w, j) => gram[i, j] * w).Sum()).Sum();
                        if (slope > 0 && curvature > 0)
                            foreach (double fraction in new[] { 1d, .5, .25 }) Add("cauchy", d.Select(v => v * slope / curvature).ToArray(), fraction);
                    }
                    else if (settings.Fallback == TrustFallback.Dogleg)
                    {
                        // Gauss-Newton dogleg in the physical trust-radius coordinates.
                        var s = layout.Axes.Select(a => (a.IsPosition ? modelRadius * a.Radius / .24 :
                            Math.Min(a.MaximumRadius, modelIntensityRadius * a.Radius / .28)) / a.Unit).ToArray();
                        var z = gradient.Select((g, j) => -g * s[j]).ToArray();
                        var physicalCauchy = z.Select((v, j) => v * s[j]).ToArray();
                        double slope = z.Sum(v => v * v);
                        double curvature = 2 * slope - TrustPredicted(gram, gradient, physicalCauchy);
                        if (slope > 0 && curvature > 0)
                        {
                            var u = z.Select(v => v * slope / curvature).ToArray();
                            double Norm(double[] v) => Math.Sqrt(v.Sum(a => a * a));
                            double un = Norm(u);
                            var gn = TimedSolve(gram, gradient, x, 1e-12, dampingScale).Select((v, j) => v / s[j]).ToArray();
                            double[] Step()
                            {
                                if (un >= 1) return u.Select(v => v / un).ToArray();
                                if (Norm(gn) <= 1) return gn;
                                var b = gn.Select((v, j) => v - u[j]).ToArray();
                                double bb = b.Sum(v => v * v), ub = b.Select((v, j) => v * u[j]).Sum();
                                double t = (1 - un * un) / (Math.Sqrt(Math.Max(0, ub * ub + bb * (1 - un * un))) + ub);
                                return u.Select((v, j) => v + t * b[j]).ToArray();
                            }
                            Add("dogleg", Step().Select((v, j) => v * s[j]).ToArray(), 1);
                            Add("scaled_cauchy", u.Select((v, j) => v * s[j] / Math.Max(1, un)).ToArray(), 1);
                        }
                    }
                    else if (settings.Fallback == TrustFallback.Nonmonotone && uphillInARow < 2)
                    {
                        // Retest, against the bounded reference, only candidates that received a real render.
                        double reference = history.Max();
                        foreach (var p in uphill.OrderBy(u => u.next))
                        {
                            double rhoRef = (reference - p.next) / p.predicted;
                            bool take = p.next <= Math.Min(reference, 1.05 * result.BestLoss) && rhoRef >= .02;
                            Array.Copy(p.theta, probe, n);
                            if (!take) { Audit("nonmonotone", p.delta, p.predicted, p.next, p.shrinks, false, reference); continue; }
                            // A rejected trial's residual buffer may have been overwritten. Meter the recapture.
                            if (result.Evaluations >= settings.Budget) break;
                            double observed = Evaluate(probe, "nonmonotone_recheck", trialResidual);
                            take = observed <= Math.Min(reference, 1.05 * result.BestLoss) && (reference - observed) / p.predicted >= .02;
                            Audit("nonmonotone", p.delta, p.predicted, observed, p.shrinks, take, reference);
                            if (take) { Accept(observed, true); return true; }
                            ++result.Rejected;
                        }
                    }
                    foreach (var p in proposals.Take(3))
                    {
                        if (result.Evaluations >= settings.Budget) break;
                        Array.Copy(p.theta, probe, n);
                        double next = Evaluate(probe, p.source, trialResidual);
                        bool take = f - next > Math.Max(1e-14, 1e-9 * f);
                        Audit(p.source, p.delta, p.predicted, next, p.shrinks, take, f);
                        if (take) { Accept(next, false); return true; }
                        ++result.Rejected;
                    }
                    return false;

                    void Add(string source, double[] d, double fraction)
                    {
                        for (int lamp = 0; lamp < lamps; ++lamp)
                            LimitLampStep(d, layout, lamp, modelRadius, modelIntensityRadius, settings.PhysicalStepAllowed == null);
                        for (int j = 0; j < n; ++j) d[j] *= fraction;
                        var candidate = new double[n];
                        bool PhysicalAllowed(double[] v) => Allowed(v, settings.CandidateAllowed) &&
                            settings.PhysicalStepAllowed(x, v, modelIntensityRadius);
                        Func<double[], bool> predicate = settings.PhysicalStepAllowed == null ? settings.CandidateAllowed : PhysicalAllowed;
                        int shrinks = BuildCandidate(x, d, candidate, layout, predicate, settings.LampPositionAllowed, null, out _);
                        double predicted = TrustPredicted(gram, gradient, d);
                        if (!Allowed(candidate, predicate) || !Allowed(candidate, settings.FinalAllowed))
                        {
                            settings.Trial?.Invoke(new TrustTrial { Iteration = result.Jacobians, Query = result.Evaluations,
                                Status = "infeasible", Source = source, Theta = candidate, Step = d, Shrinks = shrinks,
                                CurrentLoss = f, Predicted = predicted, Actual = double.NaN, PositionRadius = positionRadius,
                                IntensityRadius = intensityRadius, Damping = damping });
                            return;
                        }
                        if (d.Any(v => v != 0)) proposals.Add((source, candidate, d, predicted, shrinks));
                    }
                    void Audit(string source, double[] d, double predicted, double next, int shrinks, bool accepted, double reference)
                    {
                        settings.Trial?.Invoke(new TrustTrial { Iteration = result.Jacobians, Query = result.Evaluations,
                            Source = source, Status = !accepted ? "fallback_rejected" : source == "nonmonotone" ? "nonmonotone_accepted" :
                                predicted <= 0 ? "accepted_nonpositive_prediction" : "fallback_accepted",
                            Legal = true, Accepted = accepted, Theta = probe, Step = d, Predicted = predicted, Actual = f - next,
                            Ratio = predicted > 0 ? (f - next) / predicted : double.NaN, CurrentLoss = f, ReferenceLoss = reference,
                            ReferenceRatio = predicted > 0 ? (reference - next) / predicted : double.NaN, BestLoss = result.BestLoss,
                            Shrinks = shrinks, PositionRadius = positionRadius, IntensityRadius = intensityRadius, Damping = damping });
                    }
                    void Accept(double next, bool isUphill)
                    {
                        ++result.Accepted; consecutiveCandidateRejects = 0;
                        Array.Copy(probe, x, n); (center, trialResidual) = (trialResidual, center); f = next;
                        if (f < result.BestLoss) { firstUphillModel = 0; result.BestLoss = f; result.Best = (double[])x.Clone(); }
                        Remember(f, isUphill);
                        // Rebuild around the observed point; no trust update from a proxy/reference rho.
                        positionRadius[0] = modelRadius; intensityRadius[0] = modelIntensityRadius; damping[0] = modelLambda;
                    }
                }

                void NormalRow(int row)
                {
                    int i=active?[row]??row;
                    gradient[i] = Dot(columns[i], center);
                    for (int col = 0; col <= row; ++col)
                    {
                        int j=active?[col]??col;
                        gram[i, j] = gram[j, i] = Dot(columns[i], columns[j]);
                    }
                }
            }
            if (result.Jacobians >= settings.Iterations && result.Stop == "budget") result.Stop = "iteration_cap";
            result.LastLoss = f;
            return result;

            void NoteRefresh(string reason) => settings.Secant?.Invoke(new TrustSecantEvent { Model=result.Jacobians,
                Query=result.Evaluations, Accepted=result.Accepted, ReuseCount=streak, RefreshReason=reason, Rho=double.NaN,
                Mismatch=double.NaN, ScaledStepNorm=double.NaN });

            void Remember(double loss, bool uphillStep)
            {
                if (settings.Fallback != TrustFallback.Nonmonotone) return;
                if (history.Count == 5) history.Dequeue();
                history.Enqueue(loss);
                uphillInARow = uphillStep ? uphillInARow + 1 : 0;
                if (uphillStep && firstUphillModel == 0) firstUphillModel = result.Jacobians;
            }

            bool CanProbe()
            {
                if (Allowed(probe, settings.ProbeAllowed)) return true;
                ++result.Blocked;
                return false;
            }
            double[] TimedSolve(double[,] normal, double[] g, double[] current, double lambda, double[] scale)
            {
                if (settings.Timing == null) return SolveDamped(normal, g, current, lambda, 0, scale);
                long begin = System.Diagnostics.Stopwatch.GetTimestamp();
                var step = SolveDamped(normal, g, current, lambda, 0, scale);
                settings.Timing.solveTicks += System.Diagnostics.Stopwatch.GetTimestamp() - begin;
                return step;
            }

            double Evaluate(double[] theta, string phase, float[] values, int axis = -1, double h = 0)
            {
                ++result.ObjectiveQueries;
                ++result.Evaluations;
                double loss = query(theta, phase, values);
                if (!(loss >= 0) || double.IsInfinity(loss)) throw new InvalidOperationException("Nonfinite residual objective.");
                settings.Query?.Invoke(result.Evaluations, phase, theta, loss, axis, axis < 0 ? 0 : h * units[axis]);
                return loss;
            }
            double CheckNative(double[] theta, string phase)
            {
                ++result.NativeChecks;
                ++result.Evaluations;
                double loss = settings.NativeAcceptance(theta);
                if (!(loss >= 0) || double.IsInfinity(loss)) throw new InvalidOperationException("Nonfinite native validation objective.");
                settings.Query?.Invoke(result.Evaluations, phase, theta, loss, -1, 0);
                return loss;
            }
        }

        /// <summary>The first A2 proposal, using the same damping, radii and feasibility backtracking as RunTrust.</summary>
        public static double[] LampScaledTrustProposal(double[,] gram, double[] gradient, double[] theta, double[] units,
            Func<double[], bool> legal, out int shrinks)
        {
            return LampScaledTrustProposal(gram, gradient, theta, TrustLayout.Legacy(units, units), legal, out shrinks);
        }

        public static double[] LampScaledTrustProposal(double[,] gram, double[] gradient, double[] theta, TrustLayout layout,
            Func<double[], bool> legal, out int shrinks, double fraction = 1, bool cauchy = false,
            Func<double[], int, bool> lampLegal = null, int[] lampShrinks = null)
        {
            var scale = LampDampingScale(gram, layout);
            var step = cauchy ? gradient.Select((g, i) => -g / scale[i]).ToArray() : SolveDamped(gram, gradient, theta, .002, 0, scale);
            if (cauchy)
            {
                double slope = -step.Select((v, i) => v * gradient[i]).Sum();
                double curvature = 2 * slope - TrustPredicted(gram, gradient, step);
                if (curvature > 0) for (int i = 0; i < step.Length; ++i) step[i] *= slope / curvature;
            }
            for (int lamp = 0; lamp < layout.Lamps; ++lamp) LimitLampStep(step, layout, lamp, .24, .28);
            for (int i = 0; i < step.Length; ++i) step[i] *= fraction;
            shrinks = BuildCandidate(theta, step, new double[theta.Length], layout, legal, lampLegal, lampShrinks, out _);
            return step;
        }

        // Compare frozen, full-model proposals using the same chart, radius and candidate retraction as RunTrust.
        public static double[] FixedTrustProposal(double[,] gram, double[] gradient, double[] theta, TrustLayout layout,
            double[] dampingScale, Func<double[], bool> allowed, double fraction, out int shrinks, out string constraint)
        {
            var step = SolveDamped(gram, gradient, theta, .002, 0, dampingScale);
            for (int lamp = 0; lamp < layout.Lamps; ++lamp) LimitLampStep(step, layout, lamp, .24, .28, false);
            for (int j = 0; j < step.Length; ++j) step[j] *= fraction;
            shrinks = BuildCandidate(theta, step, new double[theta.Length], layout, allowed, null, null, out constraint);
            return step;
        }

        public static double TrustPredicted(double[,] h, double[] g, double[] d)
        {
            double total = 0;
            for (int i = 0; i < d.Length; ++i)
            {
                double p = -2 * g[i] * d[i];
                for (int j = 0; j < d.Length; ++j) p -= d[i] * h[i, j] * d[j];
                total += p;
            }
            return total;
        }

        private static (double[,] h, double[] g) SubsetNormal(float[][] columns, float[] residual, int[] blocks, int mask)
        {
            int n = columns.Length, start = 0;
            var h = new double[n, n]; var g = new double[n];
            for (int v = 0; v < blocks.Length; ++v)
            {
                int end = start + blocks[v];
                if ((mask & (1 << v)) != 0)
                    for (int i = 0; i < n; ++i)
                    {
                        for (int k = start; k < end; ++k) g[i] += (double)columns[i][k] * residual[k];
                        for (int j = 0; j <= i; ++j)
                            for (int k = start; k < end; ++k) h[i, j] += (double)columns[i][k] * columns[j][k];
                    }
                start = end;
            }
            for (int i = 0; i < n; ++i) for (int j = 0; j < i; ++j) h[j, i] = h[i, j];
            return (h, g);
        }

        private static double[] LampDampingScale(double[,] gram, TrustLayout layout)
        {
            var scale = new double[layout.Lamps];
            for (int i = 0; i < layout.Count; ++i) scale[layout.Owners[i]] = Math.Max(scale[layout.Owners[i]], gram[i, i]);
            double floor = Math.Max(1e-10, 1e-6 * scale.Max());
            return Enumerable.Range(0, layout.Count).Select(i => Math.Max(floor, scale[layout.Owners[i]])).ToArray();
        }

        public static bool TrustAuditInsideRadius(double[] step, TrustLayout layout, double pr, double ir)
        {
            var copy=(double[])step.Clone();
            for(int owner=0;owner<layout.Lamps;++owner) LimitLampStep(copy,layout,owner,pr,ir,false);
            return copy.Zip(step,(a,b)=>Math.Abs(a-b)<=1e-14).All(v=>v);
        }

        private static void LimitLampStep(double[] delta, TrustLayout layout, int lamp, double positionRadius, double intensityRadius,
            bool limitTangent = true)
        {
            int from = layout.Starts[lamp], end = from + layout.Widths[lamp];
            double norm = 0;
            for (int i = from; i < end; ++i)
                if (layout.Axes[i].IsPosition) { double dx = delta[i] * layout.Axes[i].Unit; norm += dx * dx; }
            for (int i = from; i < end; ++i)
            {
                var axis = layout.Axes[i];
                if (axis.IsPosition) delta[i] *= Math.Min(1, (axis.Radius == .24 ? positionRadius : positionRadius * (axis.Radius / .24)) / Math.Max(1e-30, Math.Sqrt(norm)));
                else
                {
                    if (!limitTangent && axis.Coordinate is (TrustCoordinate.SpotTangentU or TrustCoordinate.SpotTangentV)) continue;
                    double radius = axis.IsIntensity ? (axis.Radius == .28 ? intensityRadius : intensityRadius * (axis.Radius / .28)) : Math.Min(axis.MaximumRadius, axis.Radius * intensityRadius / .28);
                    double limit = radius / axis.Unit;
                    delta[i] = BlackBoxOptimizer.Clamp(delta[i], -limit, limit);
                }
            }
            if (!limitTangent) return;
            double angle2 = 0, angleLimit = double.PositiveInfinity;
            for (int j = from; j < end; ++j)
            {
                var axis = layout.Axes[j];
                if (axis.Coordinate is not (TrustCoordinate.SpotTangentU or TrustCoordinate.SpotTangentV)) continue;
                double physical = delta[j] * axis.Unit;
                angle2 += physical * physical;
                angleLimit = Math.Min(angleLimit, Math.Min(axis.MaximumRadius, axis.Radius * intensityRadius / .28));
            }
            if (angle2 > angleLimit * angleLimit)
            {
                double scale = angleLimit / Math.Sqrt(angle2);
                for (int j = from; j < end; ++j)
                    if (layout.Axes[j].Coordinate is TrustCoordinate.SpotTangentU or TrustCoordinate.SpotTangentV) delta[j] *= scale;
            }

        }

        private static int BuildCandidate(double[] theta, double[] delta, double[] candidate, TrustLayout layout,
            Func<double[], bool> legal, Func<double[], int, bool> lampLegal, int[] shrinksByLamp, out string reason)
        {
            reason = "none";
            if (lampLegal == null)
            {
                int shrinks = FormCandidate(theta, delta, candidate, legal);
                if (shrinks != 0) reason = "whole_rig";
                return shrinks;
            }
            for (int j = 0; j < theta.Length; ++j)
            {
                candidate[j] = BlackBoxOptimizer.Clamp(theta[j] + delta[j], 0, 1);
                delta[j] = candidate[j] - theta[j];
            }
            for (int lamp = 0; lamp < layout.Lamps; ++lamp)
            {
                if (lampLegal(candidate, lamp)) continue;
                int count = 0, from = layout.Starts[lamp], end = from + layout.Widths[lamp];
                reason = "lamp_position";
                do
                {
                    for (int j = from; j < end; ++j)
                        if (layout.Axes[j].IsPosition) candidate[j] = theta[j] + (delta[j] *= .5);
                    ++count;
                } while (count < 10 && !lampLegal(candidate, lamp));
                if (!lampLegal(candidate, lamp))
                {
                    for (int j = from; j < end; ++j)
                        if (layout.Axes[j].IsPosition) { candidate[j] = theta[j]; delta[j] = 0; }
                    ++count;
                }
                if (shrinksByLamp != null) shrinksByLamp[lamp] = count;
            }
            if (Allowed(candidate, legal)) return 0;
            reason = "rig_after_local";
            return FormCandidate(theta, delta, candidate, legal);
        }

        private static int FormCandidate(double[] theta, double[] delta, double[] candidate, Func<double[], bool> legal)
        {
            for (int j = 0; j < theta.Length; ++j)
            {
                candidate[j] = BlackBoxOptimizer.Clamp(theta[j] + delta[j], 0, 1);
                delta[j] = candidate[j] - theta[j];
            }
            int shrinks = 0;
            while (!Allowed(candidate, legal) && shrinks < 10)
            {
                for (int j = 0; j < theta.Length; ++j) candidate[j] = theta[j] + (delta[j] *= .5);
                ++shrinks;
            }
            return shrinks;
        }

        private static double SliceNorm(float[] residual, int from, int to)
        {
            double result = 0;
            for (int i = from; i < to; ++i) result += (double)residual[i] * residual[i];
            return result;
        }

        private static bool Allowed(double[] theta, Func<double[], bool> condition)
        {
            foreach (double value in theta) if (!(value >= 0 && value <= 1)) return false;
            return condition == null || condition(theta);
        }
    }
}
