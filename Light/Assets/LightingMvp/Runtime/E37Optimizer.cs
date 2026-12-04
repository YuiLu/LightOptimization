using System;
using System.Linq;
using Frozen = LightingMvp.ImageJacobianLm;
using Research = LightingMvp.E36Versioned.ImageJacobianLm;

namespace LightingMvp
{
    /// <summary>Dispatches the frozen C3 settings into a separately compiled E36 solver.</summary>
    public static class E37Optimizer
    {
        public const string FrozenBackend = "L0-E31";
        public const string ExperimentalBackend = "L0-E36-Experimental";
        public const string FrozenCommit = "96457d7a56842b6a8d0c1bdfe38dc11fab444c65";
        public const string ExperimentalCommit = "157f026cc7e1e31a0022bc033cefb64ff16417a7";

        public static (string backend, int unlock) Validate(string backend, string preset, bool spotDirections,
            bool jd = false, bool correction = false, bool lowRank = false, bool rescue = false)
        {
            backend = string.IsNullOrEmpty(backend) ? FrozenBackend : backend;
            if (backend != FrozenBackend && backend != ExperimentalBackend)
                throw new ArgumentException("Unknown optimizer backend: " + backend);
            preset = string.IsNullOrEmpty(preset) ? "U0" : preset;
            int unlock = preset switch {
                "U0" => 0, "U1" => 1, "U4" => 4, "U5" => 5,
                _ => throw new ArgumentException("Unknown optimizer preset: " + preset)
            };
            if (backend == FrozenBackend && (unlock != 0 || jd || correction || lowRank || rescue))
                throw new ArgumentException("A frozen backend cannot enable research switches.");
            if ((unlock is 4 or 5 || jd) && !spotDirections)
                throw new ArgumentException("U4/U5 and JD require Spot direction axes.");
            if (jd && unlock != 0)
                throw new ArgumentException("The integration only registers JD with a full active set.");
            if (correction || lowRank || rescue)
                throw new ArgumentException("Native correction, low-rank and rescue require an independent research entry and are unavailable in this replay adapter.");
            return (backend, unlock);
        }

        private static Research.TrustLayout Layout(Frozen.TrustLayout layout) =>
            new(Enumerable.Range(0, layout.Lamps).Select(lamp =>
                Enumerable.Range(layout.Start(lamp), layout.Width(lamp)).Select(i =>
                {
                    var a = layout.Axis(i);
                    return new Research.TrustAxis((Research.TrustCoordinate)a.Coordinate, a.Unit, a.Step, a.Radius, a.MaximumRadius, a.Minimum);
                }).ToArray()).ToArray());

        public static string[] AuditSchedules()
        {
            var axes = new[] {
                new Research.TrustAxis(Research.TrustCoordinate.X, 4, .02, .24, .70),
                new Research.TrustAxis(Research.TrustCoordinate.Y, 3, .02, .24, .70),
                new Research.TrustAxis(Research.TrustCoordinate.Z, 4, .02, .24, .70),
                new Research.TrustAxis(Research.TrustCoordinate.LogIntensity, 4, .04, .28, .75),
                new Research.TrustAxis(Research.TrustCoordinate.SpotTangentU, 180, 1, 10, 30),
                new Research.TrustAxis(Research.TrustCoordinate.SpotTangentV, 180, 1, 10, 30),
                new Research.TrustAxis(Research.TrustCoordinate.LogRedGreen, 6, .03, .25, .75),
                new Research.TrustAxis(Research.TrustCoordinate.LogBlueGreen, 6, .03, .25, .75)
            };
            var layout = new Research.TrustLayout(axes);
            return new[] { 0, 1, 4, 5 }.Select(id => "U" + id + ":" +
                string.Join(">", Research.TrustActiveSet.AuditSchedule(layout, Enumerable.Repeat(.5, axes.Length).ToArray(), id)
                    .Select(s => s.Groups + "=" + string.Join("", s.Active.Select(x => x ? "1" : "0"))))).ToArray();
        }

        /// <summary>The transport supplies native residuals, legal predicates, clock and all view costs.</summary>
        public static Frozen.TrustResult Run(string backend, int unlock, Func<double> elapsed, double[] initial,
            int residualSize, Frozen.ResidualQuery evaluate, Frozen.TrustSettings input,
            Action<Frozen.TrustJacobian, bool[]> observeModel = null, Action<Frozen.TrustTrial> observeTrial = null)
        {
            if (backend == FrozenBackend)
            {
                if (unlock != 0) throw new ArgumentException("The frozen route requires a full active set.");
                if (observeModel != null)
                {
                    var model = input.Jacobian;
                    var mask = Enumerable.Repeat(true, initial.Length).ToArray();
                    input.Jacobian = j => { model?.Invoke(j); observeModel(j, mask); };
                }
                if (observeTrial != null)
                {
                    var trial = input.Trial;
                    input.Trial = t => { trial?.Invoke(t); observeTrial(t); };
                }
                return Frozen.RunTrust(initial, residualSize, evaluate, input);
            }
            if (backend != ExperimentalBackend || input.Layout == null ||
                input.Fallback != Frozen.TrustFallback.None || input.DampingMode != Frozen.TrustDampingMode.LampScaled ||
                input.NormalMode != Frozen.TrustNormalMode.LampScaledDense || input.IndependentLampDamping ||
                input.PrepareModel != null || input.ProposalGradient != null || input.NativeAcceptance != null ||
                input.SecantLimit != 0 || input.ResumeBoundary != null || input.PauseAtBoundary != null ||
                input.ReuseColumn != null || input.RefreshAfterFailedReuse != null || input.FinishAfterModel != null ||
                input.DampingAudit != null || input.ReserveRemainingModels || input.StopOnRealIncumbent != null)
                throw new ArgumentException("E36 portable replay requires the unmodified dense C3 transport and compatible switches.");
            var layout = Layout(input.Layout);
            var active = unlock == 0 ? null : new Research.TrustActiveSet(layout, unlock, elapsed);
            var clock = new Research.TrustTiming();
            var modelSource = input.PositionModel;
            var settings = new Research.TrustSettings {
                Budget = input.Budget, Iterations = input.Iterations, Layout = layout, PhysicalSteps = input.PhysicalSteps,
                NormalMode = Research.TrustNormalMode.LampScaledDense, InitialDamping = .002,
                FixedProbeScale = input.FixedProbeScale, PositionRadius = input.PositionRadius, IntensityRadius = input.IntensityRadius,
                ProbeAllowed = input.ProbeAllowed, CandidateAllowed = input.CandidateAllowed, FinalAllowed = input.FinalAllowed,
                PhysicalStepAllowed = input.PhysicalStepAllowed, LampPositionAllowed = input.LampPositionAllowed,
                AnchoredAxis = input.AnchoredAxis, LogIntensityJacobian = input.LogIntensityJacobian,
                RecenterAccepted = input.RecenterAccepted, DeadlineReached = input.DeadlineReached, CancelRequested = input.CancelRequested,
                TraceProposalClipping = input.TraceProposalClipping, MaxConsecutiveCandidateRejects = input.MaxConsecutiveCandidateRejects,
                StallModelLimit = input.StallModelLimit, StopAfterIteration = input.StopAfterIteration, BuildModelAtZero = input.BuildModelAtZero,
                DiagnosticProbeSteps = input.DiagnosticProbeSteps, Query = input.Query, ActiveSet = active, Timing = clock,
                BeginColumnModel = input.BeginColumnModel, NormalEquations = input.NormalEquations, AuditColumns = input.AuditColumns,
                PositionModel = modelSource == null ? null : new Research.TrustPositionModel(
                    modelSource.AnchorCost, modelSource.ProbeCost, modelSource.Anchor, modelSource.Column,
                    modelSource.IntensityProbeCost, modelSource.IntensityColumn)
            };
            if (input.Jacobian != null || observeModel != null)
                settings.Jacobian = j =>
                {
                    var state = new Frozen.TrustJacobian { Iteration = j.Iteration, Query = j.Query, Blocked = j.Blocked,
                        IsSecant = j.IsSecant, PhysicalSteps = j.PhysicalSteps, Gradient = j.Gradient, Theta = j.Theta, Stencils = j.Stencils, Gram = j.Gram };
                    input.Jacobian?.Invoke(state);
                    observeModel?.Invoke(state, active?.Active ?? Enumerable.Repeat(true, initial.Length).ToArray());
                };
            if (input.Trial != null || observeTrial != null)
                settings.Trial = t =>
                {
                    var trial = new Frozen.TrustTrial { Iteration = t.Iteration, Query = t.Query, Shrinks = t.Shrinks,
                        Predicted = t.Predicted, Actual = t.Actual, NativeActual = t.NativeActual, Ratio = t.Ratio,
                        Damping = t.Damping, PositionRadius = t.PositionRadius, IntensityRadius = t.IntensityRadius, Step = t.Step,
                        PredictedByLamp = t.PredictedByLamp, ActualByLamp = t.ActualByLamp, DampingScale = t.DampingScale,
                        Theta = t.Theta, UnclippedStep = t.UnclippedStep, RadiusLimitedStep = t.RadiusLimitedStep,
                        Accepted = t.Accepted, Legal = t.Legal, Status = t.Status, Source = t.Source, Constraint = t.Constraint, LampShrinks = t.LampShrinks,
                        CurrentLoss = t.CurrentLoss, ReferenceLoss = t.ReferenceLoss, ReferenceRatio = t.ReferenceRatio, BestLoss = t.BestLoss,
                        UnclippedPrediction = t.UnclippedPrediction };
                    input.Trial?.Invoke(trial);
                    observeTrial?.Invoke(trial);
                };
            try
            {
                var r = Research.RunTrust(initial, residualSize, evaluate.Invoke, settings);
                return new Frozen.TrustResult { Best = r.Best, InitialLoss = r.InitialLoss, BestLoss = r.BestLoss, LastLoss = r.LastLoss,
                    Evaluations = r.Evaluations, ObjectiveQueries = r.ObjectiveQueries, NativeChecks = r.NativeChecks, Jacobians = r.Jacobians,
                    Accepted = r.Accepted, Rejected = r.Rejected, IllegalAccepted = r.IllegalAccepted, Blocked = r.Blocked,
                    ZeroColumns = r.ZeroColumns, SecantModels = r.SecantModels, Stop = r.Stop };
            }
            finally
            {
                if (input.Timing != null)
                {
                    input.Timing.normalTicks += clock.normalTicks;
                    input.Timing.solveTicks += clock.solveTicks;
                }
            }
        }
    }
}
