using System;
using System.IO;
using System.Linq;
using Lm = LightingMvp.ImageJacobianLm;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed partial class E21RoomStudy
        {
            private sealed partial class E27Trial
            {
                private sealed class E31Deadline : Exception { }
                private StreamWriter e31Queries, e31Candidates, e31Decisions;
                private double e31ClockStart, e31QueryStart;
                private double e31ScoreSeconds;
                private bool e31Active;
                private int e31QueryCount, e31ScoreImages;

                private double E31Seconds => arm.e31PrefixSeconds + e29PastSeconds + watch.Elapsed.TotalSeconds - e31ClockStart;
                private bool E31TimedOut() => e31Active && arm.e31Seconds > 0 && E31Seconds >= arm.e31Seconds;

                private void E31Begin(double clock)
                {
                    if (!arm.e31Ledger || audit) return;
                    e31ClockStart = clock;
                    result.e31SetupSeconds = clock;
                    result.e31BudgetSeconds = arm.e31Seconds;
                    result.e31PrefixImages = arm.e31PrefixImages;
                    result.e31PrefixModels = arm.e31PrefixModels;
                    result.e31PrefixSeconds = arm.e31PrefixSeconds;
                    e31Queries = Open("budget-queries.csv", "arm,segment,phase,query_images,total_images,cumulative_images,models,start_s,completed_s,budget_eligible");
                    e31Candidates = Open("budget-candidates.csv", "arm,segment,images,cumulative_images,models,completed_s,f,legal,eligible,incumbent,pass,max_cm,max_intensity,max_color,max_direction_deg,max_outer_deg,max_inner_deg,theta");
                    e31Decisions = Open("termination-trials.csv", "arm,segment,model,images,cumulative_s,source,status,accepted,predicted,actual,rho,lambda,position_radius,intensity_radius");
                    e31QueryCount = result.cameras;
                    e31Active = true;
                    if (arm.e31SharesIncumbent)
                    {
                        // The paired A3 fork inherits a real observation at its shared prefix.
                        // Its next scored state still starts with a fresh native query.
                        segment = "shared_prefix";
                        Observe(sample.initial, arm.e31PrefixF);
                    }
                }

                private void E31BeforeCapture()
                {
                    if (!e31Active) return;
                    e31QueryStart = E31Seconds;
                    if (arm.e31Seconds > 0 && e31QueryStart >= arm.e31Seconds) throw new E31Deadline();
                }

                private void E31Query(string phase, int images)
                {
                    if (!e31Active || audit || result.cameras == e31QueryCount) return;
                    double end = result.cameras == e31ScoreImages ? e31ScoreSeconds : E31Seconds;
                    bool eligible = arm.e31Seconds <= 0 || end <= arm.e31Seconds;
                    e31Queries.WriteLine(string.Join(",", arm.id, segment, phase, images, result.cameras,
                        result.cameras + arm.e31PrefixImages, result.models, F(e31QueryStart), F(end), Flag(eligible)));
                    e31QueryCount = result.cameras;
                    result.e31LastCompletedPhase = phase;
                }

                private bool E31Observe(double[] pose, double loss)
                {
                    if (!e31Active || audit) return true;
                    double seconds = E31Seconds;
                    e31ScoreSeconds = seconds;
                    e31ScoreImages = result.cameras;
                    bool eligible = arm.e31Seconds <= 0 || seconds <= arm.e31Seconds;
                    var e = Errors(pose);
                    var angles = E28Angles(pose);
                    e31Candidates.WriteLine(string.Join(",", arm.id, segment, result.cameras, result.cameras + arm.e31PrefixImages,
                        result.models, F(seconds), F(loss), Flag(e.legal), Flag(eligible), Flag(eligible && e.legal && loss < bestLoss),
                        Flag(e.pass), F(e.cm.Max()), F(e.intensity.Max()), F(e.chroma.Max()), F(angles.direction.Max()),
                        F(angles.outer.Max()), F(angles.inner.Max()), T(pose)));
                    return eligible;
                }

                private void E31Trial(string label, Lm.TrustTrial trial)
                {
                    if (!e31Active) return;
                    e31Decisions.WriteLine(string.Join(",", arm.id, label, trial.Iteration, result.cameras, F(E31Seconds),
                        trial.Source, trial.Status, Flag(trial.Accepted), F(trial.Predicted), F(trial.Actual), F(trial.Ratio),
                        T(trial.Damping), T(trial.PositionRadius), T(trial.IntensityRadius)));
                }

                private void E31End()
                {
                    if (!e31Active) return;
                    if (arm.e31Seconds > 0)
                    {
                        result.e31OverrunSeconds = Math.Max(0, E31Seconds - arm.e31Seconds);
                        if (result.stop == "budget") result.stop = E31TimedOut() ? "wall_clock" : "safety_image_ceiling";
                    }
                    e31Active = false;
                }

                private void E31Dispose()
                {
                    e31Queries?.Dispose(); e31Candidates?.Dispose(); e31Decisions?.Dispose();
                    e31DampingLog?.Dispose();
                    e31ChartLog?.Dispose();
                    e31GramLog?.Dispose();
                }

                private void E31Refine()
                {
                    var r = RunLm(sample.initial, arm.method, E28Left, "main",
                        limit: arm.e31Models > 0 ? arm.e31Models : int.MaxValue, stopping: arm.e31Stop == "heuristics",
                        completeBranchModels: arm.e31Models > 0 && (arm.stage is "U5-online" or "U7-visual"));
                    result.stop = r?.Stop ?? "insufficient_remaining_model_budget";
                    if (arm.e31Stop != "restart_once" || result.stop != "no_decreasing_step" || best == null || E31TimedOut()) return;
                    using var auditTrail = Open("termination-restart.csv", "arm,trigger,images,elapsed_s,before_f,after_f,additional_images,additional_models,stop");
                    int entry = result.cameras, models = result.models;
                    double seconds = E31Seconds, f = bestLoss;
                    // One same-chart rebuild with the original radii, damping initialization and nominal FD step.
                    try
                    {
                        var retry = RunLm(best, arm.method, E28Left, "same_chart_rebuild", limit: 3);
                        result.stop = retry?.Stop ?? "insufficient_remaining_model_budget";
                    }
                    catch (E31Deadline) { result.stop = "wall_clock"; throw; }
                    finally
                    {
                        auditTrail.WriteLine(string.Join(",", arm.id, r.Stop, entry, F(seconds), F(f), F(bestLoss),
                            result.cameras - entry, result.models - models, result.stop));
                    }
                }
            }
        }
    }
}
