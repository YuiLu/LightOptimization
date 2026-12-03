using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using UnityEngine;
using UnityEngine.Rendering;
using Lm = LightingMvp.ImageJacobianLm;
using Mapping = LightingMvp.NativeRenderBackend.HdrMapping;
using Frame = LightingMvp.NativeRenderBackend.Frame;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        [Serializable] private sealed class E27Job { public E27Case[] cases; public E27Arm[] arms; public string source_sha256; public bool e30LocalAssets; }
        [Serializable] private sealed class E27Case
        {
            public string id, scene, mode, target, axes, initial_sha256, truth_sha256;
            public string scene_sha256_actual;
            public int[] active;
            public double[] initial, truth;
            public string e28Target, e28Transform, e29RenderMap;
            public string[] e28Axes, e28Colors;
            public int[] e28Spots;
            public int e28GtSeed, e28InputSeed, e28Overlap;
            public double e28Distance, e28PerturbDegrees, e28IntensityStep, e28ColorStep;
            public string e28Fixture, e28Failure;
            public bool e32PointOnly, e33Simple;
            public int[] e33Only;
            public double[] e32ReplayFinal;
            public E36StallState e36Stall;
            public string[] e35RetakeLabels;
            public string[] e35RetakeRigs;
            public int[] e28Rejected;
            public double[] e28Distances;
        }
        [Serializable] private sealed class E27Arm
        {
            public string id, stage, @case, method, policy, selected;
            public int seed, cap, step_mm, branch_models, repeat;
            public bool direct, gpu;
            public bool e28, e28Save, e28AnchorDirection, e28AnchorCones;
            public string e35Columns;
            public bool e35CurrentNewAxisRadius;
            public bool e36CompareCorrections;
            public double[] e36RescueStep;
            public int e28AngleStep, e28Window, e28Bins, e28Fraction;
            public int e29Prefix, e29CmaCap, e29Secant;
            public string e29Visual, e29State, e29Checkpoint;
            public bool e29Resume;
            public bool e29Scan, e29MeasureVisual, e29GpuPixels, e29Plane, e29ConeRatio, e29Transport;
            public bool e30StableNumeric;
            public bool e30GtHashes;
            public bool e30PerLampAxes;
            public bool e30WorldTrust, e30SameProcessResume;
            public int e30FitViews;
            public double e30Distance;
            public double[] e30Distances;
            public double[] e30ResponseNext;
            public double e31Seconds, e31PrefixSeconds, e31NextDistance, e31PrefixF;
            public int e31PrefixImages, e31PrefixModels, e31Models, e31View, e31ViewMask, e31BoundaryImages;
            public string e31Stop, e31Damping, e31Chart, e31BranchKind, e31ControllerCheckpoint, e31Cache;
            public bool e31Ledger, e31Warm, e31NormalGpu, e31SharesIncumbent;
            public bool e32InputAudit, e32SingleView, e32SharedScale;
            public int e33Lamp, e33Unlock, e33Correction;
            public bool e33Grid, e33Finite;
            public string e34Residual;
            public E33Endpoint[] e33Endpoints;
        }
        [Serializable] private sealed class E27Result
        {
            public string id, stage, @case, method, policy, stop, status, reason, sourceSha256, targetSha256, config;
            public int seed, cap, cameras, models, auditCameras, acceptanceCameras, firstPassCamera = -1, firstPassModel = -1;
            public double firstPassSeconds = -1, seconds, loss, initialLoss, maxCm, maxRelative, maxColor, heldRaw, heldLog, heldDisplay;
            public bool pass, legal, explored, triggered, e33FullUnlockIncomplete;
            public int firstIncumbentCamera = -1, firstIncumbentModel = -1, incumbentUpdates, accepted;
            public double firstIncumbentSeconds = -1, optimizationSeconds;
            public double[] directionDegrees, outerDegrees, innerDegrees;
            public double[] initial, final, truth, positionCm, intensityRelative, colorError, chromaL2, chromaAngleDegrees;
            public double e31BudgetSeconds, e31PrefixSeconds, e31OverrunSeconds, e31SetupSeconds, e31RetakesSeconds;
            public int e31PrefixImages, e31PrefixModels, e31SurveyImages, e31SurveyModels, e31ReusedColumns, e31ReusedModels, e31SavedImages;
            public string e31LastCompletedPhase;
        }

        private static void RunE27Stages(string output)
        {
            if (!Application.isBatchMode) throw new InvalidOperationException("E27 is batch only.");
            var job = JsonUtility.FromJson<E27Job>(File.ReadAllText(Arg("-bbE27Job", "")));
            if (job.arms.Length == 0) return;
            using var pipeline = new TestPipeline(classroom: true);
            foreach (var group in job.arms.GroupBy(a => job.cases.FirstOrDefault(c => c.id == a.@case)?.scene ??
                         (a.@case.StartsWith("class-white", StringComparison.Ordinal) ? "classroom" :
                          a.@case.StartsWith("room-", StringComparison.Ordinal) ? "room" : "complex")))
            {
                using ISensitivityScene scene = group.Key == "classroom" ? new ClassroomSensitivityScene(pipeline.Asset, null) :
                    group.Key == "room" ? new RoomSensitivityScene() : new ComplexRoomSensitivityScene();
                var path = group.Key == "classroom" ? ClassroomAssets + "/room.bytes" :
                    group.Key == "room" ? "Assets/Scenes/UrpNativeRoom.unity" : NativeComplexRoomBuilder.ScenePath;
                using var study = new E21RoomStudy(scene, "e27-run", Path.Combine(output, "scene", group.Key), path);
                study.E27Group(group, job, output);
            }
        }

        private sealed partial class E21RoomStudy
        {
            private static readonly int[] E27Views = { 0, 1, 2 };
            private readonly Dictionary<string, E27Target> e27Targets = new Dictionary<string, E27Target>();
            private readonly Dictionary<string, E27Case> e27Derived = new Dictionary<string, E27Case>();
            private sealed class E27Target
            {
                internal Frame[] low, high;
                internal float[] packed;
                internal double scale, repeat;
                internal string hash;
                internal E23FrameObjective log;
            }

            internal void E27Group(IEnumerable<E27Arm> arms, E27Job job, string output)
            {
                e25Inputs = Arg("-bbE25Inputs", "");
                if (job.e30LocalAssets)
                    E30VerifyScene(arms.Select(a => job.cases.Single(c => c.id == a.@case)));
                else if (room is ClassroomSensitivityScene) E25Read("a_classroom");
                else if (room is ComplexRoomSensitivityScene) E25Read("a_complex");
                var originalTypes = lights.Select(l => (l.type, l.transform.rotation, l.spotAngle, l.innerSpotAngle)).ToArray();
                var original = lights.Select(l => (l.color, l.useColorTemperature, l.colorTemperature)).ToArray();
                bool oldGlobal = GraphicsSettings.lightsUseColorTemperature;
                try
                {
                    if (QualitySettings.activeColorSpace != ColorSpace.Linear || !GraphicsSettings.lightsUseLinearIntensity)
                        throw new InvalidOperationException("E27 requires linear URP lighting.");
                    GraphicsSettings.lightsUseColorTemperature = true;
                    foreach (var arm in arms)
                    {
                        string dir = Path.Combine(output, "arms", arm.id);
                        Directory.CreateDirectory(dir);
                        if (File.Exists(Path.Combine(dir, "result.json"))) continue;
                        Restore();
                        UnityEngine.Debug.Log("E27 START " + arm.id);
                        E27Case sample;
                        try { sample = job.cases.FirstOrDefault(c => c.id == arm.@case) ?? E27DerivedCase(arm.@case, job); }
                        catch (Exception ex) when (ex is InvalidDataException || ex is ArgumentException)
                        {
                            WriteJson(dir, "result.json", new E27Result { id = arm.id, stage = arm.stage, @case = arm.@case,
                                method = arm.method, policy = arm.policy, seed = arm.seed, cap = arm.cap, status = "failed",
                                reason = "frozen input: " + ex.Message, sourceSha256 = job.source_sha256 });
                            continue;
                        }
                        if (sample == null)
                        {
                            WriteJson(dir, "result.json", new E27Result { id = arm.id, stage = arm.stage, @case = arm.@case, method = arm.method,
                                policy = arm.policy, seed = arm.seed, cap = arm.cap, status = "not_run", reason = "derived input not implemented", sourceSha256 = job.source_sha256 });
                            continue;
                        }
                        if (arm.method == "Off" && sample.target != "Off")
                            sample = new E27Case { id = sample.id, scene = sample.scene, mode = sample.mode, target = "Off", active = sample.active,
                                axes = sample.axes, initial = sample.initial, truth = sample.truth };
                        using var e33Fixture = E33SimpleScope(sample);
                        E27Trial trial = null;
                        try
                        {
                            using (trial = new E27Trial(this, arm, sample, dir, job.source_sha256)) trial.Run();
                            if (arm.e30SameProcessResume && !arm.e29Resume && File.Exists(Path.Combine(dir, "checkpoint-v2.state")) &&
                                !File.Exists(Path.Combine(dir, "result.json")))
                            {
                                arm.e29Resume = true;
                                using (trial = new E27Trial(this, arm, sample, dir, job.source_sha256)) trial.Run();
                            }
                        }
                        catch (Exception exception)
                        {
                            UnityEngine.Debug.LogWarning($"E27 FAIL {arm.id}: {exception}");
                            if (trial!=null) trial.Fail(exception);
                            else WriteJson(dir,"result.json",new E27Result { id=arm.id, stage=arm.stage, @case=arm.@case, method=arm.method,
                                policy=arm.policy, seed=arm.seed, cap=arm.cap, status="failed", stop=exception.Message,
                                reason="checkpoint journal or trial setup rejected", sourceSha256=job.source_sha256 });
                        }
                        UnityEngine.Debug.Log("E27 END " + arm.id);
                    }
                }
                finally { GraphicsSettings.lightsUseColorTemperature = oldGlobal; Restore(); }

                void Restore()
                {
                    for (int i = 0; i < lights.Length; ++i)
                    {
                        lights[i].type = originalTypes[i].type; lights[i].transform.rotation = originalTypes[i].rotation;
                        lights[i].spotAngle = originalTypes[i].spotAngle; lights[i].innerSpotAngle = originalTypes[i].innerSpotAngle;
                        lights[i].color = original[i].color; lights[i].useColorTemperature = original[i].useColorTemperature;
                        lights[i].colorTemperature = original[i].colorTemperature;
                    }
                }
            }

            internal void E30VerifyScene(IEnumerable<E27Case> cases)
            {
                string actual = E21Sha(scenePath);
                foreach (var sample in cases)
                    if (sample.scene_sha256_actual != actual)
                        throw new InvalidDataException("Declared E30 scene does not match the native file: " + sample.id);
            }

            private static LightShadows E27Mode(E27Case c) => c.target == "Off" ? LightShadows.None : LightShadows.Hard;
            private static Vector3 E27Chroma(double u, double v)
            {
                var c = new Vector3((float)Math.Exp(u), 1, (float)Math.Exp(v));
                return c / Vector3.Dot(c, new Vector3(.2126f, .7152f, .0722f));
            }
            private void E27Apply(double[] rig, E27Case sample, LightShadows mode)
            {
                if (sample.e28Spots != null && sample.e28Spots.Length > 0)
                {
                    E28ApplyRig(rig, sample, mode);
                    if (sample.e33Only?.Length > 0)
                        for (int i = 0; i < lights.Length; ++i) lights[i].enabled = sample.e33Only.Contains(i);
                    return;
                }
                Apply(rig, mode != LightShadows.None, mode);
                if (sample.e32PointOnly)
                    for (int i = 0; i < lights.Length; ++i) lights[i].enabled = sample.active.Contains(i);
                int width = room.Count * 4;
                for (int i = 0; i < lights.Length && sample.mode != "original"; ++i)
                {
                    var light = lights[i];
                    if (sample.mode == "white")
                    {
                        light.color = Color.white; light.useColorTemperature = true;
                        light.colorTemperature = (float)Kelvin(rig[width + i]);
                    }
                    else
                    {
                        var c = E27Chroma(6 * rig[width + 2 * i] - 3, 6 * rig[width + 2 * i + 1] - 3);
                        float maximum = Mathf.Max(c.x, Mathf.Max(c.y, c.z));
                        var filter = new Color(c.x / maximum, c.y / maximum, c.z / maximum, 1);
                        light.useColorTemperature = false;
                        // VisibleLight converts Light.color to linear when linear intensity is enabled.
                        light.color = filter.gamma;
                        light.intensity = (float)(room.PowerOf(rig, i) * maximum);
                    }
                }
            }

            private E27Target E27FreezeTarget(E27Case sample, out int captures)
            {
                if (!string.IsNullOrEmpty(sample.e28Target)) return E28FreezeTarget(sample, out captures);
                string key = sample.mode + ":" + sample.target + ":" + Series(sample.truth);
                captures = 0;
                if (e27Targets.TryGetValue(key, out var saved)) return saved;
                E27Apply(sample.truth, sample, E27Mode(sample));
                foreach (int view in E27Views) low.Capture(view);
                var lf = E27Views.Select(low.Capture).ToArray();
                double repeat = E27Views.Select(v => NativeRenderBackend.Compare(low.Capture(v), lf[v])).Max();
                if (repeat > 1e-12) throw new InvalidDataException("Native target repeat differs.");
                var hf = Enumerable.Range(0, room.Views.Length).Select(high.Capture).ToArray();
                captures = 9 + hf.Length;
                var packed = new float[E23Channels];
                for (int view = 0, k = 0; view < lf.Length; ++view)
                    for (int i = 0; i < lf[view].PixelCount; ++i)
                    { var p = lf[view].Pixel(i); packed[k++] = p.r; packed[k++] = p.g; packed[k++] = p.b; }
                var bytes = new byte[4 * packed.Length];
                Buffer.BlockCopy(packed, 0, bytes, 0, bytes.Length);
                using var sha = SHA256.Create();
                string hex = BitConverter.ToString(sha.ComputeHash(bytes)).Replace("-", "").ToLowerInvariant();
                double scale = E25Scale(packed);
                var target = new E27Target { low = lf, high = hf, packed = packed, hash = hex, scale = scale, repeat = repeat,
                    log = new E23FrameObjective(packed, Mapping.SignedLog, scale) };
                e27Targets.Add(key, target);
                return target;
            }

            private sealed partial class E27Trial : IDisposable
            {
                private readonly E21RoomStudy h;
                private readonly E27Arm arm;
                private readonly E27Case sample;
                private readonly string dir;
                private readonly E27Result result;
                private readonly StreamWriter query, decisions, checkpoints, profiling, scores;
                private readonly Stopwatch watch = new Stopwatch();
                private readonly E25Counter counters = new E25Counter();
                private readonly Lm.TrustTiming timing = new Lm.TrustTiming();
                private readonly HashSet<int> writtenCaps = new HashSet<int>();
                private readonly System.Random random;
                private Lm.TrustLayout layout;
                private int[] indices;
                private double[] best;
                private float[] fullQueryRgb, fullQueryResidual;
                private double bestLoss = double.PositiveInfinity;
                private E27Target target;
                private E23FrameObjective main;
                private int hardCamera, offCamera, scoreCamera;
                private double render0, read0, optSeconds, mapSeconds, orchestrationSeconds, gpuUpload, gpuSubmit, gpuSync;
                private int gpuColumns, gc0, gc1, gc2;
                private string segment;
                private double optimizeStart;
                private bool audit, incomplete;
                private readonly int[] capLines = { 1560, 3150, 4725, 5907, 7086, 9450 };

                internal E27Trial(E21RoomStudy host, E27Arm a, E27Case c, string directory, string sources)
                {
                    h = host; arm = a; sample = c; dir = directory; random = new System.Random(a.seed);
                    result = new E27Result { id = a.id, stage = a.stage, @case = a.@case, method = a.method, policy = a.policy, cap = a.cap,
                        seed = a.seed, status = "completed", initial = c.initial, truth = c.truth, sourceSha256 = sources };
                    if (a.e29Resume)
                    {
                        e29ResumeState = E29Load();
                        if (e29ResumeState.source!=sources) throw new InvalidDataException("Checkpoint build changed.");
                        result=e29ResumeState.result; result.stop="";
                        // These immutable inputs are reloaded from the frozen job and checked against
                        // the original input receipt. Do not use the rounded Unity JSON envelope copy.
                        result.initial = c.initial;
                        result.truth = c.truth;
                        best=e29ResumeState.incumbent; bestLoss=e29ResumeState.bestF;
                        hardCamera=e29ResumeState.hard; offCamera=e29ResumeState.off;
                        foreach (int mark in e29ResumeState.capMarks) writtenCaps.Add(mark);
                        e29IncumbentResidual=e29ResumeState.incumbentResidual;
                        e29PastSeconds=e29ResumeState.elapsed;
                    }
                    query = Open("query-log.csv", "arm,cameras,diagnostic_cameras,segment,phase,shadows,axis,physical_step,views,full_f,branch_f,best_f,theta");
                    decisions = Open("branch-trace.csv", "arm,cameras,segment,model,source,status,legal,accepted,predicted,actual,rho,shrinks,branch_before,best_f,step_normalized,theta,unclipped_step,radius_step,lamp_shrinks,unclipped_prediction,constraint,actual_physical_step,current_reference_f");
                    checkpoints = Open("checkpoints.csv", "arm,kind,checkpoint,cameras,models,best_f,cm,relative,color,legal,pass,theta");
                    profiling = Open("profiling.csv", "arm,cameras,hard,off,diagnostic,acceptance,render_s,readback_s,mapping_fd_s,gram_gradient_s,solve_s,orchestration_s,opt_wall_s,total_s,gpu_columns,gpu_upload_s,gpu_submit_s,gpu_sync_s,gpu_exclusive_s,gc0,gc1,gc2");
                    scores = Open("view-metrics.csv", "arm,state,width,role,view,raw_nrmse,log_nrmse,display_nrmse");
                }

                private StreamWriter Open(string name, string columns)
                {
                    var path=Path.Combine(dir,name); bool append=arm.e29Resume && File.Exists(path);
                    var s=new StreamWriter(path,append); if(!append) s.WriteLine(columns); return s;
                }
                private static string T(double[] x) => x == null ? "" : Series(x);
                private void MakeLayout(double step, double colorStep = .03)
                {
                    if (sample.e28Spots != null && sample.e28Spots.Length > 0) { E28MakeLayout(step, colorStep); return; }
                    bool perLampAxes = arm.e30PerLampAxes || sample.e32PointOnly;
                    if (perLampAxes && (sample.e28Axes == null || sample.e28Axes.Length != h.room.Count ||
                        sample.active.Any(lamp => string.IsNullOrEmpty(sample.e28Axes[lamp]))))
                        throw new InvalidDataException("The fixed Point gauge requires a nonempty layout for every active lamp.");
                    var baseAxes = h.E26Axes(step);
                    var blocks = sample.active.Select(lamp => (perLampAxes ? sample.e28Axes[lamp] : sample.axes).Select(c => c switch {
                        'x' => baseAxes[0], 'y' => baseAxes[1], 'z' => baseAxes[2], 'i' => baseAxes[3],
                        't' => new Lm.TrustAxis(Lm.TrustCoordinate.Mired, MiredSpan, 5, 20, 50, MinMired),
                        'u' => new Lm.TrustAxis(Lm.TrustCoordinate.LogRedGreen, 6, colorStep, .25, .75, -3),
                        'v' => new Lm.TrustAxis(Lm.TrustCoordinate.LogBlueGreen, 6, colorStep, .25, .75, -3),
                        _ => throw new InvalidDataException("Unknown active axis " + c)
                    }).ToArray()).ToArray();
                    layout = new Lm.TrustLayout(blocks);
                    int width = 4 * h.room.Count;
                    indices = Enumerable.Range(0, layout.Count).Select(i => {
                        int owner = sample.active[layout.Owner(i)];
                        var axis = layout.Axis(i).Coordinate;
                        return axis switch { Lm.TrustCoordinate.Mired => width + owner,
                            Lm.TrustCoordinate.LogRedGreen => width + 2 * owner,
                            Lm.TrustCoordinate.LogBlueGreen => width + 2 * owner + 1, _ => 4 * owner + (int)axis };
                    }).ToArray();
                }
                private double[] Local(double[] rig) => indices.Select((i,j) => i < 0 ? .5 :
                    arm.e29ConeRatio && layout.Axis(j).Coordinate==Lm.TrustCoordinate.InnerAngle ? E28Inner(rig[i])/(E28Outer(rig[i-1])-2) : rig[i]).ToArray();
                private double[] Expand(double[] x, double[] anchor = null)
                {
                    var origin=anchor??sample.initial;
                    var rig = (double[])origin.Clone();
                    for (int i = 0; i < indices.Length; ++i) if (indices[i] >= 0) rig[indices[i]] = x[i];
                    if (arm.e29ConeRatio)
                        for (int j=0;j<indices.Length;++j) if (layout.Axis(j).Coordinate==Lm.TrustCoordinate.InnerAngle)
                        { int k=indices[j]; rig[k]=x[j]*(E28Outer(rig[k-1])-2)/98; }
                    if (E28DirectionActive) E28Retract(rig, x, origin);
                    return rig;
                }
                private bool Legal(double[] rig) => sample.e28Spots != null && sample.e28Spots.Length > 0 ? E28Legal(rig) :
                    rig.All(v => v >= 0 && v <= 1) && h.room.Contains(rig.Take(4 * h.room.Count).ToArray());
                private (double[] cm, double[] intensity, double[] chroma, bool legal, bool pass) Errors(double[] rig)
                {
                    int width = 4 * h.room.Count; var gt = sample.truth;
                    var pos = sample.active.Select(i => 100d * Vector3.Distance(h.room.PositionOf(rig, i), h.room.PositionOf(gt, i))).ToArray();
                    var power = sample.active.Select(i => Math.Abs(h.room.PowerOf(rig, i) / h.room.PowerOf(gt, i) - 1)).ToArray();
                    var color = sample.active.Select(i => sample.mode == "white" ? MiredSpan * Math.Abs(rig[width + i] - gt[width + i]) :
                        sample.mode == "colored" ? 6 * Math.Max(Math.Abs(rig[width + 2 * i] - gt[width + 2 * i]), Math.Abs(rig[width + 2 * i + 1] - gt[width + 2 * i + 1])) : 0).ToArray();
                    bool legal = Legal(rig);
                    if (sample.e28Spots != null && sample.e28Spots.Length > 0) return E28Errors(rig, pos, power, legal);
                    return (pos, power, color, legal, legal && pos.Max() <= 5 && power.Max() <= .05 && color.Max() <= (sample.mode == "white" ? 10 : .05));
                }

                internal void Run()
                {
                    watch.Start();
                    target = h.E27FreezeTarget(sample, out int targetCameras);
                    result.auditCameras += targetCameras;
                    result.targetSha256 = target.hash;
                    result.config = $"{sample.scene}:{sample.target}:{sample.mode}:{sample.axes}";
                    // The room descriptor includes live authored Light values. Canonicalize its
                    // starting rig before hashing: a preceding batch arm can leave different poses.
                    if (arm.e32InputAudit || !string.IsNullOrEmpty(arm.e29Checkpoint)) h.E27Apply(sample.initial,sample,E27Mode(sample));
                    var description = JsonUtility.ToJson(h.room.Describe(),true);
                    var sceneReceipt=Path.Combine(dir,"scene.json");
                    if (arm.e29Resume && File.ReadAllText(sceneReceipt)!=description)
                        throw new InvalidDataException("Checkpoint scene or camera description changed.");
                    if (!arm.e29Resume) File.WriteAllText(sceneReceipt,description);
                    File.WriteAllText(Path.Combine(dir, "target.csv"), "sha256,scale,repeat_raw_loss,target_cameras,gpu,driver\n" +
                        string.Join(",", target.hash, F(target.scale), F(target.repeat), targetCameras, SystemInfo.graphicsDeviceName.Replace(',', ' '), SystemInfo.graphicsDeviceVersion.Replace(',', ' ')) + "\n");
                    MakeLayout(arm.step_mm > 0 ? arm.step_mm * .001 : .02);
                    if (e29ResumeState?.e31Distances?.Length > 0)
                    {
                        if (e29ResumeState.e31Distances.Length != layout.Lamps)
                            throw new InvalidDataException("Checkpoint chart does not match the layout.");
                        e31PlaneOverride = e29ResumeState.e31Distances;
                    }
                    if (arm.e28 && !arm.e29Resume) E28LayoutReceipt();
                    FreezeReceipt();
                    if (!Legal(sample.initial)) { Fail(new InvalidDataException("Frozen initial is not collider-legal.")); return; }
                    main = arm.method == "H0" ? new E23FrameObjective(target.packed, Mapping.Raw, target.scale) : target.log;
                    if (arm.e32SharedScale) main = new E23FrameObjective(target.packed, Mapping.SignedLog, E32Primary().scale);
                    gc0 = GC.CollectionCount(0); gc1 = GC.CollectionCount(1); gc2 = GC.CollectionCount(2);
                    audit = arm.policy is "audit" or "color-audit" or "temperature-audit" or "gpu-parity" or "mixed-layout" or "e28-spot-audit" or "e28-parity" or "e29-spot-audit" or "e29-replay-target" or "e29-gauge"
                        or "e30-plane-audit" or "e30-view-audit" or "e30-render-replay" or "e30-response" or "e31-damping-audit" or "e31-gram-parity"
                        or "e31-three-view-audit" or "e32-curvature" or "e32-evidence" or "e33-spot-scan" or "e33-residual" or "e33-unlock-parity" or "e33-correction-parity" or "e33-spot-gram" or "e34-same-target" or "e34-heldout" or "e35-round-trip" or "e35-unlock-parity"
                        or "e36-checkpoints" or "e36-shadow" or "e36-scale" or "e36-stall" or "e35-shadow" or "e35-stall" or "e35-stall-rebuild" or "e35-correction";
                    if (arm.e30FitViews >= 3 || arm.policy == "e30-view-audit") E30Observations();
                    E29ValidateResume();
                    if (arm.e28 && !arm.e29Resume) E28WarmStart();
                    if (arm.e31Warm || arm.policy is "gpu-timed" or "e28-timed") Warmup();
                    if (arm.e32InputAudit) E32CheckInput();
                    render0 = h.low.RenderSeconds; read0 = h.low.ReadbackSeconds;
                    double clock0 = watch.Elapsed.TotalSeconds;
                    optimizeStart = clock0-e29PastSeconds;
                    E31Begin(clock0);
                    try
                    {
                        if (!RunPolicy())
                        { result.status = "not_run"; result.reason = "policy not implemented"; }
                    }
                    catch (E31Deadline)
                    {
                        if (best == null) throw new InvalidOperationException("Wall limit reached before the first eligible incumbent.");
                        result.stop = "wall_clock";
                    }
                    finally { E31End(); }
                    if (result.stop=="checkpoint_paused") return;
                    result.optimizationSeconds = optSeconds = watch.Elapsed.TotalSeconds - clock0 + e29PastSeconds - e29AuditSeconds;
                    double render = h.low.RenderSeconds - render0, readback = h.low.ReadbackSeconds - read0;
                    if (result.status == "not_run") { CommitResult(); return; }
                    if (incomplete || result.stop == "cancelled" || arm.e28 && E28Cancel()) result.status = "incomplete";
                    if (best != null)
                    {
                        result.final = best; result.loss = bestLoss;
                        var e = Errors(best);
                        if (arm.e28) E28SaveRigErrors(best);
                        result.positionCm = e.cm; result.intensityRelative = e.intensity; result.colorError = e.chroma;
                        if (sample.mode == "colored")
                        {
                            int width = 4 * h.room.Count;
                            var color = sample.active.Select(lamp => {
                                int k = width + 2 * lamp;
                                var a = E27Chroma(6 * best[k] - 3, 6 * best[k + 1] - 3);
                                var b = E27Chroma(6 * sample.truth[k] - 3, 6 * sample.truth[k + 1] - 3);
                                return (Vector3.Distance(a, b), Vector3.Angle(a, b));
                            }).ToArray();
                            result.chromaL2 = color.Select(v => (double)v.Item1).ToArray();
                            result.chromaAngleDegrees = color.Select(v => (double)v.Item2).ToArray();
                        }
                        result.maxCm = e.cm.Max(); result.maxRelative = e.intensity.Max(); result.maxColor = e.chroma.Max();
                        result.pass = e.pass; result.legal = e.legal;
                        if (!audit)
                        {
                            foreach (int cap in capLines.Where(c => c <= arm.cap && (c <= 4725 || c == arm.cap)))
                                if (writtenCaps.Add(cap)) Checkpoint("camera", cap);
                            bool save = arm.e28 ? arm.e28Save : arm.stage == "0" || arm.direct && arm.seed is 0 or 1701 || arm.@case.Contains("color-full-911");
                            Score(sample.initial, "initial", save); Score(best, "final", save);
                            if (save) for (int v = 0; v <= 3; v += 3)
                                NativeRenderBackend.Save(target.high[v], E19HighW, E19HighH, Path.Combine(dir, "gt-v" + v));
                        }
                    }
                    result.acceptanceCameras = scoreCamera;
                    result.seconds = watch.Elapsed.TotalSeconds;
                    if (arm.e31Ledger) result.e31RetakesSeconds = Math.Max(0, result.seconds - clock0 - (optSeconds - e29PastSeconds + e29AuditSeconds));
                    if (result.cameras > arm.cap) throw new InvalidDataException("Budget overshoot.");
                    profiling.WriteLine(string.Join(",", arm.id, result.cameras, hardCamera, offCamera, result.auditCameras, scoreCamera,
                        F(render-e29AuditRender), F(readback-e29AuditReadback), F(mapSeconds+counters.Map-e29AuditMapping), F(timing.GramGradientSeconds-e29AuditGram), F(timing.DampedSolveSeconds-e29AuditSolve),
                        F(orchestrationSeconds), F(optSeconds), F(result.seconds), gpuColumns, F(gpuUpload), F(gpuSubmit), F(gpuSync), "",
                        GC.CollectionCount(0) - gc0, GC.CollectionCount(1) - gc1, GC.CollectionCount(2) - gc2));
                    CommitResult();
                }
                private void E28WarmStart()
                {
                    // Target generation can occur in another process. Prime the native renderer before online
                    // scoring without using GT or selecting any candidate. Fixed setup draws are outside the ledger.
                    E27Case c = sample; h.E27Apply(c.initial, c, E27Mode(c));
                    using var csv = Open("render-warmup.csv", "arm,view,warmup_cameras,repeat_raw_loss");
                    foreach (int v in E27Views) { h.low.Capture(v); ++result.auditCameras; }
                    var first = E27Views.Select(v => { ++result.auditCameras; return h.low.Capture(v); }).ToArray();
                    foreach (int v in E27Views)
                    {
                        var frame = h.low.Capture(v); ++result.auditCameras;
                        double repeat = NativeRenderBackend.Compare(frame, first[v]);
                        if (arm.e29MeasureVisual)
                        {
                            double err=0;
                            for (int i=0;i<frame.PixelCount;++i) for (int ch=0;ch<3;++ch)
                            {
                                double d=(double)main.Transform(frame.Pixel(i)[ch])-main.Transform(first[v].Pixel(i)[ch]); err+=d*d;
                            }
                            e29RepeatF += err*main.weights[v]*main.weights[v];
                        }
                        csv.WriteLine(string.Join(",", arm.id, v, result.auditCameras, F(repeat)));
                        if (repeat > 1e-10) throw new InvalidDataException("Frozen input produced unstable warmed native renders.");
                    }
                }
                private void Warmup()
                {
                    using var gpu = arm.gpu ? new E25GpuColumns(main, arm.e30StableNumeric) : null;
                    var work = new float[E23Channels]; var off = new float[E23Channels]; var y = new float[E23Channels];
                    for (int k = 0; k < 3; ++k)
                    {
                        bool mode = audit; audit = true;
                        Capture(sample.initial, E27Mode(sample), E27Views, work);
                        Capture(sample.initial, LightShadows.None, E27Views, off);
                        audit = mode;
                        main.Evaluate(work, y);
                        if (gpu != null) { gpu.Anchor(work, off); gpu.Position(off, work, null, 0, .02, 3, y); }
                        else if (arm.e30StableNumeric) E30StableColumn(main, work, off, off, work, null, .02, 3, y);
                        else E25CachedColumn(main, work, work.Select(main.Transform).ToArray(), off, off, work, null, .02, 3, y);
                    }
                    if (arm.e31NormalGpu)
                    {
                        using var normal = new E31GpuNormal(layout.Count, y.Length);
                        normal.Fill(Enumerable.Repeat(y, layout.Count).ToArray(), y, new double[layout.Count, layout.Count], new double[layout.Count]);
                    }
                }
                [Serializable] private sealed class InputReceipt
                {
                    public string id, targetSha256, initialFloat64Sha256, truthFloat64Sha256;
                    public int[] active;
                    public double[] initial, truth;
                }
                private void FreezeReceipt()
                {
                    using var sha = SHA256.Create();
                    string Hex(double[] x)
                    {
                        var bytes = new byte[8 * x.Length]; Buffer.BlockCopy(x, 0, bytes, 0, bytes.Length);
                        return BitConverter.ToString(sha.ComputeHash(bytes)).Replace("-", "").ToLowerInvariant();
                    }
                    var receipt = new InputReceipt { id = arm.id, targetSha256 = target.hash, initialFloat64Sha256 = Hex(sample.initial),
                        truthFloat64Sha256 = Hex(sample.truth), active = sample.active, initial = sample.initial, truth = sample.truth };
                    var path = Path.Combine(dir, "frozen-render-inputs.json");
                    if (!File.Exists(path)) WriteJson(dir, "frozen-render-inputs.json", receipt);
                    else if (JsonUtility.ToJson(receipt, true) != File.ReadAllText(path)) throw new InvalidDataException("Frozen arm inputs changed before retry.");
                }
                private void CommitResult()
                {
                    var pending = Path.Combine(dir, "result.pending.json");
                    File.WriteAllText(pending, JsonUtility.ToJson(result, true));
                    File.Move(pending, Path.Combine(dir, "result.json"));
                }
                internal void Fail(Exception e)
                {
                    result.status = "failed"; result.reason = e.GetType().Name;
                    if (arm.e28 && best != null) { result.final = best; result.loss = bestLoss; result.legal = Legal(best); } result.stop = e.Message;
                    result.seconds = watch.Elapsed.TotalSeconds;
                    CommitResult();
                }
                public void Dispose() { query.Dispose(); decisions.Dispose(); checkpoints.Dispose(); profiling.Dispose(); scores.Dispose(); e28Branches?.Dispose(); e28Charts?.Dispose(); e29VisualLog?.Dispose(); e29SecantLog?.Dispose(); e29SecantAuditLog?.Dispose(); e29Refresh?.Dispose(); e29LadderGram?.Dispose(); e30Motion?.Dispose(); e30Probes?.Dispose(); e30Held?.Dispose(); E31Dispose(); }

                private void Score(double[] rig, string label, bool save)
                {
                    h.E27Apply(rig, sample, E27Mode(sample));
                    double rh = 0, lh = 0, dh = 0; int held = 0;
                    var fitTargets = arm.e30FitViews == 5 ? e30ObservedLow : target.low;
                    for (int v = 0; v < (arm.e32SingleView ? 1 : fitTargets.Length); ++v)
                    {
                        var f = h.low.Capture(v); ++scoreCamera;
                        scores.WriteLine(string.Join(",", arm.id, label, E19FitW, "fit_retake", v,
                            T(E29FrameMetrics(f, fitTargets[v], target.scale, sample)).Replace(';', ',')));
                    }
                    for (int v = 0; v < target.high.Length; ++v)
                    {
                        var frame = h.high.Capture(v); ++scoreCamera;
                        var m = E29FrameMetrics(frame, target.high[v], target.scale, sample);
                        bool heldRole = arm.e32SingleView ? v > 0 : v >= 3 && arm.e30FitViews < 3;
                        scores.WriteLine(string.Join(",", arm.id, label, E19HighW, heldRole ? "held" : "train_retake", v, T(m).Replace(';', ',')));
                        if (heldRole && !arm.e32InputAudit) { rh += m[0] * m[0]; lh += m[1] * m[1]; dh += m[2] * m[2]; ++held; }
                        if (save && v is 0 or 3) NativeRenderBackend.Save(frame, E19HighW, E19HighH, Path.Combine(dir, label + "-v" + v));
                    }
                    if (arm.e30FitViews >= 3)
                    {
                        for (int v = 0; v < 2; ++v)
                        {
                            var frame = e30Held.Capture(v);
                            if (save && arm.e32InputAudit && v == 0)
                            {
                                NativeRenderBackend.Save(frame, E19HighW, E19HighH, Path.Combine(dir, label + "-held"));
                                if (label == "initial") NativeRenderBackend.Save(e30ObservedHeld[v], E19HighW, E19HighH, Path.Combine(dir, "gt-held"));
                            }
                            var m = E25FrameScores(frame, e30ObservedHeld[v], E32Scale);
                            ++scoreCamera;
                            scores.WriteLine(string.Join(",", arm.id, label, E19HighW, "held", 5 + v, T(m).Replace(';', ',')));
                            rh += m[0] * m[0]; lh += m[1] * m[1]; dh += m[2] * m[2]; ++held;
                        }
                    }
                    if (label == "final" && held > 0)
                    { result.heldRaw = Math.Sqrt(rh / held); result.heldLog = Math.Sqrt(lh / held); result.heldDisplay = Math.Sqrt(dh / held); }
                }

                private void Capture(double[] rig, LightShadows shadows, int[] views, float[] rgb, E27Case input = null,
                    E23AtlasObserver atlasObserver = null, Action<int, string> atlasReceipt = null)
                {
                    if (!audit)
                    {
                        E31BeforeCapture();
                        int after = result.cameras + views.Length;
                        if (after > arm.cap) throw new InvalidOperationException("E27 actual camera cap exhausted.");
                        foreach (int cap in capLines.Where(c => c <= arm.cap && (c <= 4725 || c == arm.cap) && after > c))
                            if (writtenCaps.Add(cap)) Checkpoint("camera", cap);
                        result.cameras = after;
                        if (shadows == LightShadows.Hard) hardCamera += views.Length; else offCamera += views.Length;
                    }
                    else result.auditCameras += views.Length;
                    h.E27Apply(rig, input ?? sample, shadows);
                    for (int k = 0; k < views.Length; ++k)
                    {
                        if (atlasObserver != null)
                        {
                            var atlas = atlasObserver.Observe(() => h.low.CaptureRgb(views[k], rgb, k * E23ChannelsPerView));
                            atlasReceipt(k, atlas.Signature.Replace(',', '|'));
                        }
                        else if (e30ResponseAtlas == null) h.low.CaptureRgb(views[k], rgb, k * E23ChannelsPerView);
                        else
                        {
                            var atlas = e30ResponseAtlas.Observe(() => h.low.CaptureRgb(views[k], rgb, k * E23ChannelsPerView));
                            e30ResponseAtlasLog.WriteLine(string.Join(",", arm.id, result.auditCameras, segment, views[k], shadows, atlas.Signature.Replace(',', '|')));
                        }
                    }
                }
                private void Query(string phase, LightShadows mode, double[] rig, int[] views, double f = double.NaN, double branch = double.NaN, int axis = -1, double step = 0)
                {
                    query.WriteLine(string.Join(",", arm.id, result.cameras, result.auditCameras, segment, phase, mode, axis, F(step), string.Join(";", views), F(f), F(branch), F(bestLoss), T(rig)));
                    E31Query(phase, views.Length);
                }
                private void Observe(double[] rig, double f)
                {
                    if (!E31Observe(rig, f)) return;
                    if (best == null) result.initialLoss = f;
                    if (f < bestLoss && Legal(rig))
                    {
                        bestLoss = f; best = (double[])rig.Clone();
                        if (arm.e28 && !audit)
                        {
                            ++result.incumbentUpdates;
                            Checkpoint("incumbent", result.incumbentUpdates);
                            if (result.firstIncumbentCamera < 0 && Errors(best).pass)
                            { result.firstIncumbentCamera = result.cameras; result.firstIncumbentModel = result.models; result.firstIncumbentSeconds = watch.Elapsed.TotalSeconds - optimizeStart - e29AuditSeconds; }
                        }
                    }
                    if (!audit && result.firstPassCamera < 0 && Errors(rig).pass)
                    { result.firstPassCamera = result.cameras; result.firstPassModel = result.models; result.firstPassSeconds = watch.Elapsed.TotalSeconds - optimizeStart - e29AuditSeconds; }
                }
                private void Checkpoint(string kind, int value)
                {
                    if (best == null) return;
                    var e = Errors(best);
                    checkpoints.WriteLine(string.Join(",", arm.id, kind, value, result.cameras, result.models,
                        F(bestLoss), F(e.cm.Max()), F(e.intensity.Max()), F(e.chroma.Max()), Flag(e.legal), Flag(e.pass), T(best)));
                }
                private E23FrameObjective Objective(int[] views, double[] weight = null)
                {
                    if (views.SequenceEqual(E27Views) && weight == null) return main;
                    var frames = views.Any(v => v >= 3) ? e30ObservedLow : target.low;
                    var obj = new E23FrameObjective(views.Select(v => frames[v]).ToArray(), main.mapping, main.scale, main.customMap, main.customRgb);
                    // Preserve the original full F per-view normalizers; subset weights are not recomputed.
                    if (views.All(v => v < 3))
                        for (int i = 0; i < views.Length; ++i) obj.weights[i] = main.weights[views[i]] * Math.Sqrt(weight?[i] ?? 1);
                    return obj;
                }
                private double Full(double[] rig, string phase, bool observe = true)
                {
                    var views = TrainingViews;
                    var fit = arm.e32SingleView ? E32Primary() : arm.e30FitViews == 5 ? e30FullFit : main;
                    var buf = fullQueryRgb ??= new float[fit.Size];
                    var mode = E27Mode(sample);
                    Capture(rig, mode, views, buf);
                    var residual = observe && (arm.e29MeasureVisual || !string.IsNullOrEmpty(arm.e29Checkpoint)) ? fullQueryResidual ??= new float[buf.Length] : null;
                    double f = fit.Evaluate(buf,residual);
                    if (observe) { E29Quality(buf,residual,f,rig,phase); E29RememberResidual(rig,f,residual); Observe(rig, f); }
                    Query(phase, mode, rig, views, f);
                    return f;
                }
            }
        }
    }
}
