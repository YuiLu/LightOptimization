using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using Mapping = LightingMvp.NativeRenderBackend.HdrMapping;
using Object = UnityEngine.Object;
using static LightingMvp.Editor.NativeExperimentRendering;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        public static void BatchE32Candidate()
        {
            try
            {
                if (!Application.isBatchMode) throw new InvalidOperationException("E32-C requires Unity batch mode.");
                var args = Environment.GetCommandLineArgs();
                int job = Array.IndexOf(args, "-e32Job");
                if (job < 0 || job == args.Length - 1) throw new ArgumentException("Pass a native job file with -e32Job.");
                E32Candidate.Execute(Path.GetFullPath(args[job + 1]));
                EditorApplication.Exit(0);
            }
            catch (Exception error)
            {
                UnityEngine.Debug.LogException(error);
                EditorApplication.Exit(1);
            }
        }

        private sealed partial class E32Candidate
        {
            private const float Range = 9f, Radius = .06f;
            private const double Reference = 2, Budget = 300, RepeatTolerance = 1e-12;
            private const double PowerMin = .055, PowerMax = 9;
            private static readonly double LogPowerSpan = Math.Log(PowerMax / PowerMin);
            private static double PowerCoordinate(double power) => Math.Log(power / PowerMin) / LogPowerSpan;
            private const int MainPool = 64, MaxCameras = 1_000_000;

            [Serializable]
            private sealed class E32Job
            {
                public string role;
                public E32Task[] tasks;
            }

            [Serializable]
            private sealed class E32Task
            {
                public string id, case_id, scene, method, target_hash, scene_hash;
                public int k, seed;
                public int[] views;
                public int pool_size;
                public string generator, selector, candidate_target_id, candidate_target_hash;
                public string shared_columns;
                public bool write_shared_columns;
                public int shared_prefix;
                public int[] candidate_views;
                public double fixed_scale;
                public double[] e36_scales;
                public double e36_pre_spent, e36_lm_limit;
                public int e36_repeats;
                public Vector3[] e36_eyes, e36_looks;
                public string e36_dictionary_batch, e36_dictionary_key;
                public string e37_backend, e37_preset;
                public bool e37_diagnostics, e37_jd, e37_native_correction, e37_low_rank, e37_rescue;
                public bool audit, export_dictionary, mesh_free;
                public E34SceneProfile external_scene;
                public Lamp[] rig;
                public Vector3[] pool_override;
                public RigOption[] rig_options;
            }

            [Serializable]
            private sealed class RigOption
            {
                public Lamp[] lamps;
            }

            [Serializable]
            private sealed class RealizedRig
            {
                public int option;
                public Lamp[] lamps;
            }

            [Serializable]
            private struct Lamp
            {
                public Vector3 p;
                public float intensity;
            }

            [Serializable]
            private sealed class ViewReceipt
            {
                public int id;
                public float near, far, fov;
                public float[] view, projection;
            }

            [Serializable]
            private sealed class SceneReceipt
            {
                public string scene_hash, pipeline_hash, renderer_hash, unity, urp, gpu, device, driver, color_space, ambient_mode, target_format;
                public int width, height, shadow_atlas, shadow_tier, removed_lights, point_capacity, originally_enabled_lights, stripped_missing_components;
                public int adapted_materials;
                public bool hdr, post_processing, taa, auto_exposure, baked_gi, realtime_gi;
                public float range, shadow_bias, shadow_normal_bias, shadow_near, shadow_distance, render_scale;
                public Color ambient, fixed_color;
                public Vector3 min, max;
                public ViewReceipt[] camera_ids;
            }

            [Serializable]
            private sealed class RenderReceipt
            {
                public string target_hash;
                public double scale, repeat_raw_loss, repeat_log_loss, seconds;
                public double[] repeat_view_raw, repeat_view_log;
                public int cameras;
            }

            internal static void Execute(string jobPath)
            {
                var job = JsonUtility.FromJson<E32Job>(File.ReadAllText(jobPath));
                var root = Path.GetDirectoryName(jobPath);
                var output = Path.Combine(root, Path.GetFileNameWithoutExtension(jobPath));
                Directory.CreateDirectory(output);
                int failed = 0;
                foreach (var task in job.tasks)
                {
                    if (string.IsNullOrEmpty(task.id) || task.id.Any(c => !char.IsLetterOrDigit(c) && c != '-'))
                        throw new InvalidDataException("Invalid E32 task ID.");
                    var dir = Path.Combine(output, task.id);
                    Directory.CreateDirectory(dir);
                    var done = Path.Combine(dir, "complete");
                    if (File.Exists(done)) continue;
                    var watch = Stopwatch.StartNew();
                    try
                    {
                        if (E37HasOptions(task)) E37Options(task);
                        if (job.role == "run" && IsBlind(task.method) &&
                            (task.rig?.Length > 0 || task.pool_override?.Length > 0 || task.rig_options?.Length > 0))
                            throw new InvalidDataException("Blind runner received a rig or a pool override.");
                        using (var pipeline = new ExperimentPipeline())
                        using (var scene = new Snapshot(task, pipeline.Asset, dir))
                        {
                            switch (job.role)
                            {
                                case "capture": WriteCapture(scene, task, dir, watch); break;
                                case "pool": WritePools(scene, task, dir, watch); break;
                                case "audit": WriteAudit(scene, task, dir, watch); break;
                                case "spot": WriteSpot(scene, task, dir, watch); break;
                                case "run": RunArm(scene, root, task, dir, watch); break;
                                case "e33-density": E33Density(scene, task, dir, watch); break;
                                case "e33-run": RunE33(scene, root, task, dir, watch); break;
                                case "e34-mesh": E34AuditMeshes(scene, task, dir, watch); break;
                                case "e34-additivity": E34Additivity(scene, task, dir, watch); break;
                                case "e34-oracle": RunE33(scene, root, task, dir, watch, e34Oracle: true); break;
                                case "e35-run": RunE35(scene, root, task, dir, watch); break;
                                case "e35-oracle-pool": RunE35(scene, root, task, dir, watch, oracle: true); break;
                                case "e35-inspect": E35Inspect(dir); break;
                                case "e36-repeat": E36Frames(scene, task, dir, watch, repeat: true); break;
                                case "e36-dictionary": E36Frames(scene, task, dir, watch, repeat: false); break;
                                case "e36-frame": E36RigFrame(scene, task, dir, watch); break;
                                case "e36-l0": RunArm(scene, root, task, dir, watch, (_, _) => task.rig); break;
                                case "e36-amplitude": E36Amplitude(scene, root, task, dir, watch); break;
                                case "e36-s0-regression": E36S0Regression(scene, root, task, dir, watch); break;
                                case "e37-s0": E37S0Timed(scene, root, task, dir, watch); break;
                                case "e37-switch-smoke": E37Smoke(dir); break;
                                default: throw new InvalidDataException("Unknown E32 role " + job.role);
                            }
                            Save(dir, "scene.json", scene.Receipt);
                        }
                        File.WriteAllText(done, task.id + "\n");
                        UnityEngine.Debug.Log($"[E32-C] {job.role}/{task.id} complete in {watch.Elapsed.TotalSeconds:F2}s");
                    }
                    catch (Exception error)
                    {
                        ++failed;
                        File.WriteAllText(Path.Combine(dir, "error.txt"), error.ToString());
                        UnityEngine.Debug.LogError($"[E32-C] {job.role}/{task.id}: {error}");
                    }
                }
                if (failed > 0) throw new InvalidOperationException($"{failed} {job.role} tasks failed. See individual error receipts.");
            }

            private static bool IsBlind(string method) => method is "C0" or "C1" or "C2" or "C1-native";

            private static void Save<T>(string dir, string name, T value) =>
                File.WriteAllText(Path.Combine(dir, name), JsonUtility.ToJson(value, true) + "\n");
            private static string Num(double value) => value.ToString("R", CultureInfo.InvariantCulture);
            private static string Fields(params object[] values) => string.Join(",", values.Select(value =>
                value is IFormattable formattable ? formattable.ToString(null, CultureInfo.InvariantCulture) : value?.ToString() ?? ""));
            private static string Sha(byte[] bytes)
            {
                using var sha = SHA256.Create();
                return BitConverter.ToString(sha.ComputeHash(bytes)).Replace("-", "").ToLowerInvariant();
            }
            private static byte[] Pack(float[] rgb)
            {
                var bytes = new byte[sizeof(float) * rgb.Length];
                Buffer.BlockCopy(rgb, 0, bytes, 0, bytes.Length);
                return bytes;
            }
            private static float[] Unpack(byte[] bytes)
            {
                if (!BitConverter.IsLittleEndian || bytes.Length % sizeof(float) != 0) throw new InvalidDataException("Expected little endian float RGB.");
                var rgb = new float[bytes.Length / sizeof(float)];
                Buffer.BlockCopy(bytes, 0, rgb, 0, bytes.Length);
                return rgb;
            }
            private static float[] Matrix(Matrix4x4 matrix) => Enumerable.Range(0, 16).Select(i => matrix[i]).ToArray();

            private sealed class Snapshot : IDisposable
            {
                internal readonly Light[] Lights;
                internal readonly NativeRenderBackend Backend;
                internal readonly Vector3 Min, Max;
                internal readonly SceneReceipt Receipt;
                internal readonly int Channels;
                private readonly LightingSettings transientLighting;
                private readonly Camera transientCamera;
                private readonly System.Collections.Generic.List<Material> transientMaterials = new();
                private bool verifiedCameras;

                internal Snapshot(E32Task task, UniversalRenderPipelineAsset pipeline, string directory)
                {
                    bool room = task.scene == "room";
                    var external = room || task.scene == "complex" ? null : task.external_scene;
                    bool authoredE35 = external != null && task.scene != "inside-stage";
                    if (external == null && !room && task.scene != "complex") throw new InvalidDataException("Unknown frozen native scene.");
                    string path = authoredE35 ? E35AssetPath(task.scene, external) : external != null ? E34SceneProfile.ScenePath :
                        room ? NativeRoomBuilder.ScenePath : NativeComplexRoomBuilder.ScenePath;
                    string hash = Sha(File.ReadAllBytes(path));
                    if (hash != task.scene_hash) throw new InvalidDataException("Native scene hash changed: " + path);
                    var scene = EditorSceneManager.OpenScene(path, OpenSceneMode.Single);
                    if (scene.isDirty) throw new InvalidOperationException("The native scene loaded dirty.");
                    var authored = Object.FindObjectsOfType<Light>(true);
                    int enabledAuthored = authored.Count(l => l.isActiveAndEnabled);
                    if (authoredE35) E35AuthoredLights(authored, directory);
                    foreach (var light in authored) Object.DestroyImmediate(light);
                    int stripped = 0;
                    if (external != null) transientLighting = PrepareE34Scene(scene, external, out stripped, authoredE35);
                    int adapted = authoredE35 ? E35PrepareMaterials(transientMaterials) : 0;
                    var cameras = Object.FindObjectsOfType<Camera>();
                    if (authoredE35) transientCamera = E35Camera(external);
                    var camera = transientCamera ? transientCamera : external == null ? cameras.Single() : cameras.Single(c => c.name == "Main Camera");
                    foreach (var source in cameras) source.enabled = false;
                    Vector3[] eye = room ? new[] { camera.transform.position, new Vector3(-3.2f, 1.55f, 3.25f),
                        new Vector3(3.2f, 1.5f, -3.2f), new Vector3(-3.2f, 1.55f, -3.2f), new Vector3(0, 1.65f, 3.35f) } : NativeComplexRoomBuilder.Eyes;
                    Vector3[] look = room ? new[] { Vector3.zero, new Vector3(.3f, 1.1f, -.7f),
                        new Vector3(-.7f, 1.1f, .5f), new Vector3(.5f, 1.1f, .7f), new Vector3(0, 1.1f, -1.6f) } : NativeComplexRoomBuilder.Look;
                    if (external != null)
                    {
                        eye = new[] { camera.transform.position }.Concat(external.hold_eyes).ToArray();
                        look = new[] { camera.transform.position + camera.transform.forward }.Concat(external.hold_looks).ToArray();
                    }
                    if (task.e36_eyes?.Length > 0)
                    {
                        if (task.e36_eyes.Length != 2 || task.e36_looks?.Length != 2)
                            throw new InvalidDataException("E36 requires two preregistered training poses.");
                        Physics.SyncTransforms();
                        for (int v = 0; v < 2; ++v)
                            if (Physics.CheckSphere(task.e36_eyes[v], .06f, ~0, QueryTriggerInteraction.Ignore) ||
                                (task.e36_looks[v] - task.e36_eyes[v]).sqrMagnitude < 1e-4f)
                                throw new InvalidDataException($"E36 training camera {v + 5} intersects a collider.");
                        eye = eye.Concat(Enumerable.Repeat(eye[0], 5 - eye.Length)).Concat(task.e36_eyes).ToArray();
                        look = look.Concat(Enumerable.Repeat(look[0], 5 - look.Length)).Concat(task.e36_looks).ToArray();
                    }
                    var rotation = eye.Select((p, i) => (room || external != null) && i == 0 ? camera.transform.rotation : Quaternion.LookRotation(look[i] - p, Vector3.up)).ToArray();
                    Min = external?.min ?? (room ? new Vector3(-3.6f, .30f, -3.6f) : new Vector3(-4.2f, .35f, -3.35f));
                    Max = external?.max ?? (room ? new Vector3(3.6f, 2.85f, 3.6f) : new Vector3(4.2f, 2.80f, 3.35f));
                    if (task.k < 1 || task.views.Length == 0 || task.views.Distinct().Count() != task.views.Length)
                        throw new InvalidDataException("Invalid lamp count or camera list.");
                    Lights = new Light[task.k];
                    try
                    {
                        for (int i = 0; i < Lights.Length; ++i)
                        {
                            var go = new GameObject("E32 independent slot " + i) { hideFlags = HideFlags.HideAndDontSave };
                            var light = Lights[i] = go.AddComponent<Light>();
                            light.enabled = false; light.type = LightType.Point; light.range = Range; light.color = Color.white;
                            light.useColorTemperature = false; light.lightmapBakeType = LightmapBakeType.Realtime;
                            light.shadows = LightShadows.Hard; light.shadowStrength = 1;
                            light.GetUniversalAdditionalLightData();
                        }
                        Physics.SyncTransforms();
                        var captureViews = task.views.Concat(task.candidate_views ?? Array.Empty<int>()).Distinct().ToArray();
                        Backend = new NativeRenderBackend(camera, captureViews.Select(i => eye[i]).ToArray(),
                            captureViews.Select(i => rotation[i]).ToArray(), FitWidth, FitHeight, -1);
                        Channels = ChannelsPerView * task.views.Length;
                        var settings = Lightmapping.lightingSettings;
                        Receipt = new SceneReceipt {
                            scene_hash = hash, pipeline_hash = Sha(File.ReadAllBytes(PipelinePath)), renderer_hash = Sha(File.ReadAllBytes(RendererPath)),
                            unity = Application.unityVersion, urp = UnityEditor.PackageManager.PackageInfo.FindForAssembly(typeof(UniversalRenderPipeline).Assembly)?.version,
                            gpu = SystemInfo.graphicsDeviceName, device = SystemInfo.graphicsDeviceType.ToString(), driver = SystemInfo.graphicsDeviceVersion,
                            color_space = QualitySettings.activeColorSpace.ToString(), target_format = "R32G32B32A32_SFloat",
                            hdr = pipeline.supportsHDR, post_processing = false, taa = false, auto_exposure = false,
                            baked_gi = settings && settings.bakedGI, realtime_gi = settings && settings.realtimeGI,
                            ambient_mode = RenderSettings.ambientMode.ToString(), ambient = RenderSettings.ambientLight, fixed_color = Lights[0].color,
                            width = Backend.Width, height = Backend.Height, min = Min, max = Max, range = Lights[0].range,
                            removed_lights = authored.Length, originally_enabled_lights = enabledAuthored, stripped_missing_components = stripped,
                            adapted_materials = adapted,
                            shadow_atlas = pipeline.additionalLightsShadowmapResolution,
                            shadow_tier = Lights[0].GetUniversalAdditionalLightData().additionalLightsShadowResolutionTier,
                            shadow_bias = Lights[0].shadowBias, shadow_normal_bias = Lights[0].shadowNormalBias, shadow_near = Lights[0].shadowNearPlane,
                            shadow_distance = pipeline.shadowDistance, render_scale = pipeline.renderScale, point_capacity = pipeline.maxAdditionalLightsCount,
                            camera_ids = captureViews.Select((id, i) => {
                                var m = Backend.CaptureCameraGeometry(i);
                                return new ViewReceipt { id = id, near = m.near, far = m.far, fov = m.verticalFov, view = Matrix(m.view), projection = Matrix(m.projection) };
                            }).ToArray()
                        };
                        if (Receipt.baked_gi || Receipt.realtime_gi) throw new InvalidOperationException("Frozen scenes must have baked and realtime GI disabled.");
                    }
                    catch { Dispose(); throw; }
                }

                internal bool Free(Vector3 p) => p.x >= Min.x && p.x <= Max.x && p.y >= Min.y && p.y <= Max.y &&
                    p.z >= Min.z && p.z <= Max.z && !Physics.CheckSphere(p, Radius, ~0, QueryTriggerInteraction.Ignore);

                internal bool Legal(Lamp[] rig) => rig != null && rig.Length == Lights.Length && rig.All(l =>
                    l.intensity >= (float)PowerMin && l.intensity <= PowerMax && Free(l.p));

                internal void Apply(Lamp[] rig, LightShadows shadows)
                {
                    if (rig.Length > Lights.Length) throw new InvalidDataException("Too many lamps for snapshot.");
                    for (int i = 0; i < Lights.Length; ++i)
                    {
                        var light = Lights[i];
                        light.enabled = i < rig.Length;
                        if (!light.enabled) continue;
                        light.transform.position = rig[i].p;
                        light.intensity = rig[i].intensity;
                        light.shadows = shadows;
                    }
                }

                internal float[] Capture(Lamp[] rig, LightShadows shadows, float[] rgb = null, ShadowAtlasObserver atlas = null,
                    string[] signatures = null, int[] indices = null)
                {
                    int count = indices?.Length ?? Receipt.camera_ids.Length;
                    rgb ??= new float[count * ChannelsPerView];
                    Apply(rig, shadows);
                    int observed = 0;
                    void Verify(ScriptableRenderContext _, Camera c)
                    {
                        var data = c.GetUniversalAdditionalCameraData();
                        if (!c.allowHDR || !c.targetTexture || c.targetTexture.graphicsFormat != UnityEngine.Experimental.Rendering.GraphicsFormat.R32G32B32A32_SFloat ||
                            data.renderPostProcessing || data.antialiasing != AntialiasingMode.None || !data.renderShadows)
                            throw new InvalidOperationException("Actual native render camera violated the frozen HDR capture contract.");
                        ++observed;
                    }
                    if (!verifiedCameras) RenderPipelineManager.beginCameraRendering += Verify;
                    try
                    {
                        for (int i = 0; i < count; ++i)
                        {
                            int v = indices?[i] ?? i;
                            if (atlas == null) Backend.CaptureRgb(v, rgb, i * ChannelsPerView);
                            else signatures[i] = atlas.Observe(() => Backend.CaptureRgb(v, rgb, v * ChannelsPerView));
                        }
                        if (!verifiedCameras && observed != count)
                            throw new InvalidOperationException("Could not observe every native camera configuration.");
                    }
                    finally { if (!verifiedCameras) RenderPipelineManager.beginCameraRendering -= Verify; }
                    verifiedCameras = true;
                    return rgb;
                }

                public void Dispose()
                {
                    Backend?.Dispose();
                    foreach (var light in Lights) if (light) Object.DestroyImmediate(light.gameObject);
                    if (transientCamera) Object.DestroyImmediate(transientCamera.gameObject);
                    foreach (var material in transientMaterials) if (material) Object.DestroyImmediate(material);
                    if (transientLighting) Object.DestroyImmediate(transientLighting);
                }
            }

            private static void WriteCapture(Snapshot scene, E32Task task, string dir, Stopwatch watch)
            {
                if (task.rig_options?.Length > 0)
                {
                    bool Accept(Lamp[] l) => scene.Legal(l) && (task.method != "free" ||
                        l.All(x => !Physics.CheckSphere(x.p, .44f, ~0, QueryTriggerInteraction.Ignore)));
                    int index = Array.FindIndex(task.rig_options, r => Accept(r.lamps));
                    if (index < 0) throw new InvalidDataException("Independent evaluator exhausted its legal target proposals.");
                    task.rig = task.rig_options[index].lamps;
                    Save(dir, "rig.json", new RealizedRig { option = index, lamps = task.rig });
                    WriteOracleOptions(scene, task, dir);
                }
                if (!scene.Legal(task.rig)) throw new InvalidDataException("Independent rig violates the frozen collider domain.");
                scene.Capture(task.rig, LightShadows.Hard);
                var target = scene.Capture(task.rig, LightShadows.Hard);
                var repeat = scene.Capture(task.rig, LightShadows.Hard);
                var bytes = Pack(target);
                var scale = PositiveP90(target);
                var targets = Enumerable.Range(0, task.views.Length).Select(v => target.Skip(v * ChannelsPerView).Take(ChannelsPerView).ToArray()).ToArray();
                double[] PerView(Mapping map) => targets.Select((t, v) => new FrameObjective(t, map, scale)
                    .Evaluate(repeat.Skip(v * ChannelsPerView).Take(ChannelsPerView).ToArray())).ToArray();
                var raw = PerView(Mapping.Raw);
                var log = PerView(Mapping.SignedLog);
                var receipt = new RenderReceipt { target_hash = Sha(bytes), scale = scale, cameras = scene.Backend.RenderCount,
                    repeat_raw_loss = raw.Max(), repeat_log_loss = log.Max(), repeat_view_raw = raw, repeat_view_log = log, seconds = watch.Elapsed.TotalSeconds };
                if (receipt.repeat_raw_loss > RepeatTolerance || receipt.repeat_log_loss > RepeatTolerance)
                    throw new InvalidDataException("Exact rig repeat differs from E31 tolerance.");
                File.WriteAllBytes(Path.Combine(dir, "pixels.rgb"), bytes);
                if (task.method == "initial")
                {
                    var dark = scene.Capture(Array.Empty<Lamp>(), LightShadows.Hard);
                    using var response = new StreamWriter(Path.Combine(dir, "response.csv"));
                    response.WriteLine("slot,view,l2_ratio_to_full_rig_increment");
                    for (int i = 0; i < task.rig.Length; ++i)
                    {
                        var rgb = scene.Capture(new[] { task.rig[i] }, LightShadows.Hard);
                        for (int v = 0; v < task.views.Length; ++v)
                        {
                            var r = View(rgb, v); var d = View(dark, v); var t = View(target, v);
                            double signal = r.Select((x, p) => Square((double)x - d[p])).Sum();
                            double total = t.Select((x, p) => Square((double)x - d[p])).Sum();
                            response.WriteLine(Fields(i, task.views[v], Math.Sqrt(signal / Math.Max(1e-30, total))));
                        }
                    }
                    receipt.cameras = scene.Backend.RenderCount;
                    receipt.seconds = watch.Elapsed.TotalSeconds;
                }
                Save(dir, "render.json", receipt);
            }

            private static void WriteOracleOptions(Snapshot scene, E32Task task, string dir)
            {
                var rng = new System.Random(task.seed);
                using var csv = new StreamWriter(Path.Combine(dir, "oracle-options.csv"));
                csv.WriteLine("lamp,proposal,x,y,z,radius_m");
                for (int i = 0; i < task.rig.Length; ++i)
                    for (int j = 0; j < 48; ++j)
                    {
                        var v = new Vector3(2*(float)rng.NextDouble()-1, 2*(float)rng.NextDouble()-1, 2*(float)rng.NextDouble()-1);
                        if (v.sqrMagnitude > 1 || v.sqrMagnitude < 1e-6f) continue;
                        float radius = .04f + .04f * (float)rng.NextDouble();
                        var p = task.rig[i].p + radius * v.normalized;
                        if (scene.Free(p)) csv.WriteLine(Fields(i, j, Num(p.x), Num(p.y), Num(p.z), Num(radius)));
                    }
            }
        }
    }
}
