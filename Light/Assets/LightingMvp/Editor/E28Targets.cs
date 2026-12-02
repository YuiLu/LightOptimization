using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using UnityEngine;
using UnityEngine.Rendering;
using Mapping = LightingMvp.NativeRenderBackend.HdrMapping;
using Frame = LightingMvp.NativeRenderBackend.Frame;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private static void RunE28Capture(string output)
        {
            if (!Application.isBatchMode) throw new InvalidOperationException("E28 requires isolated batch mode.");
            var job = JsonUtility.FromJson<E27Job>(File.ReadAllText(Arg("-bbE27Job", "")));
            using var pipeline = new TestPipeline(classroom: true);
            foreach (var group in job.cases.GroupBy(c => c.scene))
            {
                using ISensitivityScene scene = group.Key switch { "classroom" => new ClassroomSensitivityScene(pipeline.Asset, null),
                    "room" => new RoomSensitivityScene(), "complex" => new ComplexRoomSensitivityScene(), _ => throw new InvalidDataException(group.Key) };
                var path = group.Key == "classroom" ? ClassroomAssets + "/room.bytes" : group.Key == "room" ?
                    "Assets/Scenes/UrpNativeRoom.unity" : NativeComplexRoomBuilder.ScenePath;
                using var study = new E21RoomStudy(scene, "e28-capture", Path.Combine(output, "scene", group.Key), path);
                if (job.e30LocalAssets) study.E30VerifyScene(group);
                study.E28Capture(group);
            }
        }

        private sealed partial class E21RoomStudy
        {
            [Serializable] private sealed class E28TargetReceipt
            {
                public string id, hash, framesSha256, unity, gpu, driver, api;
                public int targetCameras;
                public double scale, repeat;
            }
            internal void E28Capture(IEnumerable<E27Case> rows)
            {
                if (QualitySettings.activeColorSpace != ColorSpace.Linear || !GraphicsSettings.lightsUseLinearIntensity)
                    throw new InvalidOperationException("E28 requires linear Unity lighting.");
                bool previous = GraphicsSettings.lightsUseColorTemperature;
                var original = lights.Select(l => (l.type, l.transform.rotation, l.color, l.useColorTemperature, l.colorTemperature, l.spotAngle, l.innerSpotAngle)).ToArray();
                try
                {
                    GraphicsSettings.lightsUseColorTemperature = true;
                    foreach (var c in rows)
                    {
                        for (int i = 0; i < lights.Length; ++i)
                        {
                            var l = lights[i]; var o = original[i]; l.type = o.type; l.transform.rotation = o.rotation;
                            l.color = o.color; l.useColorTemperature = o.useColorTemperature; l.colorTemperature = o.colorTemperature;
                            l.spotAngle = o.spotAngle; l.innerSpotAngle = o.innerSpotAngle;
                        }
                        using var e33Fixture = E33SimpleScope(c);
                        if (!string.IsNullOrEmpty(c.e28Fixture))
                        {
                            var cdir = Path.Combine(Arg("-bbE28Targets", ""), "fixtures", c.id);
                            Directory.CreateDirectory(cdir);
                            if (File.Exists(Path.Combine(cdir,"fixture.json")))
                            {
                                var saved = JsonUtility.FromJson<E27Case>(File.ReadAllText(Path.Combine(cdir,"fixture.json")));
                                if (!string.IsNullOrEmpty(saved.e28Failure)) continue;
                                E28FreezeTarget(saved,out _); continue;
                            }
                            E28BuildFixture(c,cdir);
                            if (string.IsNullOrEmpty(c.e28Failure))
                            {
                                E28FreezeTarget(c,out _);
                                if (c.e28Fixture == "independent" && string.IsNullOrEmpty(c.e28Transform)) E28Visibility(c,cdir);
                            }
                            WriteJson(cdir,"fixture.json",c);
                        }
                        else E28FreezeTarget(c, out _);
                    }
                }
                finally { GraphicsSettings.lightsUseColorTemperature = previous; }
            }
            private E27Target E28FreezeTarget(E27Case c, out int captures)
            {
                captures = 0;
                var cacheKey = c.e28Target + ":" + c.e29RenderMap;
                if (e27Targets.TryGetValue(cacheKey, out var target)) return target;
                string root = Arg("-bbE28Targets", "");
                if (string.IsNullOrEmpty(root) || c.e28Target.Length != 64 || c.e28Target.Any(x => !Uri.IsHexDigit(x)))
                    throw new InvalidDataException("Missing E28 target store or invalid target key.");
                string path = Path.Combine(root, c.e28Target + ".rgb");
                string receipt = Path.ChangeExtension(path, ".json");
                E28TargetReceipt meta;
                Frame[] lf, hf;
                if (File.Exists(receipt))
                {
                    meta = JsonUtility.FromJson<E28TargetReceipt>(File.ReadAllText(receipt));
                    var bytes = File.ReadAllBytes(path);
                    if (meta.id != c.e28Target || meta.framesSha256 != E28Hash(bytes)) throw new InvalidDataException("Frozen target pixels changed.");
                    using var input = new BinaryReader(new MemoryStream(bytes));
                    lf = E27Views.Select(_ => Read(E19FitW * E19FitH)).ToArray();
                    hf = room.Views.Select(_ => Read(E19HighW * E19HighH)).ToArray();
                    if (input.BaseStream.Position != input.BaseStream.Length) throw new InvalidDataException("Wrong target length.");
                    Frame Read(int n)
                    {
                        var pixels = new Color[n];
                        for (int i = 0; i < n; ++i) pixels[i] = new Color(input.ReadSingle(), input.ReadSingle(), input.ReadSingle(), 1);
                        return Frame.FromPixels(pixels);
                    }
                }
                else
                {
                    if (Arg("-bbCase", "") != "e28-capture") throw new InvalidDataException("Target not frozen before launch: " + c.id);
                    E27Apply(c.truth, c, E27Mode(c));
                    foreach (int v in E27Views) low.Capture(v);
                    lf = E27Views.Select(low.Capture).ToArray();
                    double repeat = E27Views.Select(v => NativeRenderBackend.Compare(low.Capture(v), lf[v])).Max();
                    if (repeat > 1e-12) throw new InvalidDataException("E28 target capture not repeatable in-process.");
                    hf = Enumerable.Range(0, room.Views.Length).Select(high.Capture).ToArray();
                    captures = 9 + hf.Length;
                    lf = lf.Select(x => E28TransformTarget(x, c.e28Transform)).ToArray();
                    hf = hf.Select(x => E28TransformTarget(x, c.e28Transform)).ToArray();
                    using var stream = new MemoryStream();
                    using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, true))
                        foreach (var f in lf.Concat(hf)) for (int i = 0; i < f.PixelCount; ++i)
                        { var px = f.Pixel(i); writer.Write(px.r); writer.Write(px.g); writer.Write(px.b); }
                    var bytes = stream.ToArray();
                    Directory.CreateDirectory(root);
                    File.WriteAllBytes(path + ".pending", bytes);
                    if (File.Exists(path)) throw new InvalidDataException("Unreceipted target must be archived before recapture: " + path);
                    File.Move(path + ".pending", path);
                    meta = new E28TargetReceipt { id = c.e28Target, framesSha256 = E28Hash(bytes), targetCameras = captures,
                        repeat = repeat, unity = Application.unityVersion, gpu = SystemInfo.graphicsDeviceName,
                        driver = SystemInfo.graphicsDeviceVersion, api = SystemInfo.graphicsDeviceType.ToString() };
                }
                var packed = new float[E23Channels];
                for (int v = 0, k = 0; v < lf.Length; ++v)
                    for (int i = 0; i < lf[v].PixelCount; ++i)
                    { var px = lf[v].Pixel(i); packed[k++] = px.r; packed[k++] = px.g; packed[k++] = px.b; }
                var payload = new byte[sizeof(float) * packed.Length];
                Buffer.BlockCopy(packed, 0, payload, 0, payload.Length);
                var hash = E28Hash(payload); var scale = E25Scale(packed);
                if (File.Exists(receipt) && (meta.hash != hash || Math.Abs(meta.scale - scale) > 1e-12 * Math.Max(1, scale)))
                    throw new InvalidDataException("Frozen target RGB or mapping scale mismatch.");
                if (!File.Exists(receipt))
                {
                    meta.hash = hash; meta.scale = scale;
                    File.WriteAllText(receipt + ".pending", JsonUtility.ToJson(meta, true)); File.Move(receipt + ".pending", receipt);
                }
                var objective = E29Objective(packed,scale,c);
                target = new E27Target { low = lf, high = hf, packed = packed, scale = scale, hash = hash, repeat = meta.repeat, log = objective };
                e27Targets.Add(cacheKey, target);
                return target;
            }
            private static string E28Hash(byte[] bytes)
            { using var sha = SHA256.Create(); return BitConverter.ToString(sha.ComputeHash(bytes)).Replace("-", "").ToLowerInvariant(); }

            private static Frame E28TransformTarget(Frame frame, string transform)
            {
                if (string.IsNullOrEmpty(transform)) return frame;
                var p = new Color[frame.PixelCount];
                for (int i = 0; i < p.Length; ++i)
                {
                    var x = frame.Pixel(i);
                    p[i] = transform switch { "ev+0.5" => x * Mathf.Sqrt(2), "ev-0.5" => x / Mathf.Sqrt(2),
                        "wb" => new Color(1.05f * x.r, x.g, .95f * x.b, 1),
                        "display" => new Color(E28Display(x.r), E28Display(x.g), E28Display(x.b), 1),
                        _ => throw new InvalidDataException("Unknown E28 target transform: " + transform) };
                }
                return Frame.FromPixels(p);
            }
            private static double[] E28Scores(Frame frame, Frame target, double scale, string transform)
            {
                if (transform != "display") return E25FrameScores(frame, target, scale);
                return new[] { double.NaN, double.NaN, Math.Sqrt(NativeRenderBackend.Compare(E28TransformTarget(frame, "display"), target)) };
            }
            private static float E28Display(float x)
            {
                x = Mathf.Max(0, x); x /= 1 + x;
                return x <= .0031308f ? 12.92f * x : 1.055f * Mathf.Pow(x, 1 / 2.4f) - .055f;
            }
        }
    }
}
