using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using UnityEngine;
using static LightingMvp.Editor.NativeExperimentRendering;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed partial class E32Candidate
        {
            [Serializable]
            private sealed class E36CaptureReceipt
            {
                public int views, images, olat_images, setup_images;
                public double acquisition_s, generation_s, render_s, readback_s, loading_s;
                public string frame_hash;
            }

            private static void E36Frames(Snapshot scene, E32Task task, string dir, Stopwatch watch, bool repeat)
            {
                double loading = watch.Elapsed.TotalSeconds;
                var positions = task.pool_override;
                if (positions == null || positions.Length == 0)
                {
                    if (repeat || task.pool_size <= 0) throw new InvalidDataException("No frozen E36 sample positions.");
                    var generator = new FreeSequence(scene, task.seed, false, watch);
                    positions = Enumerable.Range(0, task.pool_size).Select(_ => generator.Next().Position).ToArray();
                }
                if (positions.Any(p => !scene.Free(p)) || positions.Distinct().Count() != positions.Length)
                    throw new InvalidDataException("E36 dictionary contains a duplicate or collider-illegal center.");
                if (repeat && (positions.Length != 8 || task.e36_repeats is < 1 or > 3 || !scene.Legal(task.rig)))
                    throw new InvalidDataException("E36 repeat audit requires eight candidates and a legal complete rig.");
                if (!repeat && task.rig?.Length > 0)
                    throw new InvalidDataException("A blind dictionary task received a reference rig.");
                double generation = watch.Elapsed.TotalSeconds - loading;
                File.WriteAllLines(Path.Combine(dir, "pool.csv"), new[] { "index,x,y,z" }.Concat(
                    positions.Select((p, i) => Fields(i, Num(p.x), Num(p.y), Num(p.z)))));
                var empty = Array.Empty<Lamp>();
                var rgb = new float[scene.Channels];
                var bytes = new byte[rgb.Length * sizeof(float)];
                var viewBytes = new byte[ChannelsPerView * sizeof(float)];
                var views = Arm.CaptureIndices(scene, task.views);
                var signatures = new string[views.Length];
                using var atlas = repeat ? new ShadowAtlasObserver(scene.Lights) : null;
                using var digest = new DictionaryDigest();
                using var ledger = new StreamWriter(Path.Combine(dir, "frames.csv"));
                ledger.WriteLine("stage,round,column,view,sha256,atlas_slots,frame_l2,max_abs,seconds,image");
                void Capture(Lamp[] lamps, string stage, int round, int column, Stream dump = null)
                {
                    double start = watch.Elapsed.TotalSeconds;
                    scene.Capture(lamps, LightShadows.Hard, rgb, atlas, signatures, views);
                    Buffer.BlockCopy(rgb, 0, bytes, 0, bytes.Length);
                    dump?.Write(bytes, 0, bytes.Length);
                    for (int v = 0; v < views.Length; ++v)
                    {
                        Buffer.BlockCopy(bytes, v * viewBytes.Length, viewBytes, 0, viewBytes.Length);
                        double l2 = 0, top = 0;
                        for (int i = v * ChannelsPerView; i < (v + 1) * ChannelsPerView; ++i)
                        {
                            double value = rgb[i];
                            if (double.IsNaN(value) || double.IsInfinity(value))
                                throw new InvalidDataException("E36 native capture contains a non-finite pixel.");
                            l2 += value * value; top = Math.Max(top, Math.Abs(value));
                        }
                        ledger.WriteLine(Fields(stage, round, column, task.views[v], digest.Hash(viewBytes), signatures[v],
                            Math.Sqrt(l2), top, watch.Elapsed.TotalSeconds - start, scene.Backend.RenderCount - views.Length + v + 1));
                    }
                }

                void SaveFrame(Lamp[] lamps, string stage)
                {
                    using var output = File.Create(Path.Combine(dir, stage + ".f32"));
                    Capture(lamps, stage, -1, -1, output);
                }

                SaveFrame(empty, "startup");
                SaveFrame(empty, "dark");
                SaveFrame(empty, "dark-check");
                if (repeat)
                {
                    using var output = File.Create(Path.Combine(dir, "repeat.f32"));
                    for (int round = 0; round < task.e36_repeats; ++round)
                    {
                        Capture(empty, "repeat-dark", round, -1, output);
                        for (int i = 0; i < positions.Length; ++i)
                            Capture(new[] { Nominal(positions[i]) }, "repeat-olat", round, i, output);
                        Capture(task.rig, "repeat-hard", round, -1, output);
                    }
                }
                else
                {
                    using var output = File.Create(Path.Combine(dir, "olat.f32"));
                    for (int i = 0; i < positions.Length; ++i)
                    {
                        if (watch.Elapsed.TotalSeconds - loading >= 90)
                            throw new InvalidDataException("E36 capture alone exceeded the candidate development budget.");
                        Capture(new[] { Nominal(positions[i]) }, "olat", 0, i, output);
                    }
                }
                Save(dir, "capture.json", new E36CaptureReceipt {
                    views = views.Length, images = scene.Backend.RenderCount,
                    olat_images = positions.Length * views.Length * (repeat ? task.e36_repeats : 1),
                    setup_images = views.Length * 3, acquisition_s = watch.Elapsed.TotalSeconds - loading,
                    generation_s = generation, render_s = scene.Backend.RenderSeconds, readback_s = scene.Backend.ReadbackSeconds, loading_s = loading
                });
            }

            private static void E36RigFrame(Snapshot scene, E32Task task, string dir, Stopwatch watch)
            {
                if (!scene.Legal(task.rig)) throw new InvalidDataException("E36 evaluator rig violates frozen legality.");
                double loading = watch.Elapsed.TotalSeconds;
                var views = Arm.CaptureIndices(scene, task.views);
                // A dark frame primes the camera without adding a finalist Hard evaluation.
                scene.Capture(Array.Empty<Lamp>(), LightShadows.Hard, indices: views);
                var rgb = scene.Capture(task.rig, LightShadows.Hard, indices: views);
                var bytes = Pack(rgb);
                File.WriteAllBytes(Path.Combine(dir, "pixels.rgb"), bytes);
                if (task.e36_repeats > 0)
                {
                    var second = scene.Capture(task.rig, LightShadows.Hard, indices: views);
                    File.WriteAllBytes(Path.Combine(dir, "repeat.rgb"), Pack(second));
                }
                Save(dir, "capture.json", new E36CaptureReceipt { frame_hash = Sha(bytes), views = views.Length, images = scene.Backend.RenderCount,
                    setup_images = views.Length, acquisition_s = watch.Elapsed.TotalSeconds - loading, loading_s = loading,
                    render_s = scene.Backend.RenderSeconds, readback_s = scene.Backend.ReadbackSeconds });
            }

            [Serializable]
            private sealed class E36AmplitudeReceipt
            {
                public Lamp[] initial, final;
                public double initial_F, final_F, seconds;
                public int models, images;
                public string stop;
            }

            private static void E36Amplitude(Snapshot scene, string root, E32Task task, string dir, Stopwatch watch)
            {
                if (!scene.Legal(task.rig)) throw new InvalidDataException("Illegal amplitude-only start.");
                using var arm = new Arm(scene, task, root, dir, watch);
                using var log = new StreamWriter(Path.Combine(dir, "amplitude.csv"));
                log.WriteLine("model,F_before,F_after,accepted,cameras");
                arm.Capture(Array.Empty<Lamp>(), LightShadows.Hard, "amplitude_warm");
                var a = task.rig.Select(l => (double)l.intensity / Reference).ToArray();
                Lamp[] Rig(double[] values) => task.rig.Select((lamp, i) => new Lamp { p = lamp.p, intensity = (float)(Reference * values[i]) }).ToArray();
                var residual = new float[arm.Log.Size];
                double Evaluate(double[] values, string stage, float[] r) =>
                    arm.Log.Evaluate(arm.Capture(Rig(values), LightShadows.Hard, stage), r);
                double value = Evaluate(a, "amplitude_initial", residual);
                double initial = value;
                int models = 0;
                string stop = "max_models";
                for (int model = 0; model < 20; ++model)
                {
                    var columns = new float[a.Length][];
                    for (int i = 0; i < a.Length; ++i)
                    {
                        var probe = (double[])a.Clone();
                        double delta = a[i] > PowerMax / Reference - .02 ? -.02 : .02;
                        probe[i] += delta;
                        var column = columns[i] = new float[residual.Length];
                        Evaluate(probe, "amplitude_fd", column);
                        for (int j = 0; j < column.Length; ++j)
                            column[j] = (float)((column[j] - residual[j]) / delta);
                    }
                    ++models;
                    var gram = new double[a.Length, a.Length];
                    var b = new double[a.Length];
                    for (int i = 0; i < a.Length; ++i)
                        for (int j = 0; j <= i; ++j) gram[i, j] = gram[j, i] = Dot(columns[i], columns[j]);
                    for (int i = 0; i < a.Length; ++i)
                    {
                        b[i] = -Dot(columns[i], residual);
                        for (int j = 0; j < a.Length; ++j) b[i] += gram[i, j] * a[j];
                    }
                    var updated = FitCoordinates(b, gram, a).amplitude;
                    bool accepted = false;
                    double prior = value;
                    for (int i = 0; i < 8; ++i)
                    {
                        double step = Math.Pow(.5, i);
                        var proposal = a.Select((x, j) => x + step * (updated[j] - x)).ToArray();
                        var nextResidual = new float[residual.Length];
                        double score = Evaluate(proposal, "amplitude_hard_trial", nextResidual);
                        if (score >= value - 1e-12) continue;
                        a = proposal; residual = nextResidual; value = score; accepted = true;
                        break;
                    }
                    log.WriteLine(Fields(models, prior, value, accepted, scene.Backend.RenderCount));
                    if (!accepted) { stop = "no_decreasing_step"; break; }
                }
                Save(dir, "amplitude.json", new E36AmplitudeReceipt { initial = task.rig, final = Rig(a), initial_F = initial,
                    final_F = value, models = models, images = scene.Backend.RenderCount, seconds = watch.Elapsed.TotalSeconds, stop = stop });
            }

            private static void E36S0Regression(Snapshot scene, string root, E32Task task, string dir, Stopwatch watch)
            {
                bool Valid(string s) => !string.IsNullOrEmpty(s) && s.All(c => char.IsLetterOrDigit(c) || c == '-');
                if (!Valid(task.e36_dictionary_batch) || !Valid(task.e36_dictionary_key) || task.pool_override?.Length != task.pool_size)
                    throw new InvalidDataException("Invalid E36 native S0 regression input.");
                var input = Path.Combine(root, task.e36_dictionary_batch, task.e36_dictionary_key);
                var dark = Unpack(File.ReadAllBytes(Path.Combine(input, "dark.f32")));
                using var arm = new Arm(scene, task, root, dir, watch);
                using var tracker = new E33Telemetry(dir, watch);
                using var search = new E33Search(arm, root, dark, dir, tracker);
                search.E36FrozenS0(input, task.pool_override);
            }

            private sealed partial class E33Search
            {
                internal void E36FrozenS0(string folder, Vector3[] input)
                {
                    using var stream = new BinaryReader(File.OpenRead(Path.Combine(folder, "olat.f32")));
                    foreach (var pos in input)
                    {
                        var sample = stream.ReadBytes(dark.Length * sizeof(float));
                        if (sample.Length != dark.Length * sizeof(float)) throw new EndOfStreamException("Truncated S0 regression dictionary.");
                        var weighted = columns[Count] = WeightedDifference(Unpack(sample), dark, raw.Weights);
                        energies.Add(Math.Sqrt(Dot(weighted, weighted)));
                        positions.Add(pos);
                    }
                    if (stream.BaseStream.Position != stream.BaseStream.Length)
                        throw new InvalidDataException("Trailing columns in S0 regression dictionary.");
                    var result = Select(Count, arm.Task.k, "S0");
                    var lamps = Assemble(result);
                    File.WriteAllLines(Path.Combine(dir, "baseline.csv"), new[] { "slot,id,intensity" }.Concat(
                        result.Ids.Select((id, i) => Fields(i, id, Num(lamps[i].intensity)))));
                }
            }
        }
    }
}
