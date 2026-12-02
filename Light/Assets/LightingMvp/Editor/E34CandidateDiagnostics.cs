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
            private static void E34Additivity(Snapshot scene, E32Task task, string dir, Stopwatch watch)
            {
                if (!scene.Legal(task.rig) || task.views.Length != 1) throw new InvalidDataException("Expected a legal rig and one view for additivity captures.");
                using var binary = File.Create(Path.Combine(dir, "frames.f32"));
                using var ledger = new StreamWriter(Path.Combine(dir, "frames.csv"));
                using var digest = new DictionaryDigest();
                using var atlas = new ShadowAtlasObserver(scene.Lights);
                ledger.WriteLine("frame,shadow,kind,slot,intensity,seconds,cameras,sha256,atlas");
                int index = 0;
                var bytes = new byte[scene.Channels * sizeof(float)];
                var rgb = new float[scene.Channels];
                var signatures = new string[1];
                scene.Capture(Array.Empty<Lamp>(), LightShadows.Hard, rgb);
                foreach (var shadows in new[] { LightShadows.Hard, LightShadows.None })
                {
                    void Record(string kind, Lamp[] rig, int slot = -1)
                    {
                        double before = watch.Elapsed.TotalSeconds;
                        if (shadows == LightShadows.Hard) scene.Capture(rig, shadows, rgb, atlas, signatures);
                        else scene.Capture(rig, shadows, rgb);
                        Buffer.BlockCopy(rgb, 0, bytes, 0, bytes.Length);
                        binary.Write(bytes, 0, bytes.Length);
                        string signature = shadows == LightShadows.Hard ? signatures[0].Replace(',', ';') : "";
                        ledger.WriteLine(Fields(index++, shadows == LightShadows.Hard ? "Hard" : "Off", kind, slot,
                            slot >= 0 ? Num(rig[0].intensity) : "", watch.Elapsed.TotalSeconds - before, scene.Backend.RenderCount,
                            digest.Hash(bytes), signature));
                    }
                    Record("dark", Array.Empty<Lamp>());
                    for (int i = 0; i < task.rig.Length; ++i)
                    {
                        var light = task.rig[i];
                        Record("single_matched", new[] { light }, i);
                        Record("single_reference", new[] { Nominal(light.p) }, i);
                    }
                    Record("multi", task.rig);
                }
            }

            private static void ValidateE34Oracle(E32Task task)
            {
                if (task.k != 7 || task.views.Length != 1 || task.rig_options?.Length > 0)
                    throw new InvalidDataException("Invalid oracle fixture.");
                switch (task.method)
                {
                    case "K7-A" when task.rig?.Length == 7 && task.pool_override?.Length is null or 0: return;
                    case "K7-B" when task.pool_size == 7 && task.pool_override?.Length == 7 && task.rig?.Length is null or 0: return;
                    case "K7-C" when task.pool_size == 256 && task.pool_override?.Length == 7 && task.rig?.Length is null or 0: return;
                    default: throw new InvalidDataException("Oracle arm received the wrong input fields.");
                }
            }

            private sealed partial class E33Search
            {
                private State FitOracle(StreamWriter writer)
                {
                    var ids = Enumerable.Range(0, arm.Task.k).ToArray();
                    var fit = Fit(columns, y, ids, Array.Empty<double>());
                    Residual(y, columns, ids, fit.amplitude, residual);
                    var state = new State { Ids = ids, A = fit.amplitude, Raw = Dot(residual, residual), Converged = fit.converged };
                    state.Mapped = Mapped(state);
                    Branch(writer, "joint-fixed-positions", ids.Length, state, true);
                    File.WriteAllLines(Path.Combine(dir, "oracle-nnls.csv"), new[] { "ids,powers,bounds,converged,kkt,raw_proxy,mapped_proxy_F",
                        Fields(Ids(state), Powers(state), string.Join(";", state.A.Select(Bound)), state.Converged, Kkt(state), state.Raw, state.Mapped) });
                    return state;
                }
            }
        }
    }
}
