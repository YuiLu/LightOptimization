using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        [Serializable]
        private sealed class E37EvaluatedRig
        {
            public string id;
            public double[] pose;
        }

        [Serializable]
        private sealed class E37EvaluationJob
        {
            public E27Case @case;
            public E37EvaluatedRig[] rigs;
            public double scale;
            public string held_sha256;
        }

        public static void BatchE37TypedEvaluate()
        {
            try
            {
                if (!Application.isBatchMode) throw new InvalidOperationException("E37 mixed evaluation is batch-only.");
                var jobFile = Path.GetFullPath(Arg("-e37EvaluationJob", ""));
                var job = JsonUtility.FromJson<E37EvaluationJob>(File.ReadAllText(jobFile));
                if (job.@case?.truth?.Length != 57 || !(job.scale > 0) || job.rigs == null ||
                    job.rigs.Any(r => r.pose?.Length != 57 || r.id.Any(c => !char.IsLetterOrDigit(c) && c != '-')))
                    throw new InvalidDataException("Invalid E37 mixed evaluation input.");
                var output = Path.GetFullPath(Arg("-e37Output", ""));
                Directory.CreateDirectory(output);
                using var pipeline = new TestPipeline(classroom: true);
                using var room = new RoomSensitivityScene();
                using var study = new E21RoomStudy(room, "e37-typed-held", Path.Combine(output, "scene"),
                    "Assets/Scenes/UrpNativeRoom.unity");
                study.E30VerifyScene(new[] { job.@case });
                bool before = GraphicsSettings.lightsUseColorTemperature;
                try
                {
                    GraphicsSettings.lightsUseColorTemperature = true;
                    study.E37EvaluateTyped(job, Path.Combine(Path.GetDirectoryName(jobFile), "held.rgb"), output);
                }
                finally { GraphicsSettings.lightsUseColorTemperature = before; }
                EditorApplication.Exit(0);
            }
            catch (Exception error)
            {
                UnityEngine.Debug.LogException(error);
                EditorApplication.Exit(1);
            }
        }

        private sealed partial class E21RoomStudy
        {
            internal void E37EvaluateTyped(E37EvaluationJob job, string framePath, string output)
            {
                var request = new E27Arm { id = job.@case.id, @case = job.@case.id, e28 = true };
                using var evaluator = new E27Trial(this, request, job.@case, output, E37Optimizer.ExperimentalCommit);
                evaluator.E37Held(job, framePath);
            }

            private sealed partial class E27Trial
            {
                internal void E37Held(E37EvaluationJob job, string framePath)
                {
                    var bytes = File.ReadAllBytes(framePath);
                    if (bytes.Length != 2 * E19HighW * E19HighH * 3 * sizeof(float) || E28Hash(bytes) != job.held_sha256)
                        throw new InvalidDataException("Invalid E37 mixed held-out RGB.");
                    using var input = new BinaryReader(new MemoryStream(bytes, false));
                    var targetFrames = Enumerable.Range(0, 2).Select(_ => E30ReadFrame(input, E19HighW * E19HighH)).ToArray();
                    var positions = new[] { Vector3.Lerp(h.room.Views[0], h.room.Views[3], .58f), Vector3.Lerp(h.room.Views[1], h.room.Views[4], .57f) };
                    var angles = positions.Select(p => Quaternion.LookRotation(new Vector3(0, .3f, 0) - p, Vector3.up)).ToArray();
                    using var held = new NativeRenderBackend(h.room.Camera, positions, angles, E19HighW, E19HighH, -1);
                    using var table = Open("mixed-held.csv", "rig,view,chart_sha256,target_sha256,frame_sha256,raw_nrmse,log_nrmse,display_nrmse,max_cm,max_relative,max_color,max_direction_degrees,max_outer_degrees,max_inner_degrees,legal,pass,world_to_camera,projection");
                    foreach (var rig in job.rigs)
                    {
                        var err = Errors(rig.pose);
                        var spot = E28Angles(rig.pose);
                        h.E27Apply(rig.pose, sample, LightShadows.Hard);
                        for (int view = 0; view < targetFrames.Length; ++view)
                        {
                            var image = held.Capture(view);
                            var targetFrame = targetFrames[view];
                            var value = E25FrameScores(image, targetFrame, job.scale);
                            var camera = held.CaptureCameraGeometry(view);
                            double[] Matrix(Matrix4x4 m) => Enumerable.Range(0, 16).Select(i => (double)m[i / 4, i % 4]).ToArray();
                            table.WriteLine(string.Join(",", rig.id, view + 5, ChartHash(rig.pose), E30FrameHash(targetFrame), E30FrameHash(image),
                                F(value[0]), F(value[1]), F(value[2]), F(err.cm.Max()), F(err.intensity.Max()), F(err.chroma.Max()),
                                F(spot.direction.Max()), F(spot.outer.Max()), F(spot.inner.Max()), Flag(err.legal), Flag(err.pass),
                                T(Matrix(camera.view)), T(Matrix(camera.projection))));
                        }
                    }
                }
            }
        }
    }
}
