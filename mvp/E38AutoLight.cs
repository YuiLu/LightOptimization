// Staged only in the disposable experiment project by blackbox_e38_o_capture.py.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using UnityEditor;
using UnityEditor.SceneManagement;
using static LightingMvp.Editor.NativeExperimentRendering;
using Object = UnityEngine.Object;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        [Serializable] private class AlJob { public AlCase[] tasks; }
        [Serializable] private class AlCase {
            public string id, scene, action;
            public Vector3 eye, look;
            public float fov;
            public int[] pixels;
            public AlDraw[] draws;
        }
        [Serializable] private class AlDraw {
            public Vector3 sky, horizon, ground;
            public AlLight[] lights;
        }
        [Serializable] private class AlLight {
            public string kind;
            public Vector3 position, direction, rgb;
            public float range, inner, outer;
            public bool hard;
        }
        [Serializable] private class AlMeta {
            public float[] world, projection;
            public string gpu, unity;
            public float near, far;
            public int images, triangles;
            public double render_s, readback_s;
        }
        public static void BatchE38AutoLight()
        {
            try {
                var args = Environment.GetCommandLineArgs();
                var path=args[Array.IndexOf(args,"-e38Al")+1];
                var job=JsonUtility.FromJson<AlJob>(File.ReadAllText(path));
                var root=Path.Combine(Path.GetDirectoryName(path),Path.GetFileNameWithoutExtension(path));
                foreach(var task in job.tasks) {
                    if (string.IsNullOrEmpty(task.id) || task.id.Any(c=>!char.IsLetterOrDigit(c)&&c!='-'))
                        throw new InvalidDataException("Invalid case ID");
                    var dir=Path.Combine(root,task.id);
                    if (File.Exists(Path.Combine(dir,"complete"))) continue;
                    Directory.CreateDirectory(dir);
                    using var pipeline=new ExperimentPipeline();
                    using var classroom=task.scene=="classroom" ? new ClassroomFixture(pipeline.Asset) : null;
                    if (classroom==null) {
                        string file=task.scene=="complex" ? NativeComplexRoomBuilder.ScenePath :
                            task.scene=="room" ? NativeRoomBuilder.ScenePath : "Assets/Scenes/CornellBoxMvp.unity";
                        EditorSceneManager.OpenScene(file,OpenSceneMode.Single);
                    }
                    foreach(var source in Object.FindObjectsOfType<Light>(true)) source.enabled=false;
                    var cam=classroom!=null ? classroom.Camera : Object.FindObjectsOfType<Camera>(true).First();
                    foreach(var c in Object.FindObjectsOfType<Camera>()) c.enabled=false;
                    cam.fieldOfView=task.fov;
                    RenderSettings.fog=false;
                    RenderSettings.reflectionIntensity=0;
                    RenderSettings.skybox=null;
                    RenderSettings.sun=null;
                    RenderSettings.ambientMode=AmbientMode.Trilight;
                    RenderSettings.ambientIntensity=1;
                    var rotation=Quaternion.LookRotation(task.look-task.eye,Vector3.up);
                    using var backend=new NativeRenderBackend(cam,new[]{task.eye},new[]{rotation},FitWidth,FitHeight,-1);
                    var geo=backend.CaptureCameraGeometry(0);
                    var meta=new AlMeta {
                        world=Enumerable.Range(0,16).Select(i=>geo.view.inverse[i]).ToArray(),
                        projection=Enumerable.Range(0,16).Select(i=>geo.projection[i]).ToArray(),
                        near=geo.near,far=geo.far,gpu=SystemInfo.graphicsDeviceName,unity=Application.unityVersion
                    };
                    if(task.action=="mesh") {
                        using var w=new BinaryWriter(File.Create(Path.Combine(dir,"triangles.f32")));
                        foreach(var mf in Object.FindObjectsOfType<MeshFilter>().OrderBy(f=>f.name)) {
                            var rend=mf.GetComponent<MeshRenderer>();
                            if (!rend || !rend.enabled || !mf.sharedMesh) continue;
                            var verts=mf.sharedMesh.vertices.Select(v=>mf.transform.TransformPoint(v)).ToArray();
                            var inds=mf.sharedMesh.triangles;
                            foreach(int i in inds) { var v=verts[i]; w.Write(v.x);w.Write(v.y);w.Write(v.z); }
                            meta.triangles+=inds.Length/3;
                        }
                    } else {
                        using var raw=new BinaryWriter(File.Create(Path.Combine(dir,"radiance.f32")));
                        var frame=new float[ChannelsPerView];
                        var lamps=new List<Light>();
                        Color ColorOf(Vector3 v) => new Color(v.x,v.y,v.z,1);
                        foreach(var draw in task.draws) {
                            RenderSettings.ambientSkyColor=ColorOf(draw.sky);
                            RenderSettings.ambientEquatorColor=ColorOf(draw.horizon);
                            RenderSettings.ambientGroundColor=ColorOf(draw.ground);
                            RenderSettings.sun=null;
                            while(lamps.Count<draw.lights.Length) {
                                var light=new GameObject("AL slot "+lamps.Count).AddComponent<Light>();
                                light.gameObject.hideFlags=HideFlags.HideAndDontSave;
                                light.lightmapBakeType=LightmapBakeType.Realtime;
                                light.useColorTemperature=false;
                                light.GetUniversalAdditionalLightData();
                                lamps.Add(light);
                            }
                            for(int i=0;i<lamps.Count;++i) {
                                var light=lamps[i];
                                light.enabled=i<draw.lights.Length;
                                if(!light.enabled) continue;
                                var cfg=draw.lights[i];
                                light.type=cfg.kind=="main" ? LightType.Directional :
                                           cfg.kind=="spot" ? LightType.Spot : LightType.Point;
                                if(light.type==LightType.Directional) RenderSettings.sun=light;
                                light.shadows=cfg.hard ? LightShadows.Hard : LightShadows.None;
                                light.shadowStrength=1;
                                light.transform.position=cfg.position;
                                if(cfg.direction.sqrMagnitude>1e-10f) light.transform.rotation=Quaternion.LookRotation(cfg.direction);
                                light.range=Mathf.Max(cfg.range,.02f);
                                if(light.type==LightType.Spot) {
                                    light.spotAngle=cfg.outer; light.innerSpotAngle=cfg.inner;
                                }
                                light.intensity=Mathf.Max(1e-10f,cfg.rgb.x,cfg.rgb.y,cfg.rgb.z);
                                light.color=ColorOf(cfg.rgb/light.intensity).gamma;
                            }
                            backend.CaptureRgb(0,frame);
                            if(task.pixels?.Length>0) {
                                foreach(int pix in task.pixels) for(int c=0;c<3;++c) raw.Write(frame[3*pix+c]);
                            } else {
                                byte[] bytes=new byte[frame.Length*4];
                                Buffer.BlockCopy(frame,0,bytes,0,bytes.Length);
                                raw.Write(bytes);
                            }
                        }
                        foreach(var lamp in lamps) Object.DestroyImmediate(lamp.gameObject);
                        meta.images=backend.RenderCount;
                        meta.render_s=backend.RenderSeconds;
                        meta.readback_s=backend.ReadbackSeconds;
                    }
                    File.WriteAllText(Path.Combine(dir,"meta.json"),JsonUtility.ToJson(meta,true));
                    File.WriteAllText(Path.Combine(dir,"complete"),task.id);
                    Debug.Log($"[E38-AL] {task.id} {meta.triangles} triangles {meta.images} images");
                }
                EditorApplication.Exit(0);
            } catch(Exception error) { Debug.LogException(error); EditorApplication.Exit(1); }
        }
    }
}
