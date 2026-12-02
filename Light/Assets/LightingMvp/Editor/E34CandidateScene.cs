using System;
using System.IO;
using UnityEditor;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;
using Object = UnityEngine.Object;

namespace LightingMvp.Editor
{
    public static partial class NativeRecoveryExperiment
    {
        private sealed partial class E32Candidate
        {
            [Serializable]
            private sealed class E34SceneProfile
            {
                internal const string ScenePath = "Assets/E34InsideStage/Scn_InsideMood.unity";
                public Vector3 min, max;
                public Vector3[] hold_eyes, hold_looks;
                public float ambient;
                public string asset_path;
                public Vector3 train_eye, train_look;
                public float fov;
            }

            private static LightingSettings PrepareE34Scene(Scene scene, E34SceneProfile profile, out int stripped, bool authoredE35 = false)
            {
                if (profile.hold_eyes?.Length != 2 || profile.hold_looks?.Length != 2 ||
                    profile.min.x >= profile.max.x || profile.min.y >= profile.max.y || profile.min.z >= profile.max.z)
                    throw new InvalidDataException("Invalid Inside Stage bounds or held camera profile.");
                stripped = 0;
                foreach (var root in scene.GetRootGameObjects())
                    foreach (var transform in root.GetComponentsInChildren<Transform>(true))
                        stripped += GameObjectUtility.RemoveMonoBehavioursWithMissingScript(transform.gameObject);
                foreach (var volume in Object.FindObjectsOfType<Volume>()) volume.enabled = false;
                foreach (var probes in Object.FindObjectsOfType<ReflectionProbe>()) probes.enabled = false;
                var properties = new MaterialPropertyBlock();
                foreach (var mesh in authoredE35 ? Array.Empty<MeshRenderer>() : Object.FindObjectsOfType<MeshRenderer>())
                {
                    if (!mesh.enabled) continue;
                    var materials = mesh.sharedMaterials;
                    for (int i = 0; i < materials.Length; ++i)
                    {
                        var material = materials[i];
                        if (!material || !material.shader || !material.shader.isSupported || material.shader.name == "Hidden/InternalErrorShader")
                            throw new InvalidDataException("Unusable shader in Inside Stage: " + mesh.name);
                        if (!material.HasProperty("_RippleSpeed")) continue;
                        mesh.GetPropertyBlock(properties, i);
                        properties.SetFloat("_RippleSpeed", 0);
                        mesh.SetPropertyBlock(properties, i);
                    }
                }
                var settings = new LightingSettings { bakedGI = false, realtimeGI = false, hideFlags = HideFlags.DontSave };
                Lightmapping.lightingSettings = settings;
                LightmapSettings.lightmaps = Array.Empty<LightmapData>();
                RenderSettings.ambientMode = AmbientMode.Flat;
                RenderSettings.ambientLight = new Color(profile.ambient, profile.ambient, profile.ambient, 1);
                RenderSettings.ambientIntensity = 1;
                RenderSettings.reflectionIntensity = 0;
                RenderSettings.skybox = null;
                RenderSettings.fog = false;
                return settings;
            }
        }
    }
}
