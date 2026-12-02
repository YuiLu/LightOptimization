using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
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
            private static string E35AssetPath(string scene, E34SceneProfile profile)
            {
                string relative = profile.asset_path;
                string root = "Assets/E35Scenes/" + scene + "/";
                if (scene is not ("e35-museum" or "e35-alchemist") ||
                    string.IsNullOrEmpty(relative) || !relative.StartsWith(root, StringComparison.Ordinal) ||
                    !relative.EndsWith(".unity", StringComparison.Ordinal) || relative.Split('/').Contains("..") ||
                    relative.Contains('\\') || profile.fov <= 0 || profile.fov >= 120 ||
                    (profile.train_look - profile.train_eye).sqrMagnitude < 1e-6f)
                    throw new InvalidDataException("Invalid E35-C scene asset or capture profile.");
                return relative;
            }

            private static Camera E35Camera(E34SceneProfile profile)
            {
                var node = new GameObject("E35 measurement camera") { hideFlags = HideFlags.HideAndDontSave };
                var camera = node.AddComponent<Camera>();
                camera.enabled = false;
                camera.fieldOfView = profile.fov;
                camera.nearClipPlane = .045f;
                camera.farClipPlane = 100;
                camera.clearFlags = CameraClearFlags.SolidColor;
                camera.backgroundColor = Color.black;
                camera.transform.SetPositionAndRotation(profile.train_eye,
                    Quaternion.LookRotation(profile.train_look - profile.train_eye, Vector3.up));
                return camera;
            }

            private static int E35PrepareMaterials(List<Material> temporary)
            {
                var lit = Shader.Find("Universal Render Pipeline/Lit");
                if (!lit || !lit.isSupported) throw new InvalidDataException("Stock URP Lit did not load.");
                foreach (var animator in Object.FindObjectsOfType<Animator>()) animator.enabled = false;
                foreach (var canvas in Object.FindObjectsOfType<Canvas>()) canvas.enabled = false;
                foreach (var particles in Object.FindObjectsOfType<ParticleSystemRenderer>()) particles.enabled = false;
                var mapped = new Dictionary<Material, Material>();
                Material missing = null;
                foreach (var renderer in Object.FindObjectsOfType<Renderer>())
                {
                    if (!renderer.enabled) continue;
                    var materials = renderer.sharedMaterials;
                    bool changed = false;
                    for (int i = 0; i < materials.Length; ++i)
                    {
                        var source = materials[i];
                        if (source && source.shader == lit) continue;
                        Material target;
                        if (!source) target = missing ?? (missing = NewE35Material(null, lit, temporary));
                        else if (!mapped.TryGetValue(source, out target))
                            mapped.Add(source, target = NewE35Material(source, lit, temporary));
                        materials[i] = target;
                        changed = true;
                    }
                    if (changed) renderer.sharedMaterials = materials;
                }
                return temporary.Count;
            }

            private static Material NewE35Material(Material source, Shader lit, List<Material> temporary)
            {
                var target = new Material(lit) { name = source ? source.name + " E35 URP" : "E35 default",
                    hideFlags = HideFlags.HideAndDontSave };
                temporary.Add(target);
                if (!source)
                {
                    target.SetColor("_BaseColor", new Color(.48f, .48f, .48f));
                    return target;
                }
                var saved = new SerializedObject(source).FindProperty("m_SavedProperties");
                SerializedProperty Read(string kind, params string[] names)
                {
                    var array = saved?.FindPropertyRelative(kind);
                    if (array == null) return null;
                    foreach (var name in names)
                        for (int i = 0; i < array.arraySize; ++i)
                        {
                            var item = array.GetArrayElementAtIndex(i);
                            if (item.FindPropertyRelative("first").stringValue == name)
                                return item.FindPropertyRelative("second");
                        }
                    return null;
                }
                var color = Read("m_Colors", "_BaseColor", "_Color");
                if (color != null)
                {
                    var value = color.colorValue;
                    target.SetColor("_BaseColor", new Color(value.r, value.g, value.b, 1));
                }
                void Texture(string property, string[] names)
                {
                    var value = Read("m_TexEnvs", names);
                    if (value == null) return;
                    var texture = value.FindPropertyRelative("m_Texture").objectReferenceValue as Texture;
                    if (!texture) return;
                    target.SetTexture(property, texture);
                    target.SetTextureScale(property, value.FindPropertyRelative("m_Scale").vector2Value);
                    target.SetTextureOffset(property, value.FindPropertyRelative("m_Offset").vector2Value);
                    if (property == "_BumpMap") target.EnableKeyword("_NORMALMAP");
                }
                Texture("_BaseMap", new[] { "_BaseMap", "_MainTex", "_BaseColorMap" });
                Texture("_BumpMap", new[] { "_BumpMap", "_NormalMap" });
                var metallic = Read("m_Floats", "_Metallic");
                var smoothness = Read("m_Floats", "_Smoothness", "_Glossiness");
                if (metallic != null) target.SetFloat("_Metallic", Mathf.Clamp01(metallic.floatValue));
                if (smoothness != null) target.SetFloat("_Smoothness", Mathf.Clamp01(smoothness.floatValue));
                // Preserve legacy alpha-test surfaces and their shadow silhouette.
                var alpha = Read("m_Floats", "_AlphaClip", "_AlphaCutoffEnable");
                bool clipped = alpha != null && alpha.floatValue >= .5f || source.GetTag("RenderType", false) == "TransparentCutout";
                if (clipped)
                {
                    var cutoff = Read("m_Floats", "_AlphaCutoff", "_Cutoff");
                    target.SetFloat("_Cutoff", cutoff == null ? .5f : cutoff.floatValue);
                    target.SetFloat("_AlphaClip", 1);
                    target.EnableKeyword("_ALPHATEST_ON");
                    target.SetOverrideTag("RenderType", "TransparentCutout");
                    target.renderQueue = (int)RenderQueue.AlphaTest;
                }
                return target;
            }

            private static void E35Inspect(string dir)
            {
                var meshes = Object.FindObjectsOfType<MeshRenderer>().Where(r => r.enabled)
                    .OrderBy(r => r.name, StringComparer.Ordinal);
                using var w = new StreamWriter(Path.Combine(dir, "renderer-bounds.csv"));
                w.WriteLine("name,mesh,colliders,center_x,center_y,center_z,size_x,size_y,size_z");
                foreach (var renderer in meshes)
                {
                    var filter = renderer.GetComponent<MeshFilter>();
                    var b = renderer.bounds;
                    w.WriteLine(Fields(renderer.name.Replace(',', '-'), filter && filter.sharedMesh ? filter.sharedMesh.name.Replace(',', '-') : "",
                        renderer.GetComponents<Collider>().Count(c => c.enabled && !c.isTrigger),
                        b.center.x, b.center.y, b.center.z, b.size.x, b.size.y, b.size.z));
                }
            }

            private static void E35AuthoredLights(Light[] lights, string directory)
            {
                using var output = new StreamWriter(Path.Combine(directory, "authored-lights.csv"));
                output.WriteLine("name,type,enabled,x,y,z,intensity,range");
                foreach (var light in lights.OrderBy(l => l.name, StringComparer.Ordinal))
                {
                    var p = light.transform.position;
                    output.WriteLine(Fields(light.name.Replace(',', '-'), light.type, light.isActiveAndEnabled,
                        p.x, p.y, p.z, light.intensity, light.range));
                }
            }
        }
    }
}
