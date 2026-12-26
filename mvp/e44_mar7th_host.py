"""E44-O Real Honkai: Star Rail Mar7thRoom.unity (CRP-PipelineAsset) Non-Destructive Bridge.

Safely stages a temporary Editor script into `<MAR7TH_PROJECT>/Assets/LightingMvp/Editor/E44Mar7thBridge.cs`
inside a context manager (always cleaned up including .meta on exit) and runs:
  1. Geometry export (MeshRenderer + SkinnedMeshRenderer.BakeMesh) -> Embree surfaces + cubes + free-space pool
  2. 512-dir shadow-free StarRail CRP basis probe capture -> Material-Free Zero-Ringing Proxy (`matfree-mar7th-crp.pt`)
  3. Steady-state SSR capture (2-frame refresh per camera eliminating 1-frame `_ColorPyramidTexture` lag)
  4. Two real Mar7thRoom.unity benchmarks (strictly display-only V0/T1/T2 + held-out V3/V4):
       - M1 (`mar7th-mixed-gt-k8`): Controlled 5 Point + 3 Spot RGB rig under StarRail Deferred CRP
       - M2 (`mar7th-authored-real`): Actual unmodified commercial 40+ light Mar7thRoom.unity
"""
import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch

ROOT_MVP = Path(__file__).resolve().parent
if str(ROOT_MVP) not in sys.path:
    sys.path.insert(0, str(ROOT_MVP))

from e38_autolight_proxy import basis, cube_directions, display, eliminate, unproject
from e40_base import ROOT
from e42_proxy import attenuation, fit_per_pixel_matfree, unit

UNITY_MAR7 = Path(os.environ.get('MAR7TH_UNITY', r'C:\Program Files\Unity\Hub\Editor\2022.3.42f1\Editor\Unity.exe'))
PROJ_MAR7 = Path(os.environ.get('MAR7TH_PROJECT', str(ROOT.parent / 'LightOptimize')))
BRIDGE_CS_PATH = PROJ_MAR7 / r'Assets\LightingMvp\Editor\E44Mar7thBridge.cs'
MAR7_WORK = Path(os.environ.get('MAR7TH_WORK', str(ROOT / 'tmp/e44-o/mar7th')))

WIDTH, HEIGHT = 448, 256
N_PIX = WIDTH * HEIGHT

MAR7_CAMS = [
    dict(name='V0', pos={'x': -2.8, 'y': 2.2, 'z':  1.8}, look={'x':  0.5, 'y': 0.9, 'z': -0.8}, fov=55.0),
    dict(name='T1', pos={'x':  2.6, 'y': 1.9, 'z':  2.1}, look={'x': -0.8, 'y': 0.9, 'z': -0.6}, fov=55.0),
    dict(name='T2', pos={'x': -2.4, 'y': 1.8, 'z': -2.0}, look={'x':  0.6, 'y': 0.9, 'z':  0.7}, fov=55.0),
    dict(name='V3', pos={'x':  0.0, 'y': 1.4, 'z':  1.5}, look={'x':  0.0, 'y': 1.1, 'z': -2.0}, fov=58.0),
    dict(name='V4', pos={'x':  2.2, 'y': 2.0, 'z': -2.2}, look={'x': -0.5, 'y': 0.9, 'z':  0.8}, fov=55.0),
]
MAR7_TRAIN_CAMS = MAR7_CAMS[:3]
MAR7_BOUNDS = ((-3.55, 0.55, -3.95), (3.55, 3.05, 3.35))

BRIDGE_CS = r'''using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using Debug = UnityEngine.Debug;
using Object = UnityEngine.Object;

namespace LightingMvp.Editor
{
    public static class E44Mar7thBridge
    {
        private const string ScenePath = "Assets/Unity_StarRail_CRP_Sample/Scenes/Mar7thRoom/Mar7thRoom.unity";

        [Serializable] private class CamSpec { public string name; public Vector3 pos, look; public float fov; }
        [Serializable] private class LightSpec { public Vector3 pos, rgb, dir; public float range, outer, inner; public bool is_spot; }
        [Serializable] private class JobSpec
        {
            public string mode, out_dir;
            public int width = 448, height = 256;
            public bool use_authored, hard_shadows;
            public CamSpec[] cams;
            public int[] samples;
            public Vector3[] probe_dirs, probe_pos;
            public float probe_power, probe_range;
            public LightSpec[] rig;
        }
        [Serializable] private class CamMeta { public float near, far, fov; public float[] world, projection; public int triangles; }

        public static void Run()
        {
            int exitCode = 2;
            GameObject tempRoot = null;
            VolumeProfile taaOverride = null;
            try
            {
                string jobPath = Arg("-e44Job");
                var job = JsonUtility.FromJson<JobSpec>(File.ReadAllText(jobPath));
                Directory.CreateDirectory(job.out_dir);

                EditorSceneManager.OpenScene(ScenePath, OpenSceneMode.Single);
                tempRoot = new GameObject("E44Mar7thTemp");

                var temporalType = TypeCache.GetTypesDerivedFrom<VolumeComponent>()
                    .FirstOrDefault(t => t.FullName == "Unity_StarRail_CRP_Sample.TemporalAA");
                if (temporalType != null)
                {
                    taaOverride = ScriptableObject.CreateInstance<VolumeProfile>();
                    var comp = taaOverride.Add(temporalType, true);
                    foreach (var p in comp.parameters.OfType<BoolParameter>()) p.Override(false);
                    var vol = tempRoot.AddComponent<Volume>();
                    vol.isGlobal = true; vol.priority = 10000; vol.sharedProfile = taaOverride;
                }

                var authoredLights = Object.FindObjectsOfType<Light>(true)
                    .OrderBy(l => PathOf(l.transform), StringComparer.Ordinal).ToArray();

                if (job.mode == "geometry") RunGeometry(job, tempRoot);
                else if (job.mode == "basis") RunBasis(job, tempRoot, authoredLights);
                else if (job.mode == "render") RunRender(job, tempRoot, authoredLights);
                else if (job.mode == "eval") RunLiveEval(job, tempRoot, authoredLights);
                else throw new ArgumentException("Unknown mode: " + job.mode);

                exitCode = 0;
            }
            catch (Exception e) { Debug.LogException(e); }
            finally
            {
                if (tempRoot) Object.DestroyImmediate(tempRoot);
                if (taaOverride) Object.DestroyImmediate(taaOverride);
            }
            EditorApplication.Exit(exitCode);
        }

        private static string Arg(string key)
        {
            var args = Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length - 1; i++) if (args[i] == key) return args[i + 1];
            return null;
        }

        private static string PathOf(Transform t) =>
            (t.parent ? PathOf(t.parent) + "/" : "") + t.name + "#" + t.GetSiblingIndex().ToString("D4");

        private static Camera MakeCam(GameObject root, CamSpec spec, int w, int h)
        {
            var go = new GameObject("Cam_" + spec.name);
            go.transform.SetParent(root.transform);
            go.transform.position = spec.pos;
            go.transform.LookAt(spec.look, Vector3.up);
            var cam = go.AddComponent<Camera>();
            cam.enabled = false; cam.fieldOfView = spec.fov > 1f ? spec.fov : 55f;
            cam.nearClipPlane = 0.08f; cam.farClipPlane = 100f; cam.aspect = (float)w / h;
            cam.allowHDR = true; cam.allowMSAA = false; cam.allowDynamicResolution = false;
            var uac = go.AddComponent<UniversalAdditionalCameraData>();
            uac.renderShadows = true; uac.renderPostProcessing = false;
            uac.antialiasing = AntialiasingMode.None; uac.dithering = false;
            return cam;
        }

        private static float[] FrameToFloats(NativeRenderBackend.Frame f)
        {
            var arr = new float[f.PixelCount * 3];
            for (int i = 0; i < f.PixelCount; i++) { Color c = f.Pixel(i); arr[3*i]=c.r; arr[3*i+1]=c.g; arr[3*i+2]=c.b; }
            return arr;
        }

        private static byte[] PackFloats(float[] a) { var b = new byte[a.Length * 4]; Buffer.BlockCopy(a, 0, b, 0, b.Length); return b; }

        private static float[] MatToArray(Matrix4x4 m)
        {
            var a = new float[16];
            for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) a[4 * r + c] = m[r, c];
            return a;
        }

        private static void RunGeometry(JobSpec job, GameObject root)
        {
            var meshes = Object.FindObjectsOfType<MeshRenderer>()
                .Where(r => r.enabled && r.gameObject.activeInHierarchy && r.GetComponent<MeshFilter>() && r.GetComponent<MeshFilter>().sharedMesh)
                .OrderBy(r => PathOf(r.transform), StringComparer.Ordinal).ToArray();
            var skinned = Object.FindObjectsOfType<SkinnedMeshRenderer>()
                .Where(r => r.enabled && r.gameObject.activeInHierarchy && r.sharedMesh)
                .OrderBy(r => PathOf(r.transform), StringComparer.Ordinal).ToArray();

            int triCount = 0;
            using (var raw = new BinaryWriter(File.Create(Path.Combine(job.out_dir, "triangles.f32"))))
            {
                foreach (var r in meshes)
                {
                    if (r.bounds.size.magnitude > 45f) continue;
                    var mf = r.GetComponent<MeshFilter>();
                    var verts = mf.sharedMesh.vertices;
                    var worldV = new Vector3[verts.Length];
                    for (int i = 0; i < verts.Length; i++) worldV[i] = mf.transform.TransformPoint(verts[i]);
                    var idx = mf.sharedMesh.triangles;
                    for (int i = 0; i < idx.Length; i++) { var v = worldV[idx[i]]; raw.Write(v.x); raw.Write(v.y); raw.Write(v.z); }
                    triCount += idx.Length / 3;
                }
                var baked = new Mesh();
                foreach (var smr in skinned)
                {
                    smr.BakeMesh(baked, true);
                    var verts = baked.vertices;
                    var worldV = new Vector3[verts.Length];
                    for (int i = 0; i < verts.Length; i++) worldV[i] = smr.transform.TransformPoint(verts[i]);
                    var idx = baked.triangles;
                    for (int i = 0; i < idx.Length; i++) { var v = worldV[idx[i]]; raw.Write(v.x); raw.Write(v.y); raw.Write(v.z); }
                    triCount += idx.Length / 3;
                }
                Object.DestroyImmediate(baked);
            }

            for (int ci = 0; ci < job.cams.Length; ci++)
            {
                var c = MakeCam(root, job.cams[ci], job.width, job.height);
                var meta = new CamMeta { near = c.nearClipPlane, far = c.farClipPlane, fov = c.fieldOfView,
                    world = MatToArray(c.worldToCameraMatrix.inverse), projection = MatToArray(c.projectionMatrix), triangles = triCount };
                File.WriteAllText(Path.Combine(job.out_dir, $"meta_{job.cams[ci].name}.json"), JsonUtility.ToJson(meta, true));
            }
        }

        private static void RunBasis(JobSpec job, GameObject root, Light[] authored)
        {
            foreach (var l in authored) l.enabled = false;
            var goP = new GameObject("BasisProbeLight"); goP.transform.SetParent(root.transform);
            var probe = goP.AddComponent<Light>();
            probe.shadows = LightShadows.None; probe.color = Color.white; probe.enabled = false;

            int nCam = job.cams.Length, nPerView = job.samples.Length / nCam;
            var cams = job.cams.Select(c => MakeCam(root, c, job.width, job.height)).ToArray();
            var backends = cams.Select(c => new NativeRenderBackend(c, job.width, job.height)).ToArray();
            try
            {
                for (int ci = 0; ci < nCam; ci++)
                {
                    var be = backends[ci];
                    var ids = new int[nPerView]; Array.Copy(job.samples, ci * nPerView, ids, 0, nPerView);
                    be.Capture(0);
                    using var bw = new BinaryWriter(File.Create(Path.Combine(job.out_dir, $"basis_{job.cams[ci].name}.f32")));
                    void WriteSampled()
                    {
                        var f = be.Capture(0);
                        for (int s = 0; s < nPerView; s++) { Color c = f.Pixel(ids[s]); bw.Write(c.r); bw.Write(c.g); bw.Write(c.b); }
                    }
                    probe.enabled = false; WriteSampled();
                    probe.enabled = true; probe.type = LightType.Directional; probe.intensity = 1.0f;
                    foreach (var d in job.probe_dirs) { probe.transform.rotation = Quaternion.LookRotation(-d); WriteSampled(); }
                    probe.type = LightType.Point; probe.intensity = job.probe_power; probe.range = job.probe_range;
                    foreach (var p in job.probe_pos) { probe.transform.position = p; WriteSampled(); }
                    probe.enabled = false;
                }
            }
            finally { foreach (var be in backends) be.Dispose(); }
        }

        private static void ApplySpec(Light l, LightSpec s, bool hardShadows)
        {
            l.enabled = true; l.type = s.is_spot ? LightType.Spot : LightType.Point; l.transform.position = s.pos;
            var dv = s.dir.sqrMagnitude > 1e-6f ? s.dir.normalized : Vector3.down;
            if (s.is_spot) { l.transform.rotation = Quaternion.LookRotation(dv); l.spotAngle = Mathf.Clamp(s.outer, 10f, 160f); l.innerSpotAngle = Mathf.Clamp(s.inner, 2f, l.spotAngle - 0.5f); }
            l.range = Mathf.Clamp(s.range, 0.5f, 40f);
            float inten = Mathf.Max(1e-6f, s.rgb.x, s.rgb.y, s.rgb.z);
            l.intensity = inten;
            l.color = (new Color(Mathf.Max(0f, s.rgb.x) / inten, Mathf.Max(0f, s.rgb.y) / inten, Mathf.Max(0f, s.rgb.z) / inten, 1f)).gamma;
            l.shadows = hardShadows ? LightShadows.Hard : LightShadows.None;
        }

        private static void RunRender(JobSpec job, GameObject root, Light[] authored)
        {
            if (!job.use_authored)
            {
                foreach (var l in authored) l.enabled = false;
                if (job.rig != null) for (int i = 0; i < job.rig.Length; i++)
                {
                    var go = new GameObject("E44Light_" + i); go.transform.SetParent(root.transform);
                    ApplySpec(go.AddComponent<Light>(), job.rig[i], job.hard_shadows);
                }
            }
            var cams = job.cams.Select(c => MakeCam(root, c, job.width, job.height)).ToArray();
            var backends = cams.Select(c => new NativeRenderBackend(c, job.width, job.height)).ToArray();
            try
            {
                var all = new List<float>();
                for (int i = 0; i < cams.Length; i++)
                {
                    backends[i].Capture(0); // refresh StarRail CRPColorPyramid/SSR steady state
                    all.AddRange(FrameToFloats(backends[i].Capture(0)));
                }
                File.WriteAllBytes(Path.Combine(job.out_dir, "full.rgb"), PackFloats(all.ToArray()));
            }
            finally { foreach (var be in backends) be.Dispose(); }
        }

        private static void RunLiveEval(JobSpec job, GameObject root, Light[] authored)
        {
            foreach (var l in authored) l.enabled = false;
            int maxLights = 24;
            var pool = new Light[maxLights];
            for (int i = 0; i < maxLights; i++)
            {
                var go = new GameObject("LiveLight_" + i); go.transform.SetParent(root.transform);
                pool[i] = go.AddComponent<Light>(); pool[i].enabled = false;
            }
            int nCam = job.cams.Length, nPerView = job.samples.Length / nCam, chCount = job.samples.Length * 3;
            int headerBytes = 2048, totalBytes = headerBytes + chCount * 4;
            var cams = job.cams.Select(c => MakeCam(root, c, job.width, job.height)).ToArray();
            var backends = cams.Select(c => new NativeRenderBackend(c, job.width, job.height)).ToArray();

            var path = Path.Combine(job.out_dir, "eval.bin");
            using (var fs = new FileStream(path, FileMode.Create, FileAccess.ReadWrite, FileShare.ReadWrite)) fs.SetLength(totalBytes);
            using var map = System.IO.MemoryMappedFiles.MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, totalBytes);
            using var m = map.CreateViewAccessor();
            var buf = new float[chCount]; var timer = Stopwatch.StartNew(); int queries = 0;
            try
            {
                backends[0].Capture(0);
                m.Write(0, 1);
                while (timer.Elapsed.TotalSeconds < 600)
                {
                    int flag = m.ReadInt32(0);
                    if (flag == 3) { File.WriteAllText(Path.Combine(job.out_dir, "queries.txt"), queries.ToString()); return; }
                    if (flag != 2) { System.Threading.Thread.Sleep(1); continue; }
                    int k = m.ReadInt32(8);
                    for (int i = 0; i < maxLights; i++)
                    {
                        if (i >= k) { pool[i].enabled = false; continue; }
                        int j = 32 + i * 52;
                        ApplySpec(pool[i], new LightSpec
                        {
                            pos = new Vector3(m.ReadSingle(j), m.ReadSingle(j+4), m.ReadSingle(j+8)),
                            rgb = new Vector3(m.ReadSingle(j+12), m.ReadSingle(j+16), m.ReadSingle(j+20)),
                            range = m.ReadSingle(j+24),
                            dir = new Vector3(m.ReadSingle(j+28), m.ReadSingle(j+32), m.ReadSingle(j+36)),
                            outer = m.ReadSingle(j+40), inner = m.ReadSingle(j+44), is_spot = m.ReadSingle(j+48) > 0.5f,
                        }, job.hard_shadows);
                    }
                    m.Write(4, (1 << k) - 1);
                    int outOff = 0;
                    for (int ci = 0; ci < nCam; ci++)
                    {
                        backends[ci].Capture(0); // refresh StarRail SSR steady state
                        var f = backends[ci].Capture(0);
                        for (int s = 0; s < nPerView; s++) { Color c = f.Pixel(job.samples[ci*nPerView+s]); buf[outOff++]=c.r; buf[outOff++]=c.g; buf[outOff++]=c.b; }
                    }
                    m.WriteArray(headerBytes, buf, 0, chCount);
                    queries++; m.Write(0, 1); timer.Restart();
                }
                throw new TimeoutException("E44Mar7thBridge LiveEval timed out.");
            }
            finally { foreach (var be in backends) be.Dispose(); }
        }
    }
}
'''


@contextlib.contextmanager
def staged_mar7th_bridge():
    assert not BRIDGE_CS_PATH.exists(), f'Refusing to overwrite existing {BRIDGE_CS_PATH}'
    meta_path = Path(str(BRIDGE_CS_PATH) + '.meta')
    BRIDGE_CS_PATH.write_text(BRIDGE_CS, encoding='utf-8')
    try:
        yield
    finally:
        for p in (BRIDGE_CS_PATH, meta_path):
            if p.exists():
                p.unlink()


def run_mar7th_job(job_dict, tag, work_dir=MAR7_WORK, timeout=420):
    work_dir = Path(work_dir); work_dir.mkdir(parents=True, exist_ok=True)
    job_path = work_dir / f'job_{tag}.json'
    log_path = work_dir / f'unity_{tag}.log'
    job_path.write_text(json.dumps(job_dict, indent=2), encoding='utf-8')
    cmd = [
        str(UNITY_MAR7), '-batchmode', '-projectPath', str(PROJ_MAR7),
        '-executeMethod', 'LightingMvp.Editor.E44Mar7thBridge.Run',
        '-e44Job', str(job_path), '-logFile', str(log_path),
    ]
    r = subprocess.run(cmd, timeout=timeout)
    if r.returncode != 0:
        tail = '\n'.join(log_path.read_text(encoding='utf-8', errors='ignore').splitlines()[-40:]) if log_path.exists() else ''
        raise RuntimeError(f'Mar7thRoom Unity job {tag} failed (rc={r.returncode}):\n{tail}')


def build_embree_surfaces_and_pool(geom_dir, n_samples=10000, side=32):
    from embreex.rtcore_scene import EmbreeScene
    from embreex.mesh_construction import TriangleMesh

    triangles = np.fromfile(geom_dir / 'triangles.f32', '<f4').reshape(-1, 3, 3)
    scene = EmbreeScene()
    _mesh = TriangleMesh(scene, triangles)

    def cast(o, d):
        return scene.run(np.ascontiguousarray(o, 'f4'), np.ascontiguousarray(d, 'f4'), output=1)

    c_dirs = cube_directions(side)
    for ci, cam in enumerate(MAR7_TRAIN_CAMS):
        nm = cam['name']
        dest = geom_dir / f'surface_{nm}.npz'
        if dest.exists(): continue
        meta = json.loads((geom_dir / f'meta_{nm}.json').read_text(encoding='utf-8'))
        world = np.array(meta['world'], dtype=np.float64).reshape(4, 4)
        world[:3, 2] *= -1.0
        proj = np.array(meta['projection'], dtype=np.float64).reshape(4, 4)
        k_mat = np.array([[proj[0, 0] * WIDTH / 2.0, 0.0, WIDTH / 2.0],
                          [0.0, proj[1, 1] * HEIGHT / 2.0, HEIGHT / 2.0], [0.0, 0.0, 1.0]])
        eye = world[:3, 3]
        rays = unproject(np.ones((HEIGHT, WIDTH)), k_mat, world).reshape(-1, 3) - eye
        res = cast(np.broadcast_to(eye, rays.shape) + meta['near'] * rays, rays)
        depth = res['tfar'].astype(np.float64) + meta['near']
        valid = (res['primID'] >= 0) & (depth < meta['far'])
        pts = unproject(np.where(valid, depth, 0.0).reshape(HEIGHT, WIDTH), k_mat, world).reshape(-1, 3)
        interior = valid & (np.abs(pts[:, 0]) < 5.5) & (pts[:, 1] > -0.3) & (pts[:, 1] < 4.5) & (np.abs(pts[:, 2]) < 6.5)
        normal = res['Ng'].astype(np.float64)
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
        normal[(normal * rays).sum(1) > 0] *= -1.0
        patch = depth ** 2 / (k_mat[0, 0] * k_mat[1, 1] * np.maximum(1e-3, np.abs((rays * normal).sum(1))))
        vis = np.flatnonzero(interior); area = patch[vis].sum()
        gen = np.random.default_rng([44, 7, ci])
        ids_cand = gen.choice(vis, size=min(n_samples * 3, len(vis)), replace=False, p=patch[vis] / area)
        idx = ids_cand[eliminate(pts[ids_cand], n_samples, area)]

        cubes = np.empty((n_samples, len(c_dirs)), dtype=np.float32)
        for begin in range(0, n_samples, 64):
            ii = idx[begin:begin + 64]
            o = pts[ii] + 0.004 * normal[ii]
            hits = cast(np.repeat(o, len(c_dirs), axis=0), np.tile(c_dirs, (len(ii), 1)))
            z = hits['tfar'].copy(); z[hits['primID'] < 0] = np.inf
            cubes[begin:begin + len(ii)] = np.maximum(z.reshape(-1, len(c_dirs)), 1e-5)
        np.savez(dest, x=pts.astype(np.float32), eye=eye.astype(np.float32),
                 normal=normal.astype(np.float32), depth=depth.astype(np.float32), ids=idx.astype(np.int64), cubes=cubes)

    pool_path = geom_dir / 'pool_256.npy'
    if not pool_path.exists():
        lo, hi = np.array(MAR7_BOUNDS[0], dtype=np.float32), np.array(MAR7_BOUNDS[1], dtype=np.float32)
        gen = np.random.default_rng(4407)
        probe_dirs = np.array([[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                               if not (dx == 0 and dy == 0 and dz == 0)], dtype=np.float32)
        probe_dirs /= np.linalg.norm(probe_dirs, axis=1, keepdims=True)
        cands = gen.uniform(lo, hi, size=(3000, 3)).astype(np.float32)
        hits = cast(np.repeat(cands, len(probe_dirs), axis=0), np.tile(probe_dirs, (len(cands), 1)))
        d_min = np.where(hits['primID'] >= 0, hits['tfar'], 99.0).reshape(len(cands), len(probe_dirs)).min(axis=1)
        free = cands[d_min >= 0.25]
        sel = [0]
        for _ in range(255):
            dm = np.linalg.norm(free[:, None, :] - free[sel][None, :, :], axis=-1).min(axis=1)
            sel.append(int(np.argmax(dm)))
        np.save(pool_path, free[sel].astype(np.float32))


def make_mar7_spec(l):
    p, c, d = l['pos'], l['rgb'], l.get('dir', [0.0, -1.0, 0.0])
    return dict(
        pos={'x': float(p[0]), 'y': float(p[1]), 'z': float(p[2])},
        rgb={'x': float(c[0]), 'y': float(c[1]), 'z': float(c[2])},
        dir={'x': float(d[0]), 'y': float(d[1]), 'z': float(d[2])},
        range=float(l['range']), outer=float(l.get('outer', 60.0)),
        inner=float(l.get('inner', 30.0)), is_spot=bool(l.get('is_spot', False)),
    )


def prepare_mar7th_all(work_dir=MAR7_WORK):
    work_dir = Path(work_dir)
    geom_dir, basis_dir, gt_dir = work_dir / 'geom', work_dir / 'basis', work_dir / 'gt'
    for d in (geom_dir, basis_dir, gt_dir): d.mkdir(parents=True, exist_ok=True)

    if not (geom_dir / 'triangles.f32').exists():
        with staged_mar7th_bridge():
            run_mar7th_job(dict(mode='geometry', out_dir=str(geom_dir), width=WIDTH, height=HEIGHT, cams=MAR7_TRAIN_CAMS), 'geom', work_dir)
    build_embree_surfaces_and_pool(geom_dir)

    surf_list = [np.load(geom_dir / f'surface_{c["name"]}.npz') for c in MAR7_TRAIN_CAMS]
    all_pts = np.concatenate([s['x'][s['ids']] for s in surf_list], axis=0)
    w_dir, loc, rad, dist = basis(all_pts, 256)
    samples_concat = np.concatenate([s['ids'] for s in surf_list]).astype(int).tolist()

    if not all((basis_dir / f'basis_{c["name"]}.f32').exists() for c in MAR7_TRAIN_CAMS):
        with staged_mar7th_bridge():
            run_mar7th_job(dict(
                mode='basis', out_dir=str(basis_dir), width=WIDTH, height=HEIGHT,
                cams=MAR7_TRAIN_CAMS, samples=samples_concat,
                probe_dirs=[{'x': float(a), 'y': float(b), 'z': float(c)} for a, b, c in w_dir],
                probe_pos=[{'x': float(a), 'y': float(b), 'z': float(c)} for a, b, c in loc],
                probe_power=float(dist * dist), probe_range=float(rad),
            ), 'basis', work_dir, timeout=600)

    proxy_path = work_dir / 'matfree-mar7th-crp.pt'
    if not proxy_path.exists():
        xs, wos, darks, cubes, ids_list, params_list = [], [], [], [], [], []
        for ci, cam in enumerate(MAR7_TRAIN_CAMS):
            s = surf_list[ci]; ids = s['ids'].astype(np.int64); ids_list.append(ids)
            pts = s['x'][ids]; x = torch.as_tensor(pts, dtype=torch.float32)
            ng = unit(torch.as_tensor(s['normal'][ids], dtype=torch.float32))
            wo = unit(torch.as_tensor(s['eye'], dtype=torch.float32)[None, :] - x)
            cube = torch.as_tensor(s['cubes'], dtype=torch.float32)
            b_rgb = torch.as_tensor(np.fromfile(basis_dir / f'basis_{cam["name"]}.f32', '<f4').reshape(513, 10000, 3).copy(), dtype=torch.float32)
            dark = b_rgb[0]
            d_loc = torch.as_tensor(loc, dtype=torch.float32)[None, :, :] - x[:, None, :]
            a_loc = attenuation(d_loc.square().sum(-1), rad, 1.0, urp=True)
            val_loc = ((b_rgb[257:].transpose(0, 1) - dark[:, None, :]) / (a_loc[..., None] * (dist * dist))).clamp_min(0.0)
            om_dir = torch.as_tensor(w_dir, dtype=torch.float32)[None].expand(10000, -1, -1)
            val_dir = (b_rgb[1:257].transpose(0, 1) - dark[:, None, :]).clamp_min(0.0)
            pdict = fit_per_pixel_matfree(torch.cat([unit(d_loc), om_dir], 1), torch.cat([val_loc, val_dir], 1), ng, wo, refine_steps=35)
            xs.append(x); wos.append(wo); darks.append(dark); cubes.append(cube); params_list.append(pdict)
        save_d = dict(x=torch.cat(xs), wo=torch.cat(wos), dark=torch.cat(darks), cube=torch.cat(cubes), ids_list=ids_list)
        for k in params_list[0].keys(): save_d[k] = torch.cat([p[k] for p in params_list], dim=0)
        torch.save(save_d, proxy_path)

    pool = np.load(geom_dir / 'pool_256.npy')
    d_save = torch.load(proxy_path, weights_only=False)
    pts_x, ns_x = d_save['x'], d_save['ns']

    gen = np.random.default_rng(4477)
    sel_idx = [int(gen.integers(0, len(pool)))]
    for _ in range(7):
        dm = np.linalg.norm(pool[:, None, :] - pool[sel_idx][None, :, :], axis=-1).min(axis=1)
        sel_idx.append(int(gen.choice(np.argsort(-dm)[:12])))
    p8 = pool[sel_idx]

    def aim_at_room_surface(p_xyz, seed_i):
        delta = torch.tensor(p_xyz, dtype=torch.float32)[None, :] - pts_x
        dist_v = delta.norm(dim=-1)
        ndotl = (ns_x * (delta / dist_v.clamp_min(1e-6)[:, None])).sum(dim=-1)
        good = torch.nonzero((ndotl > 0.45) & (dist_v > 1.8) & (dist_v < 4.2) & (pts_x[:, 1] < 1.8)).squeeze(-1).numpy()
        d = pts_x[int(np.random.default_rng(seed_i).choice(good))].numpy() - np.asarray(p_xyz, dtype=np.float32)
        return (d / max(float(np.linalg.norm(d)), 1e-8)).tolist()

    m1_lights = [
        dict(pos=p8[0].tolist(), rgb=[3.60, 1.85, 2.35], range=6.5, is_spot=False, dir=[0, -1, 0], outer=60.0, inner=30.0),
        dict(pos=p8[1].tolist(), rgb=[1.65, 2.65, 3.40], range=7.2, is_spot=False, dir=[0, -1, 0], outer=60.0, inner=30.0),
        dict(pos=p8[2].tolist(), rgb=[3.20, 2.85, 2.05], range=8.0, is_spot=False, dir=[0, -1, 0], outer=60.0, inner=30.0),
        dict(pos=p8[3].tolist(), rgb=[2.35, 1.75, 2.95], range=5.8, is_spot=False, dir=[0, -1, 0], outer=60.0, inner=30.0),
        dict(pos=p8[4].tolist(), rgb=[3.10, 2.15, 1.35], range=6.0, is_spot=False, dir=[0, -1, 0], outer=60.0, inner=30.0),
        dict(pos=p8[5].tolist(), rgb=[6.50, 1.35, 2.90], range=7.0, is_spot=True, dir=aim_at_room_surface(p8[5], 701), outer=64.0, inner=30.0),
        dict(pos=p8[6].tolist(), rgb=[2.20, 4.50, 6.20], range=7.5, is_spot=True, dir=aim_at_room_surface(p8[6], 702), outer=58.0, inner=28.0),
        dict(pos=p8[7].tolist(), rgb=[5.80, 4.60, 2.10], range=6.8, is_spot=True, dir=aim_at_room_surface(p8[7], 703), outer=62.0, inner=30.0),
    ]
    (work_dir / 'mar7th_benchmarks.json').write_text(json.dumps({
        'mar7th-mixed-gt-k8': dict(use_authored=False, hard_shadows=False, lights=m1_lights),
        'mar7th-authored-real': dict(use_authored=True, hard_shadows=False, lights=None),
    }, indent=2), encoding='utf-8')

    with staged_mar7th_bridge():
        for bname, use_auth, h_sh, rig_l in [
            ('mar7th-mixed-gt-k8', False, False, [make_mar7_spec(l) for l in m1_lights]),
            ('mar7th-authored-real', True, False, []),
        ]:
            bdir = gt_dir / bname; bdir.mkdir(parents=True, exist_ok=True)
            if not (bdir / 'full.rgb').exists():
                run_mar7th_job(dict(mode='render', out_dir=str(bdir), width=WIDTH, height=HEIGHT,
                                    use_authored=use_auth, hard_shadows=h_sh, cams=MAR7_CAMS, rig=rig_l), f'gt_{bname}', work_dir)
                raw5 = np.fromfile(bdir / 'full.rgb', '<f4').reshape(5, N_PIX, 3)
                disp3 = display(torch.from_numpy(raw5[:3].copy())).numpy().astype('<f4')
                (bdir / 'disp3.rgb').write_bytes(disp3.tobytes())


if __name__ == '__main__':
    prepare_mar7th_all()
