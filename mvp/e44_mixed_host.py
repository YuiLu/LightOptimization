"""E44-O Mixed Point + Spot + Optional Global Ambient Host & Benchmarks.

Extends E43 cleanly on the disposable preflight-project (staged overlay, zero repo mutations):
  1. Adds `x_has_ambient` + `x_ambient` (linear RGB) support in E32Task with `DynamicGI.UpdateEnvironment()`
     and adds `SampleSH(n) * albedo` to `StylizedPointResponse.shader` so flat Global Ambient works identically
     on URP/Lit (Material A/C) and real Forward+ Stylized (Material S).
  2. Adds `e44amb` probe (amb=0, amb=1, amb=target; lights=off) to measure exact 100% Material-Free
     per-pixel ambient sensitivity g_amb(x) = frame(amb=1) - frame(amb=0) and verify linearity.
  3. Adds `e44eval` Live Native Residual Oracle supporting variable K <= 24 Mixed Point + Spot lights
     (13 floats/lamp) and optional live Global Ambient RGB.
  4. Renders 2 realistic Mixed Point+Spot+Ambient GT benchmarks on BK_AlchemistHouse:
       - alchemist-mixed-spot-k8-A      (Material A PBR, 4 Point + 4 Spot, RGB, var range, Global Ambient)
       - alchemist-mixed-stylized-k10-S (Material S real Forward+ Stylized, 6 Point + 4 Spot, Mar7th RGB, Ambient)
"""
import csv
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch

ROOT_MVP = Path(__file__).resolve().parent
if str(ROOT_MVP) not in sys.path:
    sys.path.insert(0, str(ROOT_MVP))

from blackbox_e38_o_x_host import EXP
from e38_autolight_proxy import display
from e40_base import H, ROOT, T
from e40_solve import P, host, overlay as e40_overlay, staged
from e42_proxy import MultiViewMatFreeProxy, N_PIX, VIEWS, W39
from e43_host import E43_WORK, STYLIZED_MAT_CS, STYLIZED_SHADER_KEY

E44_WORK = Path(os.environ.get('E44_WORK', str(ROOT / 'tmp/e44-o/alchemist')))
PROXY_CACHE_DIR = Path(os.environ.get('E42_PROXY_CACHE', str(ROOT / 'tmp/e42-o/proxy_cache')))

STYLIZED_AMB_HLSL = r'''Shader "LightingMvp/Stylized Point Response"
{
    Properties
    {
        _BaseColor("Base Color", Color) = (0.8, 0.8, 0.8, 1)
        _BaseMap("Base Map", 2D) = "white" {}
        [HideInInspector] _Cull("Cull", Float) = 2
        [HideInInspector] _Cutoff("Cutoff", Range(0,1)) = 0.5
    }
    SubShader
    {
        Tags { "RenderPipeline"="UniversalPipeline" "RenderType"="Opaque" }
        Pass
        {
            Name "StylizedForward"
            Tags { "LightMode"="UniversalForward" }
            Cull [_Cull]
            HLSLPROGRAM
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE _MAIN_LIGHT_SHADOWS_SCREEN
            #pragma multi_compile _ _ADDITIONAL_LIGHTS_VERTEX _ADDITIONAL_LIGHTS
            #pragma multi_compile_fragment _ _ADDITIONAL_LIGHT_SHADOWS
            #pragma multi_compile _ _FORWARD_PLUS
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"

            TEXTURE2D(_BaseMap);
            SAMPLER(sampler_BaseMap);

            CBUFFER_START(UnityPerMaterial)
                float4 _BaseColor;
                float4 _BaseMap_ST;
            CBUFFER_END

            struct Attributes { float4 positionOS : POSITION; float3 normalOS : NORMAL; float2 uv : TEXCOORD0; };
            struct Varyings { float4 positionCS : SV_POSITION; float3 positionWS : TEXCOORD0; float3 normalWS : TEXCOORD1; float2 uv : TEXCOORD2; };

            Varyings Vert(Attributes input)
            {
                VertexPositionInputs p = GetVertexPositionInputs(input.positionOS.xyz);
                Varyings o;
                o.positionCS = p.positionCS;
                o.positionWS = p.positionWS;
                o.normalWS = TransformObjectToWorldNormal(input.normalOS);
                o.uv = TRANSFORM_TEX(input.uv, _BaseMap);
                return o;
            }

            float3 EvalStylizedLight(Light light, float3 n, float3 v, float3 albedo)
            {
                float ndl = saturate(dot(n, light.direction));
                float ramp = (0.28 * step(0.18, ndl) + 0.38 * step(0.48, ndl) + 0.48 * step(0.76, ndl));
                float rim = step(0.45, 1.0 - saturate(dot(n, v))) * step(0.40, ndl);
                return light.color * light.distanceAttenuation * light.shadowAttenuation
                    * (albedo * (ramp + 0.15 * ndl) + float3(0.09, 0.21, 0.39) * rim);
            }

            float4 Frag(Varyings input) : SV_Target
            {
                float3 n = normalize(input.normalWS);
                float3 v = GetWorldSpaceNormalizeViewDir(input.positionWS);
                float3 albedo = SAMPLE_TEXTURE2D(_BaseMap, sampler_BaseMap, input.uv).rgb * _BaseColor.rgb;
                float3 amb = max(SampleSH(n), 0.0);
                float3 rgb = (0.006 + amb) * albedo;

                Light mainLight = GetMainLight();
                rgb += EvalStylizedLight(mainLight, n, v, albedo);

                InputData inputData = (InputData)0;
                inputData.positionWS = input.positionWS;
                inputData.normalizedScreenSpaceUV = GetNormalizedScreenSpaceUV(input.positionCS);
                uint pixelLightCount = GetAdditionalLightsCount();
                LIGHT_LOOP_BEGIN(pixelLightCount)
                    Light light = GetAdditionalLight(lightIndex, input.positionWS, half4(1, 1, 1, 1));
                    rgb += EvalStylizedLight(light, n, v, albedo);
                LIGHT_LOOP_END

                return float4(rgb, 1.0);
            }
            ENDHLSL
        }
        UsePass "Universal Render Pipeline/Lit/ShadowCaster"
    }
}
'''

E44_CS = r'''
            private static void SetFlatAmbient(Vector3 linearRgb)
            {
                RenderSettings.ambientMode = AmbientMode.Flat;
                RenderSettings.ambientLight = (new Color(Mathf.Max(0f, linearRgb.x), Mathf.Max(0f, linearRgb.y), Mathf.Max(0f, linearRgb.z), 1f)).gamma;
                RenderSettings.reflectionIntensity = 0f;
                DynamicGI.UpdateEnvironment();
            }

            private static void E44AmbProbe(Snapshot scene, E32Task t, string dir)
            {
                SetFlatAmbient(Vector3.zero);
                var d0 = scene.Capture(Array.Empty<Lamp>(), LightShadows.None);
                File.WriteAllBytes(Path.Combine(dir, "dark_zero.rgb"), Pack(d0));

                SetFlatAmbient(Vector3.one);
                var d1 = scene.Capture(Array.Empty<Lamp>(), LightShadows.None);
                File.WriteAllBytes(Path.Combine(dir, "amb_white.rgb"), Pack(d1));

                if (t.x_has_ambient) {
                    SetFlatAmbient(t.x_ambient);
                    var dt = scene.Capture(Array.Empty<Lamp>(), LightShadows.None);
                    File.WriteAllBytes(Path.Combine(dir, "amb_target.rgb"), Pack(dt));
                }
            }

            private static void E44MixedEval(Snapshot scene, E32Task t, string dir)
            {
                int chCount = t.x_samples.Length * 3;
                int headerBytes = 2048;
                int totalBytes = headerBytes + chCount * 4;
                var path = Path.Combine(dir, "eval.bin");
                using (var stream = new FileStream(path, FileMode.Create, FileAccess.ReadWrite, FileShare.ReadWrite))
                    stream.SetLength(totalBytes);
                using var map = System.IO.MemoryMappedFiles.MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, totalBytes);
                using var m = map.CreateViewAccessor();
                var timer = Stopwatch.StartNew();
                var buf = new float[chCount];
                int queries = 0;

                if (t.x_has_ambient) SetFlatAmbient(t.x_ambient);
                scene.Capture(Array.Empty<Lamp>(), LightShadows.Hard);
                scene.Capture(Array.Empty<Lamp>(), LightShadows.Hard);
                m.Write(0, 1);

                while (timer.Elapsed.TotalSeconds < 600) {
                    int flag = m.ReadInt32(0);
                    if (flag == 3) { File.WriteAllText(Path.Combine(dir, "queries.txt"), queries.ToString()); return; }
                    if (flag != 2) { System.Threading.Thread.Sleep(1); continue; }

                    int k = m.ReadInt32(8);
                    int ambOn = m.ReadInt32(12);
                    if (k < 1 || k > scene.Lights.Length) throw new InvalidDataException("Bad E44 k=" + k);
                    if (ambOn != 0) {
                        SetFlatAmbient(new Vector3(m.ReadSingle(16), m.ReadSingle(20), m.ReadSingle(24)));
                    }

                    int mask = 0;
                    var rig = new Lamp[k];
                    for (int i = 0; i < k; i++) {
                        int j = 32 + i * 52;
                        var p = new Vector3(m.ReadSingle(j), m.ReadSingle(j + 4), m.ReadSingle(j + 8));
                        float r = Mathf.Max(0f, m.ReadSingle(j + 12));
                        float g = Mathf.Max(0f, m.ReadSingle(j + 16));
                        float b = Mathf.Max(0f, m.ReadSingle(j + 20));
                        float rng = Mathf.Clamp(m.ReadSingle(j + 24), 1.0f, 30.0f);
                        var dvec = new Vector3(m.ReadSingle(j + 28), m.ReadSingle(j + 32), m.ReadSingle(j + 36));
                        if (dvec.sqrMagnitude < 1e-6f) dvec = Vector3.down; else dvec.Normalize();
                        float outer = Mathf.Clamp(m.ReadSingle(j + 40), 10f, 160f);
                        float inner = Mathf.Clamp(m.ReadSingle(j + 44), 2f, outer - 0.5f);
                        bool isSpot = m.ReadSingle(j + 48) > 0.5f;

                        float inten = Mathf.Max(1e-6f, r, g, b);
                        rig[i] = new Lamp { p = p, intensity = inten };
                        var l = scene.Lights[i];
                        l.type = isSpot ? LightType.Spot : LightType.Point;
                        l.range = rng;
                        l.color = (new Color(r / inten, g / inten, b / inten, 1f)).gamma;
                        if (isSpot) {
                            l.transform.rotation = Quaternion.LookRotation(dvec);
                            l.spotAngle = outer;
                            l.innerSpotAngle = inner;
                        }
                        if (scene.Free(p)) mask |= 1 << i;
                    }
                    m.Write(4, mask);
                    int fullMask = (1 << k) - 1;
                    if (mask == fullMask) {
                        var raw = scene.Capture(rig, LightShadows.Hard);
                        for (int s = 0; s < t.x_samples.Length; s++) {
                            int pix = t.x_samples[s];
                            buf[3 * s]     = raw[3 * pix];
                            buf[3 * s + 1] = raw[3 * pix + 1];
                            buf[3 * s + 2] = raw[3 * pix + 2];
                        }
                        m.WriteArray(headerBytes, buf, 0, chCount);
                        queries++;
                    }
                    m.Write(0, 1);
                    timer.Restart();
                }
                throw new TimeoutException("E44MixedEval client timed out.");
            }
'''


def e44_overlay():
    src = e40_overlay()
    code = src[EXP].decode()

    fld = 'public bool x_edits;'
    assert code.count(fld) == 1
    code = code.replace(fld, fld + '\n                public bool x_has_ambient;\n                public Vector3 x_ambient;')

    a_mat = 'if (variant == "A") return 0;'
    assert code.count(a_mat) == 1
    code = code.replace(a_mat, a_mat + '\n' + STYLIZED_MAT_CS)

    hook_amb = 'XMaterials(task.x_material,transientMaterials); XObjects(task);'
    assert code.count(hook_amb) == 1
    code = code.replace(hook_amb, hook_amb + ' if (task.x_has_ambient) SetFlatAmbient(task.x_ambient);')

    a1 = 'case "physics39": E39Physics(scene,dir); break;'
    assert code.count(a1) == 1
    code = code.replace(a1, a1
                        + '\n                                case "e44amb": E44AmbProbe(scene,task,dir); break;'
                        + '\n                                case "e44eval": E44MixedEval(scene,task,dir); break;')
    a2 = 'private static void E39Physics('
    assert code.count(a2) == 1
    code = code.replace(a2, E44_CS + '\n            ' + a2)

    src[EXP] = code.encode()
    src[STYLIZED_SHADER_KEY] = STYLIZED_AMB_HLSL.encode()
    return src


def make_mixed_x_rig(lights_list):
    out = []
    for l in lights_list:
        p = l['pos']; c = l['rgb']; d = l.get('dir', [0.0, -1.0, 0.0])
        out.append(dict(
            position={'x': float(p[0]), 'y': float(p[1]), 'z': float(p[2])},
            rgb={'x': float(c[0]), 'y': float(c[1]), 'z': float(c[2])},
            direction={'x': float(d[0]), 'y': float(d[1]), 'z': float(d[2])},
            range=float(l['range']),
            outer=float(l.get('outer', 60.0)),
            inner=float(l.get('inner', 30.0)),
            spot=bool(l.get('is_spot', False)),
        ))
    return out


def pick_visible_spot_dir(proxy, p_xyz, rng_gen, min_dist=1.8, max_dist=5.0):
    p_t = torch.tensor(p_xyz, dtype=torch.float32)[None, :]
    delta = p_t - proxy.x
    dist = delta.norm(dim=-1)
    om = delta / dist.clamp_min(1e-6)[:, None]
    with torch.no_grad():
        vis = proxy.vis(om[:, None, :], dist[:, None], sigma_deg=2.0, tau_r=0.02)[:, 0]
        ndotl = (proxy.ns * om).sum(dim=-1)
    good = torch.nonzero((vis > 0.85) & (ndotl > 0.35) & (dist > min_dist) & (dist < max_dist)).squeeze(-1).numpy()
    if len(good) == 0:
        good = torch.nonzero((vis > 0.5) & (dist > 1.0)).squeeze(-1).numpy()
    choice = int(rng_gen.choice(good))
    target_pt = proxy.x[choice].numpy()
    d = target_pt - np.asarray(p_xyz, dtype=np.float32)
    d = d / max(float(np.linalg.norm(d)), 1e-8)
    return d.tolist()


def build_mixed_benchmarks(cache_dir=PROXY_CACHE_DIR):
    with (ROOT / 'tmp/e40-o/pool/alchemist/stream.csv').open() as f:
        pool = np.array([[float(r['x']), float(r['y']), float(r['z'])] for r in csv.DictReader(f)], dtype=np.float32)

    pf_a = MultiViewMatFreeProxy('alchemist', 'A', cache_dir=cache_dir)

    def farthest_sample(k, seed):
        gen = np.random.default_rng(seed)
        idx = [int(gen.integers(0, len(pool)))]
        for _ in range(k - 1):
            d = np.linalg.norm(pool[:, None, :] - pool[idx][None, :, :], axis=-1).min(axis=1)
            cands = np.argsort(-d)[:15]
            idx.append(int(gen.choice(cands)))
        return pool[idx], gen

    pts8, gen8 = farthest_sample(8, seed=4401)
    specs8 = [
        dict(is_spot=False, rgb=[2.20, 1.35, 0.58], range=5.8),
        dict(is_spot=False, rgb=[0.75, 1.05, 1.65], range=8.0),
        dict(is_spot=False, rgb=[1.95, 1.72, 1.25], range=7.2),
        dict(is_spot=False, rgb=[0.55, 1.65, 0.90], range=4.8),
        dict(is_spot=True,  rgb=[3.40, 2.55, 1.50], range=6.8, outer=52.0, inner=26.0),
        dict(is_spot=True,  rgb=[1.65, 2.35, 3.20], range=7.5, outer=46.0, inner=22.0),
        dict(is_spot=True,  rgb=[3.20, 1.45, 1.95], range=6.2, outer=62.0, inner=30.0),
        dict(is_spot=True,  rgb=[2.90, 2.75, 2.30], range=7.0, outer=42.0, inner=18.0),
    ]
    rig8 = []
    for i, sp in enumerate(specs8):
        item = dict(pos=pts8[i].tolist(), rgb=sp['rgb'], range=sp['range'], is_spot=sp['is_spot'])
        if sp['is_spot']:
            item['dir'] = pick_visible_spot_dir(pf_a, pts8[i], gen8)
            item['outer'] = sp['outer']; item['inner'] = sp['inner']
        else:
            item['dir'] = [0.0, -1.0, 0.0]; item['outer'] = 60.0; item['inner'] = 30.0
        rig8.append(item)

    pts10, gen10 = farthest_sample(10, seed=4402)
    specs10 = [
        dict(is_spot=False, rgb=[2.10, 1.45, 1.75], range=5.8),
        dict(is_spot=False, rgb=[1.25, 1.80, 2.20], range=7.0),
        dict(is_spot=False, rgb=[2.30, 2.05, 1.35], range=7.5),
        dict(is_spot=False, rgb=[1.45, 1.15, 1.85], range=5.5),
        dict(is_spot=False, rgb=[1.85, 1.75, 1.55], range=8.0),
        dict(is_spot=False, rgb=[0.65, 1.55, 1.30], range=5.0),
        dict(is_spot=True,  rgb=[3.50, 1.95, 2.40], range=6.8, outer=54.0, inner=26.0),
        dict(is_spot=True,  rgb=[1.75, 2.55, 3.30], range=7.2, outer=48.0, inner=22.0),
        dict(is_spot=True,  rgb=[3.40, 2.80, 1.40], range=6.5, outer=58.0, inner=28.0),
        dict(is_spot=True,  rgb=[3.20, 0.65, 1.55], range=5.8, outer=46.0, inner=20.0),
    ]
    rig10 = []
    for i, sp in enumerate(specs10):
        item = dict(pos=pts10[i].tolist(), rgb=sp['rgb'], range=sp['range'], is_spot=sp['is_spot'])
        if sp['is_spot']:
            item['dir'] = pick_visible_spot_dir(pf_a, pts10[i], gen10)
            item['outer'] = sp['outer']; item['inner'] = sp['inner']
        else:
            item['dir'] = [0.0, -1.0, 0.0]; item['outer'] = 60.0; item['inner'] = 30.0
        rig10.append(item)

    return {
        'alchemist-mixed-spot-k8-A': dict(scene='alchemist', mat='A', ambient=[0.055, 0.075, 0.130], lights=rig8),
        'alchemist-mixed-stylized-k10-S': dict(scene='alchemist', mat='S', ambient=[0.065, 0.055, 0.115], lights=rig10),
    }


def prepare_e44(work_dir=E44_WORK, cache_dir=PROXY_CACHE_DIR):
    os.chdir(ROOT)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    benchmarks = build_mixed_benchmarks(cache_dir=cache_dir)
    (work_dir / 'benchmarks.json').write_text(json.dumps(benchmarks, indent=2), encoding='utf-8')
    ids_list = [np.load(W39 / f'V/geometry/alchemist-{v}/surface.npz')['ids'].astype(np.int64) for v in VIEWS]

    with staged(P, e44_overlay()):
        for mat_c, test_amb in [('A', [0.055, 0.075, 0.130]), ('S', [0.065, 0.055, 0.115])]:
            out_pt = work_dir / f'amb-basis-alchemist-{mat_c}.pt'
            if out_pt.exists():
                continue
            t = host.cfg('alchemist', f'amb-{mat_c}', mat_c, T,
                         x_has_ambient=True, x_ambient={'x': test_amb[0], 'y': test_amb[1], 'z': test_amb[2]})
            t['k'] = 1
            host.jobs(work_dir / 'amb_probes', f'probe-{mat_c}', 'e44amb', [t])
            pdir = work_dir / 'amb_probes' / f'probe-{mat_c}' / f'amb-{mat_c}'
            f0 = np.fromfile(pdir / 'dark_zero.rgb', '<f4').reshape(3, N_PIX, 3)
            f1 = np.fromfile(pdir / 'amb_white.rgb', '<f4').reshape(3, N_PIX, 3)
            ft = np.fromfile(pdir / 'amb_target.rgb', '<f4').reshape(3, N_PIX, 3)
            d0_s = np.concatenate([f0[i, ids_list[i]] for i in range(3)], axis=0)
            d1_s = np.concatenate([f1[i, ids_list[i]] for i in range(3)], axis=0)
            dt_s = np.concatenate([ft[i, ids_list[i]] for i in range(3)], axis=0)
            g_amb = np.maximum(d1_s - d0_s, 0.0)
            pred_t = d0_s + g_amb * np.asarray(test_amb, dtype=np.float32)[None, :]
            rel_err = float(np.linalg.norm(pred_t - dt_s) / max(np.linalg.norm(dt_s), 1e-8))
            torch.save(dict(dark_zero=torch.from_numpy(d0_s.copy()), g_amb=torch.from_numpy(g_amb.copy()),
                            dark_gt_amb=torch.from_numpy(dt_s.copy()), test_amb=test_amb, linearity_rel_err=rel_err), out_pt)

        gt_root = work_dir / 'gt_renders'
        for name, cfg in benchmarks.items():
            if (work_dir / f'{name}-disp3.rgb').exists() and (gt_root / f'gt-{name}' / name / 'full.rgb').exists():
                continue
            amb = cfg['ambient']
            x_rig = make_mixed_x_rig(cfg['lights'])
            t = host.cfg('alchemist', name, cfg['mat'], T + H, x_rig=x_rig, x_edits=False,
                         x_has_ambient=True, x_ambient={'x': amb[0], 'y': amb[1], 'z': amb[2]})
            t['k'] = len(x_rig)
            host.jobs(gt_root, f'gt-{name}', 'x-render', [t])
            raw5 = np.fromfile(gt_root / f'gt-{name}' / name / 'full.rgb', '<f4').reshape(5, N_PIX, 3)
            disp3 = display(torch.from_numpy(raw5[:3].copy())).numpy().astype('<f4')
            (work_dir / f'{name}-disp3.rgb').write_bytes(disp3.tobytes())


if __name__ == '__main__':
    prepare_e44()
