"""E43-O Realistic Benchmark Host: Native Unity RGB + Variable-Range + Unknown-K + Real Stylized Toon Shader.

Staged cleanly over the disposable preflight-project (automatically restored on exit; zero repo mutations):
  1. Adds Material variant 'S' (Forward+ StylizedPointResponse.shader: hard 3-band cel + cyan Fresnel rim)
     preserving per-material _BaseMap & _BaseColor across all sharedMaterials slots on BK_AlchemistHouse.
  2. Adds live native residual oracle `e43eval` supporting variable K <= 24 RGB colored lights with variable range.
  3. Captures real native Unity `basis.f32` for `alchemist-S`, fits Material-Free proxy, and renders the 3 realistic
     GT benchmarks (strictly display-only training targets V0/T1/T2 + held-out V3/V4 + per-lamp half-edits):
       - alchemist-real-rgb-k6  (Material A, K=6 medieval warm/cool colored lights, variable range 4.2-8.5m)
       - alchemist-mar7th-k10   (Material C glossy, K=10 March-7th-style pink/cyan/gold/magenta lights, range 4.0-8.5m)
       - alchemist-stylized-k8  (Material S real Forward+ StylizedPointResponse.shader, K=8 colored lights, range 4.5-8.0m)
"""
import csv
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT_MVP = Path(__file__).resolve().parent
if str(ROOT_MVP) not in sys.path:
    sys.path.insert(0, str(ROOT_MVP))

from blackbox_e38_o_x_host import EXP
from e38_autolight_proxy import basis, display
from e40_base import H, ROOT, T
from e40_solve import P, host, overlay as e40_overlay, staged
from e42_proxy import VIEWS, W39, attenuation, fit_per_pixel_matfree, unit

E43_WORK = Path(os.environ.get('E43_WORK', str(ROOT / 'tmp/e43-o')))
STYLIZED_SHADER_KEY = 'Light/Assets/LightingMvp/Shaders/StylizedPointResponse.shader'

STYLIZED_FORWARD_PLUS_HLSL = r'''Shader "LightingMvp/Stylized Point Response"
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
                float3 rgb = 0.006 * albedo;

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

STYLIZED_MAT_CS = r'''
                if (variant == "S") {
                    var styl = Shader.Find("LightingMvp/Stylized Point Response");
                    if (!styl) throw new InvalidDataException("Missing Stylized Point Response shader");
                    var itemsS = XSurfaces();
                    int changedS = 0;
                    for (int i = 0; i < itemsS.Length; i++) {
                        var rend = itemsS[i];
                        var mats = rend.sharedMaterials;
                        bool any = false;
                        for (int j = 0; j < mats.Length; j++) {
                            var orig = mats[j];
                            if (!orig || orig.shader.name != "Universal Render Pipeline/Lit" || orig.GetFloat("_Surface") != 0) continue;
                            var m = new Material(styl);
                            if (orig.HasProperty("_BaseColor")) m.SetColor("_BaseColor", orig.GetColor("_BaseColor"));
                            if (orig.HasProperty("_BaseMap")) {
                                m.SetTexture("_BaseMap", orig.GetTexture("_BaseMap"));
                                m.SetTextureScale("_BaseMap", orig.GetTextureScale("_BaseMap"));
                                m.SetTextureOffset("_BaseMap", orig.GetTextureOffset("_BaseMap"));
                            }
                            transient.Add(m);
                            mats[j] = m;
                            any = true;
                            ++changedS;
                        }
                        if (any) rend.sharedMaterials = mats;
                    }
                    RenderSettings.ambientMode = AmbientMode.Flat;
                    RenderSettings.ambientLight = Color.black;
                    RenderSettings.reflectionIntensity = 0;
                    return changedS;
                }
'''

E43_EVAL_CS = r'''
            private static void E43RgbEval(Snapshot scene, E32Task t, string dir)
            {
                int chCount = t.x_samples.Length * 3;
                int headerBytes = 1024;
                int totalBytes = headerBytes + chCount * 4;
                var path = Path.Combine(dir, "eval.bin");
                using (var stream = new FileStream(path, FileMode.Create, FileAccess.ReadWrite, FileShare.ReadWrite))
                    stream.SetLength(totalBytes);
                using var map = System.IO.MemoryMappedFiles.MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, totalBytes);
                using var m = map.CreateViewAccessor();
                var timer = Stopwatch.StartNew();
                var buf = new float[chCount];
                int queries = 0;
                scene.Capture(Array.Empty<Lamp>(), LightShadows.Hard);
                scene.Capture(Array.Empty<Lamp>(), LightShadows.Hard);
                m.Write(0, 1);
                while (timer.Elapsed.TotalSeconds < 600) {
                    int flag = m.ReadInt32(0);
                    if (flag == 3) { File.WriteAllText(Path.Combine(dir, "queries.txt"), queries.ToString()); return; }
                    if (flag != 2) { System.Threading.Thread.Sleep(1); continue; }
                    int k = m.ReadInt32(8);
                    if (k < 1 || k > scene.Lights.Length) throw new InvalidDataException("Bad E43 k=" + k);
                    int mask = 0;
                    var rig = new Lamp[k];
                    for (int i = 0; i < k; i++) {
                        int j = 16 + i * 28;
                        var p = new Vector3(m.ReadSingle(j), m.ReadSingle(j + 4), m.ReadSingle(j + 8));
                        float r = Mathf.Max(0f, m.ReadSingle(j + 12));
                        float g = Mathf.Max(0f, m.ReadSingle(j + 16));
                        float b = Mathf.Max(0f, m.ReadSingle(j + 20));
                        float rng = Mathf.Clamp(m.ReadSingle(j + 24), 1.0f, 30.0f);
                        float inten = Mathf.Max(1e-6f, r, g, b);
                        rig[i] = new Lamp { p = p, intensity = inten };
                        var l = scene.Lights[i];
                        l.type = LightType.Point;
                        l.range = rng;
                        l.color = (new Color(r / inten, g / inten, b / inten, 1f)).gamma;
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
                throw new TimeoutException("E43RgbEval client timed out.");
            }
'''


def e43_overlay():
    src = e40_overlay()
    code = src[EXP].decode()
    a_mat = 'if (variant == "A") return 0;'
    assert code.count(a_mat) == 1
    code = code.replace(a_mat, a_mat + '\n' + STYLIZED_MAT_CS)
    a1 = 'case "physics39": E39Physics(scene,dir); break;'
    assert code.count(a1) == 1
    code = code.replace(a1, a1 + '\n                                case "e43eval": E43RgbEval(scene,task,dir); break;')
    a2 = 'private static void E39Physics('
    assert code.count(a2) == 1
    code = code.replace(a2, E43_EVAL_CS + '\n            ' + a2)
    src[EXP] = code.encode()
    src[STYLIZED_SHADER_KEY] = STYLIZED_FORWARD_PLUS_HLSL.encode()
    return src


def make_x_rig(lights_list):
    """Convert list of (x, y, z, r, g, b, range) into E38X XSource dicts."""
    return [
        dict(
            position={'x': float(x), 'y': float(y), 'z': float(z)},
            rgb={'x': float(r), 'y': float(g), 'z': float(b)},
            direction={'x': 0.0, 'y': -1.0, 'z': 0.0},
            range=float(rng), inner=30.0, outer=60.0, spot=False,
        )
        for (x, y, z, r, g, b, rng) in lights_list
    ]


def build_realistic_rigs():
    with (ROOT / 'tmp/e40-o/pool/alchemist/stream.csv').open() as f:
        pool = np.array([[float(r['x']), float(r['y']), float(r['z'])] for r in csv.DictReader(f)], dtype=np.float32)

    def farthest_sample(k, seed):
        rng = np.random.default_rng(seed)
        idx = [int(rng.integers(0, len(pool)))]
        for _ in range(k - 1):
            d = np.linalg.norm(pool[:, None, :] - pool[idx][None, :, :], axis=-1).min(axis=1)
            cands = np.argsort(-d)[:15]
            idx.append(int(rng.choice(cands)))
        return pool[idx]

    pts6 = farthest_sample(6, seed=4301)
    cols6 = [
        (2.40, 1.30, 0.50, 5.2), (1.85, 1.40, 0.78, 4.2), (0.68, 0.95, 1.55, 8.5),
        (0.45, 1.70, 0.85, 4.5), (2.15, 1.88, 1.30, 7.2), (1.35, 1.15, 0.85, 5.0),
    ]
    pts10 = farthest_sample(10, seed=4302)
    cols10 = [
        (2.20, 1.50, 1.75, 5.5), (1.35, 1.85, 2.25, 6.8), (2.45, 2.25, 1.45, 7.5),
        (2.50, 0.30, 0.95, 4.0), (1.30, 1.10, 1.75, 5.0), (1.90, 1.82, 1.55, 8.5),
        (1.75, 0.92, 0.80, 4.2), (1.05, 1.45, 1.90, 7.0), (2.05, 1.75, 1.15, 6.0),
        (0.85, 1.25, 1.65, 5.2),
    ]
    pts8 = farthest_sample(8, seed=4303)
    cols8 = [
        (2.10, 1.45, 1.70, 6.0), (1.25, 1.75, 2.15, 7.0), (2.35, 2.05, 1.25, 7.5),
        (2.20, 0.45, 1.00, 4.5), (1.65, 1.60, 1.45, 8.0), (0.60, 1.55, 1.25, 5.0),
        (1.95, 1.25, 0.70, 5.5), (0.95, 1.15, 1.85, 6.5),
    ]
    return {
        'alchemist-real-rgb-k6': dict(scene='alchemist', mat='A', lights=[(*pts6[i].tolist(), *cols6[i]) for i in range(6)]),
        'alchemist-mar7th-k10':  dict(scene='alchemist', mat='C', lights=[(*pts10[i].tolist(), *cols10[i]) for i in range(10)]),
        'alchemist-stylized-k8': dict(scene='alchemist', mat='S', lights=[(*pts8[i].tolist(), *cols8[i]) for i in range(8)]),
    }


def acquire_and_build(work_dir=E43_WORK):
    os.chdir(ROOT)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    benchmarks = build_realistic_rigs()
    (work_dir / 'benchmarks.json').write_text(json.dumps(benchmarks, indent=2), encoding='utf-8')

    acq_s = work_dir / 'acquire-S'
    need_acq = not all((acq_s / f'alchemist-{v}/basis.f32').exists() for v in VIEWS)
    gt_root = work_dir / 'gt_renders'

    with staged(P, e43_overlay()):
        if need_acq:
            tasks_b = []
            for v in VIEWS:
                g = np.load(W39 / f'V/geometry/alchemist-{v}/surface.npz')
                ids = g['ids']
                pts = g['x'][ids]
                w_dir, loc, rad, dist = basis(pts, 256)
                t = host.cfg('alchemist', f'alchemist-{v}', 'S', [v],
                             x_samples=ids.tolist(),
                             x_dir=[{'x': float(a), 'y': float(b), 'z': float(c)} for a, b, c in w_dir],
                             x_pos=[{'x': float(a), 'y': float(b), 'z': float(c)} for a, b, c in loc],
                             x_power=float(dist * dist), x_range=float(rad))
                t['k'] = 1
                tasks_b.append(t)
            host.jobs(work_dir, 'acquire-S', 'x-basis', tasks_b)

        for name, cfg in benchmarks.items():
            if (work_dir / f'{name}-disp3.rgb').exists() and (gt_root / f'gt-{name}' / name / 'full.rgb').exists():
                continue
            x_rig = make_x_rig(cfg['lights'])
            t = host.cfg('alchemist', name, cfg['mat'], T + H, x_rig=x_rig, x_edits=True)
            t['k'] = len(x_rig)
            host.jobs(gt_root, f'gt-{name}', 'x-render', [t])
            raw5 = np.fromfile(gt_root / f'gt-{name}' / name / 'full.rgb', '<f4').reshape(5, 448 * 256, 3)
            disp3 = display(torch.from_numpy(raw5[:3].copy())).numpy().astype('<f4')
            (work_dir / f'{name}-disp3.rgb').write_bytes(disp3.tobytes())

    cache_s = work_dir / 'matfree-alchemist-S.pt'
    if not cache_s.exists():
        t0 = time.perf_counter()
        xs, wos, darks, cubes, ids_list, params_list = [], [], [], [], [], []
        for v in VIEWS:
            g = np.load(W39 / f'V/geometry/alchemist-{v}/surface.npz')
            ids = g['ids'].astype(np.int64)
            ids_list.append(ids)
            pts = g['x'][ids]
            x = torch.as_tensor(pts, dtype=torch.float32)
            ng = unit(torch.as_tensor(g['normal'][ids], dtype=torch.float32))
            wo = unit(torch.as_tensor(g['eye'], dtype=torch.float32)[None, :] - x)
            cube = torch.as_tensor(g['cubes'], dtype=torch.float32)
            w_dir, loc, rad, dist = basis(pts, 256)
            basis_rgb = torch.as_tensor(np.fromfile(acq_s / f'alchemist-{v}/basis.f32', '<f4').reshape(513, 10000, 3).copy(), dtype=torch.float32)
            dark = basis_rgb[0]
            d_loc = torch.as_tensor(loc, dtype=torch.float32)[None, :, :] - x[:, None, :]
            a_loc = attenuation(d_loc.square().sum(-1), rad, 1.0, urp=True)
            om_loc = unit(d_loc)
            val_loc = ((basis_rgb[257:].transpose(0, 1) - dark[:, None, :]) / (a_loc[..., None] * (dist * dist))).clamp_min(0.0)
            om_dir = torch.as_tensor(w_dir, dtype=torch.float32)[None].expand(10000, -1, -1)
            val_dir = (basis_rgb[1:257].transpose(0, 1) - dark[:, None, :]).clamp_min(0.0)
            pdict = fit_per_pixel_matfree(torch.cat([om_loc, om_dir], 1), torch.cat([val_loc, val_dir], 1), ng, wo, refine_steps=35)
            xs.append(x); wos.append(wo); darks.append(dark); cubes.append(cube); params_list.append(pdict)
        save_d = dict(x=torch.cat(xs), wo=torch.cat(wos), dark=torch.cat(darks), cube=torch.cat(cubes), ids_list=ids_list)
        for k in params_list[0].keys():
            save_d[k] = torch.cat([p[k] for p in params_list], dim=0)
        torch.save(save_d, cache_s)
        print(f'Saved alchemist-S Material-Free proxy to {cache_s} in {time.perf_counter()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    acquire_and_build()
