"""E38-O P1-S. One frozen E32 editor, explicit pristine and calibrated cold repeats."""
import argparse
from contextlib import contextmanager
import json
import numpy as np
import blackbox_e37_o_spot_parity as e37
from blackbox_e37_o_point_parity import insert_once, SOLVER, EXTRA
from blackbox_e38_o_spot import BASE, SEED, setup, compare
from blackbox_e38_o_native import ROOT, UNITY, git, load, pre, sha, write_frozen

NATIVE = ROOT/'tmp/e32-o/native'
RUNS = NATIVE/'e38-p1s'
ED = e37.EDITOR
CORE = SOLVER.removeprefix('Light/')
ACTIVE = EXTRA.removeprefix('Light/')

# Record URP's original order before the E23 observer sorts its visible set.
def observer(raw):
    code = raw.decode().replace('\r\n','\n')
    code = insert_once(code,'internal int[] visible;', 'internal int[] visible, e38Order;\n                internal string e38Camera;')
    code = insert_once(code,'var layout = new E23Layout { visible = present };', r'''var layout = new E23Layout {
                        visible = present,
                        e38Order = Enumerable.Range(0,visible.Length).Select(i => Array.IndexOf(lamps,visible[i].light)+1).ToArray(),
                        e38Camera = string.Join(";",Enumerable.Range(0,16).Select(i => F(camera.worldToCameraMatrix[i])))
                            + ";" + string.Join(";",Enumerable.Range(0,16).Select(i => F(camera.projectionMatrix[i])))
                    };''')
    return code.encode()


def capture(raw):
    code = raw.decode().replace('\r\n','\n')
    code = insert_once(code,'atlasReceipt(k, atlas.Signature.Replace(\',\', \'|\'));',r'''atlasReceipt(k, atlas.Signature.Replace(',', '|'));
                            if (e38Capture != null) e38Capture(k,atlas);''')
    return insert_once(code,'private void Capture(double[] rig, LightShadows shadows, int[] views, float[] rgb, E27Case input = null,',
        'private Action<int,E23Layout> e38Capture;\n                private void Capture(double[] rig, LightShadows shadows, int[] views, float[] rgb, E27Case input = null,').encode()


def search(raw):
    code = e37.patched_search(raw).decode()
    code = insert_once(code,'bool e37ModelWritten = false;',r'''bool e37ModelWritten = false;
                    bool e38Audit = !modelOnly && label == "main";
                    using var e38Observer = e38Audit ? new E23AtlasObserver(h.lights) : null;
                    using var e38Log = e38Audit ? new StreamWriter(Path.Combine(dir,"e38-frames.csv")) : null;
                    e38Log?.WriteLine("query,phase,axis,step,shadow,view,order,atlas,camera,actual,rig,raw");
                    int e38Query = 0;
                    void E38Trace(double[] rig, LightShadows shadow, string phase, int axis, double delta, float[] output)
                    {
                        if (!e38Audit || e37ModelWritten) { Capture(rig,shadow,views,output); return; }
                        ++e38Query;
                        e38Capture = (k,atlas) => {
                            byte[] data = new byte[E23ChannelsPerView * sizeof(float)];
                            Buffer.BlockCopy(output,k*data.Length,data,0,data.Length);
                            var lamps = h.lights.SelectMany(l => new double[] {
                                (int)l.type, l.enabled ? 1 : 0, (int)l.shadows,
                                l.transform.position.x,l.transform.position.y,l.transform.position.z,
                                l.transform.forward.x,l.transform.forward.y,l.transform.forward.z,
                                l.intensity,l.color.r,l.color.g,l.color.b,l.innerSpotAngle,l.spotAngle,l.range
                            }).ToArray();
                            e38Log.WriteLine(string.Join(",",e38Query,phase,axis,F(delta),shadow,views[k],
                                string.Join(";",atlas.e38Order),atlas.Signature.Replace(',', '|'),atlas.e38Camera,
                                T(lamps),T(rig),E37Sha(data)));
                        };
                        try { Capture(rig,shadow,views,output,atlasObserver:e38Observer,atlasReceipt:(_,__)=>{}); }
                        finally { e38Capture=null; }
                    }''')
    code = insert_once(code,'else Capture(rig, mode, views, y);','else E38Trace(rig,mode,phase,axis,d,y);')
    code = insert_once(code,'Capture(rig, sh, views, frame);','E38Trace(rig,sh,phase,-1,0,frame);')
    return code.encode()


@contextmanager
def editor(files,extra=None):
    if (SEED/'Temp/UnityLockfile').exists() or not (SEED/'.e38-verified').is_file():
        raise ValueError('Requires the existing unlocked E32 Spot host')
    backup = {name:(SEED/name).read_bytes() for name in files}
    addon=SEED/ACTIVE
    if addon.exists() or addon.with_suffix('.cs.meta').exists():
        raise ValueError('Unexpected active set source in E32')
    try:
        for name,data in files.items():
            if data!=backup[name]:
                (SEED/name).write_bytes(data)
        if extra:
            addon.write_bytes(extra)
        yield
    finally:
        for name,raw in backup.items():
            if (SEED/name).read_bytes()!=raw:
                (SEED/name).write_bytes(raw)
        if extra:
            for path in [addon,addon.with_suffix('.cs.meta')]:
                if path.is_file() and path.resolve().is_relative_to(SEED.resolve()):
                    path.unlink()


def align(raw, keep_ranges=True):
    if keep_ranges:
        code=insert_once(raw.decode(),'var originalTypes = lights.Select(l =>',r"""var originalObjects = lights.ToArray();
                var originalRanges = lights.Select(x => x.range).ToArray();
                var sceneObjects = (Light[])room.GetType().GetField("lights",
                    System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic).GetValue(room);
                if (!originalObjects.SequenceEqual(sceneObjects))
                    throw new InvalidDataException("Physical scene IDs and solver order must agree before calibration.");
                var originalTypes = lights.Select(l =>""")
        code=insert_once(code,'lights[i].type = originalTypes[i].type;',r"""lights[i] = sceneObjects[i] = originalObjects[i];
                        lights[i].range = originalRanges[i];
                        lights[i].type = originalTypes[i].type;""")
        raw=code.encode()
    # V0 of the legal starting rig suffices. This reads no targets, held views or solution.
    changed=insert_once(raw.decode(),'target = h.E27FreezeTarget(sample, out int targetCameras);',r"""var original = h.lights.ToArray();
                    h.Apply(sample.initial, false, LightShadows.None);
                    using (var observer = new E23AtlasObserver(h.lights)) {
                        var buf = new float[E23ChannelsPerView];
                        E23Layout Probe() => observer.Observe(() => h.low.CaptureRgb(0,buf,0));
                        var signature = Probe();
                        var order = signature.e38Order;
                        var expected = Enumerable.Range(1,original.Length).ToArray();
                        if (!order.OrderBy(x=>x).SequenceEqual(expected))
                            throw new InvalidDataException("Calibration requires every physical slot exactly once.");
                        for (int i=0;i<order.Length;++i) h.lights[i] = original[order[i]-1];
                        h.E27Apply(sample.initial,sample,E27Mode(sample));
                        var confirm = Probe();
                        File.WriteAllLines(Path.Combine(dir,"e38-calibration.txt"),new[] {
                            string.Join(";",order),string.Join(";",confirm.e38Order),confirm.Signature
                        });
                        // Forward+ emits Spots first, then Points. Keep the input lamp IDs within each type.
                        var canonical = expected.OrderBy(i => sample.e28Spots.Contains(i-1) ? 0 : 1).ToArray();
                        if (!confirm.e38Order.SequenceEqual(canonical))
                            throw new InvalidDataException("Spot calibration did not produce canonical slots.");
                        result.auditCameras+=2;
                    }
                    target = h.E27FreezeTarget(sample, out int targetCameras);""")
    if keep_ranges:
        changed=insert_once(changed,'for (int i=0;i<order.Length;++i) h.lights[i] = original[order[i]-1];',r"""var ranges=original.Select(x => x.range).ToArray();
                        var objects=(Light[])h.room.GetType().GetField("lights",
                            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic).GetValue(h.room);
                        for (int i=0;i<order.Length;++i) {
                            objects[i]=h.lights[i]=original[order[i]-1];
                            h.lights[i].range=ranges[i];
                        }""")
    return changed.encode()


HARD=('U-A-35001-B-U0','U-35017-B-U0')


def include_hard(cases,arms):
    """Restore the published E35/E36 initial vectors and the independent 23-view targets."""
    import zipfile
    from blackbox_e29_report import decode_target
    old=ROOT/'docs/blackbox-e35-o'
    new=ROOT/'docs/blackbox-e36-o'
    a,b=HARD
    with zipfile.ZipFile(old/'native-ledgers.zip') as arc:
        src=json.loads(arc.read('arms/'+a+'/frozen-render-inputs.json'))
        ra=json.loads(arc.read('arms/'+a+'/result.json'))
    ga=load(old/'frozen-protocol.json')['preregistration']['gt']['A']
    cases[a]=dict(ga,id=a,truth=src['truth'],initial=src['initial'],target_sha256=src['targetSha256'])
    cases[b]=load(new/'manifest.json')['cases'][b]
    with zipfile.ZipFile(new/'native-online.zip') as arc:
        rb=json.loads(arc.read('arms/'+b+'/result.json'))
    for name,ref,gt in zip(HARD,[ra,rb],'AB',strict=True):
        case=cases[name]
        for key in ['truth','initial']:
            assert np.allclose(case[key],ref[key],atol=4e-16,rtol=0)
        key=case['e28Target']
        assert case['target_sha256']==ref['targetSha256']
        with zipfile.ZipFile(old/f'frozen-native-GT-{gt}.zip') as arc:
            for rel in ('targets/'+key+'.json','targets/'+key+'.rgb','observations/'+key+'.sha256','observations/'+key+'.rgb'):
                data=decode_target(arc.read(rel+'.xor32shuffle')) if rel.endswith('.rgb') else arc.read(rel)
                pre.read_bytes(NATIVE/rel,data)
        meta=load(NATIVE/f'targets/{key}.json')
        pixels=(NATIVE/f'targets/{key}.rgb').read_bytes()
        assert sha(pixels)==meta['framesSha256']==case.get('frames_sha256',meta['framesSha256'])
        assert meta['hash']==case['target_sha256'] and len(pixels)==23*448*256*12
        case['frames_sha256']=sha(pixels)
        arms.append(dict(arms[0],id=name,case=name,e28Save=False))
    return cases,arms


def supports_mask(files):
    # E35 A uses two enabled Spots. Copy just E33's activation rule to both common hosts.
    study=files[ED+'E27Study.cs'].decode()
    study=insert_once(study,'public bool e32PointOnly;','public bool e32PointOnly;\n            public int[] e33Only;')
    study=insert_once(study,'{ E28ApplyRig(rig, sample, mode); return; }',r"""{
                    E28ApplyRig(rig, sample, mode);
                    if (sample.e33Only?.Length>0)
                        for (int i=0;i<lights.Length;++i) lights[i].enabled=sample.e33Only.Contains(i);
                    return;
                }""")
    files[ED+'E27Study.cs']=study.encode()
    path=ED+'E32Input.cs'
    files[path]=insert_once(files[path].decode(),'(!sample.e32PointOnly || sample.active.Contains(i))',
        '(sample.e33Only?.Length>0 ? sample.e33Only.Contains(i) : !sample.e32PointOnly || sample.active.Contains(i))').encode()


def controls(stage):
    cases=setup()
    if not compare(cases,NATIVE/'targets'):
        raise ValueError('Two full historical targets required')
    cases,arms,src=e37.install_inputs(NATIVE,load(BASE/'manifest.json'),NATIVE/'targets')
    mods={ED+'E27Search.cs':search,ED+'E27Study.cs':capture,ED+'E23AtlasStudy.cs':observer,ED+'E32Input.cs':e37.patched_input}
    files={name:patch((SEED/name).read_bytes()) for name,patch in mods.items()}
    if stage.startswith('cold'):
        arms=[dict(r,e31Models=1) for r in arms]
    if stage=='paired-fixed':
        # Only launch the timed comparison after the two fixed-build cold controls agree.
        from blackbox_e38_o_spot_verify import cold
        class LocalRuns:
            def read(self,key):
                return (RUNS/key).read_bytes()
        audit=cold(LocalRuns())
        if not all(v['passed'] for v in audit if v['stage']=='cold-fixed'):
            raise RuntimeError('Spot first-model gate did not pass')
        cases,arms=include_hard(cases,arms)
        supports_mask(files)
        # Avoid the per-view diagnostic SHA pass during timed solves.
        files[ED+'E27Search.cs']=e37.patched_search((SEED/ED/'E27Search.cs').read_bytes())
    if stage.endswith(('canonical','fixed')):
        files[ED+'E27Study.cs']=align(files[ED+'E27Study.cs'],stage.endswith('fixed'))
    if stage=='paired-fixed':
        path=ED+'E27Study.cs'
        files[path]=insert_once(files[path].decode(),'if (!confirm.e38Order.SequenceEqual(canonical))',
            'if (sample.e33Only?.Length>0) canonical=canonical.Where(i => sample.e33Only.Contains(i-1)).ToArray();\n                        if (!confirm.e38Order.SequenceEqual(canonical))').encode()
    out=RUNS/stage
    tasks=['O0','repeat'] if stage.startswith('cold') else ['O0','O1']
    for task in tasks:
        addon=None
        updates=files.copy()
        updates[CORE]=git('show',f'{pre.L0}:{SOLVER}')
        assert updates[CORE].replace(b'\r\n',b'\n')==(SEED/CORE).read_bytes().replace(b'\r\n',b'\n')
        if task=='O1':
            updates[CORE]=git('show',f'{pre.U0}:{SOLVER}')
            addon=git('show',f'{pre.U0}:{EXTRA}')
        fingerprint={name:sha(raw) for name,raw in updates.items()}
        if addon:
            fingerprint[ACTIVE]=sha(addon)
        write_frozen(out/task/'sources.json',dict(overlay=fingerprint,host=src['code']))
        with editor(updates,addon):
            e37.run(UNITY,SEED,NATIVE,(out/task).relative_to(NATIVE),cases,arms,sha(json.dumps(fingerprint,sort_keys=True).encode()))
    for tag in tasks:
        for name in cases:
            e37.native_receipt(out/tag/'arms'/name,cases[name])
    if stage.startswith('cold'):
        a,b=[load(out/t/'process.json') for t in tasks]
        assert a['assemblies']==b['assemblies'] and a['assemblies']
        print('Verified identical binaries',a['assemblies'],flush=True)
    else:
        print('Parity',e37.report(out,cases),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['cold','cold-canonical','cold-fixed','paired-fixed'])
    controls(ap.parse_args().stage)
