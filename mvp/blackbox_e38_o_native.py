"""Isolated Candidate host. E38 instrumentation is never installed in the user's project."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from blackbox_e37_o_first_model import OBS, launch
from blackbox_e37_o_point_parity import ADAPTER, EXTRA, SOLVER, compare_results, insert_once
from blackbox_e37_o_slot_parity import align_adapter, align_observer, staged
from blackbox_e38_o_inputs import (audit, csv_out, joint_count, paired_options, pose_hash, rig_f32,
                                  rows, single_options, pose, xyz)
from blackbox_e38_o_lock import (CASES, DOC, P, ROOT, SID, UNITY, W, X, git, pre, sha, write_frozen)

EXP = ADAPTER.replace('Lm.cs','Experiment.cs')
AMP = ADAPTER.replace('E32CandidateLm.cs','E36CandidateCapture.cs')
VIEWS = dict(room=(((3.03,1.82,2.45),(.12,1.05,-.46)),((2.9,1.66,-2.75),(-.1,1.17,.82))),
             complex=(((-3.45,1.55,2.9),(.8,1.05,-.6)),((3.45,1.5,-2.9),(-.7,1.1,.9))))
B = W/'blind'
E = W/'evaluator'


def cameras(scene):
    return {k:[dict(zip('xyz',v[i])) for v in VIEWS[scene]]
            for i,k in enumerate(('e36_eyes','e36_looks'))}


def load(f):
    return json.loads(f.read_bytes())


def pinned(name):
    return git('show', f'{pre.CANDIDATE}:{name}').replace(b'\r\n',b'\n')


# These evaluator-only roles have no access to the online solver. Map uses exactly the
# same double encoding and Unity Mathf.Lerp float32 decoding as Candidate.Refine.
EVALUATOR = r'''
            private static void E38Check(Snapshot scene, E32Task task, string dir)
            {
                var min = scene.Min;
                var span = scene.Max - min;
                Lamp Map(Lamp l) {
                    var p = l.p;
                    for (int j = 0; j < 3; ++j)
                        p[j] = Mathf.Lerp(min[j], scene.Max[j], (float)(((double)p[j] - min[j]) / span[j]));
                    return new Lamp { p = p, intensity = (float)(PowerMin * Math.Exp(
                        Math.Max(0, Math.Min(1, PowerCoordinate(l.intensity))) * LogPowerSpan)) };
                }
                if (task.method == "seal") {
                    var points = new System.Collections.Generic.List<Lamp>();
                    foreach (var lamp in task.rig) {
                        if (scene.Free(lamp.p) && points.All(a => Vector3.Distance(lamp.p,a.p) >= .65f)) points.Add(lamp);
                        if (points.Count == 7) break;
                    }
                    if (!scene.Legal(points.ToArray())) throw new InvalidDataException("Not enough legal samples.");
                    Save(dir, "rig.json", new RealizedRig { lamps = points.ToArray() });
                    return;
                }
                if (task.method == "stream") {
                    var seq = new FreeSequence(scene, task.seed, false, Stopwatch.StartNew());
                    SavePool(dir,"stream.csv", Enumerable.Range(0, task.pool_size).Select(i => seq.Next()).ToArray());
                    return;
                }
                using var ledger = new StreamWriter(Path.Combine(dir,"legal.csv"));
                ledger.WriteLine("option,legal,mapped_legal,initial_hash,mapped_hash,mapped");
                for (int i = 0; i < task.rig_options.Length; ++i) {
                    var r = task.rig_options[i].lamps;
                    var mapped = r.Select(Map).ToArray();
                    string Packed(Lamp[] a) => string.Join(";", a.SelectMany(l =>
                        new double[]{l.p.x,l.p.y,l.p.z,l.intensity}).Select(Num));
                    ledger.WriteLine(Fields(i, scene.Legal(r)?1:0, scene.Legal(mapped)?1:0,
                        RigHash(r), RigHash(mapped), Packed(mapped)));
                }
            }

            private static void E38Capture(Snapshot scene, E32Task task, string dir)
            {
                var lights = scene.Lights;
                var expected = string.Join(";", Enumerable.Range(1,lights.Length));
                var sig = new string[task.views.Length];
                using var obs = new ShadowAtlasObserver(lights) { E37OrderOnly = true };
                scene.Capture(Array.Empty<Lamp>(),LightShadows.Hard);
                scene.Capture(task.rig,LightShadows.None,atlas:obs,signatures:sig);
                if (sig.Distinct().Count()!=1) throw new InvalidDataException("Cross-view order mismatch: "+string.Join("/",sig));
                var order = sig[0].Split(';').Select(int.Parse).ToArray();
                if (string.Join(";",order.OrderBy(x=>x))!=expected) throw new InvalidDataException("Missing slots at calibration.");
                var original = (Light[])lights.Clone();
                for(int i=0;i<lights.Length;i++) lights[i]=original[order[i]-1];
                File.WriteAllText(Path.Combine(dir,"calibration.txt"),string.Join("/",sig));
                using var log = new StreamWriter(Path.Combine(dir,"probes.csv"));
                log.WriteLine("option,rep,legal,rig_hash,frame_hash,images,signature");
                obs.E37OrderOnly = false;
                for(int i=0;i<task.rig_options.Length;i++) {
                    var r = task.rig_options[i].lamps;
                    if (!scene.Legal(r)) { log.WriteLine(Fields(i,0,0,RigHash(r),"",scene.Backend.RenderCount,"")); continue; }
                    for (int j=0;j<Math.Max(1,task.e36_repeats);j++) {
                        var frame=scene.Capture(r,LightShadows.Hard,atlas:obs,signatures:sig);
                        var data=Pack(frame);
                        File.WriteAllBytes(Path.Combine(dir,i+"-"+j+".rgb"),data);
                        log.WriteLine(Fields(i,j,1,RigHash(r),Sha(data),scene.Backend.RenderCount,
                            string.Join("/",sig).Replace(",","~")));
                        if(sig.Any(s=>s.Split('|')[0]!=expected)) throw new InvalidDataException("Visible slots changed.");
                    }
                }
            }
'''


def sources():
    exp = pinned(EXP).decode()
    anchor = '            private static void WriteCapture('
    exp = insert_once(exp, anchor, EVALUATOR + anchor)
    anchor = 'case "capture":'
    exp = insert_once(exp,anchor,'''case "e38-check": E38Check(scene, task, dir); break;
                                case "e38-frames": E38Capture(scene, task, dir); break;
                                case "capture":''')
    a = align_adapter(pinned(ADAPTER), False).decode()
    # Never infer per-view order from V0. Require a bijection on each view and
    # fail closed if one rebind cannot satisfy all cameras.
    a = a.replace('!Task.views.SequenceEqual(new[] { 0 })','!(Task.views.SequenceEqual(new[] { 0 }) || Task.views.SequenceEqual(new[] { 0, 5, 6 }))')
    a = a.replace('var signature = new string[1];','var signature = new string[lmViews.Length];')
    a = a.replace('++Off;', 'Off += lmViews.Length;').replace('Hard + Off, 1, end - start','Hard + Off, lmViews.Length, end - start')
    a = a.replace('var order = signature[0]', '''if (signature.Distinct().Count() != 1)
                        throw new InvalidDataException("Per-camera orders disagree: "+string.Join("/",signature));
                    var order = signature[0]''').replace('new[] { signature[0], e37Expected', 'new[] { string.Join("/",signature), e37Expected')
    a = a.replace('if (order != null) VerifyNativeSlots(order[0]);','''if (order != null) {
                        foreach(var s in order) VerifyNativeSlots(s);
                        if (Task.views.Length>1 && FirstModel==null)
                            File.AppendAllText(Path.Combine(Output,"per-camera.txt"),stage+" "+string.Join("/",order)+" "+Sha(Pack(rgb))+"\\n");
                    }''')
    a = a.replace('e37Order = new ShadowAtlasObserver(Scene.Lights) { E37OrderOnly = true };',
                  'e37Order = new ShadowAtlasObserver(Scene.Lights) { E37OrderOnly = Task.views.Length==1 };')
    a = a.replace('internal Lamp[] Best;','internal Lamp[] Best; internal string Output;')
    a = a.replace('Scene = scene; Task = task;', 'Scene = scene; Output = dir; Task = task;')
    a = a.replace('if (arm.FirstColumns != null) return;', '''if (arm.FirstColumns != null) return;
                        if (arm.Task.audit) {
                            using var stream = File.Create(Path.Combine(arm.Output,"J.f32"));
                            foreach(var col in columns) { var packed = Pack(col); stream.Write(packed,0,packed.Length); }
                        }''')
    a = a.replace('arm.FirstFrame = Sha(Pack(frame));','''arm.FirstFrame = Sha(Pack(frame));
                        if (arm.Task.audit) File.WriteAllBytes(Path.Combine(arm.Output,"center.rgb"),Pack(frame));''')
    a = a.replace('Iterations = arm.Task.case_id == "dev-room2" ? 2 : int.MaxValue',
                  'Iterations = arm.Task.audit ? 1 : int.MaxValue')
    a = a.replace('PositionModel = new Lm.TrustPositionModel','PositionModel = arm.Task.method=="H1" ? null : new Lm.TrustPositionModel')
    a = a.replace('Budget = (MaxCameras - arm.Scene.Backend.RenderCount)', 'Budget = ((arm.Task.shared_prefix > 0 ? arm.Task.shared_prefix : MaxCameras) - arm.Scene.Backend.RenderCount)')
    a = a.replace('arm.LmDeadline = lmStart + task.e36_lm_limit','arm.LmDeadline = task.e36_lm_limit')
    amp = pinned(AMP).decode().replace('var a = task.rig.Select','arm.AlignNativeSlots(task.rig,dir);\n                var a = task.rig.Select')
    assert pinned(SOLVER)==git('show',f'{pre.L0}:{SOLVER}').replace(b'\r\n',b'\n')
    return {EXP:exp.encode(),ADAPTER:a.encode(),OBS:align_observer(pinned(OBS)),AMP:amp.encode(),SOLVER:pinned(SOLVER)}


def bind_u0(files):
    files[SOLVER].write_bytes(git('show',f'{pre.U0}:{SOLVER}'))
    files[EXTRA].write_bytes(git('show',f'{pre.U0}:{EXTRA}'))


def run(folder, name, tasks, role='e36-l0'):
    if not tasks:
        raise ValueError('Empty job')
    if folder == B:
        assert all(set(t['views']) in ({0},{0,5,6}) and 'rig_options' not in t for t in tasks)
        for t in tasks:
            assert sha((B/'targets'/f"{t['case_id']}.rgb").read_bytes())==t['target_hash']
    return launch(UNITY,P,folder,name,tasks,4,role)


def basics(s, ident, views=(0,)):
    hashes=load(pre.WORK/'preflight-evaluator/protocol.json')['configs']
    digest=next(t['scene_hash'] for t in hashes if t['scene']==s)
    return dict(scene=s,id=ident,k=7,views=list(views),scene_hash=digest)


def checked(folder, task, options):
    table = rows((folder/task['id']/'legal.csv').read_bytes())
    assert len(table)==len(options)
    for item, rig in zip(table,options,strict=True):
        assert item['initial_hash']==pose_hash(rig)
        actual = pose(np.fromstring(item['mapped'],sep=';').reshape(7,4))
        assert item['mapped_hash']==pose_hash(actual)
        yield item,actual


def freeze():
    data,meta,rigs = audit()
    templates = {k:v['template'] for k,v in meta.items()}
    checks, grouped, requests = [],{},[]
    for key,(s,seed,size,_) in sorted(CASES.items()):
        truth = data[s]['gt']
        grouped[key] = list(paired_options(s,seed,truth))
        requests.append(dict(basics(s,key+'-stream'),method='stream',seed=seed,pool_size=size))
    for s in SID:
        grouped[s] = list(single_options(s,data[s]['gt']))
        for name in (v for v in X if v.startswith(s)):
            requests.append(dict(basics(s,name),method='seal',rig=load(E/'sealed'/f'{name}.json')))
    for key, proposals in grouped.items():
        s = key if key in SID else CASES[key][0]
        options = [dict(lamps=rig) for _,_,q in proposals for rig in q.values()]
        checks.append(dict(basics(s,key),rig_options=options))
    checkdir = run(E,'preregister-v2',checks+requests,'e38-check')
    for key,(s,seed,size,_) in sorted(CASES.items()):
        a,b = [rows(f.read_bytes()) for f in (checkdir/(key+'-stream')/'stream.csv',E/'pools'/f'{key}.csv')]
        assert len(a)==len(b)==size and np.array_equal(*[np.array([[p[c] for c in 'xyz'] for p in table],dtype='<f4')
                                                        for table in (a,b)]), key
    ledger, all_tasks, directions, blocked = [],{}, {},[]
    for task in checks:
        key = task['id']
        s = task['scene']
        truth = data[s]['gt']
        record = iter(checked(checkdir,task,[q['lamps'] for q in task['rig_options']]))
        for draw, digest, options in grouped[key]:
            batch = {k:next(record) for k in options}
            ok = {k:r['legal']==r['mapped_legal']=='1' for k,(r,_) in batch.items()}
            if key not in SID:
                ok['1'] &= joint_count(truth,batch['1'][1])==7
                ok['10'] &= joint_count(truth,batch['10'][1])<7
            for k,(r,actual) in batch.items():
                ledger.append(dict(case=key,draw=draw,direction=digest,variant=k,usable=ok[k],**r))
            if (all(ok.values()) if key in SID else ok['1'] and ok['10']):
                break
        else:
            if key not in SID:
                raise ValueError(f'No legal N1/N5 pair for {key}')
            draw,digest,options = grouped[key][0]
            ok = {r['variant']:r['usable'] for r in ledger if r['case']==key and r['draw']==0}
        directions[key] = digest
        if key in SID:
            template = next(t for t in templates.values() if t['scene']==s)
            for k,r in options.items():
                ident=s+'-single-'+k
                if ok[k]:
                    all_tasks[ident]=dict(template,id=ident,rig=r)
                else:
                    blocked.append(ident)
        else:
            rigs[key].update(N1=options['10'],N5=options['1'])
            for k in ('5','20','40','60'):
                if ok[k]:
                    rigs[key]['D'+k] = options[k]
                else:
                    blocked.append(key+'-D'+k)
            for k,rig in rigs[key].items():
                ident = key+'-'+k
                all_tasks[ident]=dict(templates[key],id=ident,rig=rig)
    for s in SID:
        assert len({directions[k] for k in CASES if CASES[k][0]==s})==3
        template=next(t for t in templates.values() if t['scene']==s)
        all_tasks[s+'-exact']=dict(template,id=s+'-exact',rig=data[s]['gt'])
    csv_out('legality.csv',ledger)
    write_frozen(E/'selection.json',dict(tasks=all_tasks,blocked=blocked,directions=directions))
    return all_tasks


def passed(table):
    return all(x['status']=='completed_pass' for x in table)


def parity():
    rows0 = rows((pre.WORK/'preflight-evaluator/repeat-audit.csv').read_bytes())
    if len(rows0)!=48 or not all(r['passed']=='True' for r in rows0):
        raise ValueError('GT repeat gate did not pass')
    for extra in (['--first-model'],[]):
        r = subprocess.run([sys.executable,str(ROOT/'mvp/blackbox_e37_o_slot_parity.py'),'--unity',str(UNITY),*extra])
        if r.returncode not in (0,2) or (r.returncode and extra):
            raise RuntimeError('Prefix/Unity run failed')
    folder = pre.WORK/'p0r-aligned-point'
    assert load(folder/'binary-O0.json')['assemblies']==load(folder/'binary-O0-repeat.json')['assemblies']
    checks = rows((folder/'aligned-parity.csv').read_bytes())
    if len(checks)!=8 or not passed([r for r in checks if r['pair']=='O0/O0-repeat']):
        raise ValueError('O0 same-build drift')
    return passed(checks)


def enforce(folder, tasks, meta):
    for t in tasks:
        p = folder/t['id']
        row = load(p/'result.json')
        if pose_hash(t['rig'])!=row['initial_hash'] or row['final_hash']!=pose_hash(row['final']):
            raise ValueError('Pose identity changed: '+t['id'])
        if t['id'].endswith('-N3'):
            r=meta[t['id'][:-3]]
            first=np.fromstring((p/'first-center.csv').read_text().splitlines()[0],sep=';',dtype='<f4')
            assert sha(first.tobytes())==r['s0_mapped'] and row['initial_hash']==r['s0_input']


def ladder(data, result):
    def success(k,name):
        return joint_count(data[CASES[k][0]]['gt'],result[k+'-'+name])==7
    counts = [[sum(success(k,n) for k in CASES if CASES[k][0]==s) for n in ('N1','N2','N5')] for s in SID]
    return (any(a!=b for a,b,_ in counts) or 0<sum(a for a,_,_ in counts)<6 or
            all(a==0 and c==3 for a,_,c in counts))


def matrix(tasks, include_u0):
    data,_ = pre.load_candidate_inputs(pre.WORK)
    meta = load(E/'receipts.json')
    a = [tasks[f'{k}-N{j}'] for k in sorted(CASES) for j in range(1,6)]
    with staged(P,sources()) as files:
        exact = [tasks[s+'-exact'] for s in SID]
        folder=run(B,'R-exact',exact)
        for t in exact:
            assert joint_count(t['rig'],load(folder/t['id']/'result.json')['final'])==7
        folder=run(B,'A-O0',a)
        enforce(folder,a,meta)
        if ladder(data,{t['id']:load(folder/t['id']/'result.json')['final'] for t in a}):
            run(B,'A-ladder',[t for k,t in tasks.items() if '-D' in k])
        if include_u0:
            small = [t for t in a if t['seed']==3301 and t['id'][-1] in '13']
            bind_u0(files)
            ref=run(B,'A-O1',small)
            checks=compare_results(folder,ref,small,{t['id']:dict(initial_hash=pose_hash(t['rig']),classification='A') for t in small})
            csv_out('A-parity.csv',checks)


def multiview(tasks):
    data,_ = pre.load_candidate_inputs(pre.WORK)
    targets = [dict(basics(s,s,(5,6)), rig=data[s]['gt'], **cameras(s)) for s in SID]
    folder=run(E,'C-training-legal',targets,'capture')
    group=[]
    for k,t in tasks.items():
        if not k.endswith(('3301-N1','3337-N3')):
            continue
        s=t['scene']
        raw=(folder/s/'pixels.rgb').read_bytes()
        assert len(raw)==2*pre.CHANNELS*4
        pix=np.frombuffer(raw,'<f4').reshape(2,-1)
        scales=[float(np.quantile(r[r>0],.9,method='inverted_cdf')) for r in pix]
        obs=data[s]['targets'][0]+raw
        name=t['case_id']+'-three'
        pre.read_bytes(B/'targets'/f'{name}.rgb',obs)
        group.append(dict(t,views=[0,5,6],case_id=name,target_hash=sha(obs),e36_scales=t['e36_scales']+scales,**cameras(s)))
    assert len(group)==4
    one,two = [run(B,name,group) for name in ('C-O0','C-repeat')]
    assert load(B/'binary-C-O0.json')['assemblies']==load(B/'binary-C-repeat.json')['assemblies']
    checks=compare_results(one,two,group,{t['id']:dict(initial_hash=pose_hash(t['rig']),classification='C') for t in group})
    for r in checks:
        r['view_signatures_match']=(one/r['case']/'per-camera.txt').read_bytes()==(two/r['case']/'per-camera.txt').read_bytes()
        if not r['view_signatures_match']:
            r['status']='completed_fail'
    csv_out('C-parity.csv',checks)


def prepare():
    code=sources()
    write_frozen(W/'source-lock-v4.json',dict(candidate=pre.CANDIDATE,sources={k:sha(v) for k,v in code.items()},
        runner=sha(Path(__file__).read_bytes().replace(b'\r\n',b'\n')),
        inputs=sha((ROOT/'mvp/blackbox_e38_o_inputs.py').read_bytes().replace(b'\r\n',b'\n'))))
    with staged(P,code):
        return freeze()


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=['freeze','matrix','C','all'])
    args=ap.parse_args()
    tasks=prepare() if args.phase in ('freeze','all') else load(E/'selection.json')['tasks']
    if args.phase in ('matrix','all'):
        matrix(tasks,parity())
    if args.phase in ('C','all'):
        with staged(P,sources()):
            multiview(tasks)
