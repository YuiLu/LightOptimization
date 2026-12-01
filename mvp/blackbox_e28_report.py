"""Materialize E28 evidence and independently verify the frozen native camera ledger."""
import argparse
import collections
import csv
import hashlib
import io
import json
import math
import statistics
import struct
import zipfile
from pathlib import Path

from blackbox_e26 import digest, dump, read

RESULT_FILES = ('result.json', 'frozen-render-inputs.json', 'target.csv', 'layout-audit.csv', 'profiling.csv', 'query-log.csv',
                'checkpoints.csv', 'view-metrics.csv', 'branch-trace.csv', 'branches.csv', 'view-branches.csv', 'top-k.csv',
                'search-controller.csv', 'polling-trace.csv', 'poll-selected.csv', 'exploration-trace.csv', 'model-switch.csv',
                'cma-trials.csv', 'cma-draws.csv', 'histogram-trials.csv', 'spot-jacobian.csv', 'spot-api.csv', 'gpu-parity.csv',
                'gradient-synthetic.csv', 'chart-updates.csv', 'render-warmup.csv', 'spot-chart-audit.csv', 'spot-gram-spectra.csv', 'spot-gpu-acceptance.csv', 'scene.json')
TRIAL_FIELDS = ('id','revision','stage','case','scope','label','method','policy','seed','cap','state','reason','stop','target_sha256',
                'historical_target_sha256','historic_exact_target','initial_sha256','historical_cost_kind','historical_cameras','cameras','models',
                'accepted','auditCameras','acceptanceCameras','firstPassCamera','firstIncumbentCamera','firstIncumbentSeconds','incumbentUpdates',
                'optimizationSeconds','seconds','initialLoss','loss','maxCm','medianCm','maxRelative','medianRelative','maxColor','medianColor',
                'direction_max','outer_max','inner_max','heldRaw','heldLog','heldDisplay','highRaw','highLog','highDisplay','legal','pass','triggered','explored')


def csv_data(path):
    if not path.is_file(): return []
    with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))


def write_csv(path,rows,fields=None):
    if fields is None: fields=list(dict.fromkeys(k for row in rows for k in row)) or ['arm']
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fields,extrasaction='ignore',lineterminator='\n');w.writeheader();w.writerows(rows)


def root_result(out,a): return out/'arms'/a['id']


def state(a,r,gate):
    if r:
        q=r.get('status')
        if q=='completed':
            return 'completed_pass' if r.get('pass') or a['policy']=='e28-parity' else 'completed_fail'
        if q=='failed' and r.get('stop') in ('spot_api_and_jacobian','fixed_gpu_parity'):
            return 'completed_fail'  # An observed numerical tolerance miss is not a process failure.
        return {'failed':'execution_error','not_run':'not_run','incomplete':'incomplete','sampling_failed':'sampling_failed'}.get(q,'execution_error')
    if a.get('blocked'): return 'not_run'
    return 'not_triggered' if gate.get('launch') is False else 'not_run'


def counters(a,case,r,gate):
    active=a.get('mandatory') or gate.get('launch') is True or a.get('planned_required') and gate.get('launch') is None
    return dict(id=a['id'],stage=a['stage'],case=a['case'],label=a['label'],seed=a['seed'],mandatory=a['mandatory'],
                required_now=bool(active), gate=a.get('gate'),launch=gate.get('launch'),state=state(a,r,gate),
                reason=(r or {}).get('reason') or a.get('blocked') or gate.get('reason',''))


def finite(x):
    try: return math.isfinite(float(x))
    except (TypeError,ValueError): return False


def combined_metrics(path):
    rows=csv_data(path/'view-metrics.csv'); comp={}
    for name,col in [('Raw','raw_nrmse'),('Log','log_nrmse'),('Display','display_nrmse')]:
        for tag,role in [('high','train_retake'),('held','held')]:
            v=[float(x[col]) for x in rows if x['state']=='final' and x['role']==role and finite(x[col])]
            if v: comp[tag+name]=math.sqrt(sum(y*y for y in v)/len(v))
    return comp


def ledgers(a,r,tsv,prof,input_receipt,frozen):
    issues=[]; ident=a['id']; n=0; hard=off=0
    for i,row in enumerate(tsv,1):
        c=int(row['cameras']); states=[x for x in row['views'].split(';') if x]
        if c>0 and row['arm']!=ident: issues.append(f'{ident}: unrelated query at row {i}')
        if c!=n:
            if c-n!=len(states) or len(set(states))!=len(states): issues.append(f'{ident}: bad transition {n}->{c} at query {i}')
            if row['shadows']=='None': off+=c-n
            else: hard+=c-n
            n=c
        elif n>0 and states: issues.append(f'{ident}: duplicate or uncounted online query at row {i}')
    if n!=r['cameras'] or r['cameras']>r['cap'] or r['cap']!=a['cap']: issues.append(f'{ident}: camera total/cap mismatch')
    if len(prof)!=1 or (int(prof[0]['cameras']),int(prof[0]['hard']),int(prof[0]['off']),int(prof[0]['diagnostic']),int(prof[0]['acceptance']))!=(n,hard,off,r['auditCameras'],r['acceptanceCameras']):
        issues.append(f'{ident}: profiling camera split mismatch')
    if frozen:
        if r.get('targetSha256')!=frozen.get('target_sha256') or r.get('sourceSha256')!=frozen.get('code_version'): issues.append(f'{ident}: launch target or code identity changed')
        if digest(r['initial'])!=frozen.get('initial_sha256') or digest(r['truth'])!=frozen.get('truth_sha256'):
            # The archived invocation and the native bitwise receipts remain distinct: Unity JSON can round decimal text.
            if not input_receipt or any(abs(x-y)>1e-14 for x,y in zip(r['initial'],input_receipt.get('initial',[]))) or any(abs(x-y)>1e-14 for x,y in zip(r['truth'],input_receipt.get('truth',[]))):
                issues.append(f'{ident}: frozen parameter serialization differs')
    else: issues.append(f'{ident}: no frozen launch receipt')
    if input_receipt:
        if input_receipt['targetSha256'] != r['targetSha256']:
            issues.append(f'{ident}: target re-read mismatch')
        for key in ('initial','truth'):
            vec=input_receipt.get(key,[])
            serial=struct.pack(f'<{len(vec)}d',*vec)
            if input_receipt.get(key+'Float64Sha256') and hashlib.sha256(serial).hexdigest()!=input_receipt[key+'Float64Sha256']:
                issues.append(f'{ident}: native {key} float64 receipt mismatch')
    if n and r['firstIncumbentCamera']>=0 and (r['firstPassCamera']<0 or r['firstPassCamera']>r['firstIncumbentCamera']):
        issues.append(f'{ident}: first incumbent precedes first scored candidate')
    return issues


def launch_index(out):
    dict_a={};dict_c={}
    for file in sorted(out.glob('frozen-*.json'),key=lambda x:x.stat().st_mtime_ns):
        f=read(file)
        for a in f['arms']: dict_a[a['id']]=dict(a, launch_file=file.name)
        for c in f['cases']: dict_c[c['id']]=c
    return dict_a,dict_c


def paired(trials):
    table=[]
    a=[r for r in trials if r['state'].startswith('completed')]; ref={}
    for r in a:
        if (r['stage'],r['label']) in (('R','B0'),('A1','A1'),('E1','C3'),('E2','C3'),('D3','C3'),('D2','C3-H')):
            ref[(r['case'],r['stage'])]=r
        if r['stage']=='C' and r['label'] in ('H0','C0'): ref[(r['case'],'C',r['seed'])]=r
        if r['stage']=='F' and r['label'].startswith('CPU'): ref[(r['case'],'F',r['label'][3:])]=r
    for r in a:
        s=r['stage']; key=r['case']; lab=r['label']; tag={'R':'R','A2':'A1','B':'R','B2':'R'}.get(s,s)
        if s=='F' and lab.startswith('GPU'): base=ref.get((key,'F',lab[3:]))
        elif s=='C': base=ref.get((key,'C',r['seed']))
        else: base=ref.get((key,tag))
        if base and base['id']!=r['id']:
            ok=base['initial_sha256']==r['initial_sha256'] and base['target_sha256']==r['target_sha256']; absolute=bool(base['pass']==r['pass'])
            table.append(dict(arm=r['id'],baseline=base['id'],same_input=ok,scope=r['scope'],pass_baseline=base['pass'],pass_variant=r['pass'],
                              loss_baseline=base['loss'],loss_variant=r['loss'],delta_loss=r['loss']-base['loss'] if ok else None,
                              delta_cameras=r['cameras']-base['cameras'] if ok else None,
                              first_inc_baseline=base['firstIncumbentCamera'],first_inc_variant=r['firstIncumbentCamera'],
                              rank_consistent=absolute,cap=r['cap'],cap_baseline=base['cap']))
    return table


def _read_text(z,member):
    return z.read(member).decode('utf-8-sig')


def verify(dest):
    summary=read(dest/'stage-summary.json'); statuses=csv_data(dest/'manifest-status.csv'); indexes=read(dest/'frozen-render-inputs-index.json');
    all_arms={a['id']:a for a in read(dest/'experiment-manifest.json')['arms']}; issues=[]
    status={r['id']:r for r in statuses}
    if len(statuses)!=len(status) or set(status)!=set(all_arms): issues.append('manifest status IDs are missing, duplicated, or unexpected')
    if summary['rows']!=len(statuses): issues.append('stage summary count does not match manifest')
    failures=[r['id'] for r in statuses if r['required_now']=='True' and not r['state'].startswith('completed')]
    if failures: issues.append(f'{len(failures)} required or triggered arms not completed: '+', '.join(failures[:18]))
    if not summary.get('historical_target_exact_all'): issues.append('E27 historical target pixels could not be verified bit-for-bit in all required comparisons')
    if (dest/'frozen-baseline-train-targets.zip').is_file():
        with zipfile.ZipFile(dest/'frozen-baseline-train-targets.zip') as z:
            for member in z.namelist():
                target_id=Path(member).stem
                if hashlib.sha256(z.read(member)).hexdigest()!=indexes['targets'][target_id]['hash']:
                    issues.append(f'{target_id}: lossless archived training target hash differs')
    with zipfile.ZipFile(dest/'raw-parameters.zip') as z:
        if z.testzip(): issues.append('raw evidence archive failed CRC')
        for row in statuses:
            if not row['state'].startswith('completed'): continue
            aid=row['id']; key=f'arms/{aid}/'; a=all_arms[aid]; launch=indexes['arms'].get(aid)
            try:
                r=json.loads(_read_text(z,key+'result.json')); inp=json.loads(_read_text(z,key+'frozen-render-inputs.json'))
                prof=list(csv.DictReader(io.StringIO(_read_text(z,key+'profiling.csv'))))
                q=list(csv.DictReader(io.StringIO(_read_text(z,key+'query-log.csv'))))
                issues.extend(ledgers(a,r,q,prof,inp,launch))
                if launch:
                    frozen=json.loads(_read_text(z,launch['launch_file'])); cc=next(c for c in frozen['cases'] if c['id']==a['case']);
                    if digest(cc['initial'])!=launch['initial_sha256'] or digest(cc['truth'])!=launch['truth_sha256']:
                        issues.append(f'{aid}: frozen launch input hash mismatch')
                if state(a,r,{})!=row['state']: issues.append(f'{aid}: pass status disagrees with raw result')
                if a['policy']=='e28-parity':
                    parity=list(csv.DictReader(io.StringIO(_read_text(z,key+'gpu-parity.csv'))))
                    if not parity or all(x['pass']=='1' for x in parity)!=(row['state']=='completed_pass'):
                        issues.append(f'{aid}: GPU numeric evidence disagrees with audit status')
            except (ValueError,KeyError,StopIteration) as e: issues.append(f'{aid}: invalid or missing evidence: {e}')
    for p in csv_data(dest/'paired-trials.csv'):
        if p['same_input']!='True': issues.append(f"{p['arm']}: mismatched paired target/input")
    if issues: raise ValueError('E28 acceptance not verified:\n- '+'\n- '.join(issues))
    print(f"E28 verified: {summary['completed']} completed, exact target and render ledger checks passed.")


def figures(out,dest,trials):
    from PIL import Image, ImageDraw
    figures=dest/'figures';figures.mkdir(exist_ok=True);rows=[]
    options=[r for r in trials if r['state'].startswith('completed') and (root_result(out,r)/'gt-v0.png').is_file()]
    for stage, passed in [('R',True),('R',False),('A1',True),('A1',False),('D2',True),('D2',False),('D3',True),('D3',False),('E1',True),('E1',False),('E2',False)]:
        r=next((r for r in options if r['stage']==stage and r['pass']==passed),None)
        if r is None: continue
        d=root_result(out,r); imgs=[(d/f'{q}-v{v}.png',q,v) for v in (0,3) for q in ('initial','gt','final')]
        if not all(p.is_file() for p,_,_ in imgs): continue
        tw,th=350,200;canvas=Image.new('RGB',(tw*3,(th+24)*2+28),'#161b22');draw=ImageDraw.Draw(canvas)
        draw.text((8,7),f"{r['id']}   Final F {r['loss']:.4g}   Cameras {r['cameras']}",fill='white')
        for i,(path,label,v) in enumerate(imgs):
            x=(i%3)*tw;y=(i//3)*(th+24)+28; img=Image.open(path).convert('RGB').resize((tw,th),Image.Resampling.LANCZOS)
            canvas.paste(img,(x,y));draw.text((x+8,y+th+5),f"{'retake' if v==0 else 'held out'} / {label}",fill='white')
        rel=f"figures/{r['id']}.jpg";canvas.save(dest/rel,quality=90,optimize=True)
        rows.append(dict(arm=r['id'],state=r['state'],path=rel,compiled_from=[path.name for path,_,_ in imgs]))
    dump(dest/'figures-index.json',rows)
    return rows


def readme(dest,ss,proof,trials,plots,issues,findings):
    lines=['# E28：原生 Unity 灯阵探索与参数扩展','',
           f"冻结基线：`{ss['baseline']}`。渲染目标为 Unity URP Native Linear HDR RGB；步骤预算按实际优化相机图计数，离线捕获和独立复拍另计。",
           '',f"**完成 {ss['completed_required']}/{ss['required']} 个应执行臂**；另有 {ss['completed']-ss['completed_required']} 个保留的附加对照。匹配目标在线恢复 {ss['recovered']}/{ss['matched_trials']}，该比例按试次而不是独立场景计。实验策略仍为研究选项，Unity 默认求解路径未替换。",
           '', '## 对照有效性', '',
           f"历史快照参数来自 E27 归档成员；{ss['historic_exact_targets']}/{ss['historical_cases']} 个复拍目标与对应 E27 HDR 哈希一致。E27 未存足三视角原始 HDR；哈希不同的结果只能解释为同一 E28 新冻结目标内的配对，不能当作 E27 精确像素复跑。",
           'E27 停滞快照没有完整的在线 LM 状态；更早的 E25 有阻尼／半径日志，但缺少可回放的完整状态和原始目标，不能把 A1 冷重启记作 A0 续跑。A0 缺口单列。',
           '快照搜索只计算快照之后的图数；能追溯的到达成本单列。首次已评分候选、首次 incumbent 和最终输出是三个不同事件。',
           '', '## 实验与结果', '', '| 阶段 | 应执行 | 完成 | 达标/完成（审计通过也计入此栏） | 问题 |','|---|---:|---:|---:|---|']
    motives={'R':'复拍目标下的旧案例与算法回归','A1':'坐标、正交、组合及曲率方向的成本和质量','A2':'最低 F 单候选与多支短程联合精修','B':'停滞触发、预留成本与单视角临时目标','B2':'单视角无改善时的双视角条件诊断','C':'CMA 与 LM 预算拆分；LOIR 启发的局部 CDF','D1':'Spot 原生 API、方向列、Gram 秩和 GPU 数值','D1W':'7D 白光与 4D/6D 子空间谱、极端朝向及真实 GPU 提案验收','D2':'两个场景的单灯方向与联合恢复','D2X':'入选方向模型在其余匹配起点的补全','D3':'双灯重叠与 Point/Spot 混合阶梯','D4':'内外锥角与强度／方向耦合','E1':'独立 GT 灯阵与跨场景','E2':'曝光、白平衡与显示映射偏差（参数只诊断）','F':'数值、热身后墙钟与既有成功案例回归'}
    for key,ss0 in ss['stages'].items(): lines.append(f"| {key} | {ss0['required']} | {ss0['completed']} | {ss0['passes']}/{ss0['completed']} | {motives.get(key,'')} |")
    def table(stages, topic):
        picks=[t for t in trials if t['stage'] in stages and t['state'].startswith('completed') and t['cameras']]
        if not picks: return
        lines.extend(['',f'### {topic}','','| 起点 | 策略 | 最终达标/完成 | 中位实际图数 | 中位最终 F | 中位留出 Log NRMSE |','|---|---|---:|---:|---:|---:|'])
        groups=collections.defaultdict(list)
        for t in picks: groups[(t['case'],t['label'])].append(t)
        for (k,p),rs in groups.items():
            med=lambda col: statistics.median(float(r[col]) for r in rs if finite(r.get(col))) if any(finite(r.get(col)) for r in rs) else float('nan')
            lines.append(f"| {k} | {p} | {sum(r['pass'] for r in rs)}/{len(rs)} | {med('cameras'):.0f} | {med('loss'):.5g} | {med('heldLog'):.4g} |")
    for stage,title in [(('R',),'回归'),(('A1','A2'),'方向消融与多候选'),(('B','B2'),'自适应与视角分支'),(('C',),'CMA 和局部 CDF'),(('D2','D2X','D3','D4'),'Spot 与混合灯阵'),(('E1',),'独立 GT'),(('F',),'CPU / GPU')]: table(stage,title)
    mismatch=[t for t in trials if t['stage']=='E2' and t['state'].startswith('completed')]
    if mismatch:
        lines.extend(['','### 非匹配目标：仅图像与参数偏差诊断','',
                      '| 起点与映射 | 策略 | F | 留出 Display NRMSE | 最大强度相对偏差 |','|---|---|---:|---:|---:|'])
        for r in mismatch:
            lines.append(f"| {r['case']} | {r['label']} | {r['loss']:.5g} | {r['heldDisplay']:.4g} | {r['maxRelative']:.2%} |")
    if findings:
        lines.extend(['','## 同预算观察','']+findings)
    if proof:
        lines.extend(['','## 实测推进记录','',f"A 方向池：`{proof.get('pool')}`；B 独立集策略：`{proof.get('policy')}`；Spot 方向模型：`{proof.get('direction')}`。空值表示前置结果未齐。",''])
        for k,v in proof.get('spot_gates',{}).items(): lines.append(f"- `{k}`：{'启动' if v else '未启动'}。")
        gp=proof.get('gpu_gram_gate',{})
        if gp:
            values='、'.join(f"{x['fraction']:.1%}" for x in gp['repeats']) or '没有适用的混合 CPU 热重复'
            lines.append(f"- GPU Gram 条件：{values}；{'触发' if gp['launch'] else '未触发'}连续 20% 门槛。")
    if plots:
        lines.extend(['','## 原生渲染抽样',''])
        lines.extend(f"- [{r['arm']} · {r['state']}]({r['path']})" for r in plots)
    lines.extend(['','## 证据与验收','', '`manifest-status.csv` 逐臂区分完成但未达标、未触发、未执行、执行错误与采样失败。`paired-trials.csv` 只将同目标、同起点标为匹配。',
                  '`raw-parameters.zip` 保存参数、真实查询、部分代与拒绝候选。`frozen-baseline-train-targets.zip` 保留 E28 回归场景的三视角训练目标，不是 E27 原始目标。其他固定目标留在本地，有完整哈希索引；不提交迭代渲染图。',
                  '执行：`python mvp/blackbox_e28.py --project <隔离工程> --unity <Unity.exe> --output tmp/e28-fresh --sync`。对冻结资产和图像尺寸的检查随执行脚本运行。',
                  '验收：`python mvp/blackbox_e28.py --verify docs/blackbox-e28`。在必做臂缺失、超预算、台账不一致或历史目标无法逐像素核验时，该命令返回非零。',''])
    if issues:
        lines += ['已发现的台账问题：','']+[f'- {i}' for i in issues[:25]]+['']
    (dest/'README.md').write_text('\n'.join(lines),encoding='utf-8')


def lossless_baseline_train(out,dest,launch_rows,receipt_targets):
    keys={r['target_recipe_sha256'] for r in launch_rows if r['stage']=='R' and r.get('target_sha256')}
    if not keys: return
    low_bytes=448*256*3*3*4
    with zipfile.ZipFile(dest/'frozen-baseline-train-targets.zip','w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name in sorted(keys):
            with (out/'targets'/(name+'.rgb')).open('rb') as f: raw=f.read(low_bytes)
            if hashlib.sha256(raw).hexdigest()!=receipt_targets[name]['hash']:
                raise ValueError('Cannot archive changed target: '+name)
            z.writestr(name+'.rgb',raw)


def observations(out,trials,proof):
    selected=[]; findings=[]; groups=collections.defaultdict(list)
    for t in trials:
        if not t['state'].startswith('completed'): continue
        groups[t['stage'],t['label']].append(t)
        d=root_result(out,t); layout=csv_data(d/'layout-audit.csv')
        def add(source, axis, ordinal, loss):
            selected.append(dict(arm=t['id'],case=t['case'],source=source,ordinal=ordinal,axis=axis,full_f=loss,
                                 final_pass=t['pass'],lamp=layout[axis]['lamp'] if axis is not None else None,
                                 parameter=layout[axis]['coordinate'] if axis is not None else None))
        if t['label']=='B1' and t['stage'] in ('R','B'):
            ns=[q for q in csv_data(d/'exploration-trace.csv') if finite(q['full_f']) and float(q['full_f'])<float(q['incumbent_f'])]
            if ns:
                q=min(ns,key=lambda q:float(q['full_f']))
                add(q['source'],int(q['attempt'])//4 if q['source']=='coordinate' else None,q['attempt'],q['full_f'])
        details={(q['episode'],q['ordinal']):q for q in csv_data(d/'polling-trace.csv')}
        for q in csv_data(d/'poll-selected.csv'):
            p=details[q['episode'],q['ordinal']]
            add(q['source'],int(p['axis_or_basis']) if q['source']=='coordinate' else None,q['ordinal'],q['poll_f'])
    for k in ('WF35','new-4211','color-full-4211-xyziuv'):
        got=[r for r in selected if r['final_pass'] and r['case'] in (k,k+'-S')]
        if got:
            labels=sorted({r['source']+(f" L{r['lamp']}/{r['parameter']}" if r['lamp'] else '') for r in got})
            findings.append(f"- **{k}：** 最终达标的搜索臂记录到的首选方向为 {'、'.join(labels)}。候选归因与精修成本分开。")
    k1=groups['A2','K1']; k3=groups['A2','K3']
    if k1 and k3:
        found=lambda arms:sum(r['pass'] for r in arms)
        med=lambda arms:statistics.median(r['cameras'] for r in arms)
        findings.append(f"- **单候选与 Top-3：** K1 {found(k1)}/{len(k1)}、K3 {found(k3)}/{len(k3)}；总图数中位分别为 {med(k1):.0f} 和 {med(k3):.0f}。快照之前的历史成本不计入该比较。")
    for lab,r in proof.get('b_stats',{}).items():
        got=', '.join(f'{k} {v}' for k,v in r['recovered_by_case'].items() if v) or '无'
        findings.append(f"- **{lab}：** 难起点达标臂 {got}；成功组首次 incumbent 成本门槛{'满足' if r['preserve_first'] else '未满足'}，总图数中位比 {r['median_total_ratio']:.3g}。")
    for names,title in [(('C0','C1','C2','C3'),'CMA / LM'),(('H0','H1','H2','H3','H4','H5','H6'),'局部 CDF')]:
        stats=[]
        for label in names:
            r=groups['C',label]
            if r: stats.append(f"{label} {sum(t['pass'] for t in r)}/{len(r)}，中位 F {statistics.median(t['loss'] for t in r):.3g}")
        if stats: findings.append(f"- **{title}：** {'；'.join(stats)}。")
    if groups['C','C0']:
        findings.append('- **历史 X3 独立列报：** E27 的先 LM 再 CMA（固定三种子）为 0/3，各 4,578 图；不是 E28 直接 CMA→LM 的同目标等价臂。')
    if groups['C','C0-double']:
        r=groups['C','C0-double'][0]
        findings.append(f"- **CMA 加倍预算诊断：** 仅种子 1701，使用 {r['cameras']} 图，最终{'达标' if r['pass'] else '未达标'}；不进入 4,725 图排名。")
    angle_only=groups['D4','outer-only-hard']+groups['D4','outer-only-anchored']
    if angle_only:
        combined=[t for t in groups['D4','hard']+groups['D4','anchor'] if '-cones-' in t['case']]
        findings.append(f"- **锥角：** 只打开外锥角 {sum(r['pass'] for r in angle_only)}/{len(angle_only)}；同时开放内外锥角与既有自由度 {sum(r['pass'] for r in combined)}/{len(combined)}。七灯实验未开放锥角。")
    for level,d in proof.get('spot_stats',{}).items():
        if isinstance(d,dict): findings.append(f"- **Complex {level}：** Hard 方向 {d['C3-H']}/4；同两起点 Hard {d['C3-H-paired']}/2、Anchored Off {d['C3-A']}/2。")
    for level,data in proof.get('spot_chosen_matched',{}).items():
        findings.append(f"- **Spot {level} 推进门槛：** 入选 `{data['model']}`，{data['chosen_pass']}/{data['chosen_cases']} 达标；完成 {data['chosen_complete']}/{data['chosen_cases']}。")
    for level,data in proof.get('spot_ladder_scores',{}).items():
        if data['C3'] is not None or data['adaptive'] is not None:
            n=4 if level=='double' else 2
            findings.append(f"- **{level}：** C3 {data['C3']}/{n}，冻结搜索 {data['adaptive']}/{n}。两种方法分别对账，不把不同方法按样本拼成通过率。")
    profiles={}
    for r in groups['F','CPU-1']+groups['F','CPU-2']+groups['F','CPU-3']+groups['F','GPU-1']+groups['F','GPU-2']+groups['F','GPU-3']:
        profiles.setdefault(r['case'],collections.defaultdict(list))[r['label'][:3]].append(r)
    for k,methods in profiles.items():
        if methods.get('CPU') and methods.get('GPU'):
            c=statistics.median(r['optimizationSeconds'] for r in methods['CPU']); g=statistics.median(r['optimizationSeconds'] for r in methods['GPU'])
            findings.append(f"- **{k} CPU/GPU：** 优化墙钟中位 {c:.2f} s / {g:.2f} s，各 {len(methods['CPU'])}/{len(methods['GPU'])} 次；达标 {sum(r['pass'] for r in methods['CPU'])}/{len(methods['CPU'])} 和 {sum(r['pass'] for r in methods['GPU'])}/{len(methods['GPU'])}。")
    for scene in ('complex','classroom','room'):
        for label in ('C3','adaptive'):
            e=[r for r in groups['E1',label] if r['case'].startswith(scene) and '-GT-P' in r['case']]
            if e: findings.append(f"- **独立 {scene} / {label}：** {sum(r['pass'] for r in e)}/{len(e)} 个有效试次达标，覆盖 {len({r['case'] for r in e})} 个不同起点。")
    return selected,findings


def export(out,dest):
    dest.mkdir(parents=True,exist_ok=True)
    revisions=sorted(out.glob('experiment-manifest*.json'),key=lambda p:p.stat().st_mtime_ns)
    manifest=read(revisions[-1]); arm_set=manifest['arms']; by_case={c['id']:c for c in manifest['cases']}
    latest=read(out/'gates.json') if (out/'gates.json').is_file() else dict(decisions={},measured={})
    receipts,cases=launch_index(out); trial=[]; statuses=[]; sums={}; combined=collections.defaultdict(list); issues=[]
    targets={p.stem:read(p) for p in (out/'targets').glob('*.json')}
    for file in revisions:
        name = 'experiment-manifest-r1-original.json' if len(revisions)>1 and file.name=='experiment-manifest.json' else file.name
        (dest/name).write_bytes(file.read_bytes())
    dump(dest/'experiment-manifest.json',manifest)
    with zipfile.ZipFile(dest/'raw-parameters.zip','w',compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for a in arm_set:
            d=root_result(out,a); rp=d/'result.json'; r=read(rp) if rp.is_file() else None; g=latest['decisions'].get(a['id'],{})
            k=counters(a,by_case[a['case']],r,g);statuses.append(k);s=sums.setdefault(a['stage'],dict(required=0,completed=0,passes=0,states={}));s['required']+=int(k['required_now']);s['states'][k['state']]=s['states'].get(k['state'],0)+1
            frozen=receipts.get(a['id'],{}); c=by_case[a['case']]
            scope='audit' if a['policy'] in ('e28-spot-audit','e28-parity') else 'mismatch' if a['stage']=='E2' else 'snapshot_increment' if c['id'].endswith('-S') else 'original_start'
            data=dict(r or {},id=a['id'],stage=a['stage'],case=a['case'],label=a['label'],method=a['method'],policy=frozen.get('policy',a['policy']),seed=a['seed'],cap=a['cap'],
                      state=k['state'],reason=k['reason'],scope=scope,target_sha256=frozen.get('target_sha256'),initial_sha256=frozen.get('initial_sha256'),
                      historical_target_sha256=c.get('historical_target_sha256'),historic_exact_target=frozen.get('historic_exact_target'),
                      historical_cost_kind=c.get('historical_cost_kind'),historical_cameras=c.get('historical_cameras'),revision=frozen.get('launch_file',''))
            if k['state'].startswith('completed'):
                data['pass']=k['state']=='completed_pass'
                s['completed']+=1;s['passes']+=int(data['pass'])
                e=lambda name, f: f(r[name]) if r.get(name) else None
                data.update(medianCm=e('positionCm',statistics.median),medianRelative=e('intensityRelative',statistics.median),medianColor=e('colorError',statistics.median),
                            direction_max=e('directionDegrees',max),outer_max=e('outerDegrees',max),inner_max=e('innerDegrees',max),**combined_metrics(d))
                ip=d/'frozen-render-inputs.json';issues+=ledgers(a,r,csv_data(d/'query-log.csv'),csv_data(d/'profiling.csv'),read(ip) if ip.is_file() else None,frozen)
            trial.append(data)
            for name in RESULT_FILES:
                p=d/name
                if not p.is_file(): continue
                z.write(p,p.relative_to(out).as_posix())
                if name.endswith('.csv') and name not in ('target.csv','query-log.csv','cma-draws.csv','branch-trace.csv','checkpoints.csv','exploration-trace.csv'):
                    combined[name].extend(csv_data(p))
        for p in list(out.glob('frozen-*.json'))+list((out/'targets'/'fixtures').rglob('*.csv'))+list((out/'targets'/'fixtures').rglob('*.json')):
            z.write(p,p.relative_to(out).as_posix())
        for p in (out/'superseded').rglob('*'):
            if p.is_file() and p.suffix in ('.json','.csv'): z.write(p,p.relative_to(out).as_posix())
    for name,rows in combined.items(): write_csv(dest/name,rows)
    write_csv(dest/'manifest-status.csv',statuses);write_csv(dest/'trials.csv',trial,TRIAL_FIELDS);write_csv(dest/'paired-trials.csv',paired(trial))
    write_csv(dest/'spot-trials.csv',[r for r in trial if r['stage'].startswith('D')],TRIAL_FIELDS)
    write_csv(dest/'generalization-trials.csv',[r for r in trial if r['stage'].startswith('E')],TRIAL_FIELDS)
    branches=[dict(r,kind=name) for name in ('top-k.csv','view-branches.csv','branches.csv') for r in combined[name]];write_csv(dest/'branch-outcomes.csv',branches)
    write_csv(dest/'query-log-index.csv',[dict(arm=a['id'],member=f"arms/{a['id']}/query-log.csv",cameras=a.get('cameras')) for a in trial if a.get('cameras') is not None]);
    curves=[]
    for a in arm_set:
        if a['stage']!='A1': continue
        rows=[p for p in csv_data(root_result(out,a)/'polling-trace.csv') if finite(p['full_f'])]
        for n in (16,32,64,128):
            x=rows[n-1] if n<=len(rows) else None
            curves.append(dict(arm=a['id'],real_candidates=n,cameras=x['cameras'] if x else None,best_f=x['best_f'] if x else None,covered=bool(x)))
    write_csv(dest/'polling-common-cost.csv',curves)
    dump(dest/'frozen-render-inputs-index.json',dict(arms=receipts,targets=targets))
    dump(dest/'gates.json',latest);dump(dest/'independent-rigs.json',[v for v in cases.values() if v.get('e28Fixture')=='independent'])
    dump(dest/'render-environment.json',dict(target_capture=sorted({(t['unity'],t['gpu'],t['driver'],t['api']) for t in targets.values()}), assets=manifest['assets'], unity_project='isolated E24-compatible',optimization_mapping='per-view frozen signed log, or declared fixed display mapping'))
    historical={r['case']:bool(r['historic_exact_target']) for r in trial if r.get('historical_target_sha256') and r.get('target_sha256')}
    matched=[r for r in trial if r['state'].startswith('completed') and r['scope'] not in ('audit','mismatch')]
    ss=dict(baseline=manifest['baseline'],rows=len(statuses),required=sum(r['required_now'] for r in statuses),completed=sum(s['completed'] for s in sums.values()),
            completed_required=sum(r['required_now'] and r['state'].startswith('completed') for r in statuses),
            matched_trials=len(matched),recovered=sum(r['pass'] for r in matched),historical_cases=len(historical),historic_exact_targets=sum(historical.values()),
            historical_target_exact_all=bool(historical) and all(historical.values()),stages=sums,ledger_errors=issues)
    dump(dest/'stage-summary.json',ss)
    plots=figures(out,dest,trial); picks,findings=observations(out,trial,latest['measured'])
    write_csv(dest/'search-attribution.csv',picks)
    lossless_baseline_train(out,dest,receipts.values(),targets)
    readme(dest,ss,latest['measured'],trial,plots,issues,findings)
    print(json.dumps({k:ss[k] for k in ('required','completed_required','recovered','historic_exact_targets','historical_cases','ledger_errors')},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path);p.add_argument('--dest',type=Path,required=True);p.add_argument('--verify',action='store_true');a=p.parse_args();
    verify(a.dest) if a.verify else export(a.output,a.dest)
