"""Make compact same-rig tables directly from the numeric release."""
from e40_base import *

def fmt(v):
    return f'{float(v):.4f}' if v not in (None,'') else '—'

def pct(v):
    return f'{100*float(v):+.1f}%' if v not in (None,'') else '—'

def tables():
    decision=read(D/'gates.json')
    p0=rows(D/'paired-60.csv')
    p1=rows(D/'init-24.csv') if decision['trigger'] else []
    summary=rows(D/'summary.csv')
    v={(r['group'],r['metric'],r['scope']):r for r in summary}
    idx={r['id']:r for r in p0+p1}
    outmd=['# 每套灯阵的配对结果','',
        '按固定场景和灯阵顺序排列。每格左侧为对照，右侧为测试。误差越小越好。降幅逐套计算，负数表示测试更差。严重退化同时要求最坏 Raw 相对增加超过 25% 和绝对增加超过 0.005。','',
        '[逐项数值](contrasts.csv) · [场景与逐一剔除汇总](summary.csv) · [三镜初选触发结果](gates.json)','']
    for m in ('C','A'):
        outmd+=['## '+('高光 C/C' if m=='C' else '原材质 A/A')+'　C3 对 H1','',
            '| GT | E_geo | 降幅 | E_rest | 最坏 Raw | 严重退化 |',
            '|---|---:|---:|---:|---:|---:|']
        for key in KEYS:
            a,b=[idx[tag('p0',key,m,t)] for t in ('C3','H1')]
            def both(k):return fmt(a[k])+' → '+fmt(b[k])
            gain=1-float(b['E_geo'])/float(a['E_geo']) if float(a['E_geo'])>1.e-12 else None
            flag='是' if float(b['raw'])>max(float(a['raw'])*1.25,float(a['raw'])+.005) else '否'
            outmd.append(f"| {key} | {both('E_geo')} | {pct(gain)} | {both('E_rest')} | {both('raw')} | {flag} |")
        outmd+=['']
    outmd+=['## 三视角外观对照','',
        '三项依次列 C3、H1、AL7 在 A 起点精修后的结果。BC 为两种材质与两台留出的最大误差。','',
        '| GT | A 逐灯 E_geo | A 最坏 Raw | 插物 | BC |',
        '|---|---:|---:|---:|---:|']
    for key in KEYS:
        trio=[idx[tag('p0',key,'A',t)] for t in ('C3','H1','AL7')]
        cells=[' / '.join(fmt(r[f]) for r in trio) for f in ('E_geo','raw','insert','BC')]
        outmd.append('| '+key+' | '+' | '.join(cells)+' |')
    if p1:
        outmd+=['','## 初选换成三镜后的变化','',
            '同一 A 目标、同一求解器，左侧用 V0 初选，右侧用 V0、T1、T2 联合初选。','',
            '| GT | 初始最大位置偏差（米） | C3 终态 E_geo | H1 终态 E_geo | C3 最坏 Raw |',
            '|---|---:|---:|---:|---:|']
        for key in KEYS:
            def cell(a,k):return ' → '.join(fmt(idx[tag(q,key,'A',a)][k]) for q in ('p0','p1'))
            outmd.append('| '+key+' | '+' | '.join(cell(a,k) for a,k in [('C3','S0_d_max'),('C3','E_geo'),('H1','E_geo'),('C3','raw')])+' |')
    outmd+=['','## 去掉一个场景后是否仍然改善','',
        '每格为逐灯 E_geo 的胜次和配对相对降幅中位数。全部为 12 对，每个剔除组为 8 对。','',
        '| 对照 → 测试 | 全部 | 去掉 Inside Stage | 去掉 Museum | 去掉 Alchemist |','|---|---:|---:|---:|---:|']
    names={'H-C':'C 上 C3 → H1','H-A':'A 上 C3 → H1','T-C3':'A 上 C3 → AL7','T-H1':'A 上 H1 → AL7',
           'P1-C3':'C3 的 V0 → 三镜初选','P1-H1':'H1 的 V0 → 三镜初选'}
    for group,name in names.items():
        if not p1 and group.startswith('P1'):continue
        cells=[]
        for s in ['all']+['omit-'+k for k in SCENES]:
            r=v[group,'E_geo',s]
            cells.append(r['win']+'/'+r['count']+'，'+pct(r['median_gain']))
        outmd.append('| '+name+' | '+' | '.join(cells)+' |')
    put(D/'by-gt.md',('\n'.join(outmd)+'\n').encode())

if __name__=='__main__': tables()
