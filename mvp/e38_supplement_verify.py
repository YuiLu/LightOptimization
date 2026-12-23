"""Offline arithmetic checks for post-seal RGB controls, cubemap and matching diagnostics."""
import numpy as np
from blackbox_e38_o_verify import table,same,load,D


def verify():
    root='autolight/'
    original=table(root+'native-deployments')
    later=table(root+'redeployment')
    terms=table(root+'redeployment-terms')
    prim=[r for r in table(root+'replication') if r['status'].startswith('measured')]
    measured=[r for r in later if r['split']!='cycle']
    assert len(original)==len(measured)==72
    assert len(later)==72+sum(int(v['cycles']) for v in prim)
    assert len({(r['id'],r['view']) for r in later})==len(later)
    old={(r['id'],r['view']):r for r in original}
    for row in later:
        k=row['id'],row['view']
        if row['split']!='cycle':
            assert abs(float(row['original_display_mse'])-float(old[k]['display_mse']))<5e-8
            if float(row['local_or_dark_max_abs'])==0:
                assert row['eta']==old[k]['eta']
        avgs=[]; valid=True
        for side in ('coverage','precision'):
            selected=[r for r in terms if (r['id'],r['view'])==k and r['side']==side]
            if side=='precision':
                assert len(selected)==int(row['lamps'])
            values=[]
            for t in selected:
                a,b=float(t['numerator']),float(t['denominator'])
                if b>0:
                    same(1-a/b,t['agreement'])
                    values.append(1-a/b)
                else:
                    assert not t['agreement']
            assert len(selected)-len(values)==int(row['zero_gt' if side=='coverage' else 'zero_estimate'])
            if not selected or len(selected)>len(values):
                valid=False
                assert not row[side]
            else:
                same(np.mean(values),row[side])
            if values:
                avgs.append(np.mean(values))
        if len(avgs)==2:
            c,p=avgs
            score=2*c*p/(c+p) if c+p>0 else 0
            same(score,row['eta_nonzero_only'])
            if valid:
                same(score,row['eta'])
        if not valid:
            assert not row['eta']
    sizes=table(root+'basis-sweep')
    assert [int(q['basis']) for q in sizes]==[32,64,128,256,512,1024]
    for q in sizes:
        assert int(q['images'])==2*int(q['basis'])+29 and int(q['points'])==10000
    assert len(table(root+'ambient-calibration'))==48 and len(table(root+'main-light-control'))==8
    for kind in ('oracle','roma'):
        samples=table(root+'registration-'+kind)
        assert {(q['view'],float(q['offset_px'])) for q in samples}=={(t['view'],d) for t in prim for d in (0.,448*.066)}
        assert all(0<float(r['coverage'])<=1 and 0<=float(r['weighted_on'])<=1 for r in samples)
    print('Post-seal deployment',len(later),'measurements,',len(terms),'terms. Basis and matching coverage OK.')


if __name__=='__main__':
    verify()
