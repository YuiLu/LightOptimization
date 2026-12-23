"""After sealing, compare identical TRAINING interventions in the A deployment ledger.
This sensitivity pass never changes a blind choice or asks Unity to render extra frames.
"""
import numpy as np
from e39_replay import D,W,out,rows,sha,read
from e39_metrics import data,similarity,compact,code,frame
from blackbox_e38_o_evaluate import display
from e39_analysis import winner

B=W/'V'
O=B/'online'
E=B/'evaluator'


def relative(x,y):
    return float(np.linalg.norm(x.astype(float)-y)/max(np.linalg.norm(y.astype(float)),1.e-12))


def measure():
    locked=rows(D/'risk-blind.csv')
    assert read(D/'risk-freeze.json')['scores']==sha((D/'risk-blind.csv').read_bytes())
    limits=read(D/'protocol.json')['noise']
    samples=[];GT=[]
    for truth in read(D/'protocol.json')['order']:
        f=frame(E/'train'/truth,'full')
        x=frame(E/'score-A'/truth,'full')[2:]
        GT.append(dict(key=truth,relative=relative(x,f),train_sha=sha(f.tobytes()),deploy_sha=sha(x.tobytes())))
    for old in locked:
        key=old['id']
        n=int(old['n'])
        first,delta=data(O/'warning'/key)
        f,r=data(E/'score-A'/key)
        f=f[2:2+n];r=r[:,2:2+n]
        err=[relative(first[i],f[i]) for i in range(n)]
        diffs=[relative(first[j]-delta[k,j],f[j]-r[k,j]) for k in range(7) for j in range(n)]
        gram=r.reshape(7,-1)@r.reshape(7,-1).T
        score,i,j,norm=similarity(gram)
        y=frame(O/'targets',old['key']+'-1')[0]
        power=(r[:,0]**2).sum(1)
        meas=dict(id=key,key=old['key'],n=n,full_relative=max(err),max_dim_relative=max(diffs),
                  audit_flag=max(err+diffs)>1e-5,full_sha=sha(f.tobytes()),norms=compact(norm),gram=compact(gram),
                  score=score if norm.min()>limits['d_noise'] else None,
                  pair=code([i,j]) if norm.min()>limits['d_noise'] else '',
                  share=power.max()/power.sum(),mse=float(np.square(display(f[0].astype(float))-y).mean()),
                  original_score=old['score'],original_mse=old['mse'],original_pair=old['pair'],
                  original_pick=old['risk_pick'],original_mse_pick=old['mse_pick'])
        samples.append(meas)
    for a,b in zip(samples[::2],samples[1::2],strict=True):
        for key,col in [('score','pick'),('share','share_pick'),('mse','mse_pick')]:
            a[col]=b[col]=winner(a[key],b[key],limits['score_noise'] if key=='score' else 1.e-12)
    out('training-recheck.csv',samples)
    out('gt-recheck.csv',GT)
    print('GT max repeat',max(t['relative'] for t in GT))
    print('Max dim',max(t['max_dim_relative'] for t in samples))
    for row in samples:
        if row['audit_flag'] or row['original_pick']!=row['pick'] or row['original_mse_pick']!=row['mse_pick']:
            print(row['id'],row['full_relative'],row['original_pick'],row['pick'],row['original_mse_pick'],row['mse_pick'],row['original_pair'],row['pair'])


if __name__=='__main__': measure()
