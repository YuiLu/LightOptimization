"""Post-scoring attribution. No change to a physical mapping or the primary outcome."""
import itertools
import numpy as np
from e39_replay import D,rows,out
from e39_metrics import code,unpack
from e39_analysis import slots


def split(directory):
    lookup={(r['id'],r.get('material',r['id'][-1])):r for r in rows(D/directory/'matching.csv')}
    grams={(r['id'],r.get('material',r['id'][-1]),int(r['view'])):unpack(r) for r in rows(D/directory/'response-gram.csv')}
    lamps=[]
    for (name,m),row in lookup.items():
        gt,p,c=grams[name,m,3]+grams[name,m,4]
        diag=np.diag(p)
        pairs=np.asarray(list(itertools.combinations(range(7),2)))
        i,j=pairs.T
        for k,power in enumerate(np.diag(gt)):
            # Individual fits need not use a common permutation. This is a diagnostic lower bound only.
            base=power+diag-2*c[k]
            scores=base[i]+base[j]-power+2*p[i,j]
            a,b=int(base.argmin()),int(scores.argmin())
            def relative(x):
                return np.sqrt(max(0.,x)/power) if power>0 else None
            lamps.append(dict(id=name,material=m,gt=k+1,gt_energy=power,gt_fraction=power/np.trace(gt),
                geo_slot=slots(row,'geo')[k]+1,geo_error=relative(base[slots(row,'geo')[k]]),
                best_single=a+1,single_error=relative(base[a]),best_group=code(pairs[b]),
                group_error=relative(scores[b]),projection_of_all=c[k].sum()/power if power>0 else None,
                group_coverage=c[k,pairs[b]].sum()/power if power>0 else None))
    out(directory+'control-groups.csv',lamps)
    return lamps


if __name__=='__main__':
    for folder in ('replay/',''):
        if (D/folder/'matching.csv').exists():
            lamps=split(folder)
            main=[t for t in lamps if t['gt_fraction']>=.05]
            print('Largest pair improvement',max(main,key=lambda l:l['single_error']-l['group_error']))
            print('Least covered',min(main,key=lambda l:l['projection_of_all']))
