"""Post hoc diagnostics only. No decisions refer to these columns or crops."""
from e40_base import *
from e40_examples import plate
from blackbox_e38_o_evaluate import display

def measure():
    records=[]
    for r in rows(D/'paired-60.csv'):
        m=r['material']
        folder=E/('p0-'+m)
        def held(name):
            return np.fromfile(folder/name/'full.rgb','<f4').reshape(-1,N,3).astype(float)[-2:]
        g,p=held(r['key']),held(r['id'])
        squared=((p-g)**2).sum(2)
        ref=(g*g).sum((1,2))
        score=np.sqrt(squared.sum(1)/ref)
        assert np.isclose(score.max(),float(r['raw']))
        for j,v in enumerate(H):
            sq=squared[j]
            top=np.sort(sq)[::-1]
            pixel=int(sq.argmax())
            records.append(dict(id=r['id'],key=r['key'],method=r['method'],material=m,view=v,
                is_worst=j==int(score.argmax()),raw=score[j],sse=sq.sum(),reference_ss=ref[j],
                display_mse=np.square(display(p[j])-display(g[j])).mean(),
                peak_gt=g[j].max(),peak_return=p[j].max(),peak_error_pixel=pixel,
                peak_error_row_top=255-pixel//448,peak_error_col=pixel%448,
                **{'top'+str(k)+'_fraction':top[:k].sum()/sq.sum() if sq.sum()>0 else None for k in (1,10,115)}))
    out('pixel-energy.csv',records)
    severe=[r for r in rows(D/'contrasts.csv') if r['group']=='H-C' and r['metric']=='raw' and r['severe']=='True']
    if not severe: return
    a=max(severe,key=lambda r:float(r['delta']))
    t=next(r for r in records if r['id']==a['test'] and r['is_worst'])
    folder=E/'p0-C'
    x=int(np.clip(t['peak_error_col']-32,0,448-64))
    y=int(np.clip(255-t['peak_error_row_top']-18,0,256-36))
    def plot(name):
        f=np.fromfile(folder/name/'full.rgb','<f4').reshape(-1,256,448,3)[-2+H.index(t['view'])]
        part=f[y:y+36,x:x+64].repeat(7,axis=0).repeat(7,axis=1)
        return display(f),display(np.pad(part,((2,2),(0,0),(0,0)))),float(f.max())
    columns=[plot(a[k]) for k in ('key','reference','test')]
    names=['Reference GT','C3','H1']
    plate('highlight.png',a['key']+'     /     C/C     /     V'+str(t['view']),
        'Same exposure in all columns. Bottom row enlarges the same 64 x 36 pixels by 7x. Peaks are linear HDR channel maxima for the full view.',
        [[(label,img) for label,(img,_,_) in zip(names,columns)],
         [(f'{label}     Peak {peak:.3f}',crop) for label,(_,crop,peak) in zip(names,columns)]])

if __name__=='__main__': measure()
