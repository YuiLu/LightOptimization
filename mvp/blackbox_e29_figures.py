"""Render small, reproducible scientific figures from E29 native receipts."""
import csv
import io
import math
import zipfile
from pathlib import Path

import numpy as np


def figures(dest, table, trials):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image

    folder=dest/'figures'; folder.mkdir(exist_ok=True)
    index=[]
    colors={'A0':'#667482','A1':'#7258ad','A2':'#007c7a','A3':'#c65724'}
    def emit(fig,name):
        p=folder/name; fig.savefig(p,dpi=150,bbox_inches='tight');plt.close(fig);index.append(p)
    by_trial={r['id']:r for r in trials}; a='CF-O'
    src=[r for r in trials if r['stage']=='A' and r['case']==a]
    if src:
        fig,ax=plt.subplots(figsize=(7,3.6),layout='constrained');seen=set()
        with zipfile.ZipFile(dest/'raw-parameters.zip') as z:
            for r in src:
                f=[];c=[]; label=r['label']
                raw=z.read(f"arms/{r['run_id']}/query-log.csv").decode('utf-8-sig')
                for q in csv.DictReader(io.StringIO(raw)):
                    try: y=float(q['full_f']); n=int(q['cameras'])
                    except ValueError: continue
                    if n and math.isfinite(y) and (not f or y<f[-1]): c.append(n);f.append(max(y,1e-15))
                if f: ax.step(c,f,where='post',label=label if label not in seen else None,color=colors[label],alpha=.75)
                if r['firstIncumbentCamera']>0:
                    x=r['firstIncumbentCamera'];y=min(y for n,y in zip(c,f) if n<=x);ax.scatter(x,y,s=18,color=colors[label],zorder=5)
                seen.add(label)
        ax.set(title='CF-O | same starting point; each line is one run',xlabel='Native training camera images',ylabel='Lowest scored training F',yscale='log'); ax.grid(alpha=.2);ax.legend(ncol=4)
        emit(fig,'cf-o-loss.png')
    scan=table.get('weak-direction-scan',[])
    focus=('complex-cones-L5','complex-mix-p1','complex-mix-C-p2')
    selected={name:[q for q in scan if q['arm']==f'B-{name}-at-final-H1' and q['legal']=='1'] for name in focus}
    if any(selected.values()):
        fig,grid=plt.subplots(2,3,figsize=(10,5.4),layout='constrained',squeeze=False)
        for (name,rr),xx,yy in zip(selected.items(),grid[0],grid[1]):
            for n,(axis,c) in enumerate(zip(sorted({r['index'] for r in rr},key=int),('#007c7a','#7258ad','#c65724'))):
                q=sorted((r for r in rr if r['index']==axis),key=lambda r:float(r['scale']));x=[float(r['scale']) for r in q]
                xx.plot(x,[float(r['measured_f']) for r in q],'o-',c=c,label=('weak 1','weak 2','strong')[n]);yy.plot(x,[100*float(r['held_log']) for r in q],'o-',c=c)
            xx.set(title=name,yscale='log');xx.grid(alpha=.2);yy.grid(alpha=.2);yy.set_xlabel('Trust-scale multiplier')
            if rr: xx.legend(fontsize=7)
        grid[0,0].set_ylabel('Measured training F');grid[1,0].set_ylabel('Held-out Log NRMSE (%)')
        emit(fig,'spot-weak-directions.png')
    views=table.get('spot-view-spectrum',[])
    if views:
        fig,axes=plt.subplots(1,2,figsize=(8.8,3.5),layout='constrained')
        for ax,name in zip(axes,('complex-mix-p1','complex-cones-L5')):
            for p in views:
                if p['arm']!=f'B-{name}-at-final-H1': continue
                vals=np.fromstring(p['trust_singular'],sep=';')[::-1]
                if not len(vals): continue
                ax.semilogy(np.arange(1,len(vals)+1),np.maximum(vals,1e-12),'.-',label='Train '+p['view'])
            ax.set(title=name,xlabel='Singular value index'); ax.grid(alpha=.2)
            if ax.lines: ax.legend(fontsize=8)
        axes[0].set_ylabel('Scale-normalized native Jacobian singular value')
        emit(fig,'spot-per-view-spectrum.png')
    profile={q['run_id']:q for q in table.get('profiling',[])}
    p=[(r,profile[r['run_id']]) for r in trials if r['stage']=='D' and r['case']=='OK20' and r['method']=='C3' and r['run_id'] in profile]
    if p:
        fig,ax=plt.subplots(figsize=(6.5,3.4),layout='constrained');x=[r['label'].split('-')[-1] for r,_ in p]; z=np.zeros(len(p));
        for key,label,color in [('render_s','Render','#006f99'),('readback_s','Readback','#52a1c4'),('mapping_fd_s','Map / FD','#007c7a'),('gram_gradient_s','Gram / gradient','#7258ad')]:
            h=np.array([float(q[key]) for _,q in p]);ax.bar(x,h,bottom=z,label=label,color=color);z+=h
        total=np.array([float(q['opt_wall_s']) for _,q in p]);ax.bar(x,np.maximum(total-z,0),bottom=z,label='Other online',color='#aebac2')
        ax.set(ylabel='Seconds',title='OK20 | online wall-time decomposition');ax.legend(ncol=2,fontsize=8);emit(fig,'point-costs.png')
    for aid in ('A-CF-O-A2-s1701','R-complex-S2-L5-p2-baseline','C-off-complex-mix-p2-Off-Off-double'):
        root=folder/aid
        if not (root/'gt-v0.png').is_file(): continue
        fig,axes=plt.subplots(2,4,figsize=(10,4.25),layout='constrained')
        for v,line in zip((0,3),axes):
            images=[np.asarray(Image.open(root/f'{phase}-v{v}.png').convert('RGB'),dtype=np.float32)/255 for phase in ('gt','initial','final')]
            difference=np.clip(5*np.abs(images[2]-images[0]),0,1)
            for a,img,name in zip(line,images+[difference],('Reference','Initial','Lowest F','Display |diff| × 5')):
                a.imshow(img);a.set_title(('Train' if v==0 else 'Held')+' · '+name,fontsize=8);a.axis('off')
        fig.suptitle(aid,fontsize=11);emit(fig,aid+'-comparison.png')
    return index
