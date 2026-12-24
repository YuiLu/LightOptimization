"""Display native linear buffers with the same exposure and the project display transform."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from e40_base import D,W,rows,out,read
from e39_metrics import data
from e39_analysis import slots
from blackbox_e38_o_evaluate import display

ROOT=D/'examples'
ROOT.mkdir(exist_ok=True)


def pixels(rgb):
    return Image.fromarray(np.clip(np.rint(255*rgb.reshape(256,448,3)[::-1]),0,255).astype('u1'))


def face(size,bold=False):
    path=Path('C:/Windows/Fonts')/('segoeuib.ttf' if bold else 'segoeui.ttf')
    if not path.exists(): path=Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    return ImageFont.truetype(str(path),size) if path.exists() else ImageFont.load_default()


def plate(filename,title,caption,frames):
    cols=len(frames[0])
    w=cols*464+32
    panel=Image.new('RGB',(w,len(frames)*312+116),'#101a26')
    d=ImageDraw.Draw(panel)
    d.text((24,18),'E40-O     /     '+title,fill='#f7f8f7',font=face(26,True))
    d.text((24,57),caption,fill='#b5c9d9',font=face(17))
    for j,row in enumerate(frames):
        for i,(tag,array) in enumerate(row):
            x=24+i*464
            y=98+j*312
            d.text((x,y),tag,font=face(17,True),fill='#85dcce' if i==0 else '#d6e3ed')
            panel.paste(pixels(array),(x,y+30))
    panel.save(ROOT/filename)



def examples():
    tol=read(D/'protocol.json')['noise']['tie']
    by={(r['id'],r['material']):r for r in rows(D/'matching.csv') if r['stage']=='final'}
    transfer={(r['id'],r['material']):r for r in rows(D/'transfer.csv')}
    lamps={(r['id'],r['material'],int(r['lamp'])):r for r in rows(D/'edit-errors.csv')}
    pairs=[(r['reference'],r['test']) for r in rows(D/'contrasts.csv') if r['metric']=='E_geo' and not r['group'].startswith('P1')]
    candidates=[]
    for a,b in pairs:
        for m in 'ABC':
            if (a,m) not in by or (b,m) not in by: continue
            def value(k,field):
                r=transfer[k,m] if field=='worst' else by[k,m]
                return float(r[field]) if r[field] else None
            for category,x,y in [('appearance','worst','E_geo'),('edit','E_geo','worst'),('strong','E_strong','E_rest')]:
                if any(value(k,f) is None for f in [x,y] for k in (a,b)): continue
                dx=value(b,x)-value(a,x)
                dy=value(b,y)-value(a,y)
                if dx < -tol and dy > tol:
                    candidates.append(dict(category=category,reference=a,test=b,key=by[a,m]['key'],material=m,
                           improved=x,delta_good=dx,worse=y,delta_bad=dy))
    selected=[]
    for group in ('appearance','edit','strong'):
        sub=[r for r in candidates if r['category']==group]
        if not sub:
            selected.append(dict(category=group,count=0))
            continue
        top=min(sub,key=lambda r:(-r['delta_bad'],r['test'],r['reference'],r['material']))
        a,b,m,k=map(top.get,['reference','test','material','key'])
        j=int(float(transfer[b,m]['V4'])>float(transfer[b,m]['V3']))
        options=[i for i in range(1,8) if group!='strong' or i!=int(by[b,m]['strong'])]
        lamp=max(options,key=lambda i:float(lamps[b,m,i]['numerator']))
        base=W/'evaluation'/('p0-'+m)
        def parts(name):
            full,resp=data(base/name)
            slot=lamp-1 if name==k else slots(by[name,m],'geo')[lamp-1]
            return full[-2+j],resp[slot,-2+j],slot+1
        f,g,i=parts(k)
        u,x,p=parts(a)
        v,y,q=parts(b)
        labels=[a.split('-')[-1],b.split('-')[-1]]
        filename=group+'.png'
        plate(filename,k+'     /     V'+str(3+j)+'     /     material '+m,
            f"{a}  vs  {b}     |     50% dimming, same exposure. Bottom row shows absolute differences in linear response.",
            [[('Ground truth',display(f)),(labels[0],display(u)),(labels[1],display(v))],
             [(f'GT lamp {i}',display(g)),(f'{labels[0]} slot {p}',display(x)),(f'{labels[1]} slot {q}',display(y))],
             [('Between the two returns',display(abs(x-y))),('Reference error vs GT',display(abs(x-g))),('Test error vs GT',display(abs(y-g)))]])
        selected.append(dict(**top,count=len(sub),view=3+j,lamp=lamp,example='examples/'+filename))
    out('counterexamples.csv',selected)
    if candidates: out('counterexample-candidates.csv',candidates)

if __name__=='__main__': examples()
