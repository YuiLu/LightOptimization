"""Display native linear buffers with the same exposure and the project display transform."""
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from e39_replay import D,W,rows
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
    d.text((24,18),'E39-O     /     '+title,fill='#f7f8f7',font=face(26,True))
    d.text((24,57),caption,fill='#b5c9d9',font=face(17))
    for j,row in enumerate(frames):
        for i,(tag,array) in enumerate(row):
            x=24+i*464
            y=98+j*312
            d.text((x,y),tag,font=face(17,True),fill='#85dcce' if i==0 else '#d6e3ed')
            panel.paste(pixels(array),(x,y+30))
    panel.save(ROOT/filename)


def assignment():
    r=next(t for t in rows(D/'replay/matching.csv') if t['id']=='room-x2-AL7-1-AA')
    a,d=data(W/'R/frames'/r['id'])
    b,g=data(W/'R/frames/room-x2-ref-A')
    geo,j=slots(r,'geo')[1],slots(r,'train')[1]
    lines=[]
    for i,v in ((1,3),(2,4)):
        lines.append([(f'V{v}    Reference lamp 2',display(g[1,i])),
                      (f'Geometry    Slot {geo+1}',display(d[geo,i])),
                      (f'Training response    Slot {j+1}',display(d[j,i]))])
    plate('assignment.png','Room x2     /     AL7-1     /     A/A',
          'Same lamps and exposure in every column. Linear response to 50% dimming, then display transform. Only the control assignment changes.',lines)


def recovery():
    candidates=rows(D/'paired-48.csv')
    successful=[v for v in candidates if v['physical']=='7']
    q=min(successful or candidates,key=lambda r:float(r['E_geo']))
    f,d=data(W/'V/evaluator/score-A'/q['id'])
    h,g=data(W/'V/evaluator/score-A'/q['key'])
    mask=next(r for r in rows(D/'matching.csv') if r['id']==q['id'] and r['material']=='A')
    j=np.argmax(np.linalg.norm(g[:,:2].reshape(7,-1),axis=1))
    s=slots(mask,'geo')[j]
    plate('recovery.png',q['id']+'     /     '+q['physical']+' of 7 physical matches',
          'Held view V3. Reference and return at identical exposure. Bottom row shows the strongest held-out lamp response.',
          [[('V3    Reference',display(h[0])),('Return',display(f[0]))],
           [(f'Reference lamp {j+1}    50% response',display(g[j,0])),(f'Physical slot {s+1}    50% response',display(d[s,0]))]])
    print('Complete recoveries',len(successful),'display case',q['id'])


def cornell():
    p=W/'F/main'
    v=np.load(p/'illustration.npz')
    a=np.load(p/'direct.npz')
    def scatter(x):
        raw=np.zeros((256*448,3))
        raw[a['pixels']]=display(x)
        return raw
    plate('cornell.png','Cornell     /     Fixed main-light probe',
          'Top row uses the project display transform. Bottom row shows direct radiance at the same 10,000 samples. Black includes unsampled pixels.',
          [[('Reference',v['target']),('Native    Hard',v['hard']),('Main off    diagnostic only',v['no_main'])],
           [('Native direct    Hard',scatter(a['native'])),('Proxy direct    Hard',scatter(a['proxy'])),
            ('Absolute direct error',scatter(abs(a['native']-a['proxy'])))]])


if __name__=='__main__':
    assignment()
    recovery()
    cornell()
