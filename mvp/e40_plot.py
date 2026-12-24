"""One cell per GT and endpoint. Colors encode the sign and size of the paired reduction."""
from functools import lru_cache
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from e40_base import D,KEYS,rows

@lru_cache(None)
def font(size,bold):
    path=Path('C:/Windows/Fonts')/('msyhbd.ttc' if bold else 'msyh.ttc')
    if not path.exists():
        path=Path('/usr/share/fonts/opentype/noto')/('NotoSansCJK-Bold.ttc' if bold else 'NotoSansCJK-Regular.ttc')
    return ImageFont.truetype(str(path),size)

def comparison_map():
    values={(q['group'],q['key'],q['metric']):q for q in rows(D/'contrasts.csv')}
    stats={(q['group'],q['metric']):q for q in rows(D/'summary.csv') if q['scope']=='all'}
    groups=[('H-C','高光 C     C3 → H1'),('H-A','原材质 A     C3 → H1'),('T-C3','原材质 A     C3 → AL7-3')]
    if ('P1-C3','E_geo') in stats: groups.append(('P1-C3','C3 初选     V0 → 三镜'))
    metrics=[('E_geo','七灯'),('E_rest','其余六灯'),('raw','最坏留出')]
    bg='#ffffff'
    dark='#183147'
    muted='#426076'
    start=278
    width=346
    canvas=Image.new('RGB',(start+width*len(groups)+22,964),bg)
    d=ImageDraw.Draw(canvas)
    def label(x,y,v,n=23,b=False,ink=dark,anchor='lm'):
        d.text((x,y),v,fill=ink,font=font(n,b),anchor=anchor)
    label(32,46,'12 套灯阵的配对误差降幅',35,True)
    label(canvas.width-34,43,'E40-O     /     300 s',23,True,muted,'rm')
    label(34,100,'单位为 %。正值表示右侧方法误差更低。最坏留出取 V3、V4 中较大的线性 RGB 相对误差。',23,False,muted)
    label(35,196,'场景',21,True,muted)
    label(179,196,'灯阵',21,True,muted)
    for j,(_,title) in enumerate(groups):
        left=start+width*j
        d.rounded_rectangle((left,135,left+330,174),radius=6,fill='#183147')
        label(left+165,153,title,22,True,bg,'mm')
        for i,(_,caption) in enumerate(metrics):
            label(left+i*111+54,196,caption,21,True,muted,'mm')
    def cell(x,y,gain,flag,heavy):
        fill='#f0f3f6'
        ink=dark
        value='—'
        if gain not in ('',None):
            g=100*float(gain)
            value=(f'{g:+.1f}' if abs(g)<100 else f'{g:+.0f}').replace('-','−')
            if 0<abs(g)<.05: value=f'{g:+.2f}'
            t=min(1,abs(g)/50)
            dest=[155,222,210] if g>0 else [255,203,159]
            fill=tuple(round(q+t*(v-q)) for q,v in zip([242,245,248],dest))
            ink='#075953' if g>0 else '#833710' if g<0 else muted
        d.rounded_rectangle((x,y-20,x+107,y+22),radius=5,fill=fill,outline='#a33a1d' if flag else None,width=3)
        label(x+53,y-1,value,22 if len(value)<7 else 19,heavy or flag,ink,'mm')
    for i,k in enumerate(KEYS+['median']):
        last=i==12
        y=244+47*i+13*(i//4)
        if i%4==0:
            d.line((34,y-27,canvas.width-36,y-27),fill=dark if last else '#d1dbe4',width=2)
            if not last: label(34,y,['Inside Stage','Museum','Alchemist'][i//4],20,True)
        if last: label(34,y,'配对降幅中位数',24,True)
        else: label(179,y,['分散','重叠','强弱','遮挡'][i%4],22,False,muted)
        for j,(group,_) in enumerate(groups):
            for h,(m,_) in enumerate(metrics):
                row=stats[group,m] if last else values[group,k,m]
                gain=row['median_gain'] if last else row['gain']
                cell(start+j*width+h*111,y,gain,not last and m=='raw' and row['severe']=='True',last)
    label(34,920,'深框表示最坏留出同时恶化超过 25% 和 0.005。色深到 ±50% 封顶，数字保留实际降幅。',21,False,muted)
    canvas.save(D/'paired.png',optimize=True)

if __name__=='__main__': comparison_map()
