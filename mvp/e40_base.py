"""Shared I/O. The solver and scorer run in different processes."""
import csv,io,json,os,sys,time,zipfile
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from e39_replay import ROOT,read,rows,sha,W as OLD,D as PREV
W=ROOT/'tmp/e40-o'
D=ROOT/'docs/blackbox-e40-o'
R=W/'R'
O=W/'online'
E=W/'evaluation'
SOURCE='66dc66cd4a82c3dcea1ae2cef317b31a171568d6'
SPEC='80edb39e09c17de03ab4bcce09eb35fd4d735950d7b51dba905f4dbce9269270'
SCENES=['inside','museum','alchemist']
CLASSES=['spread','overlap','weak','occluded']
KEYS=[s+'-'+k for s in SCENES for k in CLASSES]
T=[0,5,6]
H=[3,4]
N=448*256
def now():
    return datetime.now(timezone.utc).isoformat()
def digest(p):
    return sha(p.read_bytes())
def encode(v):
    return json.dumps(v,allow_nan=False,separators=(',',':'),default=lambda a:a.tolist())
def put(p,b,frozen=False):
    p.parent.mkdir(parents=True,exist_ok=True)
    if frozen and p.exists():
        assert p.read_bytes()==b,p
        return
    tmp=p.with_name(p.name+'.partial')
    with tmp.open('wb') as f:
        f.write(b)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(p)
def save(p,obj,frozen=True):
    put(p,(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False,
                      default=lambda x:x.tolist())+'\n').encode(),frozen)
def out(name,records):
    buf=io.StringIO()
    fields=list(dict.fromkeys(k for r in records for k in r))
    assert fields,name
    writer=csv.DictWriter(buf,fields,lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
    put(D/name,buf.getvalue().encode())
def prior():
    for ln in (PREV/'hashes.txt').read_text().splitlines():
        h,k=ln.split('  ',1)
        assert digest(PREV/k)==h,k
def packs(which):
    return O/which
def order(which):
    # Alternate the leading method and material across scene and fixture.
    for i,k in enumerate(KEYS):
        for m in (('A',) if which=='p1' else ('C','A') if i%2==0 else ('A','C')):
            pair=('C3','H1') if (i+i//4+(m=='A'))%2==0 else ('H1','C3')
            for a in pair: yield k,m,a
def tag(which,k,m,a):
    return '-'.join([which,k,m,a])
def charge(d):
    return {k:float(v) for k,v in rows(d/'charge.csv')[0].items()}
