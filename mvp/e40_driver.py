"""Run the same serial queue, including the two bounded Alchemist C recoveries.

Use one controller per workspace. No parameter search or scoring-based retries. Stop
on any different failure. All solver/evaluation work stays in separate processes.
"""
import subprocess,os,sys,shutil
from e40_base import *

def call(name,*args):
    return subprocess.run([sys.executable,'-u','mvp/e40_'+name+'.py',*args],stdin=subprocess.DEVNULL).returncode

def require(name):
    if call(name): raise RuntimeError(name+' failed; inspect the controller log')

def mismatches():
    root=O/'p0/solve'
    ids=set()
    for k,m,a in order('p0'):
        if a!='C3': continue
        p,q=[root/tag('p0',k,m,t) for t in ['C3','H1']]
        x,y=[(d/'first-center.csv').read_text().splitlines() for d in [p,q]]
        if x[0]!=y[0] or digest(p/'receivers.txt')!=digest(q/'receivers.txt'):
            raise ValueError('Unexpected initial coordinates or receiver difference')
        if x!=y: ids.add((k.split('-')[0],m))
    return ids

def reference_gaps():
    ids=set()
    for k in KEYS:
        for m in 'AC':
            a=np.fromfile(E/'targets'/(k+'-'+m)/'full.rgb','<f4').astype(float)
            b=np.fromfile(E/('p0-'+m)/k/'full.rgb','<f4',count=a.size)
            if np.linalg.norm(a-b)>np.linalg.norm(a)*1.e-5: ids.add((k.split('-')[0],m))
    return ids

def main():
    import msvcrt
    os.chdir(ROOT)
    W.mkdir(exist_ok=True,parents=True)
    with (W/'controller.lock').open('a+b') as guard:
        guard.seek(0)
        msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
        advance()

def advance():
    os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='4',
                      PYTHONIOENCODING='utf-8',PYTHONPATH='mvp;tmp/embree')
    if not (W/'queue/al.json').is_file():
        gpu=os.environ.get('E40_GPU',sys.executable)
        subprocess.run([gpu,'-c','import torch,e40_solve; assert torch.cuda.is_available()'],check=True)
        os.environ['E40_GPU']=gpu
    known={('alchemist','C')}
    if (W/'repair/plan.json').exists() and not (W/'repair/activate.complete.json').exists():
        require('repair')
        return
    code=call('queue')
    if not code: return
    state=read(W/'status.json')
    if state.get('status')!='failed': raise RuntimeError('Another worker owns the queue or startup failed')
    if (state['stage']=='seal' and not (O/'p0/sealed.json').exists()
            and not (W/'invalid').exists() and mismatches()==known):
        print(now(),'isolating Alchemist C before seal',flush=True)
        require('recheck')
        shell=shutil.which('pwsh') or shutil.which('powershell')
        subprocess.run([shell,'-NoProfile','-File',str(ROOT/'mvp/Resume-E40.ps1'),'-InstallOnly'],check=True)
        code=call('queue')
        if not code: return
        state=read(W/'status.json')
    if (state.get('status')=='failed' and state['stage']=='score' and not (D/'gates-p0.json').exists()
            and not (W/'repair/plan.json').exists() and reference_gaps()==known):
        print(now(),'checking all four Alchemist C targets before replacement',flush=True)
        require('reference')
        require('three')
        require('repair')
        return
    raise RuntimeError('Unexpected failure. No further attempts. See '+str(W/'status.json'))

if __name__=='__main__': main()
