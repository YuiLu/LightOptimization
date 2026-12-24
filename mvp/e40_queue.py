"""Single local worker. Each stage is a separate process. Existing job records are immutable."""
import os,sys,subprocess,time,traceback
from pathlib import Path
from e40_base import W,ROOT,now,save,read

PLAN=['cold','precheck','prepare','lock','targets','native','al','seal','render','score','p1','finish']
def run():
    import msvcrt
    W.mkdir(exist_ok=True,parents=True)
    os.chdir(ROOT)
    handle=(W/'worker.lock').open('a+b')
    handle.seek(0)
    msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
    os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',LOKY_MAX_CPU_COUNT='4',
                      PYTHONIOENCODING='utf-8',PYTHONPATH='mvp;tmp/embree')
    phases=sys.argv[1:] or PLAN
    assert all(s in PLAN for s in phases) and sys.flags.optimize==0
    state=dict(pid=os.getpid(),started=now(),phases=phases)
    def event(stage,status,**extra):
        rec=dict(state,stage=stage,status=status,utc=now(),**extra)
        save(W/'status.json',rec,False)
        print(rec['utc'],stage,status,flush=True)
    for s in phases:
        done=W/'queue'/(s+'.json')
        if done.is_file(): continue
        event(s,'running')
        try:
            begin=time.monotonic()
            py=os.environ['E40_GPU'] if s=='al' else sys.executable
            module={'cold':'cold','precheck':'checks','seal':'seal','render':'eval','score':'eval',
                    'p1':'follow','finish':'report'}.get(s,'solve')
            log=W/(s+'.log')
            with log.open('ab',buffering=0) as f:
                f.write(('\n--- '+now()+' ---\n').encode())
                p=subprocess.Popen([py,'-u','mvp/e40_'+module+'.py',s],stdout=f,stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
                event(s,'running',child=p.pid)
                if p.wait(): raise RuntimeError('See '+str(log))
            save(done,dict(utc=now(),stage=s,seconds=time.monotonic()-begin))
        except BaseException as exc:
            event(s,'failed',error=str(exc))
            raise
        event(s,'complete')
    event(phases[-1],'finished')

if __name__=='__main__': run()
