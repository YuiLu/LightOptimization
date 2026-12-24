"""Isolate each cold-start combination in its own Unity process."""
from e40_base import *
import e39_host as host
from blackbox_e38_o_x_host import cfg,overlay,staged,run_jobs,EXP,P

def cold_source():
    src=host.overlay()
    code=src[EXP].decode()
    for a,b in [('if(task.method!="risk") scene.Capture','if(task.method[0]==\'1\') scene.Capture'),
                ('if (fixedK && task.method!="risk")','if (fixedK && task.method[1]==\'1\')'),
                ('Render(rig,"full");','Render(rig,"full"); Render(rig,"again");'),
                ('Render(rig,"full"); Render(rig,"again");','Render(rig,"full"); Render(rig,"again");'),
                ('Render(half,"allhalf");','Render(rig,"last");')]:
        assert code.count(a)==1,a
        code=code.replace(a,b)
    src[EXP]=code.encode()
    return src

def cases():
    with zipfile.ZipFile(PREV/'solver.zip') as z:
        data=json.loads(z.read('sealed.json'))
    return {v['id']:v['rig'] for v in data['results'] if v['key'] in ('inside-spread','museum-spread') and v['n']==1}

def groups():
    for i in range(3):
        for key in cases(): yield f'ref-{i}-{key}',key,'11',i
    for i in range(3):
        for q in ('00','10','01','11'):
            for key in cases(): yield f'test-{q}-{i}-{key}',key,q,i

def frames():
    prior()
    data=cases()
    assert len(data)==4
    src=cold_source()
    save(R/'capture.json',{k:sha(v) for k,v in src.items()})
    with staged(P,src):
        for name,k,q,i in groups():
            task=host.cfg(k.split('-')[0],k,method=q,rig=data[k],x_edits=True)
            path=host.jobs(R/'cold',name,'x-render',[task])/k
            assert len(list(path.glob('*.rgb')))==10 and charge(path)['images']==10+q.count('1'),path

def steps():
    from blackbox_e38_o_probes import shifted
    models=read(PREV/'lm-models.json')
    tasks=[]
    for key in sorted({k.rsplit('-',1)[0] for k in models}):
        scene='room' if key.startswith('room') else 'complex'
        def task(m,rig): return cfg(scene,key+'-'+m,key[-1],rig=rig)
        center=models[key+'-C3']['center']
        tasks.append(task('ref',center))
        for a in ['C3','H1']:
            model=models[key+'-'+a]
            assert center==model['center']
            for f in [25,50,100]:
                tasks.append(task(a+'-'+str(f),shifted(center,np.asarray(model['step'])*(f/100))))
    with staged(P,overlay()):
        run_jobs(R,'steps','x-render',tasks)

if __name__=='__main__':
    frames()
    steps()
