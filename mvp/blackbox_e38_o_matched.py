"""Compare initial C3 and H1 proposals after matching physical norm at four frozen stalls."""
import numpy as np

from blackbox_e38_o_probes import (fixed,model_outputs,grab,PHYSICAL,shifted,from_vec,data_at,residual,
                                  read_frame,coords,pose,chart,nrmse,spectrum)
from blackbox_e38_o_native import E,B,P,staged,sources,run,rows,load,csv_out,write_frozen,DOC


def experiment(render):
    states=fixed(load(E/'selection.json')['tasks'])
    samples=[]; index={}
    noise={q['case']:float(q['noise_F']) for q in rows((DOC/'center-repeat.csv').read_bytes())}
    for name,t in states.items():
        if '-A' not in name:
            continue
        directions=[]
        for model in ('C3','H1'):
            center,span,j,g,b,r,trials=model_outputs(B/('B-model-'+model),t)
            step=from_vec(trials[0]['actual_step'])*span
            directions.append((model,step,np.linalg.norm(step/PHYSICAL),center,any(u['accepted']=='1' for u in trials)))
        assert np.array_equal(coords(directions[0][3]),coords(directions[1][3]))
        length=min(q[2] for q in directions)
        options=[center]
        lines=[]
        for factor in (.5,1.,2.):
            for model,v,size,_,accepted in directions:
                proposal=shifted(center,v*factor*length/size)
                lines.append(dict(case=name,model=model,nominal_length=length*factor,scale=factor,
                       original_length=size,index=len(options),accepted_in_first_model=accepted,
                       realized_length=np.linalg.norm((coords(proposal)-coords(center))/PHYSICAL)))
                options.append(proposal)
        samples.append(grab(t,options,3))
        index[name]=lines
    cameras={}
    for name,t in load(E/'selection.json')['tasks'].items():
        if name.endswith('-exact'):
            samples.append(grab(t,[t['rig']],3,(0,5,6)))
        if not name.endswith(('3301-N1','3337-N3')):
            continue
        folder=B/'A-O0'/name
        span=chart(folder)
        gram=from_vec((folder/'first-model.csv').read_text().splitlines()[0]).reshape(28,28)
        gram*=np.outer(PHYSICAL/span,PHYSICAL/span)
        weak=[r for r in spectrum(gram,name,'C3') if r['sigma']>3e-10][:3]
        center=pose(from_vec((folder/'first-center.csv').read_text().splitlines()[0]).reshape(-1,4))
        assert len(weak)==3
        options=[center]+[shifted(center,sign*from_vec(row['unit_vector'])*PHYSICAL)
                           for row in weak for sign in (1,-1)]
        samples.append(grab(t,options,3,(0,5,6)))
        cameras[name]=weak
    write_frozen(E/'weak-plan.json',cameras)
    write_frozen(E/'matched-step-plan.json',index)
    if render:
        with staged(P,sources()):
            run(E,'matched-step',samples,'e38-frames')
    table=[]
    for name,lines in index.items():
        folder=E/'matched-step'/name
        target,scale=data_at(states[name])
        def loss(i,rep):
            v=residual(read_frame(folder/f'{i}-{rep}.rgb')[0],target,scale)
            return v@v
        for line in lines:
            i=line['index']
            if not (folder/f'{i}-0.rgb').is_file():
                table.append(dict(**line,legal=False))
                continue
            gain=[loss(0,j)-loss(i,j) for j in range(3)]
            table.append(dict(**line,legal=True,min_gain=min(gain),max_gain=max(gain),
                              gain=np.mean(gain),noise_F=noise[name],stable=min(gain)>3*noise[name]))
    csv_out('matched-step.csv',table)
    weak_rows=[]
    for name,items in cameras.items():
        folder=E/'matched-step'/name
        for j,item in enumerate(items):
            for k,sign in enumerate((1,-1)):
                i=1+2*j+k
                legal=(folder/f'{i}-0.rgb').exists()
                row=dict(**item,sign=sign,legal=legal)
                if legal:
                    responses=[]
                    for rep in range(3):
                        center=read_frame(folder/f'0-{rep}.rgb')
                        out=read_frame(folder/f'{i}-{rep}.rgb')
                        responses.append([nrmse(x,y) for x,y in zip(out,center)])
                    assert np.ptp(responses,axis=0).max()<1e-10
                    row.update(dict(zip(('V0','T1','T2'),responses[0])))
                weak_rows.append(row)
    csv_out('view-weak.csv',weak_rows)


if __name__=='__main__':
    experiment(True)
