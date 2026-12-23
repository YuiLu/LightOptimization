"""Additional diagnostics on hash-verified native RGB and first-model Gram matrices.
This is an offline experiment. It neither synthesizes new Hard draws nor passes P0-R.
"""
import argparse
import io
import json
import zipfile

import numpy as np

from blackbox_e38_o_inputs import DOC, ROOT, pre, csv_out, published_arc, rows, rig_f32, sha, xyz


def blocks(gram, ident):
    out=[]
    for j in range(len(gram)):
        intensity=np.arange(3,28,4)
        conditioning=intensity[intensity!=j]
        cross=gram[j,conditioning]
        g=gram[np.ix_(conditioning,conditioning)]
        var=gram[j,j]
        left=max(0.,var-cross@np.linalg.pinv(g,hermitian=True,rcond=1e-12)@cross)
        out.append(dict(case=ident,slot=j//4+1,axis=('x','y','z','logI')[j%4],
                        l2=np.sqrt(var),orthogonal_l2=np.sqrt(left),fraction=np.sqrt(left/var) if var>0 else None,
                        conditioned_on=len(conditioning)))
    return out


def spectrum(gram,ident,model):
    s,q=np.linalg.eigh((gram+gram.T)/2)
    if s[0]<-1e-10*max(abs(s[-1]),1e-15):
        raise ValueError('Indefinite normal matrix')
    return [dict(case=ident,model=model,weakest_first=k+1,sigma=np.sqrt(max(0.,v)),
                 unit_vector=';'.join(map(str,q[:,k]))) for k,v in enumerate(s)]


def analyze(data,meta):
    audit=[]; spectra=[]; coupling=[]; sums=[]
    for s,rig in meta.items():
        x=np.frombuffer(data[f'{s}/olat.f32'],dtype='<f4').reshape(7,-1)
        dark=np.frombuffer(data[f'{s}/dark.f32'],dtype='<f4').astype(float)
        target=np.frombuffer(data[f'{s}/V0.rgb'],dtype='<f4').astype(float)
        for z,expected in zip([dark.astype('<f4'),*x],rig['hashes'],strict=True):
            if sha(z.tobytes())!=expected:
                raise ValueError('Corrupt OLAT capture')
        assert sha(data[f'{s}/V0.rgb'])==rig['target_hash']
        power=np.asarray(rig['intensity'],dtype='f4').astype(float)
        observed=(x-dark)/2.
        contrib=observed*power[:,None]
        reconstruction=dark+contrib.sum(axis=0)
        scale=np.quantile(target[target>0],.9,method='inverted_cdf')
        log=lambda v: np.sign(v)*np.log1p(abs(v)/scale)
        sums.append(dict(scene=s,raw_relative_l2=np.linalg.norm(reconstruction-target)/np.linalg.norm(target),
                         signed_log_relative_l2=np.linalg.norm(log(reconstruction)-log(target))/np.linalg.norm(log(target)),
                         V0_sha256=rig['target_hash']))
        for kind,m in [('unit_OLAT',observed),('gt_power_OLAT',contrib),
                       ('predicted_half_log',log(reconstruction)-log(reconstruction-.5*contrib))]:
            energy=np.linalg.norm(m,axis=1)
            order=np.argsort(np.argsort(energy,kind='stable'),kind='stable')+1
            q=[]
            for j in range(7):
                b=np.delete(m,j,axis=0)
                coeff=np.linalg.lstsq(b.T,m[j],rcond=None)[0]
                left=np.linalg.norm(m[j]-coeff@b)
                q.append(dict(scene=s,slot=j+1,historical_difficult=j+1==rig['hard'],metric=kind,
                              l2=energy[j],rank_weakest=int(order[j]),after_other_six_l2=left,
                              retained=left/energy[j] if energy[j]>0 else None,gt_power=power[j],
                              native_column_sha256=rig['hashes'][j+1]))
            ranks=np.argsort(np.argsort([r['after_other_six_l2'] for r in q]))+1
            for j,row in enumerate(q):
                row['projected_rank_weakest']=int(ranks[j])
            audit.extend(q)
        factor=np.tile([.01/v for v in rig['span']]+[.05/np.log(9/.055)],7)
        gram=np.asarray(rig['gram']).reshape(28,28)*np.outer(factor,factor)
        spectra.extend(spectrum(gram,rig['id'],'archive_first_C3'))
        coupling.extend(blocks(gram,rig['id']))
    return dict(archive_olat=audit,archive_additivity=sums,archive_spectrum=spectra,archive_coupling=coupling)


def pack(src):
    z,_=published_arc('native-receipts.zip')
    inputs,_=pre.load_candidate_inputs(pre.WORK)
    r=zipfile.ZipFile(ROOT/'docs/blackbox-e37-o/p0-r-repair/repair-receipts.zip')
    blob={}; meta={}
    for s,key,ident,hard in [('room','room256-3319','room256-3319-A0',3),
                              ('complex','complex512-3301','complex512-3337-A0',6)]:
        p=f'A-exact-position-dictionaries/{key}/'
        folder=src/p
        raw=lambda n:z.read('dictionaries/'+p+n)
        frames=rows(raw('frames.csv'))
        coords=np.asarray([[r[k] for k in 'xyz'] for r in rows(raw('pool.csv'))],dtype='<f4')
        truth=rig_f32(inputs[s]['gt'])
        assert np.array_equal(coords,truth[:,:3])
        hashes=[t['sha256'] for t in frames if t['stage'] in ('dark','olat')]
        assert len(hashes)==8 and frames[1]['sha256']==frames[2]['sha256']
        assert [int(t['column']) for t in frames if t['stage']=='olat']==list(range(7))
        for n in ('dark.f32','olat.f32'):
            blob[f'{s}/{n}']=(folder/n).read_bytes()
        blob[f'{s}/V0.rgb']=inputs[s]['targets'][0]
        p0=f'p0r-aligned-point/O0/{ident}/'
        g=r.read(p0+'first-model.csv')
        scene=json.loads(r.read(p0+'scene.json'))
        span=[float(np.float32(scene['max'][k])-np.float32(scene['min'][k])) for k in 'xyz']
        meta[s]=dict(id=ident,span=span,gram=np.fromstring(g.decode().splitlines()[0],sep=';').tolist(),
                     gram_record_sha256=sha(g), source=p, hashes=hashes,hard=hard,intensity=truth[:,3].tolist(),
                     target_hash=sha(blob[f'{s}/V0.rgb']))
    analyze(blob,meta)
    blob['meta.json']=json.dumps(meta,sort_keys=True).encode()
    with zipfile.ZipFile(DOC/'archive-diagnostics.zip','w') as out:
        for name,value in sorted(blob.items()):
            info=zipfile.ZipInfo(name)
            out.writestr(info,value,compress_type=zipfile.ZIP_DEFLATED)


def replay():
    with zipfile.ZipFile(DOC/'archive-diagnostics.zip') as z:
        return analyze({n:z.read(n) for n in z.namelist()},json.loads(z.read('meta.json')))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pack',type=pre.Path,help='E36-C local blind/ containing native dictionaries')
    args=ap.parse_args()
    if args.pack:
        pack(args.pack)
    for name,table in replay().items():
        csv_out(name.replace('_','-')+'.csv',table)
        if name=='archive_olat':
            for r in table:
                if r['historical_difficult']:
                    print(r['scene'],r['slot'],r['metric'],r['rank_weakest'],r['projected_rank_weakest'],r['retained'])
        if name=='archive_additivity':
            print(table)
