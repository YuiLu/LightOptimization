"""Geometry-only fixtures, candidate and GT streams are disjoint."""
from e39_host import *
from blackbox_e38_o_x_masks import cast
from blackbox_e38_o_inputs import pose


def fixture_candidates(s):
    from embreex.rtcore_scene import EmbreeScene
    from embreex.mesh_construction import TriangleMesh
    views=[cast(B/'geometry'/f'{s}-{v}') for v in H]
    _,lo,hi,*_=PROFILES[s]
    tri=views[0][2]
    engine=EmbreeScene()
    mesh=TriangleMesh(engine,tri)
    # Surfaces below the search space, with nine support samples and a free upper volume.
    grid=np.mgrid[lo[0]:hi[0]:.19,lo[2]:hi[2]:.19].reshape(2,-1).T
    o=np.column_stack([grid[:,0],np.full(len(grid),max(1.5,lo[1]+.5)),grid[:,1]])
    patch=np.array([[a,0,b] for a in (-.235,0,.235) for b in (-.235,0,.235)])
    ray=(o[:,None]+patch).reshape(-1,3).astype('f4')
    hit=engine.run(ray,np.tile(np.float32([0,-1,0]),(len(ray),1)),output=1)
    ds=hit['tfar'].reshape(-1,9)
    keep=(ds.max(1)<3)&(ds.min(1)>.38)&(np.ptp(ds,axis=1)<.012)
    cand=o[keep].copy()
    cand[:,1]-=ds[keep,4]-.002
    counts=[]
    for pts,prim,_,eye,rays in views:
        r=eye-(cand+[0,.175,0])
        obs=engine.run(np.broadcast_to(eye,r.shape).astype('f4'),(-r).astype('f4'),output=1)
        score=(obs['tfar']>=.996)|(obs['primID']<0)
        counts.append(score.astype(float)/np.linalg.norm(r,axis=1))
    both=np.array(counts)
    order=np.argsort(-both.min(0)-.01*both.sum(0),kind='stable')
    print(s,len(cand),'visible from both',sum(both.min(0)>0),flush=True)
    return [vec(cand[i]) for i in order if both[:,i].max()>0]


def build():
    tasks=[cfg(s,s,x_pos=fixture_candidates(s)) for s in S]
    with staged(P,overlay()):
        jobs(B,'pool','e38-check',[cfg(s,s,method='stream',seed=3901,pool_size=256) for s in S])
        jobs(B,'pads','audit39',tasks)


def generate(s):
    samples=next(t for t in read(B/'inspect.json')['tasks'] if t['id']==s)['x_pos']
    audit=rows(B/'inspect'/s/'candidates.csv')
    p=np.float32([[v[k] for k in 'xyz'] for v in samples])
    ok=np.array([x['free']=='1' for x in audit])
    occlusion=np.array([x['occluded']=='1' for x in audit])
    out={}
    for j,c in enumerate(['spread','overlap','weak','occluded']):
        order=np.random.default_rng([39,S.index(s),j,71]).permutation(len(p))
        ids=[]
        for i in order:
            if not ok[i] or (j==3 and not ids and not occlusion[i]): continue
            if ids:
                closest=min(np.linalg.norm(p[i]-p[u]) for u in ids)
                if j==1 and len(ids)==1:
                    if not (.15<=closest<=.52): continue
                elif closest < (1.35 if j==0 else .7): continue
            ids.append(int(i))
            if len(ids)==7: break
        assert len(ids)==7
        intensities=[.12,.25,.5,1,2,4,7.] if j==2 else [1.8,1.8,1.4,2.3,1.9,1.35,2.25]
        out[s+'-'+c]=dict(indices=ids,occluded=occlusion[ids].tolist(),
                          rig=pose(np.column_stack([p[ids],intensities]).astype('f4')))
    return out


def fixtures():
    items={}
    for t in read(B/'pads.json')['tasks']:
        s=t['id']
        valid=rows(B/'pads'/s/'candidates.csv')
        selected=[]
        from scipy.spatial import cKDTree
        counts=[]
        pos=np.array([[v[k] for k in 'xyz'] for v in t['x_pos']])
        for view in H:
            pts,idx,_,eye,rays=cast(B/'geometry'/f'{s}-{view}')
            tree=cKDTree(rays/np.linalg.norm(rays,axis=1,keepdims=True))
            for height in (.175,.025):
                direction=pos+[0,height,0]-eye
                dist=np.linalg.norm(direction,axis=1)
                groups=tree.query_ball_point(direction/dist[:,None],r=.135/dist)
                depth=np.linalg.norm(pts-eye,axis=1)
                counts.append([int(((depth[g]>d-.05)|(idx[g]<0)).sum()) if g else 0 for g,d in zip(groups,dist)])
        score=np.min(counts,axis=0)
        for r in sorted(valid,key=lambda r:-score[int(r['index'])]):
            if r['fixture']!='1' or score[int(r['index'])]<=15: continue
            v=t['x_pos'][int(r['index'])]
            if not selected or np.linalg.norm(np.subtract(list(v.values()),list(selected[0].values())))>=.85:
                selected.append(v)
            if len(selected)==2: break
        assert len(selected)==2,s
        items[s]=selected
    write_frozen(B/'fixtures-v2.json',items)
    return items


if __name__=='__main__':
    if sys.argv[1]=='build': build()
    if sys.argv[1]=='fixtures': print(fixtures())
    if sys.argv[1]=='draw':
        for s in S:
            for key,t in generate(s).items(): print(key,t['indices'],t['occluded'])
