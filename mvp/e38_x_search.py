"""Shared display-only start, shared sampled views, free-count and fixed-count project adaptations."""
from types import SimpleNamespace
from time import perf_counter
import math
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from e38_autolight_proxy import (Rig,Proxy,Visibility,display,fit_basis,basis)
from e38_autolight_search import Search,Settings,slope
from e38_x_visibility import Filter

LO=.055
HI=9.
LIMITS={'room':([ -3.6,.30,-3.6],[3.6,2.85,3.6]),
        'complex':([-4.2,.35,-3.35],[4.2,2.80,3.35])}


def selector(y,dark,columns,xyz):
    """Greedy positive display-space correlation, bounded nonlinear refit after each addition."""
    y=np.asarray(y,dtype='f8').reshape(-1)
    base=dark.astype('f8').reshape(-1)
    cols=(columns.reshape(len(columns),-1)-base).astype('f4')
    assert cols.shape==(len(xyz),len(y)) and len(y)==30000
    def curve(x):
        x=-np.expm1(-np.maximum(0.,x))
        return np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)
    atoms=curve(columns.reshape(len(columns),-1))-curve(base)
    atoms/=np.maximum(np.linalg.norm(atoms,axis=1,keepdims=True),1e-12)
    legal=np.ones(len(xyz),bool)
    ids=[]; powers=[]; trace=[]
    residual=curve(base)-y
    for k in range(7):
        score=-(atoms@residual)
        score[~legal]=-np.inf
        i=int(score.argmax())
        assert legal[i]
        legal&=np.linalg.norm(xyz-xyz[i],axis=1)>=.05
        ids.append(i)
        sub=cols[ids].astype('f8')
        def value(v):
            return curve(base+v@sub)-y
        fit=least_squares(value,[*powers,1.],bounds=(LO,HI),max_nfev=80,ftol=1e-8)
        powers=fit.x.tolist()
        residual=fit.fun
        trace.append(dict(index=i,dot=score[i],mse=np.mean(residual**2),powers=powers,stop=int(fit.status)))
    return np.column_stack([xyz[ids],powers]).astype('f4'),trace


def point_rig(state):
    # Physical xyz, natural log power. Fixed white, range, and project inverse square law.
    x=state
    tail=x.new_tensor([9.,1.,0.,0.,1.,20.,40.]).expand(len(x),-1)
    rows=torch.cat((x[:,:3],x[:,3:4].exp().expand(-1,3),tail),1)
    return Rig(x.new_zeros((8,3)),rows,torch.zeros(len(x),device=x.device,dtype=torch.bool))


def feasible(primitives,scene,xyz):
    """Sphere of radius .06 in the same oriented box Collider domain as Snapshot.Free."""
    lo,hi=xyz.new_tensor(LIMITS[scene])
    data=xyz.new_tensor(primitives)
    inv=xyz.new_tensor(Rotation.from_quat(primitives[:,6:]).as_matrix())
    def test(points):
        local=torch.einsum('lji,jik->ljk',points[:,None]-data[None,:,:3],inv)
        gap=(local.abs()-.5*data[:,3:6].abs()).clamp_min(0.)
        return ((gap.square().sum(-1)>.06**2).all(-1)&
                ((points>=lo)&(points<=hi)).all(-1))
    return test


class Project(Proxy):
    """Fixed recorded native global light. Geometry, material and samples are per camera."""
    def global_part(self,g):
        return self.emitted+0*g.sum()

    def contributions(self,rig):
        return super().contributions(rig)


def load_view(scene,geometry,raw,shadows,device):
    tensor=lambda v:torch.as_tensor(v,device=device,dtype=torch.float32)
    points=geometry['x'][geometry['ids']]
    x=tensor(points)
    w,loc,r,d=basis(points,256)
    basis_rgb=tensor(raw)
    assert basis_rgb.shape==(513,10000,3) and torch.isfinite(basis_rgb).all()
    dark=basis_rgb[0]
    m,l=fit_basis(x,tensor(w),tensor(loc),r,dark,basis_rgb[1:257].transpose(0,1),
                  basis_rgb[257:].transpose(0,1),1.,d*d,urp=True)
    if device=='cuda':
        m.fused=l.fused=True
    vis=None
    if shadows:
        test=Visibility(tensor(geometry['cubes']))
        vis=(lambda u,d:Filter.apply(u,d,test)) if device=='cuda' else test
    return Project(x,dark,None,m,l,(torch.ones_like(x[:,:1]),),vis,float(geometry['area']),
                   local_shadows=shadows,urp=True)


class ConcatenatedBasis:
    def __init__(self,views):
        self.views=views
        self.mean=torch.cat([v.local.mean for v in views])

    def __call__(self,directions):
        return torch.cat([v.local(u) for v,u in zip(self.views,directions.split(10000),strict=True)])


class Joint:
    def __init__(self,views):
        self.views=views
        self.x=torch.cat([v.x for v in views])
        self.lut=None
        self.local=ConcatenatedBasis(views)

    def global_part(self,g):
        return torch.cat([v.global_part(g) for v in self.views])

    def contributions(self,r):
        return torch.cat([v.contributions(r) for v in self.views])

    def linear(self,r):
        return self.global_part(r.global_)+self.contributions(r).sum(1)

    def rgb(self,r):
        return display(self.linear(r))


class MultiSearch(Search):
    @torch.no_grad()
    def insert(self,r):
        proposed=[]
        for j,(view,y) in enumerate(zip(self.p.views,self.y.split(10000),strict=True)):
            def log(row):
                self.event('view_proposal',view=j,detail=row)
            candidate=Search(view,y,settings=self.cfg,record=log).insert(r)
            proposed.extend((j,candidate.subset([i])) for i in range(len(r.local),len(candidate.local)))
        out=r
        current=float(self.loss(r))
        for j,light in proposed:
            q=out.add(light)
            loss=float(self.loss(q))
            self.event('combined_gain',view=j,gain=current-loss)
            if loss<current:
                out=q
                current=loss
        self.event('insert',proposed=len(proposed),added=len(out.local)-len(r.local))
        return out


def fixed_fit(views,targets,initial,scene,boxes,stop,record):
    start=perf_counter()
    p=Joint(views)
    y=torch.cat(targets)
    v=p.x.new_tensor(initial)
    v[:,3]=v[:,3].log()
    valid=feasible(boxes,scene,v)
    assert valid(v[:,:3]).all()
    v.requires_grad_(True)
    opt=torch.optim.Adam([v],lr=.1)
    def fn():
        return (p.rgb(point_rig(v))-y).square().mean()
    def emit(epoch,score):
        rows=point_rig(v).local.detach().cpu().numpy()
        record(dict(stage='fixed',elapsed=perf_counter()-start,epoch=epoch,
                    mse=score,xyz_i=rows[:,:4].tolist()))
    emit(0,float(fn()))
    values=[]; rejects=0
    while True:
        if perf_counter()>=stop:
            return 'clock'
        old=v.detach().clone()
        opt.zero_grad(set_to_none=True)
        loss=fn()
        loss.backward()
        opt.step()
        with torch.no_grad():
            v[:,3].clamp_(math.log(LO),math.log(HI))
            keep=valid(v[:,:3])
            rejects+=int((~keep).sum())
            v[:,:3].copy_(torch.where(keep[:,None],v[:,:3],old[:,:3]))
            value=float(fn())
            if not math.isfinite(value):
                raise ValueError('nonfinite fixed refinement')
            values.append(value)
            emit(len(values),value)
            if len(values)>=500:
                rate,den,drop=slope(values[-500:])
                if drop<.003:
                    record(dict(stage='stop',elapsed=perf_counter()-start,window=500,slope=rate,
                           denominator=den,drop=drop,rejected_positions=rejects))
                    return 'slope'


def free_fit(views,targets,record):
    if len(views)==1:
        search=Search(views[0],targets[0],record=record)
    else:
        search=MultiSearch(Joint(views),torch.cat(targets),record=record)
    result=search.run()
    return result.export(),float(search.loss(result))
