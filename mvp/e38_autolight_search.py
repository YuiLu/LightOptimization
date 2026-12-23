"""Independent PyTorch implementation of AutoLight v1, sections 5–7 and algorithms 1–3."""
from dataclasses import dataclass
import heapq
import itertools
import math
import time

import numpy as np
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN
import torch

from e38_autolight_proxy import Rig, display, fibonacci, unit


@dataclass
class Settings:
    xi: float=.03
    phi: float=.04
    mu: float=.05
    ratio_window: int=40
    ratio_tolerance: float=.03
    distances: tuple=(.75,1.5,3.,6.)
    ranges: tuple=(1.5,2.5,4.)
    angles: tuple=((15.,30.),(25.,50.),(45.,75.),(65.,105.))
    brightness_steps: int=16


def slope(values):
    x=np.arange(len(values))-(len(values)-1)/2
    rate=float(np.dot(x,values)/(x@x))
    denom=max(float(np.mean(values)),1e-20)
    return rate,denom,-100*rate/denom


def cluster_colors(points,illumination,eps,min_pts):
    """Greedy adjacent color agglomeration within each DBSCAN component."""
    if not len(points):
        return []
    labels=DBSCAN(eps=eps,min_samples=min_pts).fit_predict(points)
    groups=[]
    for label in sorted(set(labels)-{-1}):
        ix=np.flatnonzero(labels==label)
        pairs=cKDTree(points[ix]).query_pairs(eps)
        edges={i:set() for i in range(len(ix))}
        members={i:[int(ix[i])] for i in edges}
        color={i:illumination[ix[i]].copy() for i in edges}
        serial=itertools.count(len(ix))
        def similarity(i,j):
            return float(color[i]@color[j]/max(1e-24,np.linalg.norm(color[i])*np.linalg.norm(color[j])))
        def merge(i,j):
            k=next(serial)
            edges[k]=(edges.pop(i)|edges.pop(j))-{i,j}
            members[k]=members.pop(i)+members.pop(j)
            color[k]=color.pop(i)+color.pop(j)
            for m in edges[k]:
                edges[m].difference_update((i,j))
                edges[m].add(k)
            return k
        heap=[]
        for i,j in pairs:
            edges[i].add(j);edges[j].add(i)
            heapq.heappush(heap,(-similarity(i,j),i,j))
        while heap:
            neg,i,j=heapq.heappop(heap)
            if -neg<math.cos(math.pi/12):
                break
            if i not in edges or j not in edges:
                continue
            k=merge(i,j)
            for m in edges[k]:
                heapq.heappush(heap,(-similarity(k,m),m,k))
        while True:
            i=next((i for i,idx in members.items() if len(idx)<min_pts),None)
            if i is None:
                break
            if edges[i]:
                merge(i,max(edges[i],key=lambda m:(similarity(i,m),-m)))
            else:
                del members[i],edges[i]
        groups.extend(np.array(sorted(ids)) for ids in members.values())
    return groups


def illumination(target,linear,nu,gain_source,lut=None):
    residual=target-display(linear,lut)
    v=residual[nu>0]
    if not v.numel():
        raise ValueError('No registered samples')
    sigma=1.4826*(v-v.median()).abs().median()
    under=(nu>0)&(residual.mean(-1)>sigma)
    gain=display(linear+gain_source,lut)-display(linear,lut)
    bare=(residual/gain.clamp_min(1e-9)).clamp_min(0)
    median=bare[under].norm(dim=-1).median() if under.any() else sigma.new_tensor(1.)
    eps=sigma/median.clamp_min(1e-9)
    return under,(residual*gain/(gain.square()+eps.square()).clamp_min(1e-20)).clamp_min(0),sigma


def phi_values(weights,delta,target_energy):
    num=weights.T@delta
    den=weights.T@target_energy
    return torch.where(den>0,num/den.clamp_min(1e-30),torch.where(num<=0,0.,torch.inf))


def cleanup(weights):
    top=weights.topk(min(3,len(weights)),dim=0).values.sum(dim=0)
    return top<.90*weights.sum(0)


def disjoint(operations):
    chosen=[]; seen=set()
    for value,ids,replacement in sorted(operations,key=lambda x:(x[0],x[1])):
        if not seen.intersection(ids):
            chosen.append((value,ids,replacement))
            seen.update(ids)
    return chosen


def apply_ops(rig,ops):
    removed={i for _,ids,_ in ops for i in ids}
    keep=[j for j in range(len(rig.local)) if j not in removed]
    out=rig.subset(keep)
    for _,_,item in ops:
        if item is not None:
            out=out.add(item)
    return out


class AdamState:
    """Independent optimizer and fresh convergence window after each light-set change."""
    def __init__(self,rig,frozen=0,local_only=False,paired=False):
        self.r=rig.detach()
        self.frozen=frozen
        self.params={}
        groups=[]
        def param(name,x,lr=.1):
            p=x.detach().clone().requires_grad_(True)
            groups.append(dict(params=[p],lr=lr))
            self.params[name]=p
        if not local_only:
            param('global',torch.cat((self.r.global_[:4].clamp_min(.001).log(),self.r.global_[4:5],
                                      self.r.global_[5:].clamp_min(.001).log())))
        if len(rig.local)>frozen:
            param('color_position',torch.cat((self.r.local[frozen:,:3],
                                              self.r.local[frozen:,3:8].clamp_min(.0001).log()),dim=1))
            if self.r.spot[frozen:].any():
                param('spot_direction',self.r.local[frozen:,8:11],.01)
                param('cone',self.r.local[frozen:,11:])
        self.paired=paired
        self.graph=None
        self.use_graph=rig.global_.is_cuda and not local_only
        self.opt=torch.optim.Adam(groups,capturable=self.use_graph,fused=True if self.use_graph else None)
        self.losses=[]

    def rig(self):
        d=self.params
        g=self.r.global_
        if 'global' in d:
            a=d['global']
            g=torch.cat((a[:4].exp(),a[4:5],a[5:].exp()))
        if 'color_position' not in d:
            return Rig(g,self.r.local,self.r.spot)
        p=self.r.local[self.frozen:]
        v=d['color_position']
        tail=torch.cat((v[:,:3],v[:,3:].exp(),d.get('spot_direction',p[:,8:11]),d.get('cone',p[:,11:])),dim=-1)
        return Rig(g,torch.cat([self.r.local[:self.frozen],tail]),self.r.spot)

    def advance(self,fn):
        self.opt.zero_grad(set_to_none=True)
        loss=fn(self.rig())
        loss.backward()
        self.opt.step()
        with torch.no_grad():
            d=self.params
            if 'global' in d:
                g=d['global']
                g[:4].clamp_(-14,10);g[5:].clamp_(-14,10)
                g[4].copy_(unit(g[4]))
            if 'color_position' in d:
                v=d['color_position']
                v[:,3:6].clamp_(-14,14)
                v[:,6].clamp_(math.log(.02),math.log(1000))
                v[:,7].clamp_(math.log(.0001),math.log(1000))
            if 'cone' in d:
                v=d['cone']
                v[:,1].clamp_(2,179)
                v[:,0].clamp_(0,178)
                v[:,0].copy_(torch.minimum(v[:,0],v[:,1]-1))
                d['spot_direction'].copy_(unit(d['spot_direction']))
            return torch.stack([loss,fn(self.rig())]) if self.paired else loss.detach().reshape(1)

    def step(self,fn):
        # Replay the same full Adam iteration with persistent buffers. No padded epochs.
        if self.use_graph and len(self.losses)==4 and torch.cuda.mem_get_info()[0]>(2<<30):
            self.graph=torch.cuda.CUDAGraph()
            self.stream=torch.cuda.Stream()
            self.stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self.stream):
                self.graph.capture_begin()
                self.output=self.advance(fn)
                self.graph.capture_end()
            torch.cuda.current_stream().wait_stream(self.stream)
        if self.graph is not None:
            self.graph.replay()
            values=self.output.tolist()
        else:
            values=self.advance(fn).tolist()
        if not all(math.isfinite(v) for v in values):
            raise FloatingPointError('Non-finite Adam loss')
        self.losses.append(values[0])
        return values[-1]


class Search:
    def __init__(self,proxy,target,nu=None,settings=None,record=None):
        self.p=proxy
        self.y=target
        self.nu=target.new_ones(len(target)) if nu is None else nu
        if target.shape!=proxy.x.shape or self.nu.shape!=(len(target),) or not self.nu.gt(0).any():
            raise ValueError('Mismatched observations')
        if not torch.isfinite(target).all() or not torch.isfinite(self.nu).all() or self.nu.min()<0 or self.nu.max()>1:
            raise ValueError('Invalid display samples or confidence')
        self.cfg=settings or Settings()
        self.trace=[]
        self.start=time.perf_counter()
        self.record=record

    def event(self,stage,**kwargs):
        row=dict(stage=stage,elapsed=time.perf_counter()-self.start,**kwargs)
        self.trace.append(row)
        if self.record:
            self.record(row)

    def point_loss(self,r):
        return self.nu*(self.y-self.p.rgb(r)).square().mean(-1)

    def loss(self,r):
        return self.point_loss(r).mean()

    def quantile(self,r):
        residual=self.y-self.p.rgb(r)
        return (self.nu[:,None]*torch.maximum(.02*residual,-.98*residual)).mean()

    def criterion(self,r):
        return math.log(max(float(self.loss(r)),1e-30))+self.cfg.mu*len(r.local)

    def refine(self,r,*,final=False,lower=False):
        fn=self.quantile if lower else self.loss
        state=AdamState(r)
        window=500 if final else 100
        while True:
            state.step(fn)
            if len(state.losses)<window:
                continue
            rate,denom,drop=slope(state.losses[-window:])
            if drop < (.003 if final else .03):
                break
        out=state.rig().detach()
        self.event('lower_envelope' if lower else 'final_refine' if final else 'refine',
                   epochs=len(state.losses),window=window,slope=rate,denominator=denom,
                   drop_per_100=drop,stop='linear fit threshold',loss=float(self.loss(out)))
        return out

    def brightness(self,base,increment,wanted):
        # Each radiance column is a unit-power candidate. Search a bounded scalar per column.
        rgb=display(base,self.p.lut)[:,None,:]
        def score(t):
            delta=display(base[:,None,:]+increment*t[None,:,None],self.p.lut)-rgb
            return ((delta-wanted[:,None,:]).square().sum(-1)*self.nu[:,None]).sum(0)
        lit=increment.amax(-1)>1e-10
        hi=increment.new_ones(increment.shape[1])
        for _ in range(20):
            saturated=(display(base[:,None,:]+increment*hi[None,:,None],self.p.lut).amin(-1)>=.99)&lit
            more=saturated.sum(0)*2<lit.sum(0)
            if not more.any():
                break
            hi=torch.where(more,hi*2,hi)
        # Coarse log grid handles clipped colors; refine in the best neighboring interval.
        steps=torch.linspace(-22,0,24,device=hi.device,dtype=hi.dtype)
        grid=torch.cat([torch.zeros_like(hi)[None],hi[None]*torch.exp2(steps[:,None])])
        ids=torch.stack([score(b) for b in grid]).argmin(0)
        k=torch.arange(len(hi),device=ids.device)
        lo,high=grid[(ids-1).clamp_min(0),k],grid[(ids+1).clamp_max(len(grid)-1),k]
        for _ in range(self.cfg.brightness_steps):
            a,b=(2*lo+high)/3,(lo+2*high)/3
            left=score(a)<score(b)
            lo,high=torch.where(left,lo,a),torch.where(left,b,high)
        cand=(high+lo)/2
        best=grid[ids,k]
        t=torch.where(score(cand)<score(best),cand,best)
        return t,score(t)

    @torch.no_grad()
    def create(self,r,idx,illum,wanted,center_weights=None):
        p=self.p
        wi=self.nu[idx] if center_weights is None else center_weights
        wi=wi/wi.sum().clamp_min(1e-12)
        center=wi@p.x[idx]
        size=(wi@(p.x[idx]-center).square().sum(-1)).sqrt().clamp_min(.02)
        color=unit(wi@illum[idx])
        if not color.any():
            return None
        dirs=p.x.new_tensor(fibonacci(128))
        scores=[]
        for chunk in dirs.split(8):
            responses=p.local(chunk[None].expand(len(p.x),-1,-1))[idx]
            weights=self.nu[idx,None,None]
            goal=wanted[idx,None,:]
            amplitude=(weights*goal*responses).sum(0)/(weights*responses.square()).sum(0).clamp_min(1e-15)
            scores.append((weights*(goal-responses*amplitude.clamp_min(0)).square()).sum((0,2)))
        direction=dirs[torch.cat(scores).argmin()]
        base=p.linear(r)
        def candidates(rows,spot):
            q=torch.stack(rows)
            rig=Rig(r.global_,q,torch.full((len(q),),spot,device=q.device,dtype=torch.bool))
            inc=torch.cat([p.contributions(rig.subset(v)) for v in torch.arange(len(q)).split(4)],1)
            brightness,scores=self.brightness(base,inc,wanted)
            best=int(scores.argmin())
            selected=rig.subset([best])
            selected.local[:,3:6]*=brightness[best]
            return float(scores[best]),selected
        points=[]
        for distance,radius in itertools.product(self.cfg.distances,self.cfg.ranges):
            pos=center+size*distance*direction
            points.append(torch.cat([pos,color,(size*distance*radius).reshape(1),
                                     (size.square()*distance**2*.25).reshape(1),-direction,p.x.new_tensor([20,40])]))
        a,point=candidates(points,False)
        spots=[]
        for angles in self.cfg.angles:
            q=point.local[0].clone()
            q[3:6]=color
            q[11:]=q.new_tensor(angles)
            spots.append(q)
        b,spot=candidates(spots,True)
        self.event('candidate',points=len(idx),point_score=a,spot_score=b,direction=direction.tolist())
        return point if a<=b else spot

    @torch.no_grad()
    def insert(self,r):
        p=self.p
        base=p.linear(r)
        mask,illum,sigma=illumination(self.y,base,self.nu,p.local.mean,p.lut)
        idx=torch.where(mask)[0]
        eps=self.cfg.xi*math.sqrt(p.area)
        count=math.ceil(len(self.y)*math.pi*eps**2/(2*p.area))
        cells=cluster_colors(p.x[idx].cpu().numpy(),illum[idx].cpu().numpy(),eps,count)
        self.event('detect',sigma=float(sigma),under=len(idx),eps=eps,min_points=count,cells=len(cells))
        out=r
        for indices in cells:
            ids=idx[indices]
            base=p.linear(out)
            rgb=display(base,p.lut)
            target=(self.y-rgb).clamp_min(0)
            missing=(self.nu[ids]*target[ids].norm(dim=-1)).sum()
            if len(out.local):
                diff=rgb[ids,None,:]-display(base[ids,None,:]-p.contributions(out)[ids],p.lut)
                power=(diff.norm(dim=-1)*self.nu[ids,None]).sum(0).max()
                if power>=missing:
                    self.event('skip',G=float(power),M=float(missing))
                    continue
            wanted=torch.zeros_like(target)
            wanted[ids]=target[ids]
            add=self.create(out,ids,illum,wanted)
            if add is not None:
                out=out.add(add)
        self.event('insert',added=len(out.local)-len(r.local))
        return out

    def phis(self,weights,base,trial):
        return phi_values(weights,self.point_loss(trial)-self.point_loss(base),
                          self.nu*self.y.square().mean(-1))

    def allowed(self,values):
        return torch.ones_like(values,dtype=torch.bool) if self.cfg.phi is None else values<=self.cfg.phi

    def merge_candidates(self,r,w):
        p=self.p
        with torch.no_grad():
            _,illum,_=illumination(self.y,p.global_part(r.global_),self.nu,p.local.mean,p.lut)
            color=unit(w.T@illum)
            wn=w/w.sum(0).clamp_min(1e-20)
            centers=wn.T@p.x
            radii=(wn*(p.x[:,None,:]-centers).square().sum(-1)).sum(0).sqrt()
            ok=((color@color.T>=math.cos(math.pi/12))&
                (torch.cdist(centers,centers)<=3*(radii[None,:]+radii[:,None]))).cpu().numpy()
            groups=set()
            for i,row in enumerate(ok):
                ids=[i]
                for j in np.flatnonzero(row):
                    if i!=j and ok[ids,j].all():
                        ids.append(int(j))
                if len(ids)>1:
                    groups.add(tuple(sorted(ids)))
        proposals=[]
        for group in sorted(groups):
            ids=list(group)
            while len(ids)>1:
                other=apply_ops(r,[(0,ids,None)])
                base=p.linear(other)
                added=(display(p.linear(r),p.lut)-display(base,p.lut)).clamp_min(0)
                weights=w[:,ids].sum(-1)
                idx=torch.where(weights>0)[0]
                light=self.create(other,idx,illum,added,weights[idx])
                if light is None:
                    break
                state=AdamState(other.add(light),len(other.local),local_only=True)
                for _ in range(30):
                    state.step(self.loss)
                cand=state.rig().detach()
                checks=self.phis(w[:,ids],r,cand)
                keep=self.allowed(checks).tolist()
                self.event('merge_fit',ids=ids,phi=checks.tolist(),epochs=30,passed=keep)
                if all(keep):
                    proposals.append((self.criterion(cand),tuple(ids),cand.subset([-1])))
                    break
                ids=[i for i,good in zip(ids,keep) if good]
        return disjoint(proposals)

    def race(self,r,candidates,w,stage):
        """Concurrently advance the unchanged baseline and all still-active candidates."""
        base=AdamState(r,paired=True)
        running=[(ops,AdamState(apply_ops(r,ops),paired=True),[]) for ops in candidates]
        results=[]
        epoch=0
        while running:
            epoch+=1
            before=base.step(self.loss)
            pending=[]
            for ops,trial,ratios in running:
                after=trial.step(self.loss)
                ratios.append(after/max(before,1e-30))
                n=self.cfg.ratio_window
                if len(ratios)<n or abs(slope(ratios[-n:])[2])>self.cfg.ratio_tolerance:
                    pending.append((ops,trial,ratios))
                    continue
                now=trial.rig().detach()
                current=base.rig().detach()
                delta=self.criterion(now)-self.criterion(current)
                ids=[j for _,group,_ in ops for j in group]
                phi=self.phis(w[:,ids],current,now)
                fail=set(i for i,ok in zip(ids,self.allowed(phi).tolist()) if not ok)
                self.event(stage,epoch=epoch,baseline_loss=before,candidate_loss=after,
                           ratio=ratios[-1],ratio_drop=slope(ratios[-n:])[2],
                           delta_J=delta,ids=ids,phi=phi.tolist(),failed=sorted(fail))
                results.append((delta,ops,now,fail))
            running=pending
        return base.rig().detach(),results

    def reduce(self,r,protected=None):
        rollback=protected is not None
        protected=protected or 0
        w=self.p.contributions(r).norm(dim=-1)
        valid=(w.sum(0)>0)
        valid[:protected]=True
        if not valid.all():
            self.event('zero_drop',removed=torch.where(~valid)[0].tolist())
            return r.subset(valid),True
        ops=[(0,(i,),None) for i in range(protected,len(r.local))]
        if not rollback and len(r.local)>1:
            ops+=self.merge_candidates(r,w)
        if not ops:
            return r,False
        baseline,individual=self.race(r,[[op] for op in ops],w,'single')
        passed=[(v,ops[0],state) for v,ops,state,fail in individual if v<0 and not fail]
        if not passed:
            return baseline,False
        delta,_,best=min(passed,key=lambda x:x[0])
        chosen=disjoint([(v,op[1],op[2]) for v,op,_ in passed])
        while len(chosen)>1:
            _,joint=self.race(r,[chosen],w,'joint')
            value,_,state,bad=joint[0]
            if not bad:
                if value<delta:
                    best=state
                break
            chosen=[op for op in chosen if not bad.intersection(op[1])]
        return best,True

    def simplify(self,r,protected=None):
        while True:
            before=len(r.local)
            r,changed=self.reduce(r,protected)
            r=self.refine(r)
            self.event('reduce',before=before,after=len(r.local),accepted=changed,protected=protected)
            if not changed:
                return r
            assert len(r.local)<before

    def run(self):
        x=self.p.x
        g=x.new_full((8,3),.05)
        g[4]=g.new_tensor([0.,1.,0.])
        empty=Rig(g,x.new_empty((0,13)),torch.empty(0,dtype=torch.bool,device=x.device))
        best=self.refine(empty,lower=True)
        self.event('initialize',rig=best.export(),loss=float(self.loss(best)))
        for cycle in range(1,5):
            inserted=self.insert(best)
            if len(inserted.local)==len(best.local):
                self.event('stop',reason='no_insertion')
                break
            new=inserted.subset(slice(len(best.local),None)).detach()
            refined=self.refine(inserted)
            trial=self.simplify(refined)
            value=self.criterion(trial)
            self.event('cycle',cycle=cycle,J=value,rig=trial.export(),loss=float(self.loss(trial)))
            if cycle==1 or value<self.criterion(best):
                best=trial
            else:
                self.event('rollback',cycle=cycle,keep=len(best.local),appended=len(new.local))
                best=self.simplify(self.refine(best.add(new)),protected=len(best.local))
                break
        best=self.refine(best,final=True)
        keep=cleanup(self.p.contributions(best).norm(dim=-1))
        best=best.subset(keep)
        self.event('export',removed=torch.where(~keep)[0].tolist(),rig=best.export(),loss=float(self.loss(best)))
        return best
