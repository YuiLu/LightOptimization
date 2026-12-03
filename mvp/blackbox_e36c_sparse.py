"""Bounded sparse inverse algorithms on complete Unity OLAT columns."""

from dataclasses import dataclass
import hashlib
from itertools import combinations
from time import perf_counter

import numpy as np

from blackbox_e36c_inputs import CANDIDATE_LIMIT
from blackbox_e36c_native import CHANNELS, fmap, scale, slog

LO, HI, COLUMN_FLOOR = .055 / 2, 9 / 2, 1e-6
METHODS = ("B0", "B1", "B2", "B3")


class Deadline(Exception):
    pass


def check(deadline):
    if perf_counter() >= deadline:
        raise Deadline


def grams(a, block=16384):
    count, width = a.shape
    gram = np.zeros((count,count))
    for j in range(0,width,block):
        block_rows=np.ascontiguousarray(a[:,j:j+block],dtype=np.float64)
        gram += block_rows@block_rows.T
    return (gram+gram.T)*.5


def weighted_fit(gram,b,lower,upper,previous=None,*,unit=1,weak=None,deadline=float("inf")):
    """Return bounded coordinate refits, rowwise KKT residuals and the stopping state."""
    one=b.ndim==1
    if one:
        gram,b=gram[None,:,:],b[None,:]
    lo=np.broadcast_to(lower,b.shape)
    hi=np.broadcast_to(upper,b.shape)
    unit=np.broadcast_to(unit,b.shape)
    x=lo.copy() if previous is None else np.clip(np.broadcast_to(previous,b.shape),lo,hi).copy()
    diag=np.diagonal(gram,axis1=-2,axis2=-1)
    mask=diag<=0 if weak is None else np.broadcast_to(weak,b.shape)
    off=gram.copy()
    indices=np.arange(b.shape[1])
    off[:,indices,indices]=0
    for iteration in range(1500):
        if iteration%32==0:
            check(deadline)
        change=np.zeros(len(b))
        for i in range(b.shape[1]):
            rest=np.einsum("bi,bi->b",off[:,i],x)
            value=np.divide(b[:,i]-rest,diag[:,i],out=np.zeros(len(b)),where=~mask[:,i])
            x_next=np.where(mask[:,i],lo[:,i],np.clip(value,lo[:,i],hi[:,i]))
            change=np.maximum(change,np.abs(x_next-x[:,i])/unit[:,i])
            x[:,i]=x_next
        if np.max(change)<=1e-9:
            break
    grad=np.einsum("bij,bj->bi",gram,x)-b
    violation=np.where(x<=lo+1e-8*unit,np.maximum(0,-grad),
                       np.where(x>=hi-1e-8*unit,np.maximum(0,grad),np.abs(grad)))
    kkt=np.max(violation*unit,axis=1)
    converged=change<=1e-9
    return (x[0],float(kkt[0]),bool(converged[0])) if one else (x,kkt,converged)


class Dictionary:
    def __init__(self,path,positions,train,views,stored_views=None):
        start=perf_counter()
        self.path=path
        self.positions=np.asarray(positions,dtype=np.float32)
        self.views=tuple(views)
        source_views=stored_views or len(views)
        self.dark=np.asarray(fmap(path/"dark.f32",1,source_views)[0,:len(views)],dtype=np.float64)
        self.target=np.asarray(train,dtype=np.float64)
        self.scales=np.array([scale(x) for x in self.target])
        self.log_target=slog(self.target,self.scales[:,None])
        self.raw_weights=1/np.sqrt(len(views)*(np.sum(self.target**2,axis=1)+1e-12))
        self.log_weights=1/np.sqrt(len(views)*(np.sum(self.log_target.astype(np.float32).astype(np.float64)**2,axis=1)+1e-12))
        self.log_target=self.log_target.ravel()
        self.weights=np.repeat(self.raw_weights,CHANNELS)
        self.log_w=np.repeat(self.log_weights,CHANNELS)
        self.scale_full=np.repeat(self.scales,CHANNELS)
        raw=fmap(path/"olat.f32",len(positions),source_views)[:,:len(views)]
        # Keep one channel-major weighted matrix and build both Grams in FP64.
        self.a=np.empty((len(positions),len(views)*CHANNELS),dtype=np.float64)
        for i,column in enumerate(raw):
            self.a[i]=((column-self.dark)*self.raw_weights[:,None]).ravel()
        self.dark=self.dark.ravel()
        self.raw_gram=grams(self.a)
        self.norms=np.sqrt(np.maximum(0,self.raw_gram.diagonal()))
        self.valid=self.norms>=COLUMN_FLOOR
        self.divisor=np.where(self.valid,self.norms,1)
        self.a/=self.divisor[:,None]
        self.gram=self.raw_gram/np.outer(self.divisor,self.divisor)
        self.spectral=float(max(0,np.linalg.eigvalsh(self.gram)[-1]))
        self.target=self.target.ravel()
        self.set_target(self.target)
        self.prepare_s=perf_counter()-start

    def set_target(self,target):
        self.target=np.asarray(target,dtype=np.float64)
        self.log_target=slog(self.target,self.scale_full)
        self.y=(self.target-self.dark)*self.weights
        self.b=self.a@self.y
        self.energy=float(self.y@self.y)

    def basis(self,ids):
        return self.a[np.asarray(ids,dtype=int)]/self.weights

    def raw_objective(self,ids,z):
        return max(0,float(self.energy-2*(self.b[ids]@z)+z@self.gram[np.ix_(ids,ids)]@z))

    def raw_batch(self,sets,deadline=float("inf")):
        g=self.gram[sets[:,:,None],sets[:,None,:]]
        z,kkt,conv=weighted_fit(g,self.b[sets],LO*self.norms[sets],HI*self.norms[sets],
                                unit=self.divisor[sets],deadline=deadline)
        loss=self.energy-2*np.sum(self.b[sets]*z,axis=1)+np.einsum("bi,bij,bj->b",z,g,z)
        return z,np.maximum(0,loss),kkt,conv

    def raw_refit(self,ids,previous=None,*,native=False,deadline=float("inf")):
        g=self.raw_gram[np.ix_(ids,ids)] if native else self.gram[np.ix_(ids,ids)]
        norm=self.norms[ids]
        if native:
            a,kkt,conv=weighted_fit(g,self.b[ids]*self.divisor[ids],LO,HI,previous,weak=~self.valid[ids],deadline=deadline)
            return a*self.divisor[ids],kkt,conv
        return weighted_fit(g,self.b[ids],LO*norm,HI*norm,previous,unit=self.divisor[ids],deadline=deadline)

    def residual_log(self,radiance):
        return (slog(radiance,self.scale_full)-self.log_target)*self.log_w

    def log_objective(self,ids,z):
        if len(ids):
            image=self.dark+z@self.basis(ids)
        else:
            image=self.dark
        r=self.residual_log(image)
        return float(r@r)

    def refine_log(self,ids,initial,deadline=float("inf")):
        started=perf_counter()
        end=min(deadline,started+5)
        basis=self.basis(ids)
        norms=self.norms[ids]
        lo,hi=LO*norms,HI*norms
        z=np.clip(initial,lo,hi)
        models=0
        stop="max_models"
        for _ in range(20):
            if perf_counter()>=end:
                stop="fit_time"
                break
            rgb=self.dark+z@basis
            residual=self.residual_log(rgb)
            old=float(residual@residual)
            deriv=self.log_w/(self.scale_full+np.abs(rgb))
            jac=basis*deriv
            gram=jac@jac.T
            g=jac@residual
            free=((z>lo+1e-10)|(g<0))&((z<hi-1e-10)|(g>0))&(norms>=COLUMN_FLOOR)
            models+=1
            if not np.any(free) or np.max(np.abs(g[free]))<1e-10:
                stop="stationary"
                break
            direction=np.zeros(len(ids))
            direction[free]=-np.linalg.lstsq(gram[np.ix_(free,free)],g[free],rcond=1e-11)[0]
            accepted=False
            for j in range(8):
                if perf_counter()>=end:
                    break
                next_z=np.clip(z+(.5**j)*direction,lo,hi)
                if np.array_equal(next_z,z):
                    continue
                r=self.residual_log(self.dark+next_z@basis)
                new=float(r@r)
                if new < old-1e-13*max(old,1e-4):
                    z=next_z
                    accepted=True
                    break
            if not accepted:
                stop="fit_time" if perf_counter()>=end else "no_decreasing_step"
                break
        rgb=self.dark+z@basis
        r=self.residual_log(rgb)
        g=2*((basis*(self.log_w/(self.scale_full+np.abs(rgb))))@r)*self.divisor[ids]
        kkt=np.where(z<=lo+1e-8*self.divisor[ids],np.maximum(0,-g),
                     np.where(z>=hi-1e-8*self.divisor[ids],np.maximum(0,g),np.abs(g)))
        return z,float(r@r),float(np.max(kkt)),models,stop

    def log_grad(self,ids,z):
        radiance=self.dark+z@self.basis(ids) if len(ids) else self.dark
        slope=self.log_w/((self.scale_full+np.abs(radiance))*self.weights)
        return 2*(self.a@(self.residual_log(radiance)*slope)),slope

    def log_lipschitz(self,slope,deadline):
        # A warm-independent Rayleigh estimate is only a step proposal. Backtracking verifies the objective.
        vec=np.full(len(self.norms),1/np.sqrt(len(self.norms)))
        slope2=slope*slope
        for _ in range(4):
            check(deadline)
            multiplication=self.a@((self.a.T@vec)*slope2)
            norm=float(np.linalg.norm(multiplication))
            if norm==0:
                return 1.0
            vec=multiplication/norm
        return max(1e-12,2*norm)

    def native_rank(self,ids,z,count):
        # Reproduce E33's residual subtraction and tie rules in its original float32 units.
        r=self.y.astype(np.float32)
        for i,amp in zip(ids,z):
            col=(self.a[i]*self.divisor[i]).astype(np.float32)
            r-=np.float32(amp/self.divisor[i])*col
        corr=self.a[:count]@r.astype(np.float64)
        valid=self.valid[:count]
        corr=np.where(valid,corr,0)
        rank=np.lexsort((np.arange(count),-np.where(corr>0,corr,self.norms[:count]),-(corr>0).astype(int)))
        if len(ids):
            rank=rank[~np.isin(rank,ids)]
        return rank,corr

    def solution(self,ids,z,kkt,converged,stop,started,trace,fits):
        if len(ids)==0:
            return dict(ids=[],powers=[],stop=stop,seconds=perf_counter()-started,trace=trace,fits=fits,complete=False)
        a=z/self.divisor[ids]
        powers=(a*2).astype(np.float32)
        return dict(ids=ids.tolist(),powers=powers.tolist(),z=z.tolist(),raw=self.raw_objective(ids,z),
                    log=self.log_objective(ids,z),kkt=float(kkt),converged=bool(converged),stop=stop,
                    seconds=perf_counter()-started,trace=trace,fits=fits,complete=True,
                    low=np.flatnonzero(a<=LO+1e-8).tolist(),high=np.flatnonzero(a>=HI-1e-8).tolist())


def trace_row(iteration,ids,z,d,**fields):
    return dict(iteration=iteration,ids=";".join(map(str,ids)),powers=";".join(f"{i:.9g}" for i in 2*z/d.divisor[ids]),**fields)


def greedy(d,k,method,deadline,*,prefix=None,reference_ids=()):
    started=perf_counter()
    count=prefix or len(d.norms)
    ids=np.empty(0,dtype=int)
    z=np.empty(0)
    kkt=0.0
    conv=True
    trace=[]
    rank_rows=[]
    fits=0
    stop="selected_k"
    try:
        for depth in range(1,k+1):
            check(deadline)
            if method=="B0":
                rank,corr=d.native_rank(ids,z,count)
                chosen=int(rank[0])
                new=np.append(ids,chosen)
                prev=np.append(z/d.divisor[ids],LO)
                z,kkt,conv=d.raw_refit(new,prev,native=True,deadline=deadline)
                ranks={int(i):j+1 for j,i in enumerate(rank)}
                for i in sorted(set(reference_ids)|{chosen}):
                    if i in ranks:
                        rank_rows.append(dict(depth=depth,atom=int(i),rank=ranks[i],chosen=int(i==chosen),truth_or_nearest=int(i in reference_ids),
                                              correlation=float(corr[i]),norm=float(d.norms[i]),raw=d.raw_objective(new,z),
                                              bound_hits=int(np.sum((z/d.divisor[new]<=LO+1e-8)|(z/d.divisor[new]>=HI-1e-8))),
                                              previous_support=";".join(map(str,ids))))
                batch_count=1
            else:
                candidates=np.setdiff1d(np.flatnonzero(d.valid[:count]),ids,assume_unique=False)
                if not len(candidates):
                    stop="fewer_than_k_effective_columns"
                    break
                sets=np.column_stack((np.broadcast_to(ids,(len(candidates),len(ids))),candidates))
                amplitude,loss,kk,cc=d.raw_batch(sets,deadline)
                best=int(np.argmin(loss))
                new,z,kkt,conv=sets[best],amplitude[best],float(kk[best]),bool(cc[best])
                batch_count=len(candidates)
            ids=new
            fits+=batch_count
            trace.append(trace_row(depth,ids,z,d,accepted=1,raw=d.raw_objective(ids,z),kkt=kkt,refits=batch_count))
    except Deadline:
        stop="candidate_time"
    result=d.solution(ids if len(ids)==k else ids[:0],z,kkt,conv,stop,started,trace,fits)
    result["atom_rank"]=rank_rows
    return result


def projected(d,k,method,deadline):
    started=perf_counter()
    ids=np.empty(0,dtype=int)
    z=np.zeros(len(d.norms))
    valid=np.flatnonzero(d.valid)
    is_log=method=="B3"
    trace=[]
    if len(valid)<k:
        return d.solution(ids,z[ids],0,False,"fewer_than_k_effective_columns",started,trace,0)
    old=d.log_objective(ids,z[ids]) if is_log else d.energy
    fitted=0
    unchanged=0
    kkt=0
    conv=False
    stop="max_updates"
    try:
        for update in range(1,31):
            check(deadline)
            t_gradient=perf_counter()
            if is_log:
                gradient,slope=d.log_grad(ids,z[ids])
                gradient_seconds=perf_counter()-t_gradient
                t_spectral=perf_counter()
                lipschitz=d.log_lipschitz(slope,deadline)
                spectral_seconds=perf_counter()-t_spectral
            else:
                gradient=2*(d.gram@z-d.b)
                gradient_seconds=perf_counter()-t_gradient
                lipschitz=max(1e-12,2*d.spectral)
                spectral_seconds=0.0
            eta=1/lipschitz
            gh=hashlib.sha256(gradient.astype("<f8").tobytes()).hexdigest()
            ok=False
            for retry in range(9):
                check(deadline)
                q=z-eta*gradient
                t=np.clip(q,LO*d.norms,HI*d.norms)
                gain=2*q*t-t*t
                order=np.lexsort((valid,-gain[valid]))
                proposed=np.sort(valid[order[:k]])
                start_fit=perf_counter()
                fit_stop="raw_nnls"
                if is_log:
                    amplitudes,loss,future_kkt,models,fit_stop=d.refine_log(proposed,t[proposed],deadline)
                    future_conv=future_kkt<=1e-7
                else:
                    amplitudes,future_kkt,future_conv=d.raw_refit(proposed,t[proposed],deadline=deadline)
                    loss=d.raw_objective(proposed,amplitudes)
                    models=1
                fitted+=1
                ok=not len(ids) or (loss<old-1e-14*max(1e-4,old))
                trace.append(trace_row(update,proposed,amplitudes,d,accepted=int(ok),retry=retry,eta=eta,objective=loss,
                    kkt=future_kkt,gradient_l2=float(np.linalg.norm(gradient)),gradient_sha256=gh,
                    projection_min_gain=float(np.min(gain[proposed])),projection_gain_sum=float(np.sum(gain[proposed])),
                    projection_negative=int(np.sum(gain[proposed]<0)),weak_cols=len(d.norms)-len(valid),
                    projected_powers=";".join(f"{v:.9g}" for v in 2*t[proposed]/d.divisor[proposed]),
                    fit_models=models,fit_seconds=perf_counter()-start_fit,fit_stop=fit_stop,lipschitz=lipschitz,
                    gradient_seconds=gradient_seconds if retry==0 else 0,spectral_seconds=spectral_seconds if retry==0 else 0))
                if ok:
                    unchanged=unchanged+1 if np.array_equal(ids,proposed) and abs(old-loss)/max(abs(old),1e-20)<=1e-6 else 0
                    old,ids=loss,proposed
                    z.fill(0)
                    z[ids]=amplitudes
                    kkt,conv=future_kkt,future_conv
                    break
                eta*=.5
            if not ok:
                stop="no_decreasing_step"
                break
            if unchanged>=2:
                stop="stable_support_and_value"
                break
    except Deadline:
        stop="candidate_time"
    return d.solution(ids,z[ids],kkt,conv,stop,started,trace,fitted)


def solve(d,k,method,acquisition=0,*,prefix=None,reference_ids=()):
    available=max(0,CANDIDATE_LIMIT-acquisition-d.prepare_s)
    deadline=perf_counter()+available
    if method in ("B0","B1"):
        return greedy(d,k,method,deadline,prefix=prefix,reference_ids=reference_ids)
    return projected(d,k,method,deadline)


def nearest_support(gt,positions):
    from scipy.optimize import linear_sum_assignment
    from blackbox_e32c_metrics import bottleneck, distance
    cost=distance(gt,positions)
    limit,_=bottleneck(cost)
    rows,ids=linear_sum_assignment(np.where(cost<=limit,cost**2,np.inf))
    if len(rows)!=len(gt) or not np.array_equal(rows,np.arange(len(gt))):
        raise ValueError("No complete minimum-bottleneck assignment")
    return ids,cost[np.arange(len(gt)),ids],limit


def validate_small():
    """Use enumerable synthetic supports and a second bounded solver as an independent reference."""
    from scipy.optimize import lsq_linear
    rng=np.random.default_rng(36113)
    a=rng.standard_normal((16,147))
    a[2]=0
    a[3]*=1e-9
    a[4]=a[1]
    norms=np.linalg.norm(a,axis=1)
    y=.7*a[6]+8*a[7]-.6*a[8]
    gram=grams(a)
    b=a@y
    active=np.array(list(combinations(np.flatnonzero(norms>=COLUMN_FLOOR),3)))
    batch=gram[active[:,:,None],active[:,None,:]]
    x,kkt,conv=weighted_fit(batch,b[active],LO,HI)
    residual=y[None,:]-np.einsum("bi,bij->bj",x,a[active])
    actual=np.einsum("bi,bi->b",residual,residual)
    shortcut=y@y-2*np.einsum("bi,bi->b",x,b[active])+np.einsum("bi,bij,bj->b",x,batch,x)
    expected=[]
    for support in active:
        fit=lsq_linear(a[support].T,y,bounds=(LO,HI),tol=1e-12,lsq_solver="exact")
        expected.append(2*fit.cost)
    ids=int(np.argmin(actual))
    norm=norms[active[ids]]
    n=b[active[ids]]/norm
    gz=batch[ids]/np.outer(norm,norm)
    z,kk,cv=weighted_fit(gz,n,LO*norm,HI*norm,unit=norm)
    bounded=weighted_fit(gram[np.ix_([2,3],[2,3])],b[[2,3]],LO,HI,weak=np.ones(2,dtype=bool))
    if np.max(np.abs(actual-shortcut))>1e-8 or abs(actual[ids]-min(expected))>1e-7 or \
       np.max(np.abs(x[ids]-z/norm))>1e-7 or not cv or not np.array_equal(bounded[0],np.full(2,LO)):
        raise ValueError("Bounded Raw Gram/refit regression failed")
    return dict(candidates=len(a),support_size=3,enumerated=len(active),explicit_vs_gram_max=float(np.max(np.abs(actual-shortcut))),
                independently_bounded_best=float(min(expected)),best=float(actual[ids]),best_ids=active[ids].tolist(),
                norm_roundtrip_max=float(np.max(np.abs(x[ids]-z/norm))),kkt_best=kk,
                worst_coordinate_kkt=float(np.max(kkt)),converged=int(np.sum(conv)),
                lower_bound_hits=int(np.sum(x<=LO+1e-8)),upper_bound_hits=int(np.sum(x>=HI-1e-8)),
                zero_column=2,weak_column=3,duplicate_pair=[1,4],winning_amplitudes=x[ids].tolist())
