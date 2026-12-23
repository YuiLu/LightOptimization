"""AutoLight v1 equations 1–5, 9, 12–18. All captures are linear; only the loss is display-space."""
from dataclasses import dataclass
import heapq
import math

import numpy as np
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F


def unit(v):
    return F.normalize(v,dim=-1,eps=1e-12)


def fibonacci(n):
    i=np.arange(n,dtype=float)
    z=1-2*(i+.5)/n
    phi=i*np.pi*(3-np.sqrt(5))
    r=np.sqrt(1-z*z)
    return np.column_stack((r*np.cos(phi),z,r*np.sin(phi)))


def unproject(depth, intrinsics, camera_to_world):
    """Pixel centers, positive camera z, linear eye depth, rows in the convention of K."""
    y,x=np.indices(depth.shape)
    rays=np.stack([x+.5,y+.5,np.ones_like(x)],axis=-1)@np.linalg.inv(intrinsics).T
    return (depth[...,None]*rays)@camera_to_world[:3,:3].T + camera_to_world[:3,3]


def eliminate(points, n, area):
    """Weighted sample elimination, compact-support power 8 weights, surface dimension 2."""
    if not 0<n<=len(points) or area<=0 or not np.isfinite(points).all():
        raise ValueError('Invalid visible surface')
    if n==len(points):
        return np.arange(n)
    radius=2*np.sqrt(area/(2*np.sqrt(3)*n))
    pairs=cKDTree(points).query_pairs(radius,output_type='ndarray')
    i,j=pairs.T
    dist=np.linalg.norm(points[i]-points[j],axis=-1)
    floor=.65*(1-(n/len(points))**1.5)
    weight=(1-np.maximum(dist/radius,floor))**8
    from scipy.sparse import csr_matrix
    mat=csr_matrix((np.r_[weight,weight],(np.r_[i,j],np.r_[j,i])),shape=(len(points),)*2)
    energy=np.asarray(mat.sum(axis=1)).ravel()
    active=np.ones(len(points),dtype=bool)
    heap=[(-e,int(k)) for k,e in enumerate(energy)]
    heapq.heapify(heap)
    left=len(points)
    while left>n:
        value,i=heapq.heappop(heap)
        if not active[i] or -value!=energy[i]:
            continue
        active[i]=False
        left-=1
        for p in range(mat.indptr[i],mat.indptr[i+1]):
            j=mat.indices[p]
            if active[j]:
                energy[j]-=mat.data[p]
                heapq.heappush(heap,(-energy[j],int(j)))
    return np.flatnonzero(active)


def basis(points, n):
    # Bound the maximum possible angular deviation for each point over the entire sphere.
    x=np.asarray(points)
    center=x.mean(axis=0)
    radii=np.linalg.norm(x-center,axis=-1)
    d=max(np.quantile(radii,.99,method='higher')/np.sin(np.deg2rad(5)),1.001*radii.max())
    directions=fibonacci(n)
    return directions,center+d*directions,4*(d+radii.max()),float(d)


def attenuation(d2, radius, kappa, urp=False):
    cutoff=(1-d2.square()/radius**4).clamp_min(0).square()
    return cutoff/(d2.clamp_min(6.103515625e-5)) if urp else cutoff*kappa/(d2+kappa)


def cone(omega,direction,angles):
    inner,outer=(angles*(math.pi/360)).cos().unbind(-1)
    return ((-(omega*unit(direction)).sum(-1)-outer)/(inner-outer).clamp_min(1e-9)).clamp(0,1).square()


def display(linear, lut=None):
    # Project's NativeRenderBackend.Display. A measured 3D LUT may be supplied in RGB order.
    v=-torch.expm1(-linear.clamp_min(0))
    if lut is not None:
        grid=v.reshape(1,1,1,-1,3)*2-1
        v=F.grid_sample(lut.permute(3,2,1,0)[None],grid,align_corners=True,
                        padding_mode='border').reshape(3,-1).T.reshape_as(v)
    return torch.where(v<=.0031308,12.92*v,1.055*v.clamp_min(.0031308).pow(1/2.4)-.055)


class Spline:
    """Batched cubic polyharmonic interpolation with the four affine side constraints."""
    def __init__(self, omega, values, chunk=64):
        if omega.ndim==2:
            omega=omega[None]
        if len(omega) not in (1,len(values)) or values.shape[1:]!=omega.shape[1:]:
            raise ValueError('Expected one or N directional bases and N x Q x RGB captures')
        if not torch.isfinite(values).all():
            raise ValueError('Invalid basis capture')
        self.omega,self.mean=omega,values.mean(dim=1)
        q=omega.size(1)
        coefs=[]
        shared=None
        for i in range(0,len(values),chunk):
            rhs=F.pad(values[i:i+chunk].double(),(0,0,0,4))
            if shared is None:
                u=omega[i:i+chunk].double()
                a=F.pad(torch.cdist(u,u).pow(3),(0,4,0,4))
                a[:,:q,q:]=F.pad(u,(1,0),value=1)
                a[:,q:,:q]=a[:,:q,q:].transpose(1,2).clone()
                if len(omega)==1:
                    shared=torch.linalg.inv(a)
            coef=shared@rhs if shared is not None else torch.linalg.solve(a,rhs)
            coefs.append(coef.to(values.dtype))
        self.coef=torch.cat(coefs)

    def __call__(self, omega):
        # omega is N x K x 3. Distances are evaluated at true sample-to-light directions.
        if getattr(self,'fused',False):
            from e38_autolight_cuda import Evaluate
            return Evaluate.apply(omega,self.omega,self.coef)
        d2=(omega.square().sum(-1,keepdim=True)+self.omega.square().sum(-1).unsqueeze(1)-
            2*torch.matmul(omega,self.omega.transpose(1,2))).clamp_min(0)
        kernel=d2*torch.sqrt(d2.clamp_min(1e-24))
        features=torch.cat([kernel,F.pad(omega,(1,0),value=1)],dim=-1)
        return (features@self.coef).clamp_min(0)


def fit_basis(x, direct, locations, radius, emitted, main_rgb, local_rgb, main_power, local_power,
              smoothness=1., urp=False):
    d=locations[None,:,:]-x[:,None,:]
    a=attenuation(d.square().sum(-1),radius,smoothness,urp)
    main=Spline(direct,(main_rgb-emitted[:,None,:])/main_power)
    local=Spline(unit(d),(local_rgb-emitted[:,None,:])/(a[...,None]*local_power))
    return main,local


def trilight(white,primary,emitted):
    response=(white-emitted).clamp_min(0)
    weights=torch.where(response>1e-8,(primary-emitted)/response.clamp_min(1e-8),0).clamp(0,1)
    return weights[:,:,None]*response[:,None,:]


def cube_directions(size):
    # Faces +X,-X,+Y,-Y,+Z,-Z. The other two coordinates are in cyclic XYZ order.
    t=(np.arange(size)+.5)*2/size-1
    v,u=np.meshgrid(t,t,indexing='ij')
    a=np.stack([np.roll(np.stack([np.full_like(u,sign),u,v],axis=-1),axis,-1)
                for axis in range(3) for sign in (1,-1)])
    return (a/np.linalg.norm(a,axis=-1,keepdims=True)).reshape(-1,3)


class Visibility:
    """Solid-angle quadrature of binary radial-depth tests, including across cube seams."""
    def __init__(self,depth,nearest=96):
        n,faces,w,h=depth.shape
        if faces!=6 or w!=h or (depth<=0).any() or depth.isnan().any():
            raise ValueError('Expected positive radial depths, +inf for open directions')
        directions=cube_directions(w)
        self.w=w
        self.depth=depth.reshape(n,-1)
        self.dirs=depth.new_tensor(directions)
        ids=cKDTree(directions).query(directions,k=min(nearest,len(directions)))[1]
        self.indices=torch.as_tensor(ids,dtype=torch.long,device=depth.device)
        self.solid=self.dirs.abs().amax(dim=-1).pow(3)

    def __call__(self,u,distance=None):
        major=u.abs().argmax(dim=-1,keepdim=True)
        ax=u.gather(-1,major)
        face=2*major+(ax<0).long()
        def coord(i):
            v=u.gather(-1,(major+i)%3)/ax.abs().clamp_min(1e-12)
            return ((v+1)*.5*self.w).long().clamp(0,self.w-1)
        idx=self.indices[((face*self.w+coord(2))*self.w+coord(1)).squeeze(-1)]
        dots=(self.dirs[idx]*u.unsqueeze(-2)).sum(-1).clamp(-1+1e-7,1-1e-7)
        g=torch.exp(-.5*(torch.acos(dots)/math.radians(3))**2)*self.solid[idx]
        z=self.depth.gather(1,idx.flatten(1)).reshape_as(g)
        hit=z.isinf() if distance is None else (distance[...,None]<z)
        return (g*hit).sum(-1)/g.sum(-1).clamp_min(1e-20)


def fog(x,eye,layers,near=.6,second=.45,b=1.,gamma=.25):
    ray=x-eye
    t=ray.norm(dim=-1)
    levels=[]
    for density,falloff,y0,y1,t0,t1,opacity in layers:
        k=falloff**2/y1
        a=ray[:,1]*k
        small=a.abs()<1e-6
        factor=torch.where(small,1-a/2+a*a/6,-torch.expm1(-a)/torch.where(small,1.,a))
        h=torch.exp(-k*(eye[1]-y0))*factor
        s=.0025*density**2*(t-t0).clamp(0,t1)
        levels.append((torch.exp(-s*h).clamp_min(1-opacity),s))
    tau=torch.minimum(levels[0][0],levels[1][0])
    u1=near*torch.exp(-levels[0][1])
    u2=second*(1-levels[1][0])
    weights=torch.stack([(1-u2)*(1-u1),(1-u2)*u1,u2],dim=-1)
    return tau[:,None],(1-tau[:,None])*b*weights,unit(ray),gamma


@dataclass
class Rig:
    # Global rows = sky, horizon, ground, main RGB, direction, three fog colors.
    # Local rows = position 3, RGB 3, range, kappa, direction 3, inner/outer degrees.
    global_: torch.Tensor
    local: torch.Tensor
    spot: torch.Tensor

    def subset(self,ids):
        return Rig(self.global_,self.local[ids],self.spot[ids])

    def add(self,other):
        return Rig(self.global_,torch.cat((self.local,other.local)),torch.cat((self.spot,other.spot)))

    def detach(self):
        return Rig(self.global_.detach().clone(),self.local.detach().clone(),self.spot.clone())

    def export(self):
        return {'global':self.global_.tolist(),'local':self.local.tolist(),'spot':self.spot.tolist()}


@dataclass
class Proxy:
    x: torch.Tensor
    emitted: torch.Tensor
    ambient: torch.Tensor
    main: Spline
    local: Spline
    fog: tuple
    visibility: Visibility
    area: float
    local_shadows: bool=False
    urp: bool=False
    lut: torch.Tensor=None

    def global_part(self,g):
        u=unit(g[4]).expand(len(self.x),1,3)
        direct=self.main(u)[:,0]*g[3]*self.visibility(u)
        tau,weights,v,gamma=self.fog
        air=(weights@g[5:])*(1+gamma*(v@u[0,0]).square()[:,None])
        return tau*(self.emitted+direct+(self.ambient*g[:3]).sum(dim=1))+air

    def contributions(self,rig):
        p=rig.local
        if not len(p):
            return self.x.new_zeros((len(self.x),0,3))
        delta=p[None,:,:3]-self.x[:,None,:]
        omega=unit(delta)
        d2=delta.square().sum(-1)
        a=attenuation(d2,p[:,6],p[:,7],self.urp)
        a=a*torch.where(rig.spot,cone(omega,p[:,8:11],p[:,11:13]),1.)
        if self.local_shadows:
            a=a*self.visibility(omega,d2.sqrt())
        return self.fog[0][:,None,:]*a[:,:,None]*self.local(omega)*p[:,3:6]

    def linear(self,rig):
        return self.global_part(rig.global_)+self.contributions(rig).sum(1)

    def rgb(self,rig):
        return display(self.linear(rig),self.lut)


def agreement(gt,estimate):
    """Eq.12. Unaggregated numerators/denominators are retained, including dark lamps."""
    gt,estimate=(np.asarray(a,dtype=np.float64) for a in (gt,estimate))
    if any(x.ndim!=3 or x.shape[2]!=3 or not np.isfinite(x).all() for x in (gt,estimate)) or len(gt)!=len(estimate):
        raise ValueError('Expected finite, paired N x K x RGB local contributions')
    a,b=gt.sum(1),estimate.sum(1)
    diff=np.abs(a-b).sum(-1)
    norm=np.abs(a).sum(-1)+np.abs(b).sum(-1)
    result={}
    for name,x in [('coverage',gt),('precision',estimate)]:
        weights=np.linalg.norm(x,axis=-1)
        num,den=weights.T@diff,weights.T@norm
        values=[float(1-n/d) if d>0 else None for n,d in zip(num,den)]
        result[name+'_terms']=[dict(numerator=float(n),denominator=float(d),agreement=v)
                               for n,d,v in zip(num,den,values)]
        result[name]=float(np.mean(values)) if values and None not in values else None
    c,p=result['coverage'],result['precision']
    result['eta']=None if c is None or p is None else 2*c*p/(c+p) if c+p>0 else 0.
    return result
