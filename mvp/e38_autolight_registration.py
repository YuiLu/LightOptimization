"""Generated-target registration, with dense RoMa matches as the only learned input.
Coordinates use pixel centers at integer x,y and positive view z. Do not use for GT or X/Y mismatches.
"""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix, vstack
from scipy.sparse.linalg import lsqr
from scipy.spatial.transform import Rotation


def roma_matches(model,unlit,target,h,w,device):
    """RoMa's forward map may be followed by its symmetric reverse map."""
    import torch
    with torch.inference_mode():
        warp,confidence=model.match(unlit,target,device=device)
    if warp.ndim==4 and warp.shape[0]==1:
        warp=warp[0]
    if confidence.ndim==3 and confidence.shape[0]==1:
        confidence=confidence[0]
    if warp.ndim!=3 or confidence.shape!=warp.shape[:2]:
        raise ValueError('Expected one forward or symmetric match and a confidence plane')
    if warp.shape[1]==2*warp.shape[0]:
        warp=warp[:,:warp.shape[1]//2]
        confidence=confidence[:,:confidence.shape[1]//2]
    if warp.shape[-1]!=4:
        raise ValueError('Expected normalized RoMa correspondence grid')
    from scipy.interpolate import griddata
    pair=warp.detach().cpu().numpy().reshape(-1,2,2)
    p=(pair+1)*np.array([w,h])/2-.5
    y,x=np.indices((h,w))
    data=np.column_stack([p[:,1],confidence.detach().cpu().numpy().ravel()])
    mh,mw=warp.shape[:2]
    grid=p[:,0].reshape(mh,mw,2)
    grid_y,grid_x=np.indices((mh,mw))
    expected=(np.stack([grid_x,grid_y],-1)+.5)*[w/mw,h/mh]-.5
    if np.max(np.abs(grid-expected))<.001:
        coords=[(y+.5)*mh/h-.5,(x+.5)*mw/w-.5]
        dense=np.stack([map_coordinates(c.reshape(mh,mw),coords,order=1,mode='constant')
                        for c in data.T],-1)
    else:
        dense=griddata(p[:,0],data,(x,y),method='linear',fill_value=0.)
    return dense[:,:,:2],np.clip(dense[:,:,2],0,1)


def grid_basis(pixel,w,h,nx,ny):
    uv=pixel/np.array([w-1,h-1])*np.array([nx-1,ny-1])
    xy=np.minimum(np.floor(uv).astype(int),np.array([nx-2,ny-2]))
    a,b=(uv-xy).T
    j=xy[:,0]+xy[:,1]*nx
    cols=np.stack([j,j+1,j+nx,j+nx+1],1)
    data=np.stack([(1-a)*(1-b),a*(1-b),(1-a)*b,a*b],1)
    return coo_matrix((data.ravel(),(np.repeat(np.arange(len(j)),4),cols.ravel())),
                      shape=(len(j),nx*ny)).tocsr()


def align(image,depth,k,matched,confidence,grid=(17,10),smoothness=1.):
    h,w=depth.shape
    if image.shape!=(h,w,3) or matched.shape!=(h,w,2) or confidence.shape!=depth.shape:
        raise ValueError('Unregistered data shapes')
    y,x=np.indices((h,w))
    pix=np.stack([x,y],-1).reshape(-1,2)
    flow=matched.reshape(-1,2)
    conf=np.asarray(confidence,dtype=float).ravel()
    mask=np.isfinite(flow).all(axis=1)&(conf>0)&(depth.ravel()>0)&np.isfinite(conf)
    if mask.sum()<32:
        raise ValueError('Too few confident depth correspondences')
    rays=np.column_stack((pix+.5,np.ones(len(pix))))@np.linalg.inv(k).T
    pts=depth.reshape(-1,1)*rays
    def project(par):
        q=pts@Rotation.from_rotvec(par[:3]).as_matrix().T+par[3:6]
        return q[:,:2]/np.maximum(1e-6,q[:,2:])*np.diag(k)[:2]*np.exp(par[6])+k[:2,2]-.5
    def residual(par):
        return ((project(par)[mask]-flow[mask])*np.sqrt(conf[mask,None])).ravel()
    cam=least_squares(residual,np.zeros(7),loss='soft_l1',f_scale=1.,xtol=1e-8)
    if not cam.success:
        raise ValueError('Camera fit did not converge')
    projection=project(cam.x)
    nx,ny=grid
    basis=grid_basis(pix,w,h,nx,ny)
    nodes=np.arange(nx*ny).reshape(ny,nx)
    u=np.r_[nodes[:-1,:].ravel(),nodes[:,:-1].ravel()]
    v=np.r_[nodes[1:,:].ravel(),nodes[:,1:].ravel()]
    n=len(u)
    edges=coo_matrix((np.r_[np.ones(n),-np.ones(n)],(np.tile(np.arange(n),2),np.r_[u,v])),
                     shape=(n,nx*ny)).tocsr()
    out=[]
    for axis in (0,1):
        d=flow[mask,axis]-projection[mask,axis]
        side=basis[mask]
        coef=np.zeros(nx*ny)
        # Iteratively reweighted least squares for soft L1 data residuals and grid smoothness.
        for _ in range(30):
            weight=np.sqrt(conf[mask])*(1+(side@coef-d)**2)**(-.25)
            mat=vstack([side.multiply(weight[:,None]),smoothness*edges])
            prev=coef
            coef=lsqr(mat,np.r_[weight*d,np.zeros(n)],atol=1e-8,btol=1e-8)[0]
            if np.max(abs(coef-prev))<1e-5:
                break
        out.append(basis@coef)
    warped=projection+np.stack(out,1)
    valid=mask&(warped>=-1e-8).all(1)&(warped<=np.array([w-1,h-1])+1e-8).all(1)
    warped[valid]=np.clip(warped[valid],0,[w-1,h-1])
    aligned=np.stack([map_coordinates(image[:,:,i],warped[:,::-1].T,order=1,mode='constant')
                      for i in range(3)],-1)
    return dict(aligned=aligned.reshape(h,w,3),confidence=np.where(valid,conf,0).reshape(h,w),
                displacement=(warped-pix).reshape(h,w,2),parameters=cam.x,coverage=valid.mean())
