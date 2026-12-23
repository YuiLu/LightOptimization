"""Deterministic numerical and control-flow fixtures, separate from every E38 production arm."""
import math
import unittest
import numpy as np
import torch

from e38_autolight_proxy import (Rig,Proxy,Visibility,agreement,attenuation,cone,unit,
                                 fit_basis,basis,fog,display,unproject,eliminate,trilight,fibonacci)
from e38_autolight_search import Search,Settings,apply_ops,disjoint,phi_values,cleanup,cluster_colors,slope


def fixture(side=11,count=32,device='cpu',dtype=torch.float64):
    make=lambda a:torch.as_tensor(a,dtype=dtype,device=device)
    a=np.linspace(-1,1,side)
    y,x=np.meshgrid(a,a)
    pts=np.column_stack((x.ravel(),y.ravel(),np.zeros(x.size)))
    xyz=make(pts)
    dirs,locations,r,d=basis(pts,count)
    w,p=make(dirs),make(locations)
    albedo=make([.45,.64,.78])[None,:].expand_as(xyz)
    emission=albedo*.003
    def response(delta):
        return delta[...,2:3].clamp_min(0)*albedo[:,None,:]
    direct=emission[:,None]+response(w[None])
    delta=p[None]-xyz[:,None]
    omega=unit(delta)
    att=attenuation(delta.square().sum(-1),r,.6)
    local=emission[:,None]+response(omega)*att[...,None]*d*d
    m,l=fit_basis(xyz,w,p,r,emission,direct,local,1,d*d,.6)
    cube=Visibility(make(np.full((len(pts),6,4,4),np.inf)),nearest=48)
    amb=trilight(albedo+emission,albedo*make([.25,.5,.25])+emission,emission)
    f=fog(xyz,make([.5,0.,-2.]),[(.45,.7,0,2,0,10,.9),(.35,.8,.2,3,.2,8,.4)])
    proxy=Proxy(xyz,emission,amb,m,l,f,cube,4.)
    g=make(np.full((8,3),.03))
    g[4]=unit(make([.3,.45,1]))
    q=make([[.2,.25,.37,.9,.35,.1,1.5,.08,0,0,-1,20,65],
            [-.35,-.5,.64,.12,.42,.7,2.,.4,.2,.3,-1.,30,100]])
    rig=Rig(g,q,torch.tensor([False,True],device=device))
    return proxy,rig,w,omega,response


class Numeric(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.f=fixture()

    def test_basis(self):
        p,r,w,omega,response=self.f
        self.assertLess(float((p.main(w[None].expand(len(p.x),-1,-1))-response(w[None])).abs().max()),1e-9)
        self.assertLess(float((p.local(omega)-response(omega)).abs().max()),1e-9)
        self.assertGreaterEqual(float((omega*w[None]).sum(-1).amin(-1).ge(math.cos(math.radians(5))).double().mean()),.99)

    def test_probe_grad(self):
        p,r,*_=self.f
        delta=1e-6
        v=r.local.detach().clone().requires_grad_()
        fn=lambda a:p.rgb(Rig(r.global_,a,r.spot)).square().mean()
        jac=torch.autograd.grad(fn(v),v)[0]
        for i,j in ((0,0),(0,3),(0,6),(0,7),(1,8),(1,11),(1,12)):
            d=torch.zeros_like(v);d[i,j]=delta
            approx=(fn(v+d)-fn(v-d))/(2*delta)
            self.assertAlmostEqual(float(approx),float(jac[i,j]),delta=2e-6)

    def test_eta_split_zero(self):
        p,r,*_=self.f
        c=p.contributions(r).numpy()
        self.assertAlmostEqual(agreement(c,c)['eta'],1.)
        split=np.concatenate((.5*c,.5*c),1)
        self.assertAlmostEqual(agreement(c,split)['eta'],1.)
        self.assertNotEqual(c.shape[1],split.shape[1])
        self.assertIsNone(agreement(c,c*0)['eta'])

    def test_dark_protection_and_joint(self):
        target=torch.tensor([.0001,.05,.4])
        w=torch.tensor([[1.,0.],[0.,1.],[0.,0.]])
        a=phi_values(w,torch.tensor([.00001,0,0]),target)
        self.assertGreater(float(a[0]),.04)
        one=phi_values(w,.03*target,target)
        two=phi_values(w,.06*target,target)
        self.assertTrue((one<.04).all() and (two>.04).all())
        self.assertEqual(len(disjoint([(-.5,(1,2),None),(-.7,(1,),None),(-.6,(0,),None)])),2)

    def test_visibility_transition(self):
        depths=torch.full((1,6,12,12),1.)
        depths[:,0]=torch.inf
        vis=Visibility(depths)
        dirs=unit(torch.tensor([[[1.,0.,0.],[0.,1.,0.],[1.,1.,0.]]]))
        a=vis(dirs)
        self.assertGreater(float(a[0,0]),.99)
        self.assertLess(float(a[0,1]),.01)
        self.assertTrue(.25<float(a[0,2])<.75)
        self.assertTrue(torch.allclose(vis(dirs,torch.full((1,3),.25)),torch.ones(1,3)))

    def test_no_underlit_and_cleanup(self):
        p,r,*_=self.f
        a=Search(p,p.rgb(r))
        self.assertEqual(len(a.insert(r).local),2)
        self.assertEqual(a.trace[0]['under'],0)
        self.assertEqual(cleanup(torch.tensor([[9.,1.],[0.,1.],[0.,1.],[1.,1.]])).tolist(),[False,True])

    def test_leak(self):
        p,r,*_=self.f
        base=p.linear(r)
        good=torch.zeros_like(base)
        good[:10]=.1
        bad=good+.1
        response=display(base+good)-display(base)
        t,s=Search(p,p.rgb(r)).brightness(base,torch.stack((good,bad),dim=1),response)
        self.assertLess(s[0],s[1])
        self.assertAlmostEqual(float(t[0]),1.,delta=.01)

    def test_clusters(self):
        x=np.array([[i*.01,0,0] for i in range(8)])
        c=np.repeat(np.array([[1,0,0],[0,0,1]],float),4,axis=0)
        self.assertEqual(sorted(map(len,cluster_colors(x,c,.05,3))),[4,4])

    def test_camera_sample(self):
        x=unproject(np.ones((8,8)),np.eye(3),np.eye(4))
        self.assertTrue(np.allclose(x[0,0],[.5,.5,1]))
        self.assertEqual(len(set(eliminate(x.reshape(-1,3),20,64))),20)
        self.assertAlmostEqual(slope(np.ones(100))[-1],0)

    def test_forced_rollback(self):
        # Scripted structure outcomes isolate Algorithm 1 from the candidate search.
        p,r,*_=self.f
        class Mock(Search):
            def refine(self,v,**kw): return v
            def insert(self,v): return v.add(r.subset([0]))
            def simplify(self,v,protected=0):
                if protected:
                    self.protected=protected
                    return v.subset([0])
                return v
            def criterion(self,v): return len(v.local)
        m=Mock(p,p.rgb(r))
        m.run()
        self.assertEqual(m.protected,1)
        self.assertEqual(sum(t['stage']=='rollback' for t in m.trace),1)


if __name__=='__main__':
    unittest.main()
