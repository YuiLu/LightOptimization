"""Development-only display, alignment and collider contract checks."""
import unittest

import numpy as np
import torch
from scipy.ndimage import shift

from e38_autolight_registration import align,roma_matches
from e38_x_search import feasible,point_rig,selector
from blackbox_e38_o_redeploy import encode


class Project(unittest.TestCase):
    def test_ambient(self):
        x=np.array([0,.001,.1,.25,.4,.5,.88,1.])
        v=encode(x)
        np.testing.assert_allclose(np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4),x,atol=1e-12)

    def test_alignment(self):
        h,w=48,72
        y,x=np.indices((h,w))
        image=np.stack([x/w,y/h,(x+y)/(w+h)],-1)
        k=np.array([[65.,0,w/2],[0.,65.,h/2],[0.,0.,1.]])
        u=np.stack([x+3.,y],-1)
        out=align(shift(image,(0,3,0),order=1),1.+x/w+y/h,k,u,(x+3<w).astype(float))
        valid=out['confidence']>0
        self.assertEqual(out['aligned'].shape,image.shape)
        self.assertGreater(valid.mean(),.89)
        self.assertLess(np.mean((out['aligned'][valid]-image[valid])**2),1e-4)

    def test_regular_flow(self):
        y,x=np.indices((12,12))
        pos=(np.stack([x,y],-1)+.5)/6-1
        warp=torch.tensor(np.concatenate([pos,pos],-1)).repeat(1,2,1)
        class Model:
            def match(self,*args,**kw):
                return warp[None],torch.ones(1,12,24)
        f,c=roma_matches(Model(),None,None,6,8,'cpu')
        y,x=np.indices((6,8))
        np.testing.assert_allclose(f,np.stack([x,y],-1),atol=1e-6)
        self.assertEqual(c.min(),1.)

    def test_collider(self):
        boxes=np.array([[1,1,0,.25,1,.5,0,0,0,1.]])
        x=torch.tensor([[1,1,0],[1.2,1,0],[1,1,.3],[5,1,1]],dtype=torch.float32)
        self.assertEqual(feasible(boxes,'room',x)(x).tolist(),[False,True,False,False])

    def test_pairing(self):
        a=torch.tensor([[1.,.4,0.,np.log(1.7)],[.1,1.,1.,0.]],requires_grad=True)
        r=point_rig(a)
        self.assertFalse(r.spot.any())
        self.assertTrue((r.local[:,6]==9).all())
        r.local[:,3:6].sum().backward()
        np.testing.assert_allclose(a.grad[:,3].numpy(),[5.1,3.])

    def test_display_start(self):
        x=np.column_stack((np.arange(9)*.25,np.ones(9),np.zeros(9)))
        dark=np.zeros((10000,3))
        columns=np.zeros((9,10000,3),dtype='f4')
        for j in range(9):
            columns[j,100*j:100*j+100]=1.
        y=columns[1:8].sum(0)*.5
        start,path=selector(y,dark,columns,x)
        self.assertEqual(set(t['index'] for t in path),set(range(1,8)))
        self.assertLess(path[-1]['mse'],1e-12)


if __name__=='__main__':
    unittest.main()
