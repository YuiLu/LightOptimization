"""CUDA-specific equivalence and graph replay checks for the development host."""
import json
import numpy as np
import torch
from test_blackbox_e38_o import fixture
from e38_autolight_search import AdamState,Search


def compare():
    torch.set_num_threads(2)
    p,r,w,u,_=fixture(16,64,device='cuda',dtype=torch.float32)
    errors=[]
    for f,v in ((p.main,w[None,:6,:].expand(len(p.x),-1,-1)),(p.local,u[:,:6])):
        # Off-node evaluations avoid ambiguous nonnegative clipping derivatives at exactly zero.
        x=torch.nn.functional.normalize(v+.017,dim=-1).requires_grad_(True)
        a=f(x)
        ga=torch.autograd.grad(a.square().sum(),x)[0]
        f.fused=True
        b=f(x)
        gb=torch.autograd.grad(b.square().sum(),x)[0]
        errors.append([float((a-b).abs().max()),float((ga-gb).norm()/ga.norm())])
    target=p.rgb(r)
    engine=Search(p,target)
    r.global_[2]*=.3
    r.local[1,4]*=.5
    ref=AdamState(r,paired=True)
    ref.use_graph=False
    test=AdamState(r,paired=True)
    difference=[]
    for _ in range(45):
        a=ref.step(engine.loss)
        b=test.step(engine.loss)
        difference.append(abs(a-b))
    assert test.graph is not None and max(difference)<1e-8
    assert np.max(errors)<1e-4
    print(json.dumps(dict(torch=torch.__version__,device=torch.cuda.get_device_name(),
          forward_max_grad_relative=errors,steps=45,max_loss_gap=max(difference)),indent=2))


if __name__=='__main__':
    compare()
