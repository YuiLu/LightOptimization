"""Memory-bounded CUDA evaluation of the same 96-tap cubemap filter as Visibility."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import torch

SOURCE=r'''
extern "C" __global__ void visibility(const float *u, const float *radius,
        const long long *nearest, const float *dirs, const float *solid, const float *depth,
        float *result, float *grad, int n, int k, int w, int count) {
    int pair=(blockIdx.x*blockDim.x+threadIdx.x)>>5, lane=threadIdx.x&31;
    if(pair>=n*k) return;
    const float *p=u+3*pair;
    int axis=fabsf(p[1])>fabsf(p[0]);
    if(fabsf(p[2])>fabsf(p[axis])) axis=2;
    int face=axis*2+(p[axis]<0);
    float mag=fmaxf(fabsf(p[axis]),1.e-12f);
    int x=min(w-1,max(0,(int)((p[(axis+1)%3]/mag+1.f)*.5f*w)));
    int y=min(w-1,max(0,(int)((p[(axis+2)%3]/mag+1.f)*.5f*w)));
    const long long *ids=nearest+((face*w+y)*w+x)*count;
    const float *z=depth+(pair/k)*6*w*w;
    float a[8]={};
    const float inv=364.756261112416f; // (180 / (3*pi))^2
    for(int j=lane;j<count;j+=32) {
        int i=(int)ids[j];
        const float *v=dirs+3*i;
        float raw=p[0]*v[0]+p[1]*v[1]+p[2]*v[2];
        const float dot=fmaxf(-1.f+1e-7f,fminf(1.f-1e-7f,raw));
        float th=acosf(dot), weight=expf(-.5f*inv*th*th)*solid[i];
        float inside=radius[pair]<z[i] ? 1.f : 0.f;
        float dw=dot==raw ? weight*inv*th/sqrtf(1.f-dot*dot) : 0.f;
        a[0]+=weight; a[1]+=weight*inside;
        #pragma unroll
        for(int d=0;d<3;d++) { a[2+d]+=dw*v[d]; a[5+d]+=dw*v[d]*inside; }
    }
    #pragma unroll
    for(int j=0;j<8;j++)
        for(int offset=16;offset;offset>>=1) a[j]+=__shfl_down_sync(0xffffffff,a[j],offset);
    if(lane==0) {
        float den=fmaxf(a[0],1.e-20f), value=a[1]/den;
        result[pair]=value;
        for(int d=0;d<3;d++) grad[3*pair+d]=(a[5+d]-value*a[2+d])/den;
    }
}
'''


@lru_cache(maxsize=1)
def kernel():
    rtc=ct.CDLL(str(next((Path(torch.__file__).parent/'lib').glob('nvrtc64_*.dll'))))
    cuda=ct.WinDLL('nvcuda.dll')
    def check(code):
        if code:
            raise RuntimeError('CUDA visibility error '+str(code))
    prog=ct.c_void_p()
    check(rtc.nvrtcCreateProgram(ct.byref(prog),SOURCE.encode(),b'visibility.cu',0,None,None))
    opts=(ct.c_char_p*2)(b'--gpu-architecture=compute_75',b'--fmad=false')
    try:
        if rtc.nvrtcCompileProgram(prog,len(opts),opts):
            size=ct.c_size_t()
            rtc.nvrtcGetProgramLogSize(prog,ct.byref(size))
            log=ct.create_string_buffer(size.value)
            rtc.nvrtcGetProgramLog(prog,log)
            raise RuntimeError(log.value.decode())
        size=ct.c_size_t()
        check(rtc.nvrtcGetPTXSize(prog,ct.byref(size)))
        ptx=ct.create_string_buffer(size.value)
        check(rtc.nvrtcGetPTX(prog,ptx))
    finally:
        rtc.nvrtcDestroyProgram(ct.byref(prog))
    module=ct.c_void_p()
    fn=ct.c_void_p()
    check(cuda.cuModuleLoadData(ct.byref(module),ptx))
    check(cuda.cuModuleGetFunction(ct.byref(fn),module,b'visibility'))
    def call(u,d,vis):
        n,k,_=u.shape
        result=u.new_empty((n,k))
        derivative=u.new_empty((n,k,3))
        buffers=[b.contiguous() for b in (u,d,vis.indices,vis.dirs,vis.solid,vis.depth,result,derivative)]
        args=[ct.c_void_p(t.data_ptr()) for t in buffers]+[
            ct.c_int(i) for i in (n,k,vis.w,vis.indices.shape[1])]
        ptrs=(ct.c_void_p*len(args))(*(ct.addressof(a) for a in args))
        stream=ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        check(cuda.cuLaunchKernel(fn,(n*k+3)//4,1,1,128,1,1,0,stream,ptrs,None))
        return result,derivative
    return call


class Filter(torch.autograd.Function):
    @staticmethod
    def forward(ctx,u,d,vis):
        assert u.ndim==3 and u.shape[2]==3 and d.shape==u.shape[:2] and len(u)==len(vis.depth)
        assert vis.indices.dtype==torch.int64 and vis.indices.device==u.device and u.is_cuda
        assert u.device.index==torch.cuda.current_device() and vis.depth.shape[1]==6*vis.w**2
        assert all(t.device==u.device and t.dtype==torch.float32 for t in (u,d,vis.depth,vis.dirs,vis.solid))
        y,grad=kernel()(u,d,vis)
        ctx.save_for_backward(grad)
        return y

    @staticmethod
    def backward(ctx,dy):
        return dy[...,None]*ctx.saved_tensors[0],None,None


def test():
    from e38_autolight_proxy import Visibility,unit
    torch.manual_seed(38007)
    depth=torch.rand(256,6,32,32,device='cuda')
    vis=Visibility(.1+depth)
    x=torch.randn(256,8,3,device='cuda',requires_grad=True)
    u=unit(x)
    d=torch.rand(256,8,device='cuda')
    ref=vis(u,d)
    got=Filter.apply(u,d,vis)
    dg,=torch.autograd.grad(got.sum(),x,retain_graph=True)
    dr,=torch.autograd.grad(ref.sum(),x)
    values=float((got-ref).abs().max()),float((dg-dr).norm()/dr.norm())
    print('visibility max, relative gradient L2',values)
    assert max(values)<1e-4


if __name__=='__main__':
    test()
