"""Optional float32 CUDA spline evaluation with analytical directional derivatives.
Inputs are fixed measured bases. The PyTorch implementation is the reference.
"""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import sys

import torch

SRC = r'''
extern "C" __global__ void spline(const float* xyz, const float* dirs, const float* coef,
                                 float* output, float* jac, int n, int q, int k, int shared) {
    int pair=(blockIdx.x*blockDim.x+threadIdx.x)>>5, lane=threadIdx.x&31;
    if (pair>=n*k) return;
    int sample=pair/k;
    const float3 u=reinterpret_cast<const float3*>(xyz)[pair];
    const float3* d=reinterpret_cast<const float3*>(dirs)+(shared ? 0 : sample*q);
    const float3* b=reinterpret_cast<const float3*>(coef)+sample*(q+4);
    float a[12]={};
    for(int i=lane;i<q;i+=32) {
        float3 v=d[i], w=b[i];
        float dx=u.x-v.x,dy=u.y-v.y,dz=u.z-v.z;
        float r2=dx*dx+dy*dy+dz*dz, r=sqrtf(r2);
        float f[4]={r*r2,3*r*dx,3*r*dy,3*r*dz};
        #pragma unroll
        for (int j=0;j<4;j++) {
            a[3*j]+=w.x*f[j]; a[3*j+1]+=w.y*f[j]; a[3*j+2]+=w.z*f[j];
        }
    }
    #pragma unroll
    for(int i=0;i<12;i++) {
        #pragma unroll
        for(int offset=16;offset;offset>>=1)
            a[i]+=__shfl_down_sync(0xffffffff,a[i],offset);
    }
    if(lane==0) {
        const float* af=coef+3*(sample*(q+4)+q);
        for(int c=0;c<3;c++) {
            float v=a[c]+af[c]+u.x*af[3+c]+u.y*af[6+c]+u.z*af[9+c];
            output[3*pair+c]=fmaxf(v,0.f);
            for(int j=0;j<3;j++)
                jac[pair*9+c*3+j]=v>0.f ? a[3+3*j+c]+af[3+3*j+c] : 0.f;
        }
    }
}
'''


@lru_cache(maxsize=1)
def kernel():
    bin_dir=Path(torch.__file__).resolve().parent/'lib'
    dll=next(p for p in bin_dir.glob('nvrtc64_*.dll'))
    rtc=ct.CDLL(str(dll))
    cuda=ct.WinDLL('nvcuda.dll')
    def check(code):
        if code:
            raise RuntimeError('CUDA error '+str(code))
    prog=ct.c_void_p()
    check(rtc.nvrtcCreateProgram(ct.byref(prog),SRC.encode(),b'spline.cu',0,None,None))
    opts=(ct.c_char_p*1)(b'--gpu-architecture=compute_75')
    try:
        if rtc.nvrtcCompileProgram(prog,1,opts):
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
    check(cuda.cuModuleGetFunction(ct.byref(fn),module,b'spline'))
    def call(u,dirs,coef):
        n,k,_=u.shape
        q=dirs.size(1)
        out=torch.empty_like(u,memory_format=torch.contiguous_format)
        jac=u.new_empty((n,k,3,3))
        buffers=[t.contiguous() for t in (u,dirs,coef,out,jac)]
        args=[ct.c_void_p(t.data_ptr()) for t in buffers]+[ct.c_int(i) for i in (n,q,k,int(len(dirs)==1))]
        ptrs=(ct.c_void_p*len(args))(*(ct.addressof(a) for a in args))
        stream=ct.c_void_p(torch.cuda.current_stream().cuda_stream)
        check(cuda.cuLaunchKernel(fn,(n*k+3)//4,1,1,128,1,1,0,stream,ptrs,None))
        return out,jac
    return call


class Evaluate(torch.autograd.Function):
    @staticmethod
    def forward(ctx,u,dirs,coef):
        if u.dtype!=torch.float32 or not u.is_cuda or u.ndim!=3 or u.shape[-1]!=3:
            raise ValueError('Expected CUDA float32 direction array')
        if (len(dirs) not in (1,len(u)) or dirs.ndim!=3 or dirs.shape[-1]!=3 or
            coef.shape!=(len(u),dirs.size(1)+4,3) or any(t.device!=u.device or t.dtype!=u.dtype for t in (dirs,coef))
            or any(t.requires_grad for t in (dirs,coef)) or u.device.index!=torch.cuda.current_device()):
            raise ValueError('Invalid frozen response basis')
        out,jac=kernel()(u,dirs,coef)
        ctx.save_for_backward(jac)
        return out

    @staticmethod
    def backward(ctx,grad):
        (jac,)=ctx.saved_tensors
        return (jac*grad.unsqueeze(-1)).sum(-2),None,None
