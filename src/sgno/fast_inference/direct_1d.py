"""Small-grid truncated DFT kernels, mathematically equivalent to retained rFFT modes."""
import math
import torch
from torch import nn
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from .packed_pipeline import PackedCore, optimize as packed_optimize
from .fast_pipeline import _head


@triton.jit
def _forward(X, COS, SIN, M, E, P, B, O,
             N:tl.constexpr,C:tl.constexpr,K:tl.constexpr,BN:tl.constexpr,BC:tl.constexpr):
    k=tl.program_id(0);b=tl.program_id(1)
    n=tl.arange(0,BN);c=tl.arange(0,BC)
    co=tl.load(COS+k*N+n,n<N,other=0);si=tl.load(SIN+k*N+n,n<N,other=0)
    v=tl.load(X+(b*2*C+c[:,None])*N+n[None,:],(c[:,None]<C)&(n[None,:]<N),other=0)
    g=tl.load(X+(b*2*C+C+c[:,None])*N+n[None,:],(c[:,None]<C)&(n[None,:]<N),other=0)
    vr=tl.sum(v*co[None,:],1);vi=-tl.sum(v*si[None,:],1)
    gr=tl.sum(g*co[None,:],1);gi=-tl.sum(g*si[None,:],1)
    idx=(c[:,None]*C+c[None,:])*K+k
    mr=tl.load(M+2*idx,(c[:,None]<C)&(c[None,:]<C),other=0)
    mi=tl.load(M+2*idx+1,(c[:,None]<C)&(c[None,:]<C),other=0)
    ar=tl.sum(gr[:,None]*mr-gi[:,None]*mi,0)
    ai=tl.sum(gr[:,None]*mi+gi[:,None]*mr,0)
    er=tl.load(E+2*(c*K+k),c<C,other=0);ei=tl.load(E+2*(c*K+k)+1,c<C,other=0)
    pr=tl.load(P+2*(c*K+k),c<C,other=0);pi=tl.load(P+2*(c*K+k)+1,c<C,other=0)
    bb=tl.load(B+c*K+k,c<C,other=0)
    rr=(er*vr-ei*vi)+(pr*ar-pi*ai)*bb
    ii=(er*vi+ei*vr)+(pr*ai+pi*ar)*bb
    off=2*((b*C+c)*K+k)
    tl.store(O+off,rr,c<C);tl.store(O+off+1,ii,c<C)


@triton.jit
def _inverse_post(X, S, COS, SIN, BW, BB, W1, B1, W2, B2, O,
                  N:tl.constexpr,C:tl.constexpr,K:tl.constexpr,H:tl.constexpr,
                  BC:tl.constexpr,BK:tl.constexpr,BH:tl.constexpr,LAST:tl.constexpr):
    n=tl.program_id(0);b=tl.program_id(1)
    c=tl.arange(0,BC);k=tl.arange(0,BK);h=tl.arange(0,BH)
    co=tl.load(COS+k*N+n,k<K,other=0);si=tl.load(SIN+k*N+n,k<K,other=0)
    off=2*((b*C+c[:,None])*K+k[None,:])
    sr=tl.load(S+off,(c[:,None]<C)&(k[None,:]<K),other=0)
    ss=tl.load(S+off+1,(c[:,None]<C)&(k[None,:]<K),other=0)
    factor=tl.where(k==0,1.,2.)/N
    skip=tl.sum((sr*co[None,:]-ss*si[None,:])*factor[None,:],1)
    x=tl.load(X+(b*2*C+c)*N+n,c<C,other=0)
    bw=tl.load(BW+c[:,None]*C+c[None,:],(c[:,None]<C)&(c[None,:]<C),other=0)
    y=tl.sum(bw*x[None,:],1)+tl.load(BB+c,c<C,other=0)+skip
    if not LAST:
        y=0.5*y*(1+libdevice.erf(y*0.7071067811865476))
    stride=C if LAST else 2*C
    tl.store(O+(b*stride+c)*N+n,y,c<C)
    if not LAST:
        w1=tl.load(W1+h[:,None]*C+c[None,:],(h[:,None]<H)&(c[None,:]<C),other=0)
        z=tl.sum(w1*y[None,:],1)+tl.load(B1+h,h<H,other=0)
        z=0.5*z*(1+libdevice.erf(z*0.7071067811865476))
        w2=tl.load(W2+c[:,None]*H+h[None,:],(c[:,None]<C)&(h[None,:]<H),other=0)
        g=tl.sum(w2*z[None,:],1)+tl.load(B2+c,c<C,other=0)
        tl.store(O+(b*2*C+C+c)*N+n,g,c<C)


class DirectCore(PackedCore):
    def __init__(self, core, n):
        super().__init__(core,1)
        self.n=n
        self.k=core.etds[0].m[0]
        assert self.k < n//2+1
        phase=2*math.pi*torch.arange(self.k,dtype=torch.float64)[:,None]*torch.arange(n,dtype=torch.float64)[None,:]/n
        self.register_buffer('cos',phase.cos().float().to(core.w1.device))
        self.register_buffer('sin',phase.sin().float().to(core.w1.device))

    def forward(self,x,grid):
        core=self.source;c=core.c;n=self.n;k=self.k
        x=core.fc0(torch.cat((x,grid),-1)).movedim(-1,1).contiguous()
        packed=self.packed(x,core.gs[0])
        for i,layer in enumerate(core.etds):
            spec=torch.empty((x.shape[0],c,k,2),device=x.device,dtype=torch.float32)
            _forward[(k,x.shape[0])](packed,self.cos,self.sin,layer.M,layer.E,layer.P,layer.B,spec,
                n,c,k,triton.next_power_of_2(n),triton.next_power_of_2(c),num_warps=4,enable_fp_fusion=False)
            last=i==core.blocks-1
            g=core.gs[0] if last else core.gs[i+1];b=core.bs[i]
            y=x.new_empty((x.shape[0],c if last else 2*c,n))
            _inverse_post[(n,x.shape[0])](packed,spec,self.cos,self.sin,b.w,b.b,g.w1,g.b1,g.w2,g.b2,y,
                n,c,k,g.h,triton.next_power_of_2(c),triton.next_power_of_2(k),triton.next_power_of_2(g.h),
                last,num_warps=4,enable_fp_fusion=False)
            packed=y
        total=x.shape[0]*n;y=x.new_empty((x.shape[0],1,n))
        _head[(triton.cdiv(total,32),)](packed,core.w1,core.b1,core.w2,core.b2,y,n,c,core.h,total,32,
            triton.next_power_of_2(max(16,c)),triton.next_power_of_2(max(16,core.h)),num_warps=4)
        return y.movedim(1,-1).unsqueeze(-2)


@torch.no_grad()
def optimize(model,ndim):
    assert ndim==1
    work=packed_optimize(model,ndim)
    work.core=DirectCore(work.core.source,work.shape[0])
    return work.eval().requires_grad_(False)
