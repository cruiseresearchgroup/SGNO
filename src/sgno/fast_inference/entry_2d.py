"""Fuse the input lift and first source MLP in FP32, with unchanged weights."""
import math,torch,triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from .fusion_2d import optimize as fused_optimize
from .fast_pipeline import _tail

@triton.jit
def _entry(U,MEAN,GRID,LW,LB,W1,B1,W2,B2,Q,O,N:tl.constexpr,C:tl.constexpr,HC:tl.constexpr,
           BP:tl.constexpr,BC:tl.constexpr,BH:tl.constexpr):
    p=tl.program_id(0)*BP+tl.arange(0,BP);batch=tl.program_id(1)
    c=tl.arange(0,BC);h=tl.arange(0,BH)
    mean=tl.load(MEAN+batch)
    u=tl.load(U+batch*N+p,p<N,other=0)-mean
    gx=tl.load(GRID+2*p,p<N,other=0);gy=tl.load(GRID+2*p+1,p<N,other=0)
    w0=tl.load(LW+3*c,c<C,other=0);w1=tl.load(LW+3*c+1,c<C,other=0);w2=tl.load(LW+3*c+2,c<C,other=0)
    x=u[:,None]*w0[None,:]+gx[:,None]*w1[None,:]+gy[:,None]*w2[None,:]+tl.load(LB+c,c<C,other=0)[None,:]
    a=tl.load(W1+h[None,:]*C+c[:,None],(h[None,:]<HC)&(c[:,None]<C),other=0)
    z=tl.sum(x[:,:,None]*a[None,:,:],1)+tl.load(B1+h,h<HC,other=0)[None,:]
    z=0.5*z*(1+libdevice.erf(z*0.7071067811865476))
    a=tl.load(W2+c[None,:]*HC+h[:,None],(h[:,None]<HC)&(c[None,:]<C),other=0)
    g=tl.sum(z[:,:,None]*a[None,:,:],1)+tl.load(B2+c,c<C,other=0)[None,:]
    tl.store(O+(batch*2*C+c[None,:])*N+p[:,None],x,(p[:,None]<N)&(c[None,:]<C))
    tl.store(O+(batch*2*C+C+c[None,:])*N+p[:,None],g,(p[:,None]<N)&(c[None,:]<C))
    tl.store(Q+batch*N+p,u,p<N)

class EntryPredictor(torch.nn.Module):
    def __init__(self,m,bp=16,warps=1):
        super().__init__();self.m=m;self.bp=bp;self.warps=warps
    def forward(self,u):
        m=self.m;core=m.core.source;g=core.gs[0];n=math.prod(m.shape);c=core.c
        mean=u.mean((2,3),keepdim=True);q=torch.empty_like(u);packed=u.new_empty((u.shape[0],2*c,*m.shape))
        _entry[(triton.cdiv(n,self.bp),u.shape[0])](u,mean,m.grid,core.fc0.weight,core.fc0.bias,g.w1,g.b1,g.w2,g.b2,q,packed,n,c,g.h,self.bp,triton.next_power_of_2(c),triton.next_power_of_2(g.h),num_warps=self.warps,enable_fp_fusion=False)
        d=m.core.forward_packed(packed).squeeze(-2).movedim(-1,1).contiguous()
        h=torch.fft.rfftn(torch.cat((q,d),1),dim=(-2,-1),norm='ortho').contiguous()
        out=torch.empty((u.shape[0],1,*h.shape[2:]),device=u.device,dtype=torch.complex64)
        _tail[(triton.cdiv(out.numel(),128),)](torch.view_as_real(h),m.M,m.B,m.F,m.Z,m.A,torch.view_as_real(out),m.f,out.numel(),m.zbatch,128,num_warps=4,enable_fp_fusion=False)
        return torch.fft.irfftn(out,s=m.shape,dim=(-2,-1),norm='ortho')+mean

@torch.no_grad()
def optimize(model,ndim=2,entry_bp=16,entry_warps=1,**kwargs):
    return EntryPredictor(fused_optimize(model,ndim,**kwargs),entry_bp,entry_warps).eval().requires_grad_(False)
