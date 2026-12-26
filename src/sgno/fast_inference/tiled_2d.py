"""Tile adjacent physical points for inverse DFT, affine update and source MLP."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from .direct_2d import DirectCore2, _rows, _cols_mix, _inv_cols
from .packed_pipeline import optimize as packed_optimize
from .fast_pipeline import _head


@triton.jit
def _inverse_tile(X,S,COS,SIN,BW,BB,W1,B1,W2,B2,O,
                  H:tl.constexpr,W:tl.constexpr,C:tl.constexpr,K:tl.constexpr,HC:tl.constexpr,
                  BC:tl.constexpr,BK:tl.constexpr,BH:tl.constexpr,BP:tl.constexpr,LAST:tl.constexpr):
    tile=tl.program_id(0);b=tl.program_id(1)
    row=tile//(W//BP);start=(tile%(W//BP))*BP
    p=start+tl.arange(0,BP);c=tl.arange(0,BC);k=tl.arange(0,BK);h=tl.arange(0,BH)
    co=tl.load(COS+k[None,:]*W+p[:,None],k[None,:]<K,other=0)
    si=tl.load(SIN+k[None,:]*W+p[:,None],k[None,:]<K,other=0)
    off=2*(((b*C+c[:,None])*H+row)*K+k[None,:])
    sr=tl.load(S+off,(c[:,None]<C)&(k[None,:]<K),other=0)
    ss=tl.load(S+off+1,(c[:,None]<C)&(k[None,:]<K),other=0)
    skip=tl.sum((sr[:,None,:]*co[None,:,:]-ss[:,None,:]*si[None,:,:])*
                (tl.where(k==0,1.,2.)/W)[None,None,:],2)
    x=tl.load(X+(b*2*C+c[:,None])*(H*W)+row*W+p[None,:],c[:,None]<C,other=0)
    bw=tl.load(BW+c[:,None]*C+c[None,:],(c[:,None]<C)&(c[None,:]<C),other=0)
    y=tl.sum(bw[:,:,None]*x[None,:,:],1)+tl.load(BB+c,c<C,other=0)[:,None]+skip
    if not LAST:y=0.5*y*(1+libdevice.erf(y*0.7071067811865476))
    stride=C if LAST else 2*C
    tl.store(O+(b*stride+c[:,None])*(H*W)+row*W+p[None,:],y,c[:,None]<C)
    if not LAST:
        w1=tl.load(W1+h[:,None]*C+c[None,:],(h[:,None]<HC)&(c[None,:]<C),other=0)
        z=tl.sum(w1[:,:,None]*y[None,:,:],1)+tl.load(B1+h,h<HC,other=0)[:,None]
        z=0.5*z*(1+libdevice.erf(z*0.7071067811865476))
        w2=tl.load(W2+c[:,None]*HC+h[None,:],(c[:,None]<C)&(h[None,:]<HC),other=0)
        g=tl.sum(w2[:,:,None]*z[None,:,:],1)+tl.load(B2+c,c<C,other=0)[:,None]
        tl.store(O+(b*2*C+C+c[:,None])*(H*W)+row*W+p[None,:],g,c[:,None]<C)


class TiledCore2(DirectCore2):
    def __init__(self,core,shape,tile=16,warps=4):
        super().__init__(core,shape);self.tile=tile;self.warps=warps
        assert shape[1]%tile==0

    def forward(self,x,grid):
        core=self.source;c=core.c;h,w=self.shape;ky=2*self.my;kx=self.mx
        x=core.fc0(torch.cat((x,grid),-1)).movedim(-1,1).contiguous();batch=x.shape[0]
        packed=self.packed(x,core.gs[0])
        for i,layer in enumerate(core.etds):
            rows=x.new_empty((batch,2*c,h,kx,2));spec=x.new_empty((batch,c,ky,kx,2));inv=x.new_empty((batch,c,h,kx,2))
            _rows[(h,kx,batch)](packed,self.xcos,self.xsin,rows,h,w,c,kx,triton.next_power_of_2(w),triton.next_power_of_2(2*c),num_warps=4,enable_fp_fusion=False)
            _cols_mix[(kx,ky,batch)](rows,self.ycos,self.ysin,layer.M,layer.E,layer.P,layer.B,spec,h,c,kx,ky,triton.next_power_of_2(h),triton.next_power_of_2(c),num_warps=4,enable_fp_fusion=False)
            _inv_cols[(h,kx,batch)](spec,self.ycos,self.ysin,inv,h,c,kx,ky,triton.next_power_of_2(ky),triton.next_power_of_2(c),num_warps=4,enable_fp_fusion=False)
            last=i==core.blocks-1;g=core.gs[0] if last else core.gs[i+1];b=core.bs[i]
            y=x.new_empty((batch,c if last else 2*c,h,w))
            _inverse_tile[(h*w//self.tile,batch)](packed,inv,self.xcos,self.xsin,b.w,b.b,g.w1,g.b1,g.w2,g.b2,y,h,w,c,kx,g.h,
                triton.next_power_of_2(c),triton.next_power_of_2(kx),triton.next_power_of_2(g.h),self.tile,last,
                num_warps=self.warps,enable_fp_fusion=False)
            packed=y
        n=h*w;total=batch*n;y=x.new_empty((batch,1,h,w))
        _head[(triton.cdiv(total,32),)](packed,core.w1,core.b1,core.w2,core.b2,y,n,c,core.h,total,32,
            triton.next_power_of_2(max(16,c)),triton.next_power_of_2(max(16,core.h)),num_warps=4)
        return y.movedim(1,-1).unsqueeze(-2)


@torch.no_grad()
def optimize(model,ndim=2,tile=16,warps=4):
    assert ndim==2
    work=packed_optimize(model,ndim);work.core=TiledCore2(work.core.source,work.shape,tile,warps)
    return work.eval().requires_grad_(False)
