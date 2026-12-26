"""Keep narrow-channel SIMD reductions and explicitly unroll source projection in FP32."""
import torch,triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from .entry_2d import EntryPredictor
from .fusion_2d import FusionCore2
from .packed_pipeline import optimize as packed_optimize
from .direct_2d import _rows,_cols_mix
from .fast_pipeline import _head

@triton.jit
def _nodot_inverse(X,S,YC,YS,XC,XS,BW,BB,W1,B1,W2,B2,O,
                 H:tl.constexpr,W:tl.constexpr,C:tl.constexpr,KX:tl.constexpr,KY:tl.constexpr,HC:tl.constexpr,
                 BC:tl.constexpr,BX:tl.constexpr,BY:tl.constexpr,BH:tl.constexpr,BP:tl.constexpr,LAST:tl.constexpr):
    tile=tl.program_id(0);b=tl.program_id(1);row=tile//(W//BP);start=tile%(W//BP)*BP
    c=tl.arange(0,BC);kx=tl.arange(0,BX);ky=tl.arange(0,BY);p=start+tl.arange(0,BP);h=tl.arange(0,BH)
    off=2*(((b*C+c[:,None,None])*KY+ky[None,:,None])*KX+kx[None,None,:])
    mask=(c[:,None,None]<C)&(ky[None,:,None]<KY)&(kx[None,None,:]<KX)
    sr=tl.load(S+off,mask,other=0);si=tl.load(S+off+1,mask,other=0)
    cy=tl.load(YC+ky*H+row,ky<KY,other=0);sy=tl.load(YS+ky*H+row,ky<KY,other=0)
    ar=tl.sum(sr*cy[None,:,None]-si*sy[None,:,None],1)/H
    ai=tl.sum(sr*sy[None,:,None]+si*cy[None,:,None],1)/H
    cx=tl.load(XC+kx[None,:]*W+p[:,None],kx[None,:]<KX,other=0)
    sx=tl.load(XS+kx[None,:]*W+p[:,None],kx[None,:]<KX,other=0)
    skip=tl.sum((ar[:,None,:]*cx[None,:,:]-ai[:,None,:]*sx[None,:,:])*(tl.where(kx==0,1.,2.)/W)[None,None,:],2)
    x=tl.load(X+(b*2*C+c[:,None])*(H*W)+row*W+p[None,:],c[:,None]<C,other=0)
    bw=tl.load(BW+c[:,None]*C+c[None,:],(c[:,None]<C)&(c[None,:]<C),other=0)
    y=tl.sum(bw[:,:,None]*x[None,:,:],1)+tl.load(BB+c,c<C,other=0)[:,None]+skip
    if not LAST:y=0.5*y*(1+libdevice.erf(y*0.7071067811865476))
    stride=C if LAST else 2*C
    tl.store(O+(b*stride+c[:,None])*(H*W)+row*W+p[None,:],y,c[:,None]<C)
    if not LAST:
        w1=tl.load(W1+h[:,None]*C+c[None,:],(h[:,None]<HC)&(c[None,:]<C),other=0)
        z=tl.load(B1+h,h<HC,other=0)[:,None]+tl.full((BH,BP),0.,tl.float32)
        for ci in tl.static_range(5):
            yi=tl.sum(tl.where(c[:,None]==ci,y,0.),0)
            z=z+tl.load(W1+h*C+ci,h<HC,other=0)[:,None]*yi[None,:]
        z=0.5*z*(1+libdevice.erf(z*0.7071067811865476))
        w2=tl.load(W2+c[:,None]*HC+h[None,:],(c[:,None]<C)&(h[None,:]<HC),other=0)
        g=tl.sum(w2[:,:,None]*z[None,:,:],1)+tl.load(B2+c,c<C,other=0)[:,None]
        tl.store(O+(b*2*C+C+c[:,None])*(H*W)+row*W+p[None,:],g,c[:,None]<C)

class NoDotCore2(FusionCore2):
    def forward_packed(self,packed):
        core=self.source;c=core.c;h,w=self.shape;ky=2*self.my;kx=self.mx;batch=packed.shape[0]
        assert c==5 and core.gs[0].h==10
        for i,layer in enumerate(core.etds):
            rows=packed.new_empty((batch,2*c,h,kx,2));spec=packed.new_empty((batch,c,ky,kx,2))
            _rows[(h,kx,batch)](packed,self.xcos,self.xsin,rows,h,w,c,kx,triton.next_power_of_2(w),triton.next_power_of_2(2*c),num_warps=self.rowwarps,enable_fp_fusion=self.fma)
            _cols_mix[(kx,ky,batch)](rows,self.ycos,self.ysin,layer.M,layer.E,layer.P,layer.B,spec,h,c,kx,ky,triton.next_power_of_2(h),triton.next_power_of_2(c),num_warps=self.colwarps,enable_fp_fusion=self.fma)
            last=i==core.blocks-1;g=core.gs[0] if last else core.gs[i+1];pw=core.bs[i]
            y=packed.new_empty((batch,c if last else 2*c,h,w))
            _nodot_inverse[(h*w//self.tile,batch)](packed,spec,self.ycos,self.ysin,self.xcos,self.xsin,pw.w,pw.b,g.w1,g.b1,g.w2,g.b2,y,h,w,c,kx,ky,g.h,triton.next_power_of_2(c),triton.next_power_of_2(kx),triton.next_power_of_2(ky),triton.next_power_of_2(g.h),self.tile,last,num_warps=self.warps,enable_fp_fusion=self.fma)
            packed=y
        n=h*w;y=packed.new_empty((batch,1,h,w))
        _head[(triton.cdiv(batch*n,32),)](packed,core.w1,core.b1,core.w2,core.b2,y,n,c,core.h,batch*n,32,triton.next_power_of_2(max(16,c)),triton.next_power_of_2(max(16,core.h)),num_warps=4)
        return y.movedim(1,-1).unsqueeze(-2)

@torch.no_grad()
def optimize(model,ndim=2,entry_bp=8,entry_warps=1,**kwargs):
    assert ndim==2
    work=packed_optimize(model,ndim);work.core=NoDotCore2(work.core.source,work.shape,**kwargs)
    return EntryPredictor(work,entry_bp,entry_warps).eval().requires_grad_(False)
