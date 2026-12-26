"""Separable truncated DFT for fixed 2D grids; FP32 arithmetic and unchanged weights."""
import math
import torch
from torch import nn
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from .packed_pipeline import PackedCore, optimize as packed_optimize
from .fast_pipeline import _head


@triton.jit
def _rows(X, COS, SIN, O, H:tl.constexpr,W:tl.constexpr,C:tl.constexpr,KX:tl.constexpr,
          BW:tl.constexpr,BC:tl.constexpr):
    row=tl.program_id(0);kx=tl.program_id(1);b=tl.program_id(2)
    x=tl.arange(0,BW);c=tl.arange(0,BC)
    v=tl.load(X+((b*2*C+c[:,None])*H+row)*W+x[None,:],(c[:,None]<2*C)&(x[None,:]<W),other=0)
    co=tl.load(COS+kx*W+x,x<W,other=0);si=tl.load(SIN+kx*W+x,x<W,other=0)
    rr=tl.sum(v*co[None,:],1);ii=-tl.sum(v*si[None,:],1)
    off=2*(((b*2*C+c)*H+row)*KX+kx)
    tl.store(O+off,rr,c<2*C);tl.store(O+off+1,ii,c<2*C)


@triton.jit
def _cols_mix(X,COS,SIN,M,E,P,B,O,H:tl.constexpr,C:tl.constexpr,KX:tl.constexpr,KY:tl.constexpr,
              BH:tl.constexpr,BC:tl.constexpr):
    kx=tl.program_id(0);ky=tl.program_id(1);b=tl.program_id(2)
    h=tl.arange(0,BH);c=tl.arange(0,BC);k=ky*KX+kx
    co=tl.load(COS+ky*H+h,h<H,other=0);si=tl.load(SIN+ky*H+h,h<H,other=0)
    off=2*(((b*2*C+c[:,None])*H+h[None,:])*KX+kx)
    vr=tl.load(X+off,(c[:,None]<C)&(h[None,:]<H),other=0)
    vi=tl.load(X+off+1,(c[:,None]<C)&(h[None,:]<H),other=0)
    gr=tl.load(X+off+2*C*H*KX,(c[:,None]<C)&(h[None,:]<H),other=0)
    gi=tl.load(X+off+2*C*H*KX+1,(c[:,None]<C)&(h[None,:]<H),other=0)
    vrr=tl.sum(vr*co[None,:]+vi*si[None,:],1);vii=tl.sum(vi*co[None,:]-vr*si[None,:],1)
    grr=tl.sum(gr*co[None,:]+gi*si[None,:],1);gii=tl.sum(gi*co[None,:]-gr*si[None,:],1)
    idx=(c[:,None]*C+c[None,:])*(KX*KY)+k
    mr=tl.load(M+2*idx,(c[:,None]<C)&(c[None,:]<C),other=0)
    mi=tl.load(M+2*idx+1,(c[:,None]<C)&(c[None,:]<C),other=0)
    ar=tl.sum(grr[:,None]*mr-gii[:,None]*mi,0);ai=tl.sum(grr[:,None]*mi+gii[:,None]*mr,0)
    j=c*(KX*KY)+k
    er=tl.load(E+2*j,c<C,other=0);ei=tl.load(E+2*j+1,c<C,other=0)
    pr=tl.load(P+2*j,c<C,other=0);pi=tl.load(P+2*j+1,c<C,other=0);bb=tl.load(B+j,c<C,other=0)
    rr=(er*vrr-ei*vii)+(pr*ar-pi*ai)*bb;ii=(er*vii+ei*vrr)+(pr*ai+pi*ar)*bb
    off=2*((b*C+c)*(KX*KY)+k)
    tl.store(O+off,rr,c<C);tl.store(O+off+1,ii,c<C)


@triton.jit
def _inv_cols(X,COS,SIN,O,H:tl.constexpr,C:tl.constexpr,KX:tl.constexpr,KY:tl.constexpr,
              BK:tl.constexpr,BC:tl.constexpr):
    row=tl.program_id(0);kx=tl.program_id(1);b=tl.program_id(2)
    k=tl.arange(0,BK);c=tl.arange(0,BC)
    co=tl.load(COS+k*H+row,k<KY,other=0);si=tl.load(SIN+k*H+row,k<KY,other=0)
    off=2*(((b*C+c[:,None])*KY+k[None,:])*KX+kx)
    rr=tl.load(X+off,(c[:,None]<C)&(k[None,:]<KY),other=0);ii=tl.load(X+off+1,(c[:,None]<C)&(k[None,:]<KY),other=0)
    vr=tl.sum(rr*co[None,:]-ii*si[None,:],1)/H;vi=tl.sum(rr*si[None,:]+ii*co[None,:],1)/H
    out=2*(((b*C+c)*H+row)*KX+kx)
    tl.store(O+out,vr,c<C);tl.store(O+out+1,vi,c<C)


@triton.jit
def _inv_post(X,S,COS,SIN,BW,BB,W1,B1,W2,B2,O,H:tl.constexpr,W:tl.constexpr,C:tl.constexpr,
              K:tl.constexpr,HC:tl.constexpr,BC:tl.constexpr,BK:tl.constexpr,BH:tl.constexpr,LAST:tl.constexpr):
    pos=tl.program_id(0);b=tl.program_id(1);row=pos//W;col=pos%W
    c=tl.arange(0,BC);k=tl.arange(0,BK);h=tl.arange(0,BH)
    co=tl.load(COS+k*W+col,k<K,other=0);si=tl.load(SIN+k*W+col,k<K,other=0)
    off=2*(((b*C+c[:,None])*H+row)*K+k[None,:])
    sr=tl.load(S+off,(c[:,None]<C)&(k[None,:]<K),other=0);ss=tl.load(S+off+1,(c[:,None]<C)&(k[None,:]<K),other=0)
    skip=tl.sum((sr*co[None,:]-ss*si[None,:])*(tl.where(k==0,1.,2.)/W)[None,:],1)
    x=tl.load(X+(b*2*C+c)*(H*W)+pos,c<C,other=0)
    bw=tl.load(BW+c[:,None]*C+c[None,:],(c[:,None]<C)&(c[None,:]<C),other=0)
    y=tl.sum(bw*x[None,:],1)+tl.load(BB+c,c<C,other=0)+skip
    if not LAST:y=0.5*y*(1+libdevice.erf(y*0.7071067811865476))
    stride=C if LAST else 2*C
    tl.store(O+(b*stride+c)*(H*W)+pos,y,c<C)
    if not LAST:
        w1=tl.load(W1+h[:,None]*C+c[None,:],(h[:,None]<HC)&(c[None,:]<C),other=0)
        z=tl.sum(w1*y[None,:],1)+tl.load(B1+h,h<HC,other=0)
        z=0.5*z*(1+libdevice.erf(z*0.7071067811865476))
        w2=tl.load(W2+c[:,None]*HC+h[None,:],(c[:,None]<C)&(h[None,:]<HC),other=0)
        g=tl.sum(w2*z[None,:],1)+tl.load(B2+c,c<C,other=0)
        tl.store(O+(b*2*C+C+c)*(H*W)+pos,g,c<C)


class DirectCore2(PackedCore):
    def __init__(self,core,shape):
        super().__init__(core,2);self.shape=shape
        self.my,self.mx=core.etds[0].m;h,w=shape
        for tag,idx,n in [('x',torch.arange(self.mx),w),('y',torch.cat((torch.arange(self.my),torch.arange(h-self.my,h))),h)]:
            phase=2*math.pi*idx.double()[:,None]*torch.arange(n,dtype=torch.float64)[None,:]/n
            self.register_buffer(tag+'cos',phase.cos().float().to(core.w1.device))
            self.register_buffer(tag+'sin',phase.sin().float().to(core.w1.device))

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
            _inv_post[(h*w,batch)](packed,inv,self.xcos,self.xsin,b.w,b.b,g.w1,g.b1,g.w2,g.b2,y,h,w,c,kx,g.h,
                triton.next_power_of_2(c),triton.next_power_of_2(kx),triton.next_power_of_2(g.h),last,num_warps=4,enable_fp_fusion=False)
            packed=y
        n=h*w;total=batch*n;y=x.new_empty((batch,1,h,w))
        _head[(triton.cdiv(total,32),)](packed,core.w1,core.b1,core.w2,core.b2,y,n,c,core.h,total,32,
            triton.next_power_of_2(max(16,c)),triton.next_power_of_2(max(16,core.h)),num_warps=4)
        return y.movedim(1,-1).unsqueeze(-2)


@torch.no_grad()
def optimize(model,ndim):
    assert ndim==2
    work=packed_optimize(model,ndim);work.core=DirectCore2(work.core.source,work.shape)
    return work.eval().requires_grad_(False)
