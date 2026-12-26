"""FP32-only fusion candidates; all trained weights and model layers retained."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from .direct_2d import DirectCore2,_rows,_cols_mix,_inv_cols
from .tiled_2d import _inverse_tile
from .packed_pipeline import optimize as packed_optimize
from .fast_pipeline import _head

@triton.jit
def _inverse_full(X,S,YC,YS,XC,XS,BW,BB,W1,B1,W2,B2,O,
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
        z=tl.sum(w1[:,:,None]*y[None,:,:],1)+tl.load(B1+h,h<HC,other=0)[:,None]
        z=0.5*z*(1+libdevice.erf(z*0.7071067811865476))
        w2=tl.load(W2+c[:,None]*HC+h[None,:],(c[:,None]<C)&(h[None,:]<HC),other=0)
        g=tl.sum(w2[:,:,None]*z[None,:,:],1)+tl.load(B2+c,c<C,other=0)[:,None]
        tl.store(O+(b*2*C+C+c[:,None])*(H*W)+row*W+p[None,:],g,c[:,None]<C)

@triton.jit
def _column_full(X,COS,SIN,M,E,P,B,O,H:tl.constexpr,C:tl.constexpr,KX:tl.constexpr,KY:tl.constexpr,
                 BH:tl.constexpr,BC:tl.constexpr,BK:tl.constexpr,BR:tl.constexpr):
    kx=tl.program_id(0);tile=tl.program_id(1);batch=tl.program_id(2)
    h=tl.arange(0,BH);c=tl.arange(0,BC);k=tl.arange(0,BK);row=tile*BR+tl.arange(0,BR)
    co=tl.load(COS+k[:,None]*H+h[None,:],(k[:,None]<KY)&(h[None,:]<H),other=0)
    si=tl.load(SIN+k[:,None]*H+h[None,:],(k[:,None]<KY)&(h[None,:]<H),other=0)
    off=2*(((batch*2*C+c[None,:])*H+h[:,None])*KX+kx)
    mask=(h[:,None]<H)&(c[None,:]<C)
    vr=tl.load(X+off,mask,other=0);vi=tl.load(X+off+1,mask,other=0)
    gr=tl.load(X+off+2*C*H*KX,mask,other=0);gi=tl.load(X+off+2*C*H*KX+1,mask,other=0)
    vrr=tl.dot(co,vr,input_precision='ieee')+tl.dot(si,vi,input_precision='ieee')
    vii=tl.dot(co,vi,input_precision='ieee')-tl.dot(si,vr,input_precision='ieee')
    grr=tl.dot(co,gr,input_precision='ieee')+tl.dot(si,gi,input_precision='ieee')
    gii=tl.dot(co,gi,input_precision='ieee')-tl.dot(si,gr,input_precision='ieee')
    idx=(c[None,:,None]*C+c[None,None,:])*(KX*KY)+k[:,None,None]*KX+kx
    mask=(c[None,:,None]<C)&(c[None,None,:]<C)&(k[:,None,None]<KY)
    mr=tl.load(M+2*idx,mask,other=0);mi=tl.load(M+2*idx+1,mask,other=0)
    ar=tl.sum(grr[:,:,None]*mr-gii[:,:,None]*mi,1);ai=tl.sum(grr[:,:,None]*mi+gii[:,:,None]*mr,1)
    idx=c[None,:]*(KX*KY)+k[:,None]*KX+kx;mask=(c[None,:]<C)&(k[:,None]<KY)
    er=tl.load(E+2*idx,mask,other=0);ei=tl.load(E+2*idx+1,mask,other=0)
    pr=tl.load(P+2*idx,mask,other=0);pi=tl.load(P+2*idx+1,mask,other=0);bb=tl.load(B+idx,mask,other=0)
    sr=(er*vrr-ei*vii)+(pr*ar-pi*ai)*bb
    ss=(er*vii+ei*vrr)+(pr*ai+pi*ar)*bb
    co=tl.load(COS+k[None,:]*H+row[:,None],(k[None,:]<KY)&(row[:,None]<H),other=0)
    si=tl.load(SIN+k[None,:]*H+row[:,None],(k[None,:]<KY)&(row[:,None]<H),other=0)
    yr=(tl.dot(co,sr,input_precision='ieee')-tl.dot(si,ss,input_precision='ieee'))/H
    yi=(tl.dot(si,sr,input_precision='ieee')+tl.dot(co,ss,input_precision='ieee'))/H
    off=2*(((batch*C+c[None,:])*H+row[:,None])*KX+kx);mask=(row[:,None]<H)&(c[None,:]<C)
    tl.store(O+off,yr,mask);tl.store(O+off+1,yi,mask)

class FusionCore2(DirectCore2):
    def __init__(self,core,shape,variant='inverse',tile=4,warps=4,rowwarps=4,colwarps=4,br=16,fma=False):
        super().__init__(core,shape)
        self.variant=variant;self.tile=tile;self.warps=warps;self.rowwarps=rowwarps;self.colwarps=colwarps;self.br=br;self.fma=fma
    def forward(self,x,grid):
        core=self.source;c=core.c;h,w=self.shape;ky=2*self.my;kx=self.mx
        x=core.fc0(torch.cat((x,grid),-1)).movedim(-1,1).contiguous();batch=x.shape[0]
        packed=self.packed(x,core.gs[0])
        return self.forward_packed(packed)
    def forward_packed(self,packed):
        core=self.source;c=core.c;h,w=self.shape;ky=2*self.my;kx=self.mx
        x=packed;batch=packed.shape[0]
        for i,layer in enumerate(core.etds):
            rows=x.new_empty((batch,2*c,h,kx,2));spec=x.new_empty((batch,c,ky,kx,2));inv=x.new_empty((batch,c,h,kx,2))
            _rows[(h,kx,batch)](packed,self.xcos,self.xsin,rows,h,w,c,kx,triton.next_power_of_2(w),triton.next_power_of_2(2*c),num_warps=self.rowwarps,enable_fp_fusion=self.fma)
            if self.variant=='column':
                _column_full[(kx,triton.cdiv(h,self.br),batch)](rows,self.ycos,self.ysin,layer.M,layer.E,layer.P,layer.B,inv,h,c,kx,ky,triton.next_power_of_2(h),16,triton.next_power_of_2(ky),self.br,num_warps=self.colwarps,enable_fp_fusion=self.fma)
            else:
                _cols_mix[(kx,ky,batch)](rows,self.ycos,self.ysin,layer.M,layer.E,layer.P,layer.B,spec,h,c,kx,ky,triton.next_power_of_2(h),triton.next_power_of_2(c),num_warps=self.colwarps,enable_fp_fusion=self.fma)
                if self.variant!='inverse':
                    _inv_cols[(h,kx,batch)](spec,self.ycos,self.ysin,inv,h,c,kx,ky,triton.next_power_of_2(ky),triton.next_power_of_2(c),num_warps=self.colwarps,enable_fp_fusion=self.fma)
            last=i==core.blocks-1;g=core.gs[0] if last else core.gs[i+1];pw=core.bs[i]
            y=x.new_empty((batch,c if last else 2*c,h,w))
            if self.variant=='inverse':
                _inverse_full[(h*w//self.tile,batch)](packed,spec,self.ycos,self.ysin,self.xcos,self.xsin,pw.w,pw.b,g.w1,g.b1,g.w2,g.b2,y,h,w,c,kx,ky,g.h,triton.next_power_of_2(c),triton.next_power_of_2(kx),triton.next_power_of_2(ky),triton.next_power_of_2(g.h),self.tile,last,num_warps=self.warps,enable_fp_fusion=self.fma)
            else:
                _inverse_tile[(h*w//self.tile,batch)](packed,inv,self.xcos,self.xsin,pw.w,pw.b,g.w1,g.b1,g.w2,g.b2,y,h,w,c,kx,g.h,triton.next_power_of_2(c),triton.next_power_of_2(kx),triton.next_power_of_2(g.h),self.tile,last,num_warps=self.warps,enable_fp_fusion=self.fma)
            packed=y
        n=h*w;total=batch*n;y=x.new_empty((batch,1,h,w))
        _head[(triton.cdiv(total,32),)](packed,core.w1,core.b1,core.w2,core.b2,y,n,c,core.h,total,32,triton.next_power_of_2(max(16,c)),triton.next_power_of_2(max(16,core.h)),num_warps=4)
        return y.movedim(1,-1).unsqueeze(-2)

@torch.no_grad()
def optimize(model,ndim=2,**kwargs):
    assert ndim==2
    work=packed_optimize(model,ndim);work.core=FusionCore2(work.core.source,work.shape,**kwargs)
    return work.eval().requires_grad_(False)
