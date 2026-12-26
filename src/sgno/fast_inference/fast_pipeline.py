"""Additional exact-algebra fusion for immutable SGNO inference snapshots."""
import math
import torch
from torch import nn
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from .fast_kernels import optimize as previous

@triton.jit
def _post(X,S,W,B,O,N:tl.constexpr,C:tl.constexpr,T:tl.constexpr,BP:tl.constexpr,BC:tl.constexpr,ACT:tl.constexpr):
 p=tl.program_id(0)*BP+tl.arange(0,BP);i=tl.arange(0,BC);o=tl.arange(0,BC);b=p//N;t=p%N
 xx=tl.load(X+(b[:,None]*C+i[None,:])*N+t[:,None],(p[:,None]<T)&(i[None,:]<C),other=0)
 ww=tl.load(W+o[None,:]*C+i[:,None],(o[None,:]<C)&(i[:,None]<C),other=0)
 v=tl.dot(xx,ww,input_precision="ieee")+tl.load(B+o,o<C,other=0)[None,:]
 v=v+tl.load(S+(b[:,None]*C+o[None,:])*N+t[:,None],(p[:,None]<T)&(o[None,:]<C),other=0)
 if ACT:v=0.5*v*(1+libdevice.erf(v*0.7071067811865476))
 tl.store(O+(b[:,None]*C+o[None,:])*N+t[:,None],v,(p[:,None]<T)&(o[None,:]<C))

@triton.jit
def _head(X,W1,B1,W2,B2,O,N:tl.constexpr,C:tl.constexpr,H:tl.constexpr,T:tl.constexpr,BP:tl.constexpr,BC:tl.constexpr,BH:tl.constexpr):
 p=tl.program_id(0)*BP+tl.arange(0,BP);c=tl.arange(0,BC);h=tl.arange(0,BH);b=p//N;t=p%N
 xx=tl.load(X+(b[:,None]*C+c[None,:])*N+t[:,None],(p[:,None]<T)&(c[None,:]<C),other=0)
 ww=tl.load(W1+h[None,:]*C+c[:,None],(h[None,:]<H)&(c[:,None]<C),other=0)
 z=tl.dot(xx,ww,input_precision="ieee")+tl.load(B1+h,h<H,other=0)[None,:]
 z=0.5*z*(1+libdevice.erf(z*0.7071067811865476))
 w2=tl.load(W2+h,h<H,other=0)
 y=tl.sum(z*w2[None,:],1)+tl.load(B2)
 tl.store(O+p,y,p<T)

@triton.jit
def _tail(X,M,B,F,Z,A,O,N:tl.constexpr,T:tl.constexpr,ZB:tl.constexpr,BLOCK:tl.constexpr):
 j=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);f=j%N;b=j//N;ok=j<T
 qr=tl.load(X+2*(b*2*N+f),ok,other=0);qi=tl.load(X+2*(b*2*N+f)+1,ok,other=0)
 dr=tl.load(X+2*(b*2*N+N+f),ok,other=0);di=tl.load(X+2*(b*2*N+N+f)+1,ok,other=0)
 mr=tl.load(M+2*f,ok,other=0);mi=tl.load(M+2*f+1,ok,other=0);br=tl.load(B+2*f,ok,other=0);bi=tl.load(B+2*f+1,ok,other=0)
 zoff=(b if ZB else 0)*N+f;zr=tl.load(Z+2*zoff,ok,other=0);zi=tl.load(Z+2*zoff+1,ok,other=0)
 filt=1+tl.load(F+f,ok,other=0);a=tl.load(A)
 yr=mr*qr-mi*qi+br+a*(filt*dr-zr);yi=mr*qi+mi*qr+bi+a*(filt*di-zi)
 tl.store(O+2*j,tl.where(f==0,0,yr),ok);tl.store(O+2*j+1,tl.where(f==0,0,yi),ok)

class PipelineCore(nn.Module):
 def __init__(self,c):
  super().__init__();self.fc0=c.fc0;self.gs=c.gs;self.etds=c.etds;self.bs=c.bs;self.blocks=c.n_blocks
  self.c=c.fc1.in_features;self.h=c.fc1.out_features
  assert c.fc2.out_features==1
  for k,v in [("w1",c.fc1.weight),("b1",c.fc1.bias),("w2",c.fc2.weight),("b2",c.fc2.bias)]:self.register_buffer(k,v.detach().contiguous())
 def forward(self,x,grid):
  x=self.fc0(torch.cat((x,grid),-1)).movedim(-1,1)
  for i in range(self.blocks):
   skip=self.etds[i](x,self.gs[i](x)).contiguous();v=x.contiguous();n=math.prod(v.shape[2:]);t=v.shape[0]*n;y=torch.empty_like(v);b=self.bs[i]
   _post[(triton.cdiv(t,32),)](v,skip,b.w,b.b,y,n,self.c,t,32,triton.next_power_of_2(max(16,self.c)),i<self.blocks-1,num_warps=4)
   x=y
  n=math.prod(x.shape[2:]);t=x.shape[0]*n;y=x.new_empty((x.shape[0],1,*x.shape[2:]))
  _head[(triton.cdiv(t,32),)](x,self.w1,self.b1,self.w2,self.b2,y,n,self.c,self.h,t,32,triton.next_power_of_2(max(16,self.c)),triton.next_power_of_2(max(16,self.h)),num_warps=4)
  return y.movedim(1,-1).unsqueeze(-2)

class PipelinePredictor(nn.Module):
 @torch.no_grad()
 def __init__(self,m):
  super().__init__();assert not m.identity and m.sgno
  self.ndim=m.ndim;self.shape=m.shape;self.core=PipelineCore(m.core)
  self.register_buffer("grid",m.grid);self.register_buffer("M",torch.view_as_real(m.multiplier.to(torch.complex64)).contiguous());self.register_buffer("B",torch.view_as_real(m.bias.to(torch.complex64)).contiguous())
  self.register_buffer("F",m.filter_coef.float().contiguous());self.register_buffer("A",m.alpha.contiguous())
  z=torch.fft.rfftn(m.zero_response,dim=tuple(range(-self.ndim,0)),norm="ortho");self.register_buffer("Z",torch.view_as_real(z).contiguous())
  self.f=math.prod(z.shape[2:]);self.zbatch=z.shape[0]!=1
  assert self.M.numel()==2*self.f and self.B.numel()==2*self.f and self.F.numel()==self.f and self.A.numel()==1
 def forward(self,u):
  axes=tuple(range(2,u.ndim));dims=tuple(range(-self.ndim,0));mean=u.mean(axes,keepdim=True);q=u-mean
  d=self.core(q.movedim(1,-1).contiguous(),self.grid.expand(u.shape[0],*self.grid.shape[1:])).squeeze(-2).movedim(-1,1).contiguous()
  h=torch.fft.rfftn(torch.cat((q,d),1).float(),dim=dims,norm="ortho").contiguous()
  out=torch.empty((u.shape[0],1,*h.shape[2:]),device=u.device,dtype=torch.complex64)
  _tail[(triton.cdiv(out.numel(),128),)](torch.view_as_real(h),self.M,self.B,self.F,self.Z,self.A,torch.view_as_real(out),self.f,out.numel(),self.zbatch,128,num_warps=4,enable_fp_fusion=False)
  return torch.fft.irfftn(out,s=self.shape,dim=dims,norm="ortho")+mean

@torch.no_grad()
def optimize(model,d,method,variant):
 assert method=="SGNO"
 return PipelinePredictor(previous(model,d,method,"spectral_paired_full")).eval().requires_grad_(False)
