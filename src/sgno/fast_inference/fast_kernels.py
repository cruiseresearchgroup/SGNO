"""Frozen FP32 kernels; same architecture/weights, explicit real arithmetic, no precision reduction."""
from copy import deepcopy
import math
import torch
from torch import nn
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

@triton.jit
def _spectral(V,G,M,E,P,B,O, CI:tl.constexpr,CO:tl.constexpr,F:tl.constexpr,K:tl.constexpr,
              D:tl.constexpr,H:tl.constexpr,WR:tl.constexpr,M1:tl.constexpr,M2:tl.constexpr,M3:tl.constexpr,
              ND:tl.constexpr,CARRY:tl.constexpr,VS:tl.constexpr,GS:tl.constexpr,TOTAL:tl.constexpr,BLOCK:tl.constexpr):
 z=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);valid=z<TOTAL
 f=z%F;c=(z//F)%CO;b=z//(CO*F)
 if ND==1:
  keep=f<M1;k=f
 elif ND==2:
  y=f//WR;x=f%WR;neg=y>=H-M1;keep=((y<M1)|neg)&(x<M2)
  k=tl.where(neg,1,0)*M1*M2+tl.where(neg,y-(H-M1),y)*M2+x
 else:
  x=f%WR;y=(f//WR)%H;d=f//(WR*H);n1=d>=D-M1;n2=y>=H-M2
  keep=((d<M1)|n1)&((y<M2)|n2)&(x<M3)
  k=(tl.where(n1,1,0)+tl.where(n2,2,0))*M1*M2*M3+tl.where(n1,d-(D-M1),d)*M2*M3+tl.where(n2,y-(H-M2),y)*M3+x
 mask=valid&keep
 ar=tl.full((BLOCK,),0,tl.float32);ai=tl.full((BLOCK,),0,tl.float32)
 for i in tl.static_range(CI):
  gr=tl.load(G+2*(b*GS+i*F+f),mask,other=0);gi=tl.load(G+2*(b*GS+i*F+f)+1,mask,other=0)
  mr=tl.load(M+2*((i*CO+c)*K+k),mask,other=0);mi=tl.load(M+2*((i*CO+c)*K+k)+1,mask,other=0)
  ar=ar+(gr*mr-gi*mi);ai=ai+(gr*mi+gi*mr)
 if CARRY:
  er=tl.load(E+2*(c*K+k),mask,other=0);ei=tl.load(E+2*(c*K+k)+1,mask,other=0)
  pr=tl.load(P+2*(c*K+k),mask,other=0);pi=tl.load(P+2*(c*K+k)+1,mask,other=0);bb=tl.load(B+c*K+k,mask,other=0)
  vr=tl.load(V+2*(b*VS+c*F+f),mask,other=0);vi=tl.load(V+2*(b*VS+c*F+f)+1,mask,other=0)
  rr=(er*vr-ei*vi)+(pr*ar-pi*ai)*bb;ii=(er*vi+ei*vr)+(pr*ai+pi*ar)*bb
 else:
  rr=ar;ii=ai
 tl.store(O+2*z,tl.where(keep,rr,0),valid);tl.store(O+2*z+1,tl.where(keep,ii,0),valid)

@triton.jit
def _pointwise(X,W,B,O, N:tl.constexpr,CI:tl.constexpr,CO:tl.constexpr,TOTAL:tl.constexpr,
               BP:tl.constexpr,BCI:tl.constexpr,BCO:tl.constexpr):
 p=tl.program_id(0)*BP+tl.arange(0,BP);ic=tl.arange(0,BCI);oc=tl.arange(0,BCO)
 b=p//N;t=p%N
 x=tl.load(X+(b[:,None]*CI+ic[None,:])*N+t[:,None],(p[:,None]<TOTAL)&(ic[None,:]<CI),other=0)
 w=tl.load(W+oc[None,:]*CI+ic[:,None],(oc[None,:]<CO)&(ic[:,None]<CI),other=0)
 bias=tl.load(B+oc,oc<CO,other=0)
 out=tl.dot(x,w,input_precision="ieee")+bias[None,:]
 tl.store(O+(b[:,None]*CO+oc[None,:])*N+t[:,None],out,(p[:,None]<TOTAL)&(oc[None,:]<CO))

@triton.jit
def _mlp(X,W1,B1,W2,B2,O,N:tl.constexpr,C:tl.constexpr,HC:tl.constexpr,TOTAL:tl.constexpr,BP:tl.constexpr,BC:tl.constexpr,BH:tl.constexpr):
 p=tl.program_id(0)*BP+tl.arange(0,BP);c=tl.arange(0,BC);h=tl.arange(0,BH);b=p//N;t=p%N
 x=tl.load(X+(b[:,None]*C+c[None,:])*N+t[:,None],(p[:,None]<TOTAL)&(c[None,:]<C),other=0)
 w=tl.load(W1+h[None,:]*C+c[:,None],(h[None,:]<HC)&(c[:,None]<C),other=0)
 z=tl.dot(x,w,input_precision="ieee")+tl.load(B1+h,h<HC,other=0)[None,:]
 z=0.5*z*(1.0+libdevice.erf(z*0.7071067811865476))
 w2=tl.load(W2+c[None,:]*HC+h[:,None],(c[None,:]<C)&(h[:,None]<HC),other=0)
 out=tl.dot(z,w2,input_precision="ieee")+tl.load(B2+c,c<C,other=0)[None,:]
 tl.store(O+(b[:,None]*C+c[None,:])*N+t[:,None],out,(p[:,None]<TOTAL)&(c[None,:]<C))

class FastPointwise(nn.Module):
 @torch.no_grad()
 def __init__(self,m):
  super().__init__();self.ci=m.in_channels;self.co=m.out_channels
  self.register_buffer("w",m.weight.detach().flatten(1).contiguous())
  self.register_buffer("b",m.bias.detach().clone() if m.bias is not None else torch.zeros(self.co,device=m.weight.device,dtype=m.weight.dtype))
 def forward(self,x):
  x=x.contiguous();n=math.prod(x.shape[2:]);total=x.shape[0]*n;y=x.new_empty((x.shape[0],self.co,*x.shape[2:]))
  _pointwise[(triton.cdiv(total,32),)](x,self.w,self.b,y,n,self.ci,self.co,total,32,triton.next_power_of_2(max(16,self.ci)),triton.next_power_of_2(max(16,self.co)),num_warps=4)
  return y

class FastMLP(nn.Module):
 @torch.no_grad()
 def __init__(self,m):
  super().__init__();a,b=m.net[0],m.net[2];self.c=a.in_channels;self.h=a.out_channels
  for k,v in [("w1",a.weight.flatten(1)),("b1",a.bias),("w2",b.weight.flatten(1)),("b2",b.bias)]:self.register_buffer(k,v.detach().contiguous())
 def forward(self,x):
  x=x.contiguous();n=math.prod(x.shape[2:]);total=x.shape[0]*n;y=torch.empty_like(x)
  _mlp[(triton.cdiv(total,32),)](x,self.w1,self.b1,self.w2,self.b2,y,n,self.c,self.h,total,32,triton.next_power_of_2(max(16,self.c)),triton.next_power_of_2(max(16,self.h)),num_warps=4)
  return y

class FastETD(nn.Module):
 @torch.no_grad()
 def __init__(self,old,d,paired=False):
  super().__init__();self.d=d;self.paired=paired;self.m=[old.m1]+([old.m2] if d>=2 else [])+([old.m3] if d==3 else [])
  if d==1:items=[(old.E,old.P,old.M,old.B)]
  elif d==2:items=[tuple(getattr(old,t+k) for k in ["E","P","M","B"]) for t in ["p","n"]]
  else:items=[(getattr(old,"E"+str(i)),getattr(old,"P"+str(i)),getattr(old,"M"+str(i)),old.B) for i in range(1,5)]
  c=items[0][0].shape[1];self.ci=self.co=c
  for tag,idx in [("E",0),("P",1),("B",3)]:
   val=torch.cat([it[idx].reshape(c,-1) for it in items],-1)
   self.register_buffer(tag,val.float().contiguous() if tag=="B" else torch.view_as_real(val.to(torch.complex64)).contiguous())
  mm=torch.cat([it[2].reshape(c,c,-1) for it in items],-1);self.k=mm.shape[-1];self.register_buffer("M",torch.view_as_real(mm).contiguous())
 def forward(self,v,g):
  dims=tuple(range(-self.d,0));shape=v.shape[-self.d:]
  if self.paired:
   h=torch.fft.rfftn(torch.cat((v,g),1).float(),dim=dims).contiguous();vh=h[:,:self.ci];gh=h[:,self.ci:];stride=2*self.ci*math.prod(h.shape[2:])
  else:
   vh=torch.fft.rfftn(v.float(),dim=dims).contiguous();gh=torch.fft.rfftn(g.float(),dim=dims).contiguous();stride=self.ci*math.prod(vh.shape[2:])
  out=torch.empty((v.shape[0],self.co,*vh.shape[2:]),device=v.device,dtype=torch.complex64);f=math.prod(vh.shape[2:]);m=self.m+[1]*(3-self.d)
  _spectral[(triton.cdiv(out.numel(),128),)](torch.view_as_real(vh),torch.view_as_real(gh),self.M,self.E,self.P,self.B,torch.view_as_real(out),self.ci,self.co,f,self.k,shape[-3] if self.d==3 else 1,shape[-2] if self.d>=2 else 1,shape[-1]//2+1,*m,self.d,True,stride,stride,out.numel(),128,num_warps=4,enable_fp_fusion=False)
  return torch.fft.irfftn(out,s=shape,dim=dims)

class FastFNO(nn.Module):
 @torch.no_grad()
 def __init__(self,old,d):
  super().__init__();self.d=d;self.m=[old.modes]*d
  if d==1:mat=old.W
  else:
   mat=torch.cat([a.transpose(0,1).reshape(a.shape[1],a.shape[0],-1) for a in old.W],-1)
  self.ci,self.co=mat.shape[:2];self.k=math.prod(mat.shape[2:]);self.register_buffer("M",torch.view_as_real(mat.reshape(self.ci,self.co,self.k)).contiguous())
 def forward(self,x):
  dims=tuple(range(-self.d,0));shape=x.shape[-self.d:];h=torch.fft.rfftn(x.float(),dim=dims).contiguous();f=math.prod(h.shape[2:])
  out=torch.empty((x.shape[0],self.co,*h.shape[2:]),device=x.device,dtype=torch.complex64);m=self.m+[1]*(3-self.d);hr=torch.view_as_real(h);o=torch.view_as_real(out)
  _spectral[(triton.cdiv(out.numel(),128),)](hr,hr,self.M,self.M,self.M,self.M,o,self.ci,self.co,f,self.k,shape[-3] if self.d==3 else 1,shape[-2] if self.d>=2 else 1,shape[-1]//2+1,*m,self.d,False,self.ci*f,self.ci*f,out.numel(),128,num_warps=4,enable_fp_fusion=False)
  return torch.fft.irfftn(out,s=shape,dim=dims)

@torch.no_grad()
def optimize(model,d,method,variant):
 work=deepcopy(model)
 if method=="SGNO":
  for i,old in enumerate(work.core.etds):work.core.etds[i]=FastETD(old,d,paired="paired" in variant)
  if "full" in variant:
   for i,g in enumerate(work.core.gs):work.core.gs[i]=FastMLP(g)
 def visit(parent):
  for n,c in list(parent.named_children()):
   if c.__class__.__name__=="FrozenFNOSpectral":setattr(parent,n,FastFNO(c,d))
   elif "full" in variant and isinstance(c,(nn.Conv1d,nn.Conv2d,nn.Conv3d)) and all(v==1 for v in c.kernel_size) and c.groups==1 and all(v==1 for v in c.stride) and all(v==0 for v in c.padding):setattr(parent,n,FastPointwise(c))
   else:visit(c)
 visit(work);return work.eval().requires_grad_(False)
