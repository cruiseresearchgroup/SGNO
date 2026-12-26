from copy import deepcopy
import torch
from torch import nn
from sgno import sgno as legacy

class FrozenETD3(nn.Module):
 @torch.no_grad()
 def __init__(self,b,ndim=3):
  super().__init__();self.m1,self.m2,self.m3=b.modes1,b.modes2,b.modes3
  dev=next(b.parameters()).device;self.channels=b.channels
  self.register_buffer("B",b._injection_budget(dev).view(1,b.channels,self.m1,self.m2,self.m3).detach().clone())
  for i in range(1,5):
   z=(legacy._CANONICAL_DT*b._lam_block(getattr(b,"log_decay"+str(i)),dev)).unsqueeze(0)
   for key,val in [("E",torch.exp(z)),("P",legacy._CANONICAL_DT*legacy._phi1(z)),("M",b._project_mix(getattr(b,"mix"+str(i))))]:
    self.register_buffer(key+str(i),val.detach().clone())
 def forward(self,v,g):
  vh=torch.fft.rfftn(v.float(),dim=(-3,-2,-1));gh=torch.fft.rfftn(g.float(),dim=(-3,-2,-1));out=torch.zeros_like(vh)
  for i,(a,b) in enumerate([(slice(None,self.m1),slice(None,self.m2)),(slice(-self.m1,None),slice(None,self.m2)),(slice(None,self.m1),slice(-self.m2,None)),(slice(-self.m1,None),slice(-self.m2,None))],1):
   s=(slice(None),slice(None),a,b,slice(None,self.m3))
   gm=torch.einsum("bixyz,ioxyz->boxyz",gh[s],getattr(self,"M"+str(i)))
   out[s]=getattr(self,"E"+str(i))*vh[s]+getattr(self,"P"+str(i))*gm*self.B
  return torch.fft.irfftn(out,s=v.shape[-3:])

class FrozenFNOSpectral(nn.Module):
 @torch.no_grad()
 def __init__(self,m,ndim):
  super().__init__();self.ndim=ndim;self.modes=m.modes;self.out_channels=m.out_channels
  self.register_buffer("W",torch.complex(m.weight_real,m.weight_imag).detach().clone())
  self.corners=getattr(m,"corner_slices",None)
 def forward(self,x):
  d=tuple(range(-self.ndim,0));h=torch.fft.rfftn(x.float(),dim=d)
  out=h.new_zeros((x.shape[0],self.out_channels,*h.shape[2:]))
  if self.ndim==1:out[...,:self.modes]=torch.einsum("bim,iom->bom",h[...,:self.modes],self.W)
  else:
   op={2:"bixy,oixy->boxy",3:"bixyz,oixyz->boxyz"}[self.ndim]
   for i,corner in enumerate(self.corners):
    s=(slice(None),slice(None),*corner);out[s]=torch.einsum(op,h[s],self.W[i])
  return torch.fft.irfftn(out,s=x.shape[2:],dim=d)

@torch.no_grad()
def freeze_fno(m,ndim):
 m=deepcopy(m).eval().requires_grad_(False)
 def visit(p):
  for n,c in list(p.named_children()):
   if c.__class__.__name__ in ["ApeBenchSpectralConv1d","ApeBenchSpectralConvND"]:setattr(p,n,FrozenFNOSpectral(c,ndim))
   else:visit(c)
 visit(m);return m

class ISFNOWrapper(nn.Module):
 def __init__(self,adapter,steps=1):
  super().__init__();self.kernel=adapter.kernel;self.kernel.kTimeStepping=steps;self.steps=steps
 def forward(self,x):
  y=self.kernel(x.movedim(1,-1).contiguous())
  return y.movedim(-1,1).contiguous() if self.steps==1 else y.permute(0,y.ndim-1,y.ndim-2,*range(1,y.ndim-2)).contiguous()

class CachedISKernel(nn.Module):
 @torch.no_grad()
 def __init__(self,orig):
  super().__init__();work=deepcopy(orig).eval().requires_grad_(False)
  self.steps=work.kTimeStepping;self.ndim=work.nDIM;self.net=work.net_reversible
  self.adv=work.conv_timeAdv
  assert self.adv.basis_type=="exp_nonl"
  w=torch.linalg.matrix_exp(self.adv.weights)-torch.eye(self.adv.weights.shape[-1],device=self.adv.weights.device)
  self.adv.weights=nn.Parameter(w.detach(),requires_grad=False);self.adv.basis_type="raw_nonl"
  self.register_buffer("kStep",torch.arange(self.steps,device=w.device)+1)
 def forward(self,x):
  b=x.shape[0];shape=x.shape[1:-1];ch=x.shape[-1]
  y=self.net(x,bUp=True);y=self.adv(y,self.kStep).reshape(self.steps*b,-1,*shape)
  y=self.net(y,bUp=False).reshape(self.steps,b,*shape,ch)
  y=y.permute(1,*range(2,y.ndim),0)
  return y.view(*y.shape[:-1]) if self.steps==1 else y
@torch.no_grad()
def freeze_isfno(m):
 w=deepcopy(m).eval().requires_grad_(False);w.kernel=CachedISKernel(w.kernel);return w
