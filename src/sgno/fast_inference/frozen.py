"""Frozen FP32 inference cache. Creates a separate snapshot; training code stays unchanged."""
from copy import deepcopy
import torch
from torch import nn
from torch.nn.utils import parametrize
from sgno import sgno as legacy
from sgno.ablations import FixedIdentity
from sgno.baselines.fno_corrector import AffineFNOShell

class FrozenETD(nn.Module):
 def __init__(self,block,ndim):
  super().__init__();self.ndim=ndim;self.m1=block.modes1
  dev=next(block.parameters()).device
  if ndim==1:
   z=(legacy._CANONICAL_DT*block._lambda(dev)[:,:self.m1]).unsqueeze(0)
   values={"E":torch.exp(z),"P":legacy._CANONICAL_DT*legacy._phi1(z),"M":block._mix_projected(dev)[:,:,:self.m1],"B":block._injection_budget(dev)[:,:self.m1].view(1,block.channels,self.m1)}
  else:
   self.m2=block.modes2
   lam=block._lambda(dev);budgets=block._injection_budget(dev).unbind(0)
   values={}
   for tag,z,b,mix in zip(("p","n"),lam,budgets,(block.mix_pos,block.mix_neg)):
    z=(legacy._CANONICAL_DT*z[:,:self.m1,:self.m2]).unsqueeze(0)
    values.update({tag+"E":torch.exp(z),tag+"P":legacy._CANONICAL_DT*legacy._phi1(z),tag+"M":block._project_mix(mix)[:,:,:self.m1,:self.m2],tag+"B":b[:,:self.m1,:self.m2].view(1,block.channels,self.m1,self.m2)})
  for k,v in values.items():self.register_buffer(k,v.detach().clone())
 def forward(self,v,g):
  if self.ndim==1:
   vh=torch.fft.rfft(v.float());gh=torch.fft.rfft(g.float());out=torch.zeros_like(vh)
   gm=torch.einsum("bim,iom->bom",gh[:,:,:self.m1],self.M)
   out[:,:,:self.m1]=self.E*vh[:,:,:self.m1]+(self.P*gm)*self.B
   return torch.fft.irfft(out,n=v.shape[-1])
  vh=torch.fft.rfft2(v.float());gh=torch.fft.rfft2(g.float());out=torch.zeros_like(vh)
  for tag,s in (("p",slice(0,self.m1)),("n",slice(-self.m1,None))):
   gm=torch.einsum("bixy,ioxy->boxy",gh[:,:,s,:self.m2],getattr(self,tag+"M"))
   out[:,:,s,:self.m2]=getattr(self,tag+"E")*vh[:,:,s,:self.m2]+getattr(self,tag+"P")*gm*getattr(self,tag+"B")
  return torch.fft.irfft2(out,s=v.shape[-2:])

from .frozen_extension import FrozenETD3

class FrozenPredictor(nn.Module):
 """Snapshot on its final device. Parameters are immutable; no mixed precision."""
 @torch.no_grad()
 def __init__(self,model,template):
  super().__init__()
  work=deepcopy(model).eval();work.requires_grad_(False)
  self.ndim=work.ndim;self.shape=tuple(work.spatial_shape)
  self.identity=isinstance(work,FixedIdentity);self.sgno=hasattr(work,"increment")
  assert self.sgno or isinstance(work,AffineFNOShell)
  self.register_buffer("alpha",work.residual_weight.detach().clone())
  if not self.identity:
   self.register_buffer("multiplier",work.multiplier().detach().clone())
   bias=torch.zeros(work.spectral_shape,device=template.device,dtype=torch.complex64).flatten()
   bias=bias.scatter(0,work.bias_indices,work.forcing).reshape(work.spectral_shape)
   self.register_buffer("bias",bias.detach().clone())
  if self.sgno:
   self.register_buffer("zero_response",work.residual.correction(template).detach().clone())
   self.register_buffer("filter_coef",torch.expm1(work.residual.predictor.exponent()).detach().clone())
   self.core=work.residual.predictor.base.core
   assert self.ndim in (1,2,3)
   for i,block in enumerate(self.core.etds):self.core.etds[i]=(FrozenETD3 if self.ndim==3 else FrozenETD)(block,self.ndim)
   # Parametrization properties live on a shared dynamic class after deepcopy.
   # Replace each leaf with a plain Conv instead of deleting that class property.
   def materialize(parent):
    for name,child in list(parent.named_children()):
     if parametrize.is_parametrized(child,"weight"):
      cls=nn.Conv1d if isinstance(child,nn.Conv1d) else nn.Conv2d if isinstance(child,nn.Conv2d) else nn.Conv3d if isinstance(child,nn.Conv3d) else None
      assert cls is not None
      plain=cls(child.in_channels,child.out_channels,child.kernel_size,stride=child.stride,padding=child.padding,dilation=child.dilation,groups=child.groups,bias=child.bias is not None,padding_mode=child.padding_mode,device=child.weight.device,dtype=child.weight.dtype)
      plain.weight.copy_(child.weight.detach())
      if child.bias is not None:plain.bias.copy_(child.bias.detach())
      plain.eval().requires_grad_(False);setattr(parent,name,plain)
     else:materialize(child)
   materialize(self.core)
   grid={1:legacy._make_grid_1d,2:legacy._make_grid_2d,3:legacy._make_grid_3d}[self.ndim](1,*self.shape,template.device,template.dtype)
   self.register_buffer("grid",grid.detach().clone())
  else:
   self.register_buffer("zero_response",work.zero_response(template).detach().clone())
   self.register_buffer("filter_coef",torch.expm1(work.exponent()).detach().clone())
   self.core=work.residual
  self.requires_grad_(False);self.eval()
 def train(self,mode=True):
  if mode:raise RuntimeError("Frozen inference snapshot cannot be trained; rebuild from a trained checkpoint.")
  return super().train(False)
 def forward(self,u):
  assert not torch.is_grad_enabled(), "Use no_grad/inference_mode for a frozen predictor"
  assert u.dtype==torch.float32 and tuple(u.shape[2:])==self.shape and u.device==self.alpha.device
  axes=tuple(range(2,u.ndim));dims=tuple(range(-self.ndim,0))
  mean=u.mean(axes,keepdim=True);q=u-mean
  if self.sgno:
   x=q.movedim(1,-1).contiguous()
   d=self.core(x,self.grid.expand(u.shape[0],*self.grid.shape[1:])).squeeze(-2).movedim(-1,1).contiguous()
  else:d=self.core(q)
  h=torch.fft.rfftn(d.float(),dim=dims)
  d=d+torch.fft.irfftn(self.filter_coef*h,s=self.shape,dim=dims).to(d.dtype)
  d=d-self.zero_response
  if self.identity:linear=q
  else:
   h=torch.fft.rfftn(q.float(),dim=dims,norm="ortho")
   linear=torch.fft.irfftn(self.multiplier*h+self.bias,s=self.shape,dim=dims,norm="ortho").to(q.dtype)
  y=linear+self.alpha*d
  return y-y.mean(axes,keepdim=True)+mean

class GraphPredictor:
 """Fixed-shape CUDA-graph execution; returned output is overwritten on next call."""
 @torch.no_grad()
 def __init__(self,model,template):
  self.model=model  # the graph records raw addresses, so the weights must stay alive
  self.x=template.clone()
  torch.cuda.synchronize()
  stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(stream):
   for _ in range(5):model(self.x)
  torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize()
  self.graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(self.graph):self.y=model(self.x)
  torch.cuda.synchronize()
 def __call__(self,x):
  self.x.copy_(x);self.graph.replay();return self.y
