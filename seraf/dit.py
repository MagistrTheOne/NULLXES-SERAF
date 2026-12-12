"""Full-track continuous flow transformer. Four codec frames per position."""
import math
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .text import SwiGLU


def rope(x: Tensor, pos: Tensor) -> Tensor:
    freq = torch.exp(-math.log(10000) * torch.arange(0, 64, 2, device=x.device).float() / 64)
    angle = pos.float()[:, None] * freq[None, :]
    c, s = angle.cos().to(x.dtype), angle.sin().to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a*c-b*s, a*s+b*c), dim=-1).flatten(-2)


def attention(q: Tensor, k: Tensor, v: Tensor, mask: Tensor, chunk: int, recompute: bool) -> Tensor:
    def attend(a: Tensor, b: Tensor, c: Tensor, m: Tensor) -> Tensor:
        return F.scaled_dot_product_attention(a, b, c, attn_mask=m[:, None, None, :])
    pieces = []
    for first in range(0, q.shape[-2], chunk):
        args = (q[..., first:first+chunk, :], k, v, mask)
        pieces.append(checkpoint(attend, *args, use_reentrant=False) if recompute and torch.is_grad_enabled() else attend(*args))
    return torch.cat(pieces, dim=-2)


class DiTBlock(nn.Module):
    def __init__(self, index: int):
        super().__init__()
        self.global_attention = (index + 1) % 4 == 0
        self.shift = 64 if index % 2 else 0
        self.norms = nn.ModuleList(nn.LayerNorm(768, elementwise_affine=False) for _ in range(3))
        self.qkv = nn.Linear(768, 2304)
        self.self_out = nn.Linear(768, 768)
        self.cross_q = nn.Linear(768, 768)
        self.cross_kv = nn.Linear(768, 1536)
        self.cross_out = nn.Linear(768, 768)
        self.ff = SwiGLU(768, 2048)
        self.modulation = nn.Linear(768, 9 * 768)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x: Tensor, condition: Tensor, text: Tensor, text_mask: Tensor,
                valid: Tensor, chunk: int, recompute: bool) -> Tensor:
        b, n, _ = x.shape
        mods = self.modulation(F.silu(condition)).reshape(b, 9, 1, 768).unbind(1)
        def norm(i: int, z: Tensor) -> Tensor:
            return self.norms[i](z) * (1 + mods[i*3+1]) + mods[i*3]
        q, k, v = self.qkv(norm(0, x)).reshape(b,n,3,12,64).permute(2,0,3,1,4)
        pos = torch.arange(n, device=x.device)
        q,k = rope(q,pos),rope(k,pos)
        if self.global_attention:
            y = attention(q,k,v,valid,chunk,recompute)
        else:
            pieces = []
            first = 0
            while first < n:
                last = min(n, first + (self.shift if first == 0 and self.shift else 128))
                m = valid[:, first:last]
                # All-padding windows have zero outputs, with a safe key for SDPA.
                safe = m.clone()
                safe[:, 0] |= ~m.any(dim=1)
                a = attention(q[:,:,first:last],k[:,:,first:last],v[:,:,first:last],safe,chunk,recompute)
                pieces.append(a.masked_fill(~m[:,None,:,None],0))
                first = last
            y = torch.cat(pieces,dim=-2)
        x = x + mods[2] * self.self_out(y.transpose(1,2).reshape(b,n,768))
        q = self.cross_q(norm(1,x)).reshape(b,n,12,64).transpose(1,2)
        k,v = self.cross_kv(text).reshape(b,text.shape[1],2,12,64).permute(2,0,3,1,4)
        y = attention(q,k,v,text_mask,chunk,recompute)
        x = x + mods[5] * self.cross_out(y.transpose(1,2).reshape(b,n,768))
        x = x + mods[8] * self.ff(norm(2,x))
        return x.masked_fill(~valid[...,None],0)


class FlowDiT(nn.Module):
    def __init__(self, *, query_chunk: int = 256, recompute: bool = True):
        super().__init__()
        if query_chunk <= 0:
            raise ValueError("Positive attention query chunk required")
        self.query_chunk, self.recompute = query_chunk, recompute
        self.input = nn.Linear(256,768)
        self.time = nn.Sequential(nn.Linear(258,768),nn.SiLU(),nn.Linear(768,768))
        self.position = nn.Linear(2,768)
        self.blocks = nn.ModuleList(DiTBlock(i) for i in range(16))
        self.norm = nn.LayerNorm(768)
        self.output = nn.Linear(768,256)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, z: Tensor, weight: Tensor, samples: Tensor, t: Tensor,
                text: Tensor, text_mask: Tensor) -> Tensor:
        if z.ndim != 3 or z.shape[1] != 64 or z.shape[-1] == 0:
            raise ValueError("Expected latent [B,64,F]")
        b, _, frames = z.shape
        if weight.shape != (b,frames) or samples.shape != (b,) or t.shape != (b,):
            raise ValueError("Invalid duration, flow time or frame weights")
        if not bool(torch.isfinite(z).all() and torch.isfinite(weight).all() and
                    (weight >= 0).all() and (weight <= 1).all() and
                    (samples > 0).all() and (t >= 0).all() and (t <= 1).all()):
            raise ValueError("Invalid flow inputs")
        expected = (samples[:,None] - torch.arange(frames,device=z.device)*960).clamp(0,960).float()/960
        if not torch.allclose(weight.float(),expected) or bool((samples > frames*960).any()):
            raise ValueError("Frame coverage disagrees with duration")
        pad = (-frames) % 4
        w = F.pad(weight,(0,pad))
        valid = w.reshape(b,-1,4).sum(-1)>0
        packed = F.pad(z.masked_fill(weight[:,None,:]==0,0),(0,pad)).transpose(1,2).reshape(b,-1,256)
        x = self.input(packed)
        n = x.shape[1]
        seconds = samples.float()/48000
        p = torch.arange(n,device=z.device).float()[None,:]*0.08
        relative = (p/seconds[:,None]).clamp(0,1)
        x = x + self.position(torch.stack((relative,1-relative),dim=-1))
        freq = torch.exp(-math.log(10000)*torch.arange(128,device=z.device).float()/128)
        angle = t.float()[:,None]*1000*freq
        cond = self.time(torch.cat((angle.sin(),angle.cos(),seconds.log1p()[:,None],t.float()[:,None]),dim=-1))
        for block in self.blocks:
            if self.recompute and self.training and torch.is_grad_enabled():
                x = checkpoint(block,x,cond,text,text_mask,valid,self.query_chunk,True,use_reentrant=False)
            else:
                x = block(x,cond,text,text_mask,valid,self.query_chunk,False)
        out = self.output(self.norm(x)).reshape(b,-1,64).transpose(1,2)[...,:frames]
        return out.masked_fill(weight[:,None,:]==0,0)
