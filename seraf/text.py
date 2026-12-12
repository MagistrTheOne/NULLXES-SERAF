"""Native byte tokenizer and bidirectional text transformer, trained from scratch."""
import torch
from torch import Tensor, nn
from torch.nn import functional as F

PAD, BOS, EOS, NULL = 256, 257, 258, 259
MAX_TOKENS = 512


def tokenize(descriptions: list[str], *, device: torch.device, dropped: list[bool] | None = None) -> tuple[Tensor, Tensor]:
    if not descriptions or (dropped is not None and len(dropped) != len(descriptions)):
        raise ValueError("Invalid text batch")
    rows = []
    for i, description in enumerate(descriptions):
        if not isinstance(description, str) or not description.strip():
            raise ValueError("An approved nonempty description is required")
        data = list(description.encode("utf-8", errors="strict"))
        if len(data) + 2 > MAX_TOKENS:
            raise ValueError("Description exceeds 510 UTF-8 bytes")
        rows.append([BOS, NULL, EOS] if dropped is not None and dropped[i] else [BOS, *data, EOS])
    length = max(map(len, rows))
    ids = torch.tensor([row + [PAD] * (length - len(row)) for row in rows], device=device)
    return ids, ids != PAD


class SwiGLU(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.in_proj = nn.Linear(width, 2 * hidden)
        self.out_proj = nn.Linear(hidden, width)

    def forward(self, x: Tensor) -> Tensor:
        a, b = self.in_proj(x).chunk(2, dim=-1)
        return self.out_proj(F.silu(a) * b)


class TextBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(384)
        self.qkv = nn.Linear(384, 1152)
        self.out = nn.Linear(384, 384)
        self.ffnorm = nn.LayerNorm(384)
        self.ff = SwiGLU(384, 1024)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        b, n, _ = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, n, 3, 6, 64).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        x = x + self.out(y.transpose(1, 2).reshape(b, n, 384))
        return (x + self.ff(self.ffnorm(x))).masked_fill(~mask[..., None], 0)


class TextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(260, 384, padding_idx=PAD)
        self.position = nn.Embedding(MAX_TOKENS, 384)
        self.blocks = nn.ModuleList(TextBlock() for _ in range(6))
        self.norm = nn.LayerNorm(384)
        self.projection = nn.Linear(384, 768)

    def forward(self, ids: Tensor, mask: Tensor) -> Tensor:
        if ids.ndim != 2 or ids.dtype != torch.long or mask.shape != ids.shape or mask.dtype != torch.bool:
            raise ValueError("Expected int64 tokens and boolean mask [B,N]")
        if not 0 < ids.shape[1] <= MAX_TOKENS or not bool(mask.any(dim=1).all()):
            raise ValueError("Invalid text sequence length")
        if not bool(((ids >= 0) & (ids < 260)).all()) or not torch.equal(mask, ids != PAD):
            raise ValueError("Invalid token IDs or padding")
        x = self.embedding(ids) + self.position(torch.arange(ids.shape[1], device=ids.device))
        for block in self.blocks:
            x = block(x, mask)
        return self.projection(self.norm(x)).masked_fill(~mask[..., None], 0)
