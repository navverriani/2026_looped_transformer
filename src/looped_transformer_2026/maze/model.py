"""
Looped Transformer for mazes, with the same structure as the looped ASR encoders of the project:
prelude blocks, a shared group of blocks applied ``num_loops`` times, coda blocks.

Every grid position is one token. Positions via 2D RoPE (relative), so the model can run on larger grids than in
training. Output: logits per position, on the path or not.

Options:

- ``injection``: the prelude output is added again before every loop after the first (LARM, Bansal et al. "recall").
- ``state_norm``: RMSNorm on the state after every loop. Without it, the residual state grows linearly with the
  number of loops, so the injection and the coda get relatively weaker with more loops (see experiment_notes/taha.md).
- ``att_radius``: local attention, every position only attends to positions within this Chebyshev distance on the
  grid. A block is then a local, translation-equivariant operator: the same on any grid size.
- random number of loops in training (see train.py), with gradients only through the last ``num_backprop`` loops.

Randomizations in the loop, only in training (``model.train()``), eval is deterministic:

- ``weight_noise``: in every loop, Gaussian noise on the weight matrices of the shared blocks,
  std = weight_noise * std of the matrix.
- ``state_noise``: before loop i of k, Gaussian noise on the state, std = state_noise * (1 - i/k) * RMS of the
  state per position (decreasing schedule, as the noise levels of a diffusion model; Albert's idea).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, Optional, Sequence, Tuple, Union

import torch
from torch import nn
import torch.nn.functional as F

from .data import NUM_TOKENS


@dataclass
class MazeModelConfig:
    dim: int = 128
    num_heads: int = 4
    ff_mult: int = 4
    num_prelude: int = 1
    num_shared: int = 2
    num_coda: int = 1
    num_loops: int = 4
    injection: bool = True
    rope_base: float = 100.0
    weight_noise: float = 0.0
    state_noise: float = 0.0
    state_norm: bool = False
    att_radius: Optional[int] = None

    def to_dict(self):
        return asdict(self)

    def num_layer_applications(self, num_loops: Optional[int] = None) -> int:
        return self.num_prelude + self.num_shared * (num_loops or self.num_loops) + self.num_coda


def rope_2d(side: int, head_dim: int, base: float, device) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Angles for 2D RoPE: the rotated pairs (i, i + head_dim/2), the first quarter of them by the row, the second by
    the column of the position.

    :return: cos, sin, both [side*side, head_dim/2]
    """
    assert head_dim % 4 == 0
    quarter = head_dim // 4
    inv_freq = base ** (-torch.arange(quarter, device=device, dtype=torch.float32) / quarter)
    pos = torch.arange(side, device=device, dtype=torch.float32)
    rows = pos.repeat_interleave(side)
    cols = pos.repeat(side)
    angles = torch.cat([rows[:, None] * inv_freq, cols[:, None] * inv_freq], dim=-1)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [..., L, head_dim]"""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def local_attention_mask(side: int, radius: int, device) -> torch.Tensor:
    """:return: bool [side*side, side*side], True where the Chebyshev distance on the grid is <= radius"""
    pos = torch.arange(side, device=device)
    rows, cols = pos.repeat_interleave(side), pos.repeat(side)
    return ((rows[:, None] - rows[None, :]).abs() <= radius) & ((cols[:, None] - cols[None, :]).abs() <= radius)


class Block(nn.Module):
    """Pre-RMSNorm Transformer block: self-attention with RoPE (cos/sin given), squared-ReLU feed-forward, no biases.
    Optional dropout on the attention and feed-forward outputs (residual dropout)."""

    def __init__(self, dim: int, num_heads: int, ff_mult: int, dropout: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.norm_att = nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm_ff = nn.RMSNorm(dim)
        self.ff_in = nn.Linear(dim, ff_mult * dim, bias=False)
        self.ff_out = nn.Linear(ff_mult * dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        batch, length, dim = x.shape
        qkv = self.qkv(self.norm_att(x)).view(batch, length, 3, self.num_heads, dim // self.num_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # each [B, H, L, head_dim]
        att = F.scaled_dot_product_attention(apply_rope(q, cos, sin), apply_rope(k, cos, sin), v, attn_mask=mask)
        x = x + self.dropout(self.proj(att.transpose(1, 2).reshape(batch, length, dim)))
        return x + self.dropout(self.ff_out(F.relu(self.ff_in(self.norm_ff(x))).square()))


class LoopedMazeModel(nn.Module):
    def __init__(self, cfg: MazeModelConfig):
        super().__init__()
        self.cfg = cfg

        def blocks(num):
            return nn.ModuleList(Block(cfg.dim, cfg.num_heads, cfg.ff_mult) for _ in range(num))

        self.embed = nn.Embedding(NUM_TOKENS, cfg.dim)
        self.prelude = blocks(cfg.num_prelude)
        self.shared = blocks(cfg.num_shared)
        self.coda = blocks(cfg.num_coda)
        self.loop_norm = nn.RMSNorm(cfg.dim) if cfg.state_norm else None
        self.final_norm = nn.RMSNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, 2)

    def forward(
        self,
        grid: torch.Tensor,
        *,
        num_loops: Optional[int] = None,
        num_backprop: Optional[int] = None,
        decode_at: Optional[Sequence[int]] = None,
    ) -> Union[torch.Tensor, Dict[int, torch.Tensor]]:
        """
        :param grid: int64 [B, side, side]
        :param num_loops: default cfg.num_loops
        :param num_backprop: if set, gradients only through the last this many loops (and prelude via injection)
        :param decode_at: if set, run max(decode_at) loops and decode after each k in it (one pass for all k)
        :return: logits [B, side, side, 2], or with decode_at: {k: logits after k loops}
        """
        batch, side, _ = grid.shape
        cos, sin = rope_2d(side, self.cfg.dim // self.cfg.num_heads, self.cfg.rope_base, grid.device)
        mask = None
        if self.cfg.att_radius is not None:
            mask = local_attention_mask(side, self.cfg.att_radius, grid.device)
        x = self.embed(grid.flatten(1))
        for block in self.prelude:
            x = block(x, cos, sin, mask)
        prelude_out = x
        if decode_at is not None:
            num_loops = max(decode_at)
        num_loops = num_loops or self.cfg.num_loops
        outputs = {}
        for i in range(num_loops):
            if num_backprop is not None and i == num_loops - num_backprop and i > 0:
                x = x.detach()
            if self.training and self.cfg.state_noise > 0:
                rms = x.detach().pow(2).mean(-1, keepdim=True).sqrt()
                x = x + self.cfg.state_noise * (1 - i / num_loops) * rms * torch.randn_like(x)
            if self.cfg.injection and i > 0:
                x = x + prelude_out
            for block in self.shared:
                if self.training and self.cfg.weight_noise > 0:
                    x = torch.func.functional_call(block, self._noisy_params(block), (x, cos, sin, mask))
                else:
                    x = block(x, cos, sin, mask)
            if self.loop_norm is not None:
                x = self.loop_norm(x)
            if decode_at is not None and i + 1 in decode_at:
                outputs[i + 1] = self._decode(x, cos, sin, mask, batch, side)
        if decode_at is not None:
            return outputs
        return self._decode(x, cos, sin, mask, batch, side)

    def _decode(self, x, cos, sin, mask, batch: int, side: int) -> torch.Tensor:
        for block in self.coda:
            x = block(x, cos, sin, mask)
        return self.head(self.final_norm(x)).view(batch, side, side, 2)

    def _noisy_params(self, block: nn.Module) -> dict:
        """Params of the block with fresh noise on the weight matrices (not the norm scales). Gradients go to the
        original params."""
        params = {}
        for name, p in block.named_parameters():
            if p.dim() >= 2:
                p = p + self.cfg.weight_noise * p.detach().std() * torch.randn_like(p)
            params[name] = p
        return params
