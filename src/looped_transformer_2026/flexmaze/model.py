"""
Looped Transformer for the FlexMDM maze benchmark: non-autoregressive, the whole path in one pass.

Input sequence: 12 subgoal slots, SEP, a canvas of MASK tokens (fixed length = longest possible path).
Output: per canvas position a cell or PAD (end of the path). The loop structure is the one of the maze models
(``looped_transformer_2026.maze.model``): prelude, shared blocks applied k times with input injection and RMSNorm on
the state after every loop (the two fixes found on our maze task), coda. Global attention with 1D RoPE.

Options:

- ``structured_emb``: the vector of a cell token is a free vector + a row vector + a column vector (in the input
  embedding, the output layer and the self-conditioning feedback), so that neighbors in the grid are related from
  the start. Without it: one free vector per token, as plain token ids.
- ``dropout``: residual dropout in all blocks (the paper's DiT: 0.1).
- ``self_cond``: after every loop but the last, the prediction of the current state (output layer on the state,
  without the coda) is turned into probabilities and fed back into the canvas before the next loop, so that the
  model sees its current draft of the path and can correct it (as self-conditioned CTC in the ASR encoders, and as
  the iterative refinement of diffusion models).

Training with a random number of loops (``train.py``) uses ``num_backprop`` of ``forward``: gradients only through
the last loops.

The same class, with one pass and no looping, is the denoiser of the masked diffusion baseline (``train.py``).

``generate``: looped generation with hard decisions (Albert, Slack 2026-11-22): in every step a few loops, then the
most confident canvas positions are fixed to their predicted tokens and are input of the next steps.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch import nn
import torch.nn.functional as F

from ..maze.model import Block
from .data import MASK, NUM_CELLS, NUM_OUT, PAD, SIDE, VOCAB


@dataclass
class SeqModelConfig:
    dim: int = 256
    num_heads: int = 8
    ff_mult: int = 4
    num_prelude: int = 1
    num_shared: int = 2
    num_coda: int = 1
    num_loops: int = 4
    injection: bool = True
    state_norm: bool = True
    rope_base: float = 10000.0
    structured_emb: bool = False
    dropout: float = 0.0
    self_cond: bool = False

    def to_dict(self):
        return asdict(self)


def rope_1d(length: int, head_dim: int, base: float, device) -> Tuple[torch.Tensor, torch.Tensor]:
    """:return: cos, sin [length, head_dim/2], for ``maze.model.apply_rope`` (pairs (i, i + head_dim/2))"""
    half = head_dim // 2
    inv_freq = base ** (-torch.arange(half, device=device, dtype=torch.float32) / half)
    angles = torch.arange(length, device=device, dtype=torch.float32)[:, None] * inv_freq
    return angles.cos(), angles.sin()


class StructuredTable(nn.Module):
    """
    A table of ``num`` vectors (one per token id): vector(t) = tok[t] + row[r(t)] + col[c(t)] for a cell token
    t = r * SIDE + c, and tok[t] + row[SIDE] + col[SIDE] for the other tokens (PAD, SEP, MASK).
    """

    def __init__(self, num: int, dim: int, std: float):
        super().__init__()
        self.tok = nn.Parameter(torch.randn(num, dim) * std)
        self.row = nn.Parameter(torch.randn(SIDE + 1, dim) * std)
        self.col = nn.Parameter(torch.randn(SIDE + 1, dim) * std)
        ids = torch.arange(num)
        is_cell = ids < NUM_CELLS
        self.register_buffer("rows", torch.where(is_cell, ids // SIDE, SIDE), persistent=False)
        self.register_buffer("cols", torch.where(is_cell, ids % SIDE, SIDE), persistent=False)

    def forward(self) -> torch.Tensor:
        """:return: [num, dim]"""
        return self.tok + self.row[self.rows] + self.col[self.cols]


class LoopedSeqModel(nn.Module):
    def __init__(self, cfg: SeqModelConfig, canvas_len: int):
        super().__init__()
        self.cfg = cfg
        self.canvas_len = canvas_len

        def blocks(num):
            return nn.ModuleList(Block(cfg.dim, cfg.num_heads, cfg.ff_mult, cfg.dropout) for _ in range(num))

        if cfg.structured_emb:
            self.embed_table = StructuredTable(VOCAB, cfg.dim, std=1.0 / 3**0.5)
            self.head_table = StructuredTable(NUM_OUT, cfg.dim, std=0.02)
            self.head_bias = nn.Parameter(torch.zeros(NUM_OUT))
        else:
            self.embed = nn.Embedding(VOCAB, cfg.dim)
            self.head = nn.Linear(cfg.dim, NUM_OUT)
        if cfg.self_cond:
            self.feedback_table = StructuredTable(NUM_OUT, cfg.dim, std=0.02) if cfg.structured_emb else None
            self.feedback = None if cfg.structured_emb else nn.Linear(NUM_OUT, cfg.dim, bias=False)
        self.prelude = blocks(cfg.num_prelude)
        self.shared = blocks(cfg.num_shared)
        self.coda = blocks(cfg.num_coda)
        self.loop_norm = nn.RMSNorm(cfg.dim) if cfg.state_norm else None
        self.final_norm = nn.RMSNorm(cfg.dim)

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        num_loops: Optional[int] = None,
        num_backprop: Optional[int] = None,
        decode_at: Optional[Sequence[int]] = None,
        return_intermediate: bool = False,
    ) -> Union[torch.Tensor, Dict[int, torch.Tensor], Tuple[torch.Tensor, List[torch.Tensor]]]:
        """
        :param tokens: int64 [B, L], the canvas are the last ``canvas_len`` positions
        :param num_loops: default cfg.num_loops
        :param num_backprop: if set, gradients only through the last this many loops (and the prelude via the
            injection): the loops before run without autograd, and their intermediate predictions are not returned
        :param decode_at: if set, run max(decode_at) loops and decode after each k in it (one pass)
        :param return_intermediate: also return the self-conditioning predictions after loops 1..k-1
        :return: logits [B, canvas_len, NUM_OUT], or with decode_at: {k: logits after k loops},
            or with return_intermediate: (logits, list of intermediate logits)
        """
        cos, sin = rope_1d(tokens.shape[1], self.cfg.dim // self.cfg.num_heads, self.cfg.rope_base, tokens.device)
        x = F.embedding(tokens, self.embed_table()) if self.cfg.structured_emb else self.embed(tokens)
        for block in self.prelude:
            x = block(x, cos, sin)
        prelude_out = x
        num_loops = max(decode_at) if decode_at is not None else (num_loops or self.cfg.num_loops)
        cut = num_loops - num_backprop if num_backprop is not None and num_backprop < num_loops else 0
        grad = torch.is_grad_enabled()
        outputs, intermediate, feedback = {}, [], None
        for i in range(num_loops):
            with torch.set_grad_enabled(grad and i >= cut):
                if self.cfg.injection and i > 0:
                    x = x + prelude_out
                if feedback is not None:
                    x = torch.cat([x[:, : -self.canvas_len], x[:, -self.canvas_len :] + feedback], dim=1)
                for block in self.shared:
                    x = block(x, cos, sin)
                if self.loop_norm is not None:
                    x = self.loop_norm(x)
                if self.cfg.self_cond and i < num_loops - 1:
                    logits = self._head(self.final_norm(x[:, -self.canvas_len :]))
                    if return_intermediate and i >= cut:  # else not kept (64 loops of logits: GPU memory)
                        intermediate.append(logits)
                    probs = logits.softmax(-1)
                    feedback = probs @ self.feedback_table() if self.cfg.structured_emb else self.feedback(probs)
                if decode_at is not None and i + 1 in decode_at:
                    outputs[i + 1] = self._decode(x, cos, sin)
        if decode_at is not None:
            return outputs
        logits = self._decode(x, cos, sin)
        return (logits, intermediate) if return_intermediate else logits

    @torch.no_grad()
    def generate(self, tokens: torch.Tensor, *, steps: int, loops_per_step: int, warm: bool, confidence: bool = True,
                 remask: Optional[str] = None, pad_last: bool = False,
                 generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """
        Looped generation with hard decisions: the canvas starts as MASK; every step runs ``loops_per_step`` loops
        and reads out the canvas (coda), then fixes still masked positions to their argmax tokens (``commit_step``:
        the most confident ones, or random ones without ``confidence``; all are fixed after the last step). The fixed
        tokens are input of the next step (embedding and prelude again, injected in every loop).
        Block applications: ``steps * (num_prelude + num_shared * loops_per_step + num_coda)``.

        :param tokens: int64 [B, L], the canvas part is ignored
        :param warm: one continuous loop: the state and the self-conditioning feedback go on into the next step,
            only the injected input changes (Albert: "we keep operating on continuous vectors"); else every step is a
            new pass from the prelude output (as a step of masked diffusion, with the looped model as denoiser)
        :param remask: decisions can be taken back (``remask_step``): "mp" (Mask-Predict: every step the least
            confident of all positions are masked again), "rn" (random positions masked again, Albert's "add noise
            again" with the schedule 1 -> 0); None: a fixed position stays fixed (``commit_step``)
        :param pad_last: PAD is decided after all cells (``commit_step``, ``remask_step``)
        :return: canvas tokens [B, canvas_len]
        """
        n = self.canvas_len
        tokens = tokens.clone()
        tokens[:, -n:] = MASK
        kept = torch.zeros(tokens.shape[0], n, device=tokens.device)  # remask: the confidence of each set token
        cos, sin = rope_1d(tokens.shape[1], self.cfg.dim // self.cfg.num_heads, self.cfg.rope_base, tokens.device)
        state, feedback = None, None
        for step in range(steps):
            x = F.embedding(tokens, self.embed_table()) if self.cfg.structured_emb else self.embed(tokens)
            for block in self.prelude:
                x = block(x, cos, sin)
            prelude_out = x
            continuing = warm and state is not None
            if continuing:
                x = state
            else:
                feedback = None
            for i in range(loops_per_step):
                if self.cfg.injection and (continuing or i > 0):
                    x = x + prelude_out
                if feedback is not None:
                    x = torch.cat([x[:, :-n], x[:, -n:] + feedback], dim=1)
                for block in self.shared:
                    x = block(x, cos, sin)
                if self.loop_norm is not None:
                    x = self.loop_norm(x)
                if self.cfg.self_cond and (warm or i < loops_per_step - 1):
                    probs = self._head(self.final_norm(x[:, -n:])).softmax(-1)
                    feedback = probs @ self.feedback_table() if self.cfg.structured_emb else self.feedback(probs)
            state = x
            logits = self._decode(x, cos, sin)
            if remask:
                canvas, kept = remask_step(tokens[:, -n:], kept, logits, step, steps, remask, pad_last, generator)
            else:
                canvas = commit_step(tokens[:, -n:], logits, steps - step, confidence, generator, pad_last=pad_last)
            tokens = torch.cat([tokens[:, :-n], canvas], dim=1)
        return tokens[:, -n:]

    def _head(self, h: torch.Tensor) -> torch.Tensor:
        if self.cfg.structured_emb:
            return h @ self.head_table().T + self.head_bias
        return self.head(h)

    def _decode(self, x, cos, sin) -> torch.Tensor:
        for block in self.coda:
            x = block(x, cos, sin)
        return self._head(self.final_norm(x[:, -self.canvas_len :]))


def commit_step(canvas: torch.Tensor, logits: torch.Tensor, steps_left: int, confidence: bool,
                generator: Optional[torch.Generator] = None, pad_last: bool = False) -> torch.Tensor:
    """
    One step of the generation with hard decisions: of the still masked positions, ceil(masked / steps_left) get
    their argmax token (so that all are set after ``steps_left`` steps), the most confident ones (max probability),
    or random ones without ``confidence``.

    :param canvas: [B, n] canvas tokens, MASK = not set yet
    :param logits: [B, n, NUM_OUT]
    :param pad_last: positions predicted as PAD only after all positions predicted as a cell
    :return: the new canvas [B, n]
    """
    masked = canvas == MASK
    num = (masked.sum(1) + steps_left - 1) // steps_left  # [B]
    conf, pred = logits.float().softmax(-1).max(-1)
    if not confidence:
        conf = torch.rand(conf.shape, generator=generator).to(conf.device)
    if pad_last:
        conf = torch.where(pred == PAD, conf - 2.0, conf)  # in [-2, -1): after the cells, before the set positions
    conf = conf.masked_fill(~masked, -3.0)  # set positions last
    rank = conf.argsort(dim=1, descending=True).argsort(dim=1)
    return torch.where(masked & (rank < num[:, None]), pred, canvas)


def remask_step(canvas: torch.Tensor, kept: torch.Tensor, logits: torch.Tensor, step: int, steps: int, mode: str,
                pad_last: bool = False, generator: Optional[torch.Generator] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    One step of the generation in which decisions can be taken back: the masked positions get their argmax token,
    then of all positions ceil(n * (step + 1) / steps) stay set (the same schedule as ``commit_step``, all set after
    the last step) and the others are masked again, so that they are predicted again with more context.

    - "mp": Mask-Predict (Ghazvininejad et al. 2019): the most confident stay set. The confidence of a token is its
      probability when it was predicted (the model is trained only on masked positions, so its output at set
      positions says nothing).
    - "rn": random positions stay set: Albert's "add noise again" (Slack 2026-11-23), the noise level falling
      linearly from 1 to 0 over the steps.

    :param canvas: [B, n] canvas tokens, MASK = not set
    :param kept: [B, n] the confidence of the set tokens (any value at masked positions)
    :param logits: [B, n, NUM_OUT]
    :param step: 0-based index of this step
    :param pad_last: PAD tokens stay set only after all cell tokens
    :return: (the new canvas [B, n], the new ``kept``)
    """
    n = canvas.shape[1]
    masked = canvas == MASK
    conf, pred = logits.float().softmax(-1).max(-1)
    tokens = torch.where(masked, pred, canvas)
    kept = torch.where(masked, conf, kept)
    if mode == "mp":
        score = kept.clone()
    elif mode == "rn":
        score = torch.rand(kept.shape, generator=generator).to(kept.device)
    else:
        raise ValueError(f"unknown remask mode {mode!r}")
    if pad_last:
        score = torch.where(tokens == PAD, score - 2.0, score)
    num = -(-n * (step + 1) // steps)  # ceil
    rank = score.argsort(dim=1, descending=True).argsort(dim=1)
    return torch.where(rank < num, tokens, torch.full_like(tokens, MASK)), kept
