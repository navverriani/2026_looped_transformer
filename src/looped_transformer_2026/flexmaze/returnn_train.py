"""
The training of ``train.py`` as RETURNN config functions (PyTorch backend): ``get_model``, ``train_step`` and the
LR schedule. The Sisyphus graph (``sis.py``) puts them into the config with their options bound by
``functools.partial``.

Differences to ``train.py.run``, all small:

- Batches: RETURNN goes through the training data in random order, epoch by epoch (``train.py`` draws every batch
  with replacement). The number of epochs is chosen so that the number of steps is about ``TrainConfig.steps``,
  and the LR schedule runs over the epochs, so it ends at 0 at the end of training.
- EMA: updated at the start of every step with the weights of the previous step (``train.py``: at the end of every
  step), so the update of the very last step is missing. The averaged weights are buffers of the model and so part
  of the checkpoint.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .model import LoopedSeqModel, SeqModelConfig


class ReturnnMazeModel(nn.Module):
    """``LoopedSeqModel`` and, with ``ema_decay``, the exponential moving average of its weights as buffers."""

    def __init__(self, model_cfg: Dict[str, Any], canvas_len: int, ema_decay: Optional[float] = None):
        super().__init__()
        self.net = LoopedSeqModel(SeqModelConfig(**model_cfg), canvas_len)
        self.canvas_len = canvas_len
        self.ema_decay = ema_decay
        if ema_decay:
            for name, p in self.net.named_parameters():
                self.register_buffer(self._ema_name(name), p.detach().clone())

    @staticmethod
    def _ema_name(param_name: str) -> str:
        return "ema__" + param_name.replace(".", "__")

    @torch.no_grad()
    def ema_update(self):
        for name, p in self.net.named_parameters():
            shadow = getattr(self, self._ema_name(name))
            shadow.mul_(self.ema_decay).add_(p.detach(), alpha=1 - self.ema_decay)

    @torch.no_grad()
    def apply_ema(self):
        """Copies the averaged weights into the model (for evaluation)."""
        for name, p in self.net.named_parameters():
            p.copy_(getattr(self, self._ema_name(name)))


def get_model(*, model_cfg: Dict[str, Any], canvas_len: int, ema_decay: Optional[float] = None, **_kwargs):
    return ReturnnMazeModel(model_cfg, canvas_len, ema_decay)


def train_step(
    *,
    model: ReturnnMazeModel,
    extern_data,
    mode: str = "looped",
    aux_weight: float = 0.0,
    min_train_loops: Optional[int] = None,
    max_train_loops: Optional[int] = None,
    num_backprop: Optional[int] = None,
    mdm_t_min: float = 0.02,
    seed: int = 0,
    **_kwargs,
):
    """
    Losses as in ``train.py.run``. Data: ``data`` [B, L] the encoded input (subgoals, SEP, canvas of MASK),
    ``classes`` [B, L] the target, of which the last ``canvas_len`` positions are the target canvas.
    """
    import returnn.frontend as rf

    run_ctx = rf.get_run_ctx()
    if model.ema_decay:
        model.ema_update()  # with the weights after the previous step
    inp = extern_data["data"].raw_tensor.long()
    tgt = extern_data["classes"].raw_tensor.long()[:, -model.canvas_len :]
    if mode == "mdm":
        from .train import mdm_mask

        t = mdm_t_min + (1 - mdm_t_min) * torch.rand(inp.shape[0], device=inp.device)
        x, mask = mdm_mask(inp, tgt, t)
        logits = model.net(x)
        run_ctx.mark_as_loss(F.cross_entropy(logits[mask], tgt[mask]), "ce", dims=())
        acc_on = mask
    else:
        k = None
        if max_train_loops:
            # depends only on the seed and the global step, so the same after a restart
            k = int(np.random.default_rng([seed + 1, int(run_ctx.step)]).integers(min_train_loops, max_train_loops + 1))
        logits, intermediate = model.net(inp, num_loops=k, num_backprop=num_backprop, return_intermediate=True)
        run_ctx.mark_as_loss(F.cross_entropy(logits.flatten(0, 1), tgt.flatten()), "ce", dims=())
        if aux_weight and intermediate:
            aux = sum(F.cross_entropy(lg.flatten(0, 1), tgt.flatten()) for lg in intermediate) / len(intermediate)
            run_ctx.mark_as_loss(aux, "aux", scale=aux_weight, dims=())
        acc_on = torch.ones_like(tgt, dtype=torch.bool)
    token_err = (logits.argmax(-1) != tgt)[acc_on].float().mean()
    run_ctx.mark_as_loss(token_err, "token_err", as_error=True, dims=())


def dynamic_learning_rate(
    *, global_train_step: int, epoch_continuous: Optional[float], learning_rate: float, warmup_steps: int,
    warmup_frac: float, num_epochs: int, **_kwargs
) -> float:
    """
    Linear warmup over ``warmup_steps`` steps, then cosine decay to 0 at the end of training. The progress is the
    finished share of all epochs; ``warmup_frac`` is the share of the warmup (``warmup_steps / TrainConfig.steps``).
    """
    if global_train_step < warmup_steps:
        return learning_rate * (global_train_step + 1) / warmup_steps
    frac = (epoch_continuous or 0.0) / num_epochs
    progress = min(1.0, max(0.0, (frac - warmup_frac) / (1 - warmup_frac)))
    return learning_rate * 0.5 * (1 + math.cos(math.pi * progress))


def weight_decay_all(**_kwargs) -> bool:
    """Weight decay on all parameters, as ``torch.optim.AdamW`` in ``train.py`` (RETURNN skips biases by default)."""
    return True
