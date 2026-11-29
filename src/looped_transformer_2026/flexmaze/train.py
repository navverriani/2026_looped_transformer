"""
Training and evaluation on the FlexMDM maze benchmark: the looped Transformer, and a masked diffusion baseline.

One model for all K in {2, 7, 12} (the training pairs of the three K mixed), evaluated per K on the 5% held-out
pairs: success rate (the paper's metric), and the share of exactly the BFS path.

- Looped models: evaluated for several numbers of loops (one pass, decoded after each k). Optionally trained with a
  random number of loops per step (uniform in ``min_train_loops``..``max_train_loops``), with gradients only through
  the last ``num_backprop`` loops.
- Masked diffusion (MDM, ``mode="mdm"``), as the paper's baseline: the canvas tokens are masked independently with
  probability t ~ U(t_min, 1), cross-entropy on the masked tokens (mean over them; MDLM weighs with 1/t). Subgoals
  are never masked. No time conditioning (MDLM: not needed for masked diffusion; the paper's DiT has it).
  Sampling as in the paper with 256 steps: start from all MASK, in the step from t to s every masked position is
  unmasked with probability (t - s) / t, its token drawn from the model (``sample``) or the argmax (``argmax``).

Run, from the repo root:

    PYTHONPATH=src .venv/bin/python -m looped_transformer_2026.flexmaze.train --exp improve

Results go to ``~/maze_runs/<exp>/`` (results.json, model.pt).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass, replace
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .data import KS, MASK, MAX_SUBGOALS, decode_path, diameter, encode, get_maze, is_success, make_examples
from .model import LoopedSeqModel, SeqModelConfig


@dataclass
class TrainConfig:
    pairs_per_k: int = 15_000  # as in the paper
    val_frac: float = 0.05  # as in the paper
    steps: int = 20_000
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_steps: int = 500
    grad_clip: float = 1.0
    ema_decay: Optional[float] = None  # evaluate with an exponential moving average of the weights
    aux_weight: float = 0.0  # self-conditioning: weight of the mean loss of the intermediate predictions
    min_train_loops: Optional[int] = None  # looped: random number of loops per step, uniform in [min, max]
    max_train_loops: Optional[int] = None
    num_backprop: Optional[int] = None  # looped: gradients only through the last this many loops
    # drop training examples whose start/goal pair (either direction, any K) is held out: the BFS target path of a
    # pair is the same for all K, so without this about 7% of the held-out pairs have their path in training
    dedup_val: bool = False
    mdm_eval_steps: Sequence[int] = ()  # MDM: if set, evaluate with argmax at these numbers of sampling steps
    mode: str = "looped"  # or "mdm"
    mdm_t_min: float = 0.02
    mdm_steps: int = 256  # sampling steps, as in the paper
    eval_loops: Sequence[int] = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
    seed: int = 0


_xy_reg = dict(structured_emb=True, dropout=0.1)
_reg = dict(lr=5e-4, ema_decay=0.999)
EXPERIMENTS = {
    # 1 prelude + 2 shared blocks x 4 loops + 1 coda = 10 block applications (the paper's DiT: 8 layers)
    "flex-loop": (SeqModelConfig(), TrainConfig()),
    # the same compute without looping: 10 distinct blocks
    "flex-deep": (SeqModelConfig(num_shared=8, num_loops=1, injection=False, state_norm=False),
                  TrainConfig(eval_loops=(1,))),
    # A: cell embeddings with row and column, regularization as in the paper (dropout 0.1, EMA, lower LR)
    "flex-loop-xy-reg": (SeqModelConfig(**_xy_reg), TrainConfig(**_reg)),
    # B: A + self-conditioning on the current draft of the path
    "flex-loop-xy-reg-sc": (SeqModelConfig(**_xy_reg, self_cond=True), TrainConfig(**_reg, aux_weight=0.2)),
    # B with a random number of loops (2..12) per step, gradients through the last 4: should make more loops useful
    "flex-loop-xy-reg-sc-rndk": (
        SeqModelConfig(**_xy_reg, self_cond=True),
        TrainConfig(**_reg, aux_weight=0.2, min_train_loops=2, max_train_loops=12, num_backprop=4,
                    eval_loops=(1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)),
    ),
    # C: masked diffusion with the same data, budget, embeddings and regularization; 10 distinct blocks
    "flex-mdm-xy-reg": (SeqModelConfig(**_xy_reg, num_shared=8, num_loops=1, injection=False, state_norm=False),
                        TrainConfig(**_reg, mode="mdm")),
}
GROUPS = {"improve": ["flex-loop-xy-reg", "flex-loop-xy-reg-sc", "flex-mdm-xy-reg"]}

# Repetitions with clean held-out pairs: A (no self-conditioning), the looped model with self-conditioning and random
# loops, and MDM (evaluated over the number of sampling steps), 3 seeds each ("final", ordered by seed), and the
# looped model and MDM with twice the training steps ("long").
_MDM_EVAL_STEPS = (1, 2, 4, 8, 16, 32, 64, 256)
_FINAL_BASES = ["flex-loop-xy-reg", "flex-loop-xy-reg-sc-rndk", "flex-mdm-xy-reg"]


def _clean(base: str, **overrides):
    model_cfg, cfg = EXPERIMENTS[base]
    mdm = dict(mdm_eval_steps=_MDM_EVAL_STEPS) if cfg.mode == "mdm" else {}
    return model_cfg, replace(cfg, dedup_val=True, **mdm, **overrides)


for _seed in range(3):
    for _base in _FINAL_BASES:
        EXPERIMENTS[f"{_base}-dd-s{_seed}"] = _clean(_base, seed=_seed)
for _base in _FINAL_BASES[1:]:
    EXPERIMENTS[f"{_base}-dd-40k"] = _clean(_base, steps=40_000)
GROUPS["final"] = [f"{b}-dd-s{s}" for s in range(3) for b in _FINAL_BASES]
GROUPS["long"] = [f"{b}-dd-40k" for b in _FINAL_BASES[1:]]


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * progress))


def start_goal(subgoals) -> frozenset:
    """The unordered pair of start and goal cell."""
    return frozenset((tuple(subgoals[0]), tuple(subgoals[-1])))


def build_data(cfg: TrainConfig):
    """:return: maze, canvas length, train (inputs, targets), val examples per K (list of (subgoals, path))"""
    grid = get_maze()
    canvas_len = diameter(grid)
    train, val = {}, {}
    for k in KS:
        examples = make_examples(grid, k, cfg.pairs_per_k, seed=cfg.seed * 1000 + k)
        num_val = int(round(cfg.val_frac * len(examples)))
        train[k], val[k] = examples[:-num_val], examples[-num_val:]
    held_out = {start_goal(s) for k in KS for s, _ in val[k]} if cfg.dedup_val else set()
    train_inp, train_tgt = [], []
    for k in KS:
        for subgoals, path in train[k]:
            if start_goal(subgoals) in held_out:
                continue
            i, t = encode(subgoals, path, canvas_len)
            train_inp.append(i)
            train_tgt.append(t)
    return grid, canvas_len, (np.stack(train_inp), np.stack(train_tgt)), val


class EMA:
    """Exponential moving average of the parameters: ema = decay * ema + (1 - decay) * param after every step."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.params = [p for p in model.parameters()]
        self.shadow = [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def update(self):
        torch._foreach_mul_(self.shadow, self.decay)
        torch._foreach_add_(self.shadow, [p.detach() for p in self.params], alpha=1 - self.decay)

    @contextlib.contextmanager
    def applied(self):
        """Within the context, the model has the averaged weights."""
        backup = [p.detach().clone() for p in self.params]
        with torch.no_grad():
            for p, s in zip(self.params, self.shadow):
                p.copy_(s)
        try:
            yield
        finally:
            with torch.no_grad():
                for p, b in zip(self.params, backup):
                    p.copy_(b)


def mdm_mask(inp: torch.Tensor, tgt: torch.Tensor, t: torch.Tensor) -> tuple:
    """
    The noised input of masked diffusion: the canvas is the target path, every token masked with probability t
    (per example).

    :param inp: [B, L] model input (subgoals, SEP, canvas; the canvas part is replaced)
    :param tgt: [B, canvas_len] target canvas tokens
    :param t: [B]
    :return: (masked input [B, L], bool mask of the canvas [B, canvas_len])
    """
    canvas_len = tgt.shape[1]
    mask = torch.rand(tgt.shape, device=tgt.device) < t[:, None]
    return torch.cat([inp[:, :-canvas_len], torch.where(mask, MASK, tgt)], dim=1), mask


@torch.no_grad()
def mdm_sample(model, inp: torch.Tensor, canvas_len: int, steps: int, greedy: bool, generator) -> torch.Tensor:
    """
    Ancestral sampling of the canvas: from t = 1 (all MASK) to t = 0 in ``steps`` equal steps, every masked position
    is unmasked with probability (t - s) / t, with a token drawn from the model (or its argmax).

    :param inp: [B, L], the canvas part is ignored (all MASK)
    :return: canvas tokens [B, canvas_len]
    """
    x = inp.clone()
    x[:, -canvas_len:] = MASK
    for i in range(steps):
        t, s = 1 - i / steps, 1 - (i + 1) / steps
        masked = x[:, -canvas_len:] == MASK
        unmask = masked & (torch.rand(masked.shape, generator=generator, device="cpu").to(x.device) < (t - s) / t)
        if not unmask.any():
            continue
        logits = model(x)[unmask]  # only the positions unmasked in this step: [n, NUM_OUT]
        if greedy:
            tokens = logits.argmax(-1)
        else:
            probs = logits.float().softmax(-1).cpu()
            tokens = torch.multinomial(probs, 1, generator=generator).squeeze(-1).to(x.device)
        canvas = x[:, -canvas_len:]  # a view of x
        canvas[unmask] = tokens
    return x[:, -canvas_len:]


def _mdm_variant(variant: str, cfg: TrainConfig) -> tuple:
    """:return: (sampling steps, greedy) of an MDM eval variant: "sample", "argmax" (cfg.mdm_steps) or "argmax-<n>\""""
    if variant.startswith("argmax-"):
        return int(variant.split("-")[1]), True
    return cfg.mdm_steps, variant == "argmax"


@torch.no_grad()
def evaluate(model, grid, examples, canvas_len: int, cfg: TrainConfig, device: str) -> Dict[str, dict]:
    """:return: {variant: {"success": ..., "bfs_path": ...}}, variants: numbers of loops, or MDM sampling modes"""
    model.eval()
    if cfg.mode == "mdm":
        variants = [f"argmax-{n}" for n in cfg.mdm_eval_steps] or ["sample", "argmax"]
    else:
        variants = [str(k) for k in cfg.eval_loops]
    success = {v: 0 for v in variants}
    exact = {v: 0 for v in variants}
    generator = torch.Generator().manual_seed(1234)
    batch_size = 750 if cfg.mode == "mdm" else 128
    for i in range(0, len(examples), batch_size):
        batch = examples[i : i + batch_size]
        inp = torch.from_numpy(np.stack([encode(s, p, canvas_len)[0] for s, p in batch])).to(device)
        if cfg.mode == "mdm":
            preds = {v: mdm_sample(model, inp, canvas_len, *_mdm_variant(v, cfg), generator) for v in variants}
        else:
            preds = {str(k): logits.argmax(-1) for k, logits in model(inp, decode_at=cfg.eval_loops).items()}
        for v, pred in preds.items():
            for (subgoals, path), tokens in zip(batch, pred.cpu().numpy()):
                out = decode_path(tokens)
                success[v] += is_success(grid, subgoals, out)
                exact[v] += out == list(path)
    model.train()
    return {v: {"success": success[v] / len(examples), "bfs_path": exact[v] / len(examples)} for v in variants}


def run(name: str, model_cfg: SeqModelConfig, cfg: TrainConfig, *, device: str, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    loop_rng = np.random.default_rng(cfg.seed + 1)  # separate, so the batches are the same as without random loops
    t0 = time.time()
    grid, canvas_len, (inp, tgt), val = build_data(cfg)
    print(f"[{name}] {len(inp)} training examples, canvas {canvas_len}, data {time.time() - t0:.0f}s", flush=True)
    inp, tgt = torch.from_numpy(inp).to(device), torch.from_numpy(tgt).to(device)

    model = LoopedSeqModel(model_cfg, canvas_len).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"[{name}] {num_params / 1e6:.2f}M params, device {device}, mode {cfg.mode}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    ema = EMA(model, cfg.ema_decay) if cfg.ema_decay else None

    start = time.time()
    for step in range(cfg.steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, cfg)
        idx = torch.from_numpy(rng.integers(0, len(inp), cfg.batch_size)).to(device)
        x, y = inp[idx], tgt[idx]
        if cfg.mode == "mdm":
            t = cfg.mdm_t_min + (1 - cfg.mdm_t_min) * torch.rand(len(idx), device=device)
            x, mask = mdm_mask(x, y, t)
            logits = model(x)
            loss = F.cross_entropy(logits[mask], y[mask])
            acc_on = mask
        else:
            k = int(loop_rng.integers(cfg.min_train_loops, cfg.max_train_loops + 1)) if cfg.max_train_loops else None
            logits, intermediate = model(x, num_loops=k, num_backprop=cfg.num_backprop, return_intermediate=True)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            if cfg.aux_weight and intermediate:
                aux = sum(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1)) for lg in intermediate)
                loss = loss + cfg.aux_weight * aux / len(intermediate)
            acc_on = torch.ones_like(y, dtype=torch.bool)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        if ema:
            ema.update()
        if step % 1000 == 0 or step == cfg.steps - 1:
            tok_acc = (logits.argmax(-1) == y)[acc_on].float().mean().item()
            print(f"[{name}] step {step:6d}  loss {loss.item():.4f}  token acc {tok_acc:.3f}  "
                  f"{time.time() - start:.0f}s", flush=True)

    train_seconds = time.time() - start
    with ema.applied() if ema else contextlib.nullcontext():
        results = {str(k): evaluate(model, grid, val[k], canvas_len, cfg, device) for k in KS}
        torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    summary = {
        "name": name,
        "num_params": num_params,
        "train_seconds": train_seconds,
        "eval_seconds": time.time() - start - train_seconds,
        "canvas_len": canvas_len,
        "model": model_cfg.to_dict(),
        "train": {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(cfg).items()},
        "results": results,
    }
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print_table(summary)
    return summary


def print_table(summary: dict):
    results = summary["results"]
    variants = list(next(iter(results.values())).keys())
    print(f"\n[{summary['name']}] success rate (exactly the BFS path), rows: K, cols: loops / sampling")
    print("K    " + "".join(f"{v:>14}" for v in variants))
    for k, by_v in results.items():
        print(f"{k:>2}   " + "".join(f"{by_v[v]['success']:7.3f} ({by_v[v]['bfs_path']:.2f})" for v in variants))
    print(flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True, help=f"comma-separated, from {list(EXPERIMENTS)} or {list(GROUPS)}")
    parser.add_argument("--steps", type=int, help="override number of training steps")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--out", default=os.path.expanduser("~/maze_runs"))
    args = parser.parse_args()
    for name in [n for part in args.exp.split(",") for n in GROUPS.get(part, [part])]:
        model_cfg, cfg = EXPERIMENTS[name]
        if args.steps:
            cfg = TrainConfig(**{**asdict(cfg), "steps": args.steps})
        run(name, model_cfg, cfg, device=args.device, out_dir=os.path.join(args.out, name))


if __name__ == "__main__":
    main()
