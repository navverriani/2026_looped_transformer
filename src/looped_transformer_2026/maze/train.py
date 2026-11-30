"""
Training and evaluation of the looped maze model.

Train on mazes of one size, evaluate the exact-match accuracy (all positions right) on that size and larger sizes,
for several numbers of loops. The question: does the looped model solve larger mazes when it loops more often?

Run, from the repo root:

    PYTHONPATH=src .venv/bin/python -m looped_transformer_2026.maze.train --exp loop-inj-rnd

``--exp`` is one of :data:`EXPERIMENTS`; ``--exp all`` runs them all one after another.
Results go to ``~/maze_runs/<exp>/`` (config.json, results.json, model.pt).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .data import make_dataset
from .model import LoopedMazeModel, MazeModelConfig


@dataclass
class TrainConfig:
    train_n: int = 5  # cells per side in training, grid side 2n+1 = 11
    train_size: int = 100_000
    steps: int = 6000
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_steps: int = 300
    grad_clip: float = 1.0
    # random number of loops per step, uniform in min_train_loops..max_train_loops; None: always cfg.num_loops
    min_train_loops: int = 1
    max_train_loops: int | None = None
    num_backprop: int | None = None  # gradients only through the last this many loops
    eval_ns: Sequence[int] = (5, 7, 9, 12)
    eval_loops: Sequence[int] = (1, 2, 3, 4, 6, 8, 12, 16)
    eval_size: int = 500
    # padding test: the eval mazes of the training size in the center of a grid of walls of this side
    pad_side: int | None = None
    seed: int = 0


# All have 1 prelude + 1 coda block and 8 shared-block applications in training (on average for rnd), so the same
# compute. "deep" has 10 distinct blocks, the looped ones 4.
EXPERIMENTS: Dict[str, tuple] = {
    "deep": (MazeModelConfig(num_shared=8, num_loops=1, injection=False), TrainConfig(eval_loops=(1,))),
    "loop": (MazeModelConfig(num_shared=2, num_loops=4, injection=False), TrainConfig()),
    "loop-inj": (MazeModelConfig(num_shared=2, num_loops=4, injection=True), TrainConfig()),
    "loop-inj-rnd": (
        MazeModelConfig(num_shared=2, num_loops=4, injection=True),
        TrainConfig(max_train_loops=7, num_backprop=4),
    ),
}

# The three randomizations, each alone on top of loop-inj, trained longer (12k steps) than above, with loop-inj
# itself at 12k steps as reference.
_inj = MazeModelConfig(num_shared=2, num_loops=4, injection=True)
EXPERIMENTS.update(
    {
        "inj-12k": (_inj, TrainConfig(steps=12_000)),
        "inj-rndk-12k": (_inj, TrainConfig(steps=12_000, max_train_loops=7, num_backprop=4)),
        "inj-wnoise-12k": (MazeModelConfig(**{**_inj.to_dict(), "weight_noise": 0.05}), TrainConfig(steps=12_000)),
        "inj-snoise-12k": (MazeModelConfig(**{**_inj.to_dict(), "state_noise": 0.5}), TrainConfig(steps=12_000)),
    }
)

# Fixes for the three findings of the diagnostics (experiment_notes/taha.md), each on top of loop-inj, 6k steps:
# state_norm against the growing state norm, random k only in a solvable range, local attention for size invariance.
# Local attention radius 3 with 2 shared blocks: ~6 positions per loop; dead-end filling needs up to 40 local steps
# on side 11, up to 206 on side 25, so 10 loops in training and up to 128 in eval.
_long_loops = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
_inj_norm = MazeModelConfig(**{**_inj.to_dict(), "state_norm": True})
EXPERIMENTS.update(
    {
        "inj-norm": (_inj_norm, TrainConfig(eval_loops=_long_loops, pad_side=25)),
        "inj-norm-rndk": (
            _inj_norm,
            TrainConfig(min_train_loops=4, max_train_loops=10, num_backprop=4, eval_loops=_long_loops, pad_side=25),
        ),
        "local-norm": (
            MazeModelConfig(**{**_inj_norm.to_dict(), "att_radius": 3, "num_loops": 10}),
            TrainConfig(eval_loops=(2, 4, 6, 8, 10, 12, 16, 24, 32, 48, 64, 96, 128), pad_side=25),
        ),
    }
)

GROUPS = {
    "all": ["deep", "loop", "loop-inj", "loop-inj-rnd"],
    "rand": ["inj-12k", "inj-rndk-12k", "inj-wnoise-12k", "inj-snoise-12k"],
    "fix": ["inj-norm", "inj-norm-rndk", "local-norm"],
}


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Linear warmup, then cosine decay to 0."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(
    model: LoopedMazeModel, grids: torch.Tensor, targets: torch.Tensor, loops: Sequence[int]
) -> Dict[str, Dict[str, float]]:
    """
    For every number of loops k in ``loops`` (one pass, decoded after each k):
    exact match (all positions of the grid right) and path recall (fraction of path positions predicted as path).
    """
    model.eval()
    side = grids.shape[1]
    batch_size = max(8, 64 * 121 // (side * side))
    exact = {k: 0 for k in loops}
    path_hit = {k: 0 for k in loops}
    path_total = (targets == 1).sum().item()
    for i in range(0, len(grids), batch_size):
        g, t = grids[i : i + batch_size], targets[i : i + batch_size]
        for k, logits in model(g, decode_at=loops).items():
            pred = logits.argmax(-1)
            exact[k] += (pred == t).flatten(1).all(1).sum().item()
            path_hit[k] += ((pred == 1) & (t == 1)).sum().item()
    model.train()
    return {str(k): {"exact": exact[k] / len(grids), "path_recall": path_hit[k] / path_total} for k in loops}


def pad_to(grids: torch.Tensor, targets: torch.Tensor, side: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Mazes in the center of a larger grid of walls (WALL = 0), targets 0 outside."""
    n, s, _ = grids.shape
    o = (side - s) // 2
    g = torch.zeros((n, side, side), dtype=grids.dtype, device=grids.device)
    t = torch.zeros((n, side, side), dtype=targets.dtype, device=targets.device)
    g[:, o : o + s, o : o + s] = grids
    t[:, o : o + s, o : o + s] = targets
    return g, t


def run(name: str, model_cfg: MazeModelConfig, cfg: TrainConfig, *, device: str, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    print(f"[{name}] generating {cfg.train_size} training mazes, n={cfg.train_n} ...", flush=True)
    train_grids, train_targets = (torch.from_numpy(a).to(device) for a in make_dataset(cfg.train_size, cfg.train_n, cfg.seed))
    eval_sets = {
        n: tuple(torch.from_numpy(a).to(device) for a in make_dataset(cfg.eval_size, n, seed=10_000 + n))
        for n in cfg.eval_ns
    }

    model = LoopedMazeModel(model_cfg).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"[{name}] {num_params / 1e6:.2f}M params, device {device}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    start = time.time()
    for step in range(cfg.steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, cfg)
        idx = torch.from_numpy(rng.integers(0, cfg.train_size, cfg.batch_size)).to(device)
        grids, targets = train_grids[idx], train_targets[idx]
        if cfg.max_train_loops:
            num_loops = int(rng.integers(cfg.min_train_loops, cfg.max_train_loops + 1))
        else:
            num_loops = model_cfg.num_loops
        num_backprop = min(cfg.num_backprop, num_loops) if cfg.num_backprop else None
        logits = model(grids, num_loops=num_loops, num_backprop=num_backprop)
        loss = F.cross_entropy(logits.reshape(-1, 2), targets.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        if step % 500 == 0 or step == cfg.steps - 1:
            acc = (logits.argmax(-1) == targets).flatten(1).all(1).float().mean().item()
            print(
                f"[{name}] step {step:5d}  loss {loss.item():.4f}  batch exact {acc:.3f}  "
                f"loops {num_loops}  {time.time() - start:.0f}s",
                flush=True,
            )

    results: Dict[str, Dict[str, dict]] = {}
    for n, (grids, targets) in eval_sets.items():
        results[str(n)] = evaluate(model, grids, targets, cfg.eval_loops)
    if cfg.pad_side:
        grids, targets = eval_sets[cfg.train_n] if cfg.train_n in eval_sets else next(iter(eval_sets.values()))
        results[f"pad{cfg.pad_side}"] = evaluate(model, *pad_to(grids, targets, cfg.pad_side), cfg.eval_loops)
    summary = {
        "name": name,
        "num_params": num_params,
        "train_seconds": time.time() - start,
        "model": model_cfg.to_dict(),
        "train": {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(cfg).items()},
        "results": results,
    }
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(summary, f, indent=2)
    torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))
    print_table(summary)
    return summary


def print_table(summary: dict):
    """Exact-match accuracy, rows: maze size (cells per side, grid side), columns: number of loops."""
    results = summary["results"]
    loops = list(next(iter(results.values())).keys())
    print(f"\n[{summary['name']}] exact match, rows: n (grid side), cols: loops")
    print("n (side)  " + "".join(f"{k:>7}" for k in loops))
    for n, by_loops in results.items():
        label = f"{n:>2} ({2 * int(n) + 1:>2})" if n.isdigit() else f"{n:>7}"  # pad<side>: padding test
        print(f"{label}   " + "".join(f"{by_loops[k]['exact']:7.3f}" for k in loops))
    print(flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True, help=f"comma-separated, from {list(EXPERIMENTS)} or {list(GROUPS)}")
    parser.add_argument("--steps", type=int, help="override number of training steps")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--out", default=os.path.expanduser("~/maze_runs"))
    args = parser.parse_args()

    names = [name for part in args.exp.split(",") for name in GROUPS.get(part, [part])]
    for name in names:
        model_cfg, cfg = EXPERIMENTS[name]
        if args.steps:
            cfg = TrainConfig(**{**asdict(cfg), "steps": args.steps})
        run(name, model_cfg, cfg, device=args.device, out_dir=os.path.join(args.out, name))


if __name__ == "__main__":
    main()
