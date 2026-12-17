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
  Optionally also in confidence order (``mdm_conf_steps``).
- The looped model trained with the forward process of MDM (``mode="loopdiff"``, Albert's idea): the input canvas
  masked as for MDM, several loops, cross-entropy on the masked positions. Looped models can also be evaluated with
  the generation with hard decisions (``gen_eval``, ``model.generate``).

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
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .data import (
    KS,
    MASK,
    MAX_SUBGOALS,
    MAZE_CELLS,
    decode_path,
    diameter,
    encode,
    get_maze,
    is_success,
    make_example_groups,
    make_examples,
    through_subgoals,
)
from .insert import ins_variant, insert_generate, insertion_batch, subgoal_indices
from .model import LoopedSeqModel, SeqModelConfig, commit_step, remask_step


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
    # detours (``data.make_example_groups``): per pair the shortest path and up to this many - 1 longer paths, each
    # one training example; held out by pair, evaluated on one random path of each held-out pair
    paths_per_pair: int = 1
    max_path_len: Optional[int] = None  # canvas length; default: the diameter of the maze; longer paths are dropped
    mdm_eval_steps: Sequence[int] = ()  # MDM: if set, evaluate with argmax at these numbers of sampling steps
    # MDM: also with argmax in confidence order at these numbers of steps (the schedule of ``model.commit_step``)
    mdm_conf_steps: Sequence[int] = ()
    # looped: also the generation with hard decisions (``model.generate``): "cold<l>-<S>" (every step a new pass of
    # l loops), "warm<l>-<S>" (one continuous loop, l loops per step), S steps; "r" after l: random positions
    # instead of the most confident ones (e.g. "cold4r-8")
    gen_eval: Sequence[str] = ()
    # "looped"; "mdm"; "loopdiff": the looped model trained as masked diffusion (the canvas masked as in MDM,
    # cross-entropy on the masked positions; Albert's looped Transformer with the forward process of a diffusion LM);
    # "insert": generation by insertion (``insert.py``), evaluated with the variants "ins-<S>" in ``gen_eval``
    mode: str = "looped"
    # the training target of an example is the shortest way through its subgoals (``data.through_subgoals``), not its
    # path: with detours the target is then unique again (a diagnostic, the held-out pairs are unchanged)
    canonical_targets: bool = False
    # cells per side of the maze (41x41 grid: 20); it fixes the token ids at import (``data.MAZE_CELLS``, environment
    # FLEXMAZE_CELLS), so ``main`` runs an experiment with another size in a new process
    maze_cells: int = 20
    # fixed training time (the budget protocol of the ASR report): train for this many seconds of wall-clock time,
    # the learning rate schedule (warm-up, cosine) stretched over the time instead of the steps; ``steps`` is then
    # only an upper bound, the steps done are in the summary
    budget_seconds: Optional[float] = None
    insert_middle_prob: float = 0.5  # insert: share of training states from perfect generation (``insertion_state``)
    mdm_t_min: float = 0.02
    mdm_steps: int = 256  # sampling steps, as in the paper
    eval_loops: Sequence[int] = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
    seed: int = 0


_xy_reg = dict(structured_emb=True, dropout=0.1)
_reg = dict(lr=5e-4, ema_decay=0.999)
# generation with hard decisions: cold4 = a step costs as one MDM step (1 + 2 x 4 + 1 = 10 block applications),
# warm1 = 4 block applications per step (prelude, 2 shared, coda)
_GEN_EVAL = ("cold4-2", "cold4-4", "cold4-8", "cold4-16", "cold4-32", "cold4r-8", "cold4r-32",
             "warm1-4", "warm1-8", "warm1-16", "warm1-32", "warm1-64")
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
    # D (Albert, Slack 2026-11-22): B trained with the forward process of masked diffusion (the canvas partly given),
    # several loops per step; evaluated from the empty canvas (loops) and with hard decisions (gen_eval)
    "flex-loopdiff-xy-reg-sc-rndk": (
        SeqModelConfig(**_xy_reg, self_cond=True),
        TrainConfig(**_reg, mode="loopdiff", aux_weight=0.2, min_train_loops=2, max_train_loops=12, num_backprop=4,
                    eval_loops=(1, 2, 3, 4, 6, 8, 12, 16, 32, 64), gen_eval=_GEN_EVAL),
    ),
}
GROUPS = {"improve": ["flex-loop-xy-reg", "flex-loop-xy-reg-sc", "flex-mdm-xy-reg"]}

# Small 2x2 pilot for the masked-training D variant:
# random loops 2..12 vs. fixed 4 loops, and intermediate self-conditioning loss 0.2 vs. 0.0.
for _seed in (0, 1):
    EXPERIMENTS[f"flex-loopdiff-pilot-rnd-aux-s{_seed}"] = (
        SeqModelConfig(**_xy_reg, self_cond=True),
        TrainConfig(
            **_reg, mode="loopdiff", aux_weight=0.2, min_train_loops=2, max_train_loops=12, num_backprop=4,
            steps=10_000, seed=_seed, dedup_val=True,
            eval_loops=(1, 2, 3, 4, 6, 8, 12, 16, 32, 64), gen_eval=_GEN_EVAL,
        ),
    )
    EXPERIMENTS[f"flex-loopdiff-pilot-fixed-aux-s{_seed}"] = (
        SeqModelConfig(**_xy_reg, self_cond=True),
        TrainConfig(
            **_reg, mode="loopdiff", aux_weight=0.2, num_backprop=4, steps=10_000, seed=_seed,
            dedup_val=True,
            eval_loops=(1, 2, 3, 4, 6, 8, 12, 16, 32, 64), gen_eval=_GEN_EVAL,
        ),
    )
    EXPERIMENTS[f"flex-loopdiff-pilot-rnd-noaux-s{_seed}"] = (
        SeqModelConfig(**_xy_reg, self_cond=True),
        TrainConfig(
            **_reg, mode="loopdiff", aux_weight=0.0, min_train_loops=2, max_train_loops=12, num_backprop=4,
            steps=10_000, seed=_seed,
            dedup_val=True,
            eval_loops=(1, 2, 3, 4, 6, 8, 12, 16, 32, 64), gen_eval=_GEN_EVAL,
        ),
    )
    EXPERIMENTS[f"flex-loopdiff-pilot-fixed-noaux-s{_seed}"] = (
        SeqModelConfig(**_xy_reg, self_cond=True),
        TrainConfig(
            **_reg, mode="loopdiff", aux_weight=0.0, num_backprop=4, steps=10_000, seed=_seed,
            dedup_val=True,
            eval_loops=(1, 2, 3, 4, 6, 8, 12, 16, 32, 64), gen_eval=_GEN_EVAL,
        ),
    )
GROUPS["loopdiff-pilot"] = [
    f"flex-loopdiff-pilot-rnd-aux-s{_seed}" for _seed in (0, 1)
] + [
    f"flex-loopdiff-pilot-fixed-aux-s{_seed}" for _seed in (0, 1)
] + [
    f"flex-loopdiff-pilot-rnd-noaux-s{_seed}" for _seed in (0, 1)
] + [
    f"flex-loopdiff-pilot-fixed-noaux-s{_seed}" for _seed in (0, 1)
]

# Repetitions with clean held-out pairs: A (no self-conditioning), the looped model with self-conditioning and random
# loops, and MDM (evaluated over the number of sampling steps), 3 seeds each ("final", ordered by seed), and the
# looped model and MDM with twice the training steps ("long").
_MDM_EVAL_STEPS = (1, 2, 4, 8, 16, 32, 64, 256)
_FINAL_BASES = ["flex-loop-xy-reg", "flex-loop-xy-reg-sc-rndk", "flex-mdm-xy-reg"]


def _clean(base: str, **overrides):
    model_cfg, cfg = EXPERIMENTS[base]
    mdm = dict(mdm_eval_steps=_MDM_EVAL_STEPS) if cfg.mode == "mdm" else {}
    return model_cfg, replace(cfg, **{"dedup_val": True, **mdm, **overrides})


for _seed in range(3):
    for _base in _FINAL_BASES:
        EXPERIMENTS[f"{_base}-dd-s{_seed}"] = _clean(_base, seed=_seed)
for _base in _FINAL_BASES[1:]:
    EXPERIMENTS[f"{_base}-dd-40k"] = _clean(_base, steps=40_000)
GROUPS["final"] = [f"{b}-dd-s{s}" for s in range(3) for b in _FINAL_BASES]
GROUPS["long"] = [f"{b}-dd-40k" for b in _FINAL_BASES[1:]]

# Detours as in the paper (xlm-core's reconstruction, see ``data.make_example_groups``): up to 10 paths per pair,
# canvas of 128 (99.5% of the paths fit, the longer ones are dropped); the looped model B and MDM
_DETOURS = dict(paths_per_pair=10, max_path_len=128)
for _base in _FINAL_BASES[1:]:
    EXPERIMENTS[f"{_base}-det-s0"] = _clean(_base, seed=0, **_DETOURS)
GROUPS["detours"] = [f"{b}-det-s0" for b in _FINAL_BASES[1:]]

# D (Albert's idea), as "final" (3 seeds, clean held-out pairs) and with detours
_D = "flex-loopdiff-xy-reg-sc-rndk"
for _seed in range(3):
    EXPERIMENTS[f"{_D}-dd-s{_seed}"] = _clean(_D, seed=_seed)
EXPERIMENTS[f"{_D}-det-s0"] = _clean(_D, seed=0, **_DETOURS)
GROUPS["albert"] = [f"{_D}-dd-s{s}" for s in range(3)] + [f"{_D}-det-s0"]

# After the first D runs (2026-11-30): D with 40k steps (as "long"), D and MDM with detours for seeds 1-2; the
# continuous loop also in random order (warm1r) and with 128 steps (with detours warm1 still improved at 64)
_GEN_EVAL_2 = _GEN_EVAL + ("warm1r-8", "warm1r-32", "warm1r-64", "warm1-128", "warm1r-128")
EXPERIMENTS[f"{_D}-dd-40k"] = _clean(_D, steps=40_000, gen_eval=_GEN_EVAL_2)
for _seed in (1, 2):
    EXPERIMENTS[f"{_D}-det-s{_seed}"] = _clean(_D, seed=_seed, gen_eval=_GEN_EVAL_2, **_DETOURS)
    EXPERIMENTS[f"flex-mdm-xy-reg-det-s{_seed}"] = _clean("flex-mdm-xy-reg", seed=_seed, **_DETOURS)
GROUPS["albert2"] = [f"{_D}-dd-40k"] + [f"{b}-det-s{s}" for s in (1, 2) for b in (_D, "flex-mdm-xy-reg")]

# After the decoding tests of 2026-12-12 (Albert's re-noising, ``remask="rn"``, helps D and MDM): D with a fixed
# number of 4 loops in training (a training step costs about as much as MDM's: does D need the random loops?), and
# 40k steps for seeds 1-2 of D and MDM (seed 0: "long"). Evaluated also with re-noising at the cost of an MDM step
# (cold4rn: 10 block applications per step); MDM's re-noising variants ("confrn-<S>") by ``analyze``.
_RN_EVAL = ("warm1-8", "warm1-32", "warm1-64", "cold4r-32", "cold4rn-8", "cold4rn-16", "cold4rn-32")
_D_FIXED = "flex-loopdiff-xy-reg-sc"
EXPERIMENTS[_D_FIXED] = (
    SeqModelConfig(**_xy_reg, self_cond=True),
    TrainConfig(**_reg, mode="loopdiff", aux_weight=0.2, num_backprop=4, eval_loops=(1, 2, 3, 4, 6, 8, 16, 64),
                gen_eval=_RN_EVAL),
)
for _seed in range(3):
    EXPERIMENTS[f"{_D_FIXED}-dd-s{_seed}"] = _clean(_D_FIXED, seed=_seed)
for _seed in (1, 2):
    EXPERIMENTS[f"{_D}-dd-40k-s{_seed}"] = _clean(_D, steps=40_000, seed=_seed, gen_eval=_GEN_EVAL_2 + _RN_EVAL[4:])
    EXPERIMENTS[f"flex-mdm-xy-reg-dd-40k-s{_seed}"] = _clean("flex-mdm-xy-reg", steps=40_000, seed=_seed)
GROUPS["fixed"] = [f"{_D_FIXED}-dd-s{s}" for s in range(3)]
GROUPS["long2"] = [f"{b}-dd-40k-s{s}" for s in (1, 2) for b in (_D, "flex-mdm-xy-reg")]

# The detours (2026-12-12). (1) Diagnostic: the training target is the shortest way through the subgoals, so unique
# again; if the detour failures (jumps, skipped subgoals) disappear, they come from the several valid paths per
# input. (3) Generation by insertion (``insert.py``), no fixed canvas positions: the looped model (B's loop, fixed 4
# loops, 10 block applications per step) and the same compute without looping (10 distinct blocks, as MDM).
_INS_EVAL = ("ins-8", "ins-12", "ins-16")
EXPERIMENTS["flex-insert-loop"] = (
    SeqModelConfig(**_xy_reg, self_cond=True),
    TrainConfig(**_reg, mode="insert", aux_weight=0.2, num_backprop=4, gen_eval=_INS_EVAL),
)
EXPERIMENTS["flex-insert-deep"] = (
    SeqModelConfig(**_xy_reg, num_shared=8, num_loops=1, injection=False, state_norm=False),
    TrainConfig(**_reg, mode="insert", gen_eval=_INS_EVAL),
)
for _seed in range(3):
    for _base in ("flex-insert-loop", "flex-insert-deep"):
        EXPERIMENTS[f"{_base}-dd-s{_seed}"] = _clean(_base, seed=_seed)
        EXPERIMENTS[f"{_base}-det-s{_seed}"] = _clean(_base, seed=_seed, **_DETOURS)
    EXPERIMENTS[f"{_D}-det-canon-s{_seed}"] = _clean(
        _D, seed=_seed, canonical_targets=True, **_DETOURS,
        gen_eval=("warm1-32", "warm1-64", "warm1-128", "cold4r-32", "cold4rn-32", "cold4rn-64"))
    EXPERIMENTS[f"flex-mdm-xy-reg-det-canon-s{_seed}"] = _clean("flex-mdm-xy-reg", seed=_seed, canonical_targets=True,
                                                                **_DETOURS)
GROUPS["insert"] = [f"flex-insert-{m}-{d}-s0" for d in ("det", "dd") for m in ("loop", "deep")]
GROUPS["canon"] = [f"{_D}-det-canon-s0", "flex-mdm-xy-reg-det-canon-s0"]

# A larger maze (not in the paper): 61x61 grid, 30 cells per side (2465 valid cells instead of 1092). Longest shortest
# path 117 instead of 79 cells; with detours 99.5% of the paths have at most 179 cells (41x41: 125), so canvas 192.
# Seeds 0-1, otherwise as the runs on the 41x41 maze (D with random loops, MDM, looped insertion model).
_BIG = dict(maze_cells=30)
_BIG_DET = dict(maze_cells=30, paths_per_pair=10, max_path_len=192)
_BIG_D = dict(eval_loops=(4, 16, 64), gen_eval=("warm1-32", "warm1-64", "warm1-128", "cold4r-32", "cold4rn-32",
                                                "cold4rn-64"))
_BIG_MDM = dict(mdm_eval_steps=(1, 8, 32, 256), gen_eval=("confrn-32", "confrn-64"))
for _seed in range(2):
    for _data, _o in (("dd", _BIG), ("det", _BIG_DET)):
        EXPERIMENTS[f"{_D}-m30-{_data}-s{_seed}"] = _clean(_D, seed=_seed, **_BIG_D, **_o)
        EXPERIMENTS[f"flex-mdm-xy-reg-m30-{_data}-s{_seed}"] = _clean("flex-mdm-xy-reg", seed=_seed, **_BIG_MDM, **_o)
        EXPERIMENTS[f"flex-insert-loop-m30-{_data}-s{_seed}"] = _clean("flex-insert-loop", seed=_seed, **_o)
GROUPS["big"] = [f"{b}-m30-{d}-s{s}" for d in ("det", "dd") for s in range(2)
                 for b in (_D, "flex-mdm-xy-reg", "flex-insert-loop")]

# The final test (2026-12-16), with the protocol of the ASR report: every model gets the same fixed training time on
# the same GPU (one after the other), the learning rate schedule stretched over it; every model is trained once, all
# with the same data (seed 3: held-out pairs that no earlier decision has seen); the held-out pairs are split into a
# dev and a test half (``evaluate``). Looped models against the models without a loop: D (random loops) and D with
# fixed 4 loops against MDM without detours; the looped insertion model against the deep one with detours.
BUDGET_HOURS = 2.5
_BUDGET = dict(seed=3, steps=10**9, budget_seconds=BUDGET_HOURS * 3600)
_BUDGET_D_EVAL = dict(eval_loops=(4, 16, 64), gen_eval=("warm1-32", "warm1-128", "cold4rn-8", "cold4rn-16",
                                                        "cold4rn-32"))
GROUPS["budget"] = [f"{_D}-dd-budget", "flex-mdm-xy-reg-dd-budget", "flex-insert-loop-det-budget",
                    "flex-insert-deep-det-budget", f"{_D_FIXED}-dd-budget"]
EXPERIMENTS[f"{_D}-dd-budget"] = _clean(_D, **_BUDGET, **_BUDGET_D_EVAL)
EXPERIMENTS[f"{_D_FIXED}-dd-budget"] = _clean(_D_FIXED, **_BUDGET, **_BUDGET_D_EVAL)
EXPERIMENTS["flex-mdm-xy-reg-dd-budget"] = _clean("flex-mdm-xy-reg", **_BUDGET, mdm_eval_steps=(1, 32, 256),
                                                  gen_eval=("confrn-8", "confrn-16", "confrn-32"))
for _base in ("flex-insert-loop", "flex-insert-deep"):
    EXPERIMENTS[f"{_base}-det-budget"] = _clean(_base, **_BUDGET, **_DETOURS, gen_eval=("ins-8", "ins-16"))


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def lr_at(step: int, cfg: TrainConfig, progress: Optional[float] = None) -> float:
    """
    :param progress: the share of the cosine part (after the warm-up) that is done; default from the steps, in a run
        with ``budget_seconds`` from the time (``run``)
    """
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    if progress is None:
        progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def _sync(device: str):
    """wait for the queued GPU work (timing)"""
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def start_goal(subgoals) -> frozenset:
    """The unordered pair of start and goal cell."""
    return frozenset((tuple(subgoals[0]), tuple(subgoals[-1])))


def build_data(cfg: TrainConfig):
    """:return: maze, canvas length, train (inputs, targets), val examples per K (list of (subgoals, path))"""
    assert cfg.maze_cells == MAZE_CELLS, f"maze with {cfg.maze_cells} cells per side: set FLEXMAZE_CELLS={cfg.maze_cells}"
    grid = get_maze()
    longest_shortest = diameter(grid)
    canvas_len = cfg.max_path_len or longest_shortest
    assert canvas_len >= longest_shortest, "the canvas must fit every shortest path"
    train, val = {}, {}
    for k in KS:
        if cfg.paths_per_pair > 1:
            groups = make_example_groups(grid, k, cfg.pairs_per_k, seed=cfg.seed * 1000 + k,
                                         paths_per_pair=cfg.paths_per_pair, max_len=canvas_len)
            num_val = int(round(cfg.val_frac * len(groups)))
            pick = np.random.default_rng(cfg.seed * 1000 + k)  # the evaluated path of each held-out pair
            train[k] = [ex for group in groups[:-num_val] for ex in group]
            val[k] = [group[pick.integers(len(group))] for group in groups[-num_val:]]
            continue
        examples = make_examples(grid, k, cfg.pairs_per_k, seed=cfg.seed * 1000 + k)
        num_val = int(round(cfg.val_frac * len(examples)))
        train[k], val[k] = examples[:-num_val], examples[-num_val:]
    held_out = {start_goal(s) for k in KS for s, _ in val[k]} if cfg.dedup_val else set()
    train_inp, train_tgt = [], []
    bfs_cache = {}
    for k in KS:
        for subgoals, path in train[k]:
            if start_goal(subgoals) in held_out:
                continue
            if cfg.canonical_targets:
                path = through_subgoals(grid, subgoals, bfs_cache)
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


@torch.no_grad()
def mdm_sample_confident(model, inp: torch.Tensor, canvas_len: int, steps: int, remask: Optional[str] = None,
                         pad_last: bool = False, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """
    MDM with argmax in confidence order: in every step, the most confident masked positions get their argmax token,
    the same number per step (``model.commit_step``, as the looped generation with hard decisions). ``remask`` and
    ``pad_last`` as in ``model.generate``.

    :return: canvas tokens [B, canvas_len]
    """
    x = inp.clone()
    x[:, -canvas_len:] = MASK
    kept = torch.zeros(x.shape[0], canvas_len, device=x.device)
    for i in range(steps):
        if remask:
            canvas, kept = remask_step(x[:, -canvas_len:], kept, model(x), i, steps, remask, pad_last, generator)
        else:
            canvas = commit_step(x[:, -canvas_len:], model(x), steps - i, confidence=True, pad_last=pad_last)
        x = torch.cat([x[:, :-canvas_len], canvas], dim=1)
    return x[:, -canvas_len:]


def _decide_opts(flags: str) -> dict:
    """The options ``remask`` and ``pad_last`` from the flags of a variant name: "mp", "rn", "pl" (e.g. "mppl")."""
    opts = {}
    for f in re.findall(r"mp|rn|pl", flags):
        if f == "pl":
            opts["pad_last"] = True
        else:
            opts["remask"] = f
    return opts


def mdm_conf_variant(variant: str) -> dict:
    """The options of ``mdm_sample_confident`` for a variant "conf<flags>-<S>", e.g. "conf-8", "confmppl-32"."""
    m = re.fullmatch(r"conf((?:mp|rn|pl)*)-(\d+)", variant)
    assert m, f"unknown MDM confidence variant {variant!r}"
    return dict(steps=int(m.group(2)), **_decide_opts(m.group(1)))


def _mdm_variant(variant: str, cfg: TrainConfig) -> tuple:
    """:return: (sampling steps, greedy) of an MDM eval variant: "sample", "argmax" (cfg.mdm_steps) or "argmax-<n>\""""
    if variant.startswith("argmax-"):
        return int(variant.split("-")[1]), True
    return cfg.mdm_steps, variant == "argmax"


def gen_variant(variant: str) -> dict:
    """
    The options of ``model.generate`` for a variant of ``TrainConfig.gen_eval``, e.g. "cold4-8", "warm1r-16". Flags
    after the number of loops: "r" random positions; "mp" / "rn" decisions taken back (``remask``), "pl" PAD last
    (``pad_last``), e.g. "warm1mp-32", "warm1mppl-32".
    """
    m = re.fullmatch(r"(cold|warm)(\d+)(r?)((?:mp|rn|pl)*)-(\d+)", variant)
    assert m, f"unknown generation variant {variant!r}"
    return dict(warm=m.group(1) == "warm", loops_per_step=int(m.group(2)), confidence=not m.group(3),
                steps=int(m.group(5)), **_decide_opts(m.group(4)))


def eval_variants(cfg: TrainConfig) -> List[str]:
    if cfg.mode == "mdm":
        variants = [f"argmax-{n}" for n in cfg.mdm_eval_steps] or ["sample", "argmax"]
        return variants + [f"conf-{n}" for n in cfg.mdm_conf_steps] + list(cfg.gen_eval)  # gen_eval: conf<flags>-<S>
    if cfg.mode == "insert":
        return list(cfg.gen_eval)
    return [str(k) for k in cfg.eval_loops] + list(cfg.gen_eval)


@torch.no_grad()
def predict(model, examples, canvas_len: int, cfg: TrainConfig, device: str,
            variants: Optional[Sequence[str]] = None) -> Dict[str, List[list]]:
    """
    :param variants: default ``eval_variants(cfg)``: for looped models numbers of loops (from the empty canvas) or
        ``gen_eval`` variants, for MDM "sample", "argmax", "argmax-<n>", "conf-<n>"
    :return: {variant: the predicted path of every example}
    """
    model.eval()
    variants = list(variants or eval_variants(cfg))
    out = {v: [] for v in variants}
    generator = torch.Generator().manual_seed(1234)
    batch_size = 750 if cfg.mode == "mdm" else 128
    for i in range(0, len(examples), batch_size):
        batch = examples[i : i + batch_size]
        inp = torch.from_numpy(np.stack([encode(s, p, canvas_len)[0] for s, p in batch])).to(device)
        preds = {}
        if cfg.mode == "mdm":
            for v in variants:
                if v.startswith("conf"):
                    preds[v] = mdm_sample_confident(model, inp, canvas_len, **mdm_conf_variant(v),
                                                    generator=generator)
                else:
                    preds[v] = mdm_sample(model, inp, canvas_len, *_mdm_variant(v, cfg), generator)
        elif cfg.mode == "insert":
            for v in variants:
                preds[v] = insert_generate(model, inp, **ins_variant(v))
        else:
            loops = [int(v) for v in variants if v.isdigit()]
            if loops:
                preds.update({str(k): logits.argmax(-1) for k, logits in model(inp, decode_at=loops).items()})
            for v in variants:
                if not v.isdigit():
                    preds[v] = model.generate(inp, **gen_variant(v), generator=generator)
        for v in variants:
            out[v].extend(decode_path(tokens) for tokens in preds[v].cpu().numpy())
    model.train()
    return out


@torch.no_grad()
def evaluate(model, grid, examples, canvas_len: int, cfg: TrainConfig, device: str) -> Dict[str, dict]:
    """
    :return: {variant: {"success": ..., "bfs_path": ..., "success_dev": ..., "success_test": ...}}, variants:
        ``eval_variants(cfg)``; "bfs_path": the share of exactly the target path of the example (with detours: the
        one evaluated path); dev / test: the held-out examples at even / odd positions (their order is random), as
        the dev and test sets of the ASR report (two halves, ``num_dev`` and ``num_test`` examples)
    """
    paths = predict(model, examples, canvas_len, cfg, device)
    out = {}
    for v, ps in paths.items():
        ok = [bool(is_success(grid, s, p)) for (s, _), p in zip(examples, ps)]
        out[v] = {"success": sum(ok) / len(ok),
                  "bfs_path": sum(p == list(path) for (_, path), p in zip(examples, ps)) / len(examples),
                  "success_dev": sum(ok[0::2]) / max(1, len(ok[0::2])),
                  "success_test": sum(ok[1::2]) / max(1, len(ok[1::2])),
                  "num_dev": len(ok[0::2]), "num_test": len(ok[1::2])}
    return out


def run(name: str, model_cfg: SeqModelConfig, cfg: TrainConfig, *, device: str, out_dir: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    loop_rng = np.random.default_rng(cfg.seed + 1)  # separate, so the batches are the same as without random loops
    t0 = time.time()
    grid, canvas_len, (inp, tgt), val = build_data(cfg)
    print(f"[{name}] {len(inp)} training examples, canvas {canvas_len}, data {time.time() - t0:.0f}s", flush=True)
    if cfg.mode == "insert":  # the partial paths are made on the CPU
        tgt_np, (sub_idx, lens) = tgt, subgoal_indices(inp, tgt)
        ins_rng = np.random.default_rng(cfg.seed + 2)
    inp, tgt = torch.from_numpy(inp).to(device), torch.from_numpy(tgt).to(device)

    model = LoopedSeqModel(model_cfg, canvas_len).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"[{name}] {num_params / 1e6:.2f}M params, device {device}, mode {cfg.mode}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    ema = EMA(model, cfg.ema_decay) if cfg.ema_decay else None

    # the training clock: monotonic, on macOS mach_absolute_time, which stops while the computer sleeps (lid closed),
    # so a sleep does not count as training time of a run with budget_seconds
    start = time.monotonic()
    steps_done, warm_end = 0, None  # warm_end: budget runs, the time at the end of the warm-up
    for step in range(cfg.steps):
        progress = None
        if cfg.budget_seconds:
            elapsed = time.monotonic() - start
            if elapsed >= cfg.budget_seconds:
                break
            if step == cfg.warmup_steps:
                warm_end = elapsed
            if warm_end is not None:
                progress = (elapsed - warm_end) / max(1e-9, cfg.budget_seconds - warm_end)
        for group in opt.param_groups:
            group["lr"] = lr_at(step, cfg, progress)
        rows = rng.integers(0, len(inp), cfg.batch_size)
        idx = torch.from_numpy(rows).to(device)
        x, y = inp[idx], tgt[idx]
        if cfg.mode == "insert":
            canvas, target, gaps = insertion_batch(tgt_np, lens, sub_idx, rows, ins_rng, cfg.insert_middle_prob)
            x[:, -canvas_len:] = torch.from_numpy(canvas).to(device)
            y, mask = torch.from_numpy(target).to(device), torch.from_numpy(gaps).to(device)
            k = int(loop_rng.integers(cfg.min_train_loops, cfg.max_train_loops + 1)) if cfg.max_train_loops else None
            logits, intermediate = model(x, num_loops=k, num_backprop=cfg.num_backprop, return_intermediate=True)
            loss = F.cross_entropy(logits[mask], y[mask])
            if cfg.aux_weight and intermediate:
                aux = sum(F.cross_entropy(lg[mask], y[mask]) for lg in intermediate)
                loss = loss + cfg.aux_weight * aux / len(intermediate)
            acc_on = mask
        elif cfg.mode == "mdm":
            t = cfg.mdm_t_min + (1 - cfg.mdm_t_min) * torch.rand(len(idx), device=device)
            x, mask = mdm_mask(x, y, t)
            logits = model(x)
            loss = F.cross_entropy(logits[mask], y[mask])
            acc_on = mask
        elif cfg.mode == "loopdiff":
            # Albert's idea: the input as in masked diffusion (the canvas partly given), several loops as B
            k = int(loop_rng.integers(cfg.min_train_loops, cfg.max_train_loops + 1)) if cfg.max_train_loops else None
            t = cfg.mdm_t_min + (1 - cfg.mdm_t_min) * torch.rand(len(idx), device=device)
            x, mask = mdm_mask(x, y, t)
            logits, intermediate = model(x, num_loops=k, num_backprop=cfg.num_backprop, return_intermediate=True)
            loss = F.cross_entropy(logits[mask], y[mask])
            if cfg.aux_weight and intermediate:
                aux = sum(F.cross_entropy(lg[mask], y[mask]) for lg in intermediate)
                loss = loss + cfg.aux_weight * aux / len(intermediate)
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
        steps_done = step + 1
        if step % 1000 == 0 or step == cfg.steps - 1:
            tok_acc = (logits.argmax(-1) == y)[acc_on].float().mean().item()
            print(f"[{name}] step {step:6d}  loss {loss.item():.4f}  token acc {tok_acc:.3f}  "
                  f"lr {lr_at(step, cfg, progress):.2e}  {time.monotonic() - start:.0f}s", flush=True)

    _sync(device)
    train_seconds = time.monotonic() - start
    print(f"[{name}] {steps_done} training steps in {train_seconds / 3600:.2f} h", flush=True)
    with ema.applied() if ema else contextlib.nullcontext():
        torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))  # before the evaluation, which can fail
        results = {str(k): evaluate(model, grid, val[k], canvas_len, cfg, device) for k in KS}
    summary = {
        "name": name,
        "num_params": num_params,
        "train_seconds": train_seconds,
        "steps_done": steps_done,
        "device": device,
        "eval_seconds": time.monotonic() - start - train_seconds,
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


# the two decoders of the final table (as greedy CTC and AED+CTC in the ASR report): one pass of 10 block applications
# and 32 steps with re-noising (320); the insertion model: at most 8 and 16 passes
_BUDGET_DECODERS = {"mdm": ("argmax-1", "confrn-32"), "loopdiff": ("4", "cold4rn-32"), "insert": ("ins-8", "ins-16")}


def budget_table(out: str, names: Sequence[str]) -> str:
    """
    The final test as markdown: per model the steps that fit into the training time, and four numbers as in the ASR
    report, two decoders x the dev and test halves of the held-out pairs (success in %, pooled over K); then every
    evaluated decoder per K (all held-out pairs).
    """
    head = ["| Model | Parameters | Steps | Training h | Decoders | First: dev / test | Second: dev / test |",
            "|---|---|---|---|---|---|---|"]
    per_k = ["| Model [decoding] | K=2 | K=7 | K=12 |", "|---|---|---|---|"]
    for name in names:
        path = os.path.join(out, name, "results.json")
        r = json.load(open(path)) if os.path.exists(path) else {}
        if "results" not in r:
            continue
        res, decoders = r["results"], _BUDGET_DECODERS[r["train"]["mode"]]

        def pooled(v, part):
            n = sum(res[k][v][f"num_{part}"] for k in res)
            return 100 * sum(res[k][v][f"success_{part}"] * res[k][v][f"num_{part}"] for k in res) / n

        cells = [f"{pooled(v, 'dev'):.1f} / {pooled(v, 'test'):.1f}" if v in res["2"] else "-" for v in decoders]
        head.append(f"| {name} | {r['num_params'] / 1e6:.2f}M | {r['steps_done']} | {r['train_seconds'] / 3600:.2f} "
                    f"| {' / '.join(decoders)} | {cells[0]} | {cells[1]} |")
        for v in res["2"]:
            per_k.append(f"| {name} [{v}] | " + " | ".join(f"{100 * res[k][v]['success']:.1f}" for k in res) + " |")
    return "\n".join(head + [""] + per_k)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", required=True, help=f"comma-separated, from {list(EXPERIMENTS)} or {list(GROUPS)}")
    parser.add_argument("--steps", type=int, help="override number of training steps")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--out", default=os.path.expanduser("~/maze_runs"))
    parser.add_argument("--budget-hours", type=float, help="override the fixed training time of budget runs")
    args = parser.parse_args()
    names = [n for part in args.exp.split(",") for n in GROUPS.get(part, [part])]
    for name in names:
        model_cfg, cfg = EXPERIMENTS[name]
        if cfg.budget_seconds:  # a run of the final test: skipped if done (so a restart continues with the rest)
            if args.budget_hours:
                cfg = replace(cfg, budget_seconds=args.budget_hours * 3600)
            if os.path.exists(os.path.join(args.out, name, "results.json")):
                print(f"[{name}] done before, skipped: {os.path.join(args.out, name)}", flush=True)
                continue
        if cfg.maze_cells != MAZE_CELLS:  # the maze size fixes the token ids at import: run it in a new process
            cmd = [sys.executable, "-m", f"{__package__}.train", "--exp", name, "--device", args.device, "--out", args.out]
            cmd += ["--steps", str(args.steps)] if args.steps else []
            subprocess.run(cmd, env={**os.environ, "FLEXMAZE_CELLS": str(cfg.maze_cells)}, check=True)
            continue
        if args.steps:
            cfg = TrainConfig(**{**asdict(cfg), "steps": args.steps})
        run(name, model_cfg, cfg, device=args.device, out_dir=os.path.join(args.out, name))
    budget_names = [n for n in names if EXPERIMENTS[n][1].budget_seconds]
    if budget_names:
        table = budget_table(args.out, budget_names)
        print(table, flush=True)
        with open(os.path.join(args.out, "budget_table.md"), "w") as f:
            f.write(table + "\n")


if __name__ == "__main__":
    main()
