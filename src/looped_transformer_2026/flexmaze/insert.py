"""
Generation by insertion (2026-12-12), against the failure of the fixed canvas on the detours: there the canvas
position of a subgoal depends on which of several valid paths is taken, so a model that fills all positions at once
mixes paths (jumps) or skips subgoals. FlexMDM (the paper) avoids fixed positions by insertions; Albert proposed
insertions on the canvas for the looped model (Slack 2026-11-22).

Simplified here, as the Insertion Transformer with the balanced binary-tree order (Stern et al. 2019): the canvas
holds the current partial path, left-aligned (then PAD). It starts as the subgoals (g_1, ..., g_K). In every step
the model predicts, at canvas position j, the cell to insert between token j and token j + 1, or PAD for none; all
predicted cells are inserted at once. It stops when nothing is inserted (or after the maximum number of steps). A gap
of n missing cells needs about log2(n) + 1 steps. Only insertions (no deletions), one cell per gap and step.

Training (``train.py``, mode "insert"): from a target path, a partial path that keeps all subgoals and some other
cells of it (``insertion_state``); the target of each gap is its middle missing cell (PAD if none is missing);
cross-entropy on the gaps. The same ``LoopedSeqModel`` as for the other modes (output head over cells and PAD).
"""

from __future__ import annotations

import re
from typing import Optional, Tuple

import numpy as np
import torch

from .data import MAX_SUBGOALS, PAD


def subgoal_indices(inp: np.ndarray, tgt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    :param inp: [N, L] encoded inputs (the subgoal slots first), ``data.encode``
    :param tgt: [N, n] target canvas (the path, then PAD)
    :return: (the index of each subgoal in its path [N, MAX_SUBGOALS], -1 for unused slots; path lengths [N])
    """
    lens = (tgt != PAD).sum(1)
    idx = np.full((len(inp), MAX_SUBGOALS), -1, dtype=np.int64)
    for i in range(len(inp)):
        path = tgt[i, : lens[i]].tolist()
        pos = 0
        for j, g in enumerate(inp[i, :MAX_SUBGOALS].tolist()):
            if g == PAD:
                break
            pos = path.index(g, pos)  # subgoals are cells of the path, in path order
            idx[i, j] = pos
            pos += 1
    return idx, lens


def insertion_state(length: int, sub_idx: np.ndarray, rng: np.random.Generator, middle_prob: float = 0.5,
                    max_rounds: int = 8) -> np.ndarray:
    """
    A partial path of a target path of ``length`` cells, as indices into it (sorted, all subgoals kept). With
    ``middle_prob``: the state after a random number of rounds of perfect generation (every gap gets its middle cell),
    as seen at test time; else every other cell kept with a random probability, for robustness to imperfect steps.
    """
    keep = np.zeros(length, dtype=bool)
    keep[sub_idx[sub_idx >= 0]] = True
    if rng.random() < middle_prob:
        for _ in range(int(rng.integers(0, max_rounds))):
            kept = np.flatnonzero(keep)
            gap = kept[1:] - kept[:-1] >= 2
            if not gap.any():
                break
            keep[(kept[:-1][gap] + kept[1:][gap]) // 2] = True
    else:
        keep |= rng.random(length) < rng.random()
    return np.flatnonzero(keep)


def insertion_batch(tgt: np.ndarray, lens: np.ndarray, sub_idx: np.ndarray, rows: np.ndarray, rng: np.random.Generator,
                    middle_prob: float = 0.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    :param tgt: [N, n] target canvases; ``lens``, ``sub_idx`` from ``subgoal_indices``
    :param rows: the examples of the batch
    :return: (canvas input [B, n]: the partial path, then PAD; target [B, n]: per gap the middle missing cell or PAD;
        loss mask [B, n]: the gaps, positions 0 .. len(partial) - 2)
    """
    n = tgt.shape[1]
    canvas = np.full((len(rows), n), PAD, dtype=np.int64)
    target = np.full((len(rows), n), PAD, dtype=np.int64)
    mask = np.zeros((len(rows), n), dtype=bool)
    for b, i in enumerate(rows):
        kept = insertion_state(int(lens[i]), sub_idx[i], rng, middle_prob)
        canvas[b, : len(kept)] = tgt[i, kept]
        a, z = kept[:-1], kept[1:]
        missing = z - a >= 2
        target[b, : len(a)] = np.where(missing, tgt[i, (a + z) // 2], PAD)
        mask[b, : len(a)] = True
    return canvas, target, mask


def ins_variant(variant: str) -> dict:
    """The options of ``insert_generate`` for an eval variant "ins-<S>" or "ins<loops>-<S>", e.g. "ins-12"."""
    m = re.fullmatch(r"ins(\d*)-(\d+)", variant)
    assert m, f"unknown insertion variant {variant!r}"
    return dict(steps=int(m.group(2)), **({"num_loops": int(m.group(1))} if m.group(1) else {}))


@torch.no_grad()
def insert_generate(model, inp: torch.Tensor, steps: int, num_loops: Optional[int] = None,
                    return_steps: bool = False):
    """
    Generation by insertion from the subgoals (the subgoal slots of ``inp``), at most ``steps`` steps.

    :param inp: int64 [B, L] encoded inputs (``data.encode``), the canvas part is ignored
    :return: canvas tokens [B, canvas_len] (the path, then PAD); with ``return_steps`` also the number of steps
        that inserted something, per example
    """
    n = model.canvas_len
    seqs = [[t for t in row if t != PAD] for row in inp[:, :MAX_SUBGOALS].tolist()]
    used = [0] * len(seqs)
    active = list(range(len(seqs)))
    for _ in range(steps):
        if not active:
            break
        x = inp[active].clone()
        canvas = torch.full((len(active), n), PAD, dtype=torch.long)
        for b, i in enumerate(active):
            canvas[b, : len(seqs[i])] = torch.tensor(seqs[i][:n])
        x[:, -n:] = canvas.to(x.device)
        pred = model(x, num_loops=num_loops).argmax(-1).cpu().tolist()
        still = []
        for b, i in enumerate(active):
            seq, new = seqs[i], []
            for j, t in enumerate(seq):
                new.append(t)
                if j < len(seq) - 1 and pred[b][j] != PAD:
                    new.append(pred[b][j])
            if len(new) > len(seq):
                seqs[i] = new[:n]
                used[i] += 1
                if len(new) < n:
                    still.append(i)
        active = still
    out = torch.full((len(seqs), n), PAD, dtype=torch.long)
    for i, seq in enumerate(seqs):
        out[i, : len(seq)] = torch.tensor(seq[:n])
    return (out, used) if return_steps else out
