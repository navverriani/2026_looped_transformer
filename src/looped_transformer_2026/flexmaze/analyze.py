"""
Analysis of trained flexmaze models, without training: the kinds of errors on the held-out pairs, and evaluation
variants that the training run did not have (the generation with hard decisions for looped models, confidence order
for MDM).

    PYTHONPATH=src python -m looped_transformer_2026.flexmaze.analyze --runs ~/maze_runs --out ~/maze_runs/analysis

``--runs``: searched recursively for run directories (``results.json`` and ``model.pt`` of ``train.run``). Per run
``<out>/<name>.json``, and all in ``<out>/summary.txt``. Default variants by the mode of the run: ``LOOPED_VARIANTS``
(B, A), ``LOOPDIFF_VARIANTS`` (D, Albert's idea), ``MDM_VARIANTS``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from collections import Counter
from typing import Dict, List, Sequence

import torch

from .data import KS
from .model import LoopedSeqModel, SeqModelConfig
from .train import TrainConfig, build_data, default_device, predict

KINDS = ("success", "empty", "wall", "jump", "ends", "order")
LOOPED_VARIANTS = ("4", "64", "cold4-4", "cold4-8", "cold4-32", "warm1-8", "warm1-32")
MDM_VARIANTS = ("argmax-1", "argmax-8", "argmax-64", "conf-1", "conf-2", "conf-4", "conf-8", "conf-16", "conf-32")
# D: one pass, a new pass per step in confidence vs. random order, the continuous loop in both orders
LOOPDIFF_VARIANTS = ("4", "16", "64", "cold4-8", "cold4r-8", "cold4r-32", "warm1-8", "warm1-32", "warm1-64",
                     "warm1-128", "warm1r-8", "warm1r-32", "warm1r-64", "warm1r-128")
DEFAULT_VARIANTS = {"mdm": MDM_VARIANTS, "loopdiff": LOOPDIFF_VARIANTS, "insert": ("ins-8", "ins-12", "ins-16")}


def failure_kind(grid, subgoals: Sequence, path: Sequence) -> str:
    """
    The first that applies: "success" (``data.is_success``), "empty" (no cell before the first PAD), "wall" (an
    invalid cell), "jump" (two consecutive cells that are not neighbors), "ends" (does not start at g_1 or does not
    end at g_K), "order" (a contiguous path between g_1 and g_K that misses subgoals or visits them out of order).
    """
    if not path:
        return "empty"
    if any(grid[p] != 0 for p in path):
        return "wall"
    if any(abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1 for a, b in zip(path, path[1:])):
        return "jump"
    if path[0] != tuple(subgoals[0]) or path[-1] != tuple(subgoals[-1]):
        return "ends"
    i = 0
    for p in path:
        if i < len(subgoals) and p == tuple(subgoals[i]):
            i += 1
    return "success" if i == len(subgoals) else "order"


def kind_stats(grid, examples, paths) -> dict:
    """Shares of the kinds, and the length of the predicted path vs. the target path (all examples)."""
    kinds = Counter(failure_kind(grid, s, p) for (s, _), p in zip(examples, paths))
    diffs = [len(p) - len(t) for (_, t), p in zip(examples, paths)]
    n = len(examples)
    return {
        "kinds": {k: kinds[k] / n for k in KINDS},
        "same_length": sum(d == 0 for d in diffs) / n,
        "longer": sum(d > 0 for d in diffs) / n,
        "shorter": sum(d < 0 for d in diffs) / n,
        "mean_length_diff": sum(diffs) / n,
    }


def analyze_run(run_dir: str, device: str, variants: Sequence[str] = ()) -> dict:
    summary = json.load(open(os.path.join(run_dir, "results.json")))
    cfg = TrainConfig(**summary["train"])
    variants = list(variants) or list(DEFAULT_VARIANTS.get(cfg.mode, LOOPED_VARIANTS))
    grid, canvas_len, _, val = build_data(cfg)
    model = LoopedSeqModel(SeqModelConfig(**summary["model"]), canvas_len).to(device)
    model.load_state_dict(torch.load(os.path.join(run_dir, "model.pt"), map_location=device))
    out = {"name": summary["name"], "mode": cfg.mode, "variants": {}}
    for k in KS:
        paths = predict(model, val[k], canvas_len, cfg, device, variants)
        for v in variants:
            out["variants"].setdefault(v, {})[str(k)] = kind_stats(grid, val[k], paths[v])
    return out


def find_runs(root: str) -> List[str]:
    found = glob.glob(os.path.join(os.path.expanduser(root), "**", "results.json"), recursive=True)
    return sorted({os.path.dirname(f) for f in found if os.path.exists(os.path.join(os.path.dirname(f), "model.pt"))})


def summary_lines(result: dict) -> List[str]:
    lines = [f"{result['name']} (% of the held-out pairs, K = 2 / 7 / 12)"]
    for v, by_k in result["variants"].items():
        cells = []
        for kind in ("success", "jump", "ends", "order", "wall"):
            cells.append(f"{kind} " + "/".join(f"{100 * by_k[k]['kinds'][kind]:.0f}" for k in ("2", "7", "12")))
        same = "/".join(f"{100 * by_k[k]['same_length']:.0f}" for k in ("2", "7", "12"))
        lines.append(f"  {v:>10}: " + ", ".join(cells) + f"; target length {same}")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", required=True, help="directory, searched recursively for runs")
    parser.add_argument("--names", help="comma-separated run names (default: all found)")
    parser.add_argument("--variants", help="comma-separated (default: DEFAULT_VARIANTS by mode, else LOOPED_VARIANTS)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    names = set(args.names.split(",")) if args.names else None
    variants = args.variants.split(",") if args.variants else ()
    lines: List[str] = []
    for run_dir in find_runs(args.runs):
        name = os.path.basename(run_dir)
        if names is not None and name not in names:
            continue
        start = time.time()
        result = analyze_run(run_dir, args.device, variants)
        with open(os.path.join(args.out, f"{name}.json"), "w") as f:
            json.dump(result, f, indent=2)
        lines += summary_lines(result)
        print("\n".join(summary_lines(result)) + f"\n  ({time.time() - start:.0f}s)", flush=True)
        with open(os.path.join(args.out, "summary.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
