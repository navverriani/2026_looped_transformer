"""
Figure of the task: the maze with a held-out pair (K=7), and with detours an output of D that skips a subgoal.

    PYTHONPATH=<repo>/src python fig_maze.py <run dir of D with detours, seed 0> <run dir of D without detours, seed 0>
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from looped_transformer_2026.flexmaze.analyze import failure_kind
from looped_transformer_2026.flexmaze.model import LoopedSeqModel, SeqModelConfig
from looped_transformer_2026.flexmaze.train import TrainConfig, build_data, default_device, predict

plt.rcParams.update({"font.size": 7.5, "legend.fontsize": 6.5, "pdf.fonttype": 42})
device = default_device()


def run(run_dir, variant, k, n):
    summary = json.load(open(os.path.join(run_dir, "results.json")))
    cfg = TrainConfig(**summary["train"])
    grid, canvas_len, _, val = build_data(cfg)
    model = LoopedSeqModel(SeqModelConfig(**summary["model"]), canvas_len).to(device).eval()
    model.load_state_dict(torch.load(os.path.join(run_dir, "model.pt"), map_location=device))
    ex = val[k][:n]
    with torch.no_grad():
        preds = predict(model, ex, canvas_len, cfg, device, [variant])[variant]
    return grid, ex, [[tuple(c) for c in p] for p in preds]


def draw(ax, grid, sub, path, pred, title):
    ax.imshow(np.where(grid != 0, 0.25, 1.0), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    t = np.array(path)
    ax.plot(t[:, 1], t[:, 0], color="#257de0", lw=2.2, alpha=0.45, solid_capstyle="round", label="target path")
    if pred is not None:
        p = np.array(pred)
        ax.plot(p[:, 1], p[:, 0], color="#f47230", lw=1.0, label="output of D")
    s = np.array(sub)
    ax.scatter(s[:, 1], s[:, 0], s=14, c="black", zorder=3, label="subgoals")
    for i, (r, c) in enumerate(sub):
        ax.annotate(str(i + 1), (c, r), xytext=(2.5, 2.5), textcoords="offset points", fontsize=5.5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=7.5, pad=3)


det_dir, dd_dir = sys.argv[1], sys.argv[2]
grid, ex, preds = run(dd_dir, "warm1-32", 7, 64)
ok = [i for i, ((s, p), q) in enumerate(zip(ex, preds)) if q == [tuple(c) for c in p]]
i_ok = max(ok, key=lambda i: min(abs(a[0] - b[0]) + abs(a[1] - b[1]) for a, b in zip(ex[i][0], ex[i][0][1:])))
grid2, ex2, preds2 = run(det_dir, "warm1-128", 7, 128)
kinds = [failure_kind(grid2, s, q) for (s, _), q in zip(ex2, preds2)]
print("kinds", {k: kinds.count(k) for k in set(kinds)})
i_bad = next(i for i, k in enumerate(kinds) if k == "order" and len(ex2[i][1]) < 70)

fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.95))
s, p = ex[i_ok]
draw(axes[0], grid, s, p, preds[i_ok], "(a) no detours: solved")
s2, p2 = ex2[i_bad]
draw(axes[1], grid2, s2, p2, preds2[i_bad], "(b) detours: subgoal skipped")
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02), handlelength=1.6,
           columnspacing=1.0)
fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.4)
fig.savefig("figs/maze.pdf")
fig.savefig("figs/maze.png", dpi=250)
print("example ok", i_ok, len(p), "bad", i_bad, len(p2), len(preds2[i_bad]))
