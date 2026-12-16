#!/usr/bin/env python3
"""Plots of the report from tables-data/ (no number is written here): figures/wer-search.pdf, figures/ctc-depth.pdf."""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# one hue, light to dark: CTC, AED rescoring, joint AED+CTC
BLUES = ["#84b9f3", "#338ced", "#0f4a96"]
# fixed colors of the loop encoders as in the diagrams (two loops orange, self-conditioning green), a marker each
SERIES = {
    "Loop": ("#257de0", "o"),
    "Two loops": ("#f47230", "P"),
    "Loop, CTC after every pass": ("#6a4ce2", "s"),
    "+ self-conditioning": ("#00b894", "^"),
    "+ prelude injection": ("#f2a600", "D"),
    "+ pass embedding": ("#ee7fac", "v"),
    "+ prelude inj., two loops": ("#a3400f", "X"),
}
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
    }
)


def main():
    os.makedirs(f"{HERE}/figures", exist_ok=True)
    wer_search(load("decoding"))
    ctc_depth(load("ctc-depth"))


def load(name):
    return json.load(open(f"{HERE}/tables-data/{name}.data.json"))


def num(v):
    # a pending cell (the dot of the preview) or an empty one is no number
    return v if isinstance(v, (int, float)) else None


def group(name):
    # no loop, one loop, two loops
    no_loop = name.startswith(("Conformer", "Transformer++", "No loop")) or name.endswith("no loop")
    return 0 if no_loop else 2 if "wo loops" in name else 1


def wer_search(rows):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 0.9 + 0.165 * len(rows)), sharey=True)
    keys = ["ctc", "rescore", "joint"]
    cuts = [y - 0.5 for y in range(1, len(rows)) if group(rows[y]["model"]) != group(rows[y - 1]["model"])]
    for ax, s in zip(axes, ["dev_other", "test_other"]):
        vals = [v for r in rows for k in keys if (v := num(r[f"{k}_{s}"])) is not None]
        lo, hi = min(vals) - 0.25, max(vals) + 0.25
        for y, r in enumerate(rows):
            v = [num(r[f"{k}_{s}"]) for k in keys]
            have = [x for x in v if x is not None]
            if not have:
                ax.text((lo + hi) / 2, y, "—", color=INK2, ha="center", va="center")
                continue
            ax.plot([min(have), max(have)], [y, y], color=AXIS, lw=1.2, zorder=1, solid_capstyle="round")
            for x, c in zip(v, BLUES):
                if x is not None:
                    ax.plot(x, y, "o", ms=6.5, color=c, mec="white", mew=1.2, zorder=2)
            if v[0] is not None:
                ax.text(v[0] + 0.07, y, f"{v[0]:.2f}", color=INK, ha="left", va="center")
            if v[2] is not None:
                ax.text(v[2] - 0.07, y, f"{v[2]:.2f}", color=INK, ha="right", va="center")
        ax.set_xlim(lo - 0.15, hi + 0.15)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        for y in cuts:
            ax.axhline(y, color=AXIS, lw=0.6)
        ax.set_xlabel(f"WER [%] on {s.replace('_', '-')}")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ["top", "right", "left"]:
            ax.spines[side].set_visible(False)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([r["model"] for r in rows], color=INK)
    names = ["CTC, greedy", "+ AED rescoring", "AED+CTC, joint search"]
    marks = [plt.Line2D([], [], marker="o", ls="", ms=6.5, color=c, mec="white", mew=1.2) for c in BLUES]
    fig.legend(marks, names, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.6, 1.0), labelcolor=INK2)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.22 / fig.get_figheight()))
    fig.savefig(f"{HERE}/figures/wer-search.pdf")
    plt.close(fig)


def ctc_depth(rows):
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    grey = False
    for r in rows:
        pts = [(int(k[4:]), num(v)) for k, v in r.items() if k.startswith("ctc_")]
        pts = [(x, y) for x, y in pts if y is not None]
        if not pts:
            continue
        xs, ys = zip(*pts)
        if r["model"] in SERIES:
            c, m = SERIES[r["model"]]
            ax.plot(xs, ys, color=c, lw=1.4, marker=m, ms=4.5, mec="white", mew=0.7, label=r["model"], zorder=3)
        elif group(r["model"]) == 0:
            ax.plot(xs, ys, color="#9c9c9c", lw=1.2, marker="o", ms=3.5, label=None if grey else "No loop", zorder=2)
            grey = True
    ax.set_xticks([4, 10, 12, 16, 20, 28, 32])
    ax.set_xticklabels(["4", "10", "12", "16", "20", "28", "32"])
    ax.set_xlim(1, 34)
    # the controls' loss after 2 blocks is far above the rest, the caption gives it
    ax.set_ylim(top=0.8)
    ax.set_xlabel("Block applications before the CTC output")
    ax.set_ylabel("CTC loss, cross-validation")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=2, width=0.6)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    marks, names = ax.get_legend_handles_labels()
    order = sorted(range(len(names)), key=lambda i: (["No loop"] + list(SERIES)).index(names[i]))
    ax.legend([marks[i] for i in order], [names[i] for i in order], frameon=False, loc="upper right", labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(f"{HERE}/figures/ctc-depth.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
