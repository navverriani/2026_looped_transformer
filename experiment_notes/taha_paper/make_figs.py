"""Figures of the report from fig_data.json (collect_data.py). python make_figs.py"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42})
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8c8c8c"
STYLE = {  # model: color, decoder: line style and marker; MDM hollow markers, D filled
    "B, one pass": dict(color=GRAY, ls=":", marker="o", ms=3, mfc=GRAY),
    "D, one pass": dict(color=ORANGE, ls=":", marker="o", ms=3, mfc=ORANGE),
    "MDM, random order": dict(color=BLUE, ls="-", marker="o", ms=4, mfc="white"),
    "MDM, re-noising": dict(color=BLUE, ls="--", marker="s", ms=4, mfc="white"),
    "D, warm1": dict(color=ORANGE, ls="-", marker="^", ms=4, mfc=ORANGE),
    "D, cold4, re-noising": dict(color=ORANGE, ls="--", marker="s", ms=4, mfc=ORANGE),
}
LABEL = {
    "B, one pass": "B, one pass with $k$ loops",
    "MDM, random order": "MDM, $S$ steps, random order",
    "MDM, re-noising": "MDM, $S$ steps, re-noising",
    "D, one pass": "D, one pass with $k$ loops",
    "D, warm1": "D, warm1-$S$",
    "D, cold4, re-noising": "D, cold4-$S$, re-noising",
}

data = json.load(open("fig_data.json"))
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.25), sharey=True)
for i, (ax, k) in enumerate(zip(axes, data["K"])):
    for name, st in STYLE.items():
        pts = data["series"][name]
        ax.plot([x for x, _ in pts], [y[i] for _, y in pts], lw=1.1, mew=0.8, label=LABEL[name], **st)
    ax.set_xscale("log")
    ax.set_xticks([4, 10, 30, 100, 300, 1000, 2560])
    ax.set_xticklabels(["4", "10", "30", "100", "300", "1000", "2560"])
    ax.minorticks_off()
    ax.set_xlim(3.3, 3300)
    ax.set_ylim(40, 100)
    ax.grid(True, color="#e6e6e6", lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"$K = {k}$", fontsize=7.5, pad=3)
    ax.set_xlabel("Block applications per path")
axes[0].set_ylabel("Success [%], held-out pairs")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02),
           handlelength=2.6, columnspacing=1.5)
fig.tight_layout(rect=(0, 0, 1, 0.83), w_pad=0.8)
fig.savefig("figs/compute.pdf")
fig.savefig("figs/compute.png", dpi=200)
