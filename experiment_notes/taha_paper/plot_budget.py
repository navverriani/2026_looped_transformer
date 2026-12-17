"""Figure of the final flexmaze test (fixed training time, 2.5 h per model on an Apple M4): budget.pdf / budget.png."""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
# the results.json of the five runs (default: experiment_notes/taha_budget_results), written to figs/
RUNS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "taha_budget_results")
OUT = os.path.join(HERE, "figs")
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def load(name):
    return json.load(open(os.path.join(RUNS, name, "results.json")))


def pooled(r, v):  # success in % over all held-out pairs of K = 2, 7, 12
    res = r["results"]
    n = {k: res[k][v]["num_dev"] + res[k][v]["num_test"] for k in res}
    return 100 * sum(res[k][v]["success"] * n[k] for k in res) / sum(n.values())


D_FIX, D_RND = "flex-loopdiff-xy-reg-sc-dd-budget", "flex-loopdiff-xy-reg-sc-rndk-dd-budget"
MDM, INS_L, INS_D = "flex-mdm-xy-reg-dd-budget", "flex-insert-loop-det-budget", "flex-insert-deep-det-budget"
runs = {n: load(n) for n in (D_FIX, D_RND, MDM, INS_L, INS_D)}

fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={"width_ratios": [1.5, 1.0, 0.75]})

# (a) success vs generation compute: one pass, then 8 / 16 / 32 steps with re-noising (10 block applications each)
x = [10, 80, 160, 320]
series = [(D_FIX, ["4", "cold4rn-8", "cold4rn-16", "cold4rn-32"], BLUE, "D, fixed 4 loops (4.5M)"),
          (MDM, ["argmax-1", "confrn-8", "confrn-16", "confrn-32"], ORANGE, "MDM, no loop (8.8M)"),
          (D_RND, ["4", "cold4rn-8", "cold4rn-16", "cold4rn-32"], AQUA, "D, random loops (4.5M)")]
for name, vs, col, label in series:
    a.plot(x, [pooled(runs[name], v) for v in vs], color=col, lw=2, marker="o", ms=4.5, mec="white", mew=1.2,
           label=label, zorder=3)
# low-compute decoders: D's continuous loop (32 steps, 4 block applications each) and the paper's MDM sampler
a.plot([128], [pooled(runs[D_FIX], "warm1-32")], marker="D", ms=5, color=BLUE, mfc="white", mew=1.6, ls="", zorder=4)
a.plot([2560], [pooled(runs[MDM], "argmax-256")], marker="D", ms=5, color=ORANGE, mfc="white", mew=1.6, ls="", zorder=4)
a.annotate("D: 32 steps of 1 loop", (128, pooled(runs[D_FIX], "warm1-32")), xytext=(11, 97.6), color=INK2,
           fontsize=7, arrowprops=dict(arrowstyle="-", color="#c2c2c2", lw=0.8))
a.annotate("MDM, paper's\nsampler (256 steps)", (2560, pooled(runs[MDM], "argmax-256")), xytext=(330, 84), color=INK2,
           fontsize=7, arrowprops=dict(arrowstyle="-", color="#c2c2c2", lw=0.8))
a.set_xscale("log")
a.set_xticks([10, 80, 320, 2560], ["10\n1 pass", "80", "320", "2560"])
a.minorticks_off()
a.set_xlim(7, 4500)
a.set_ylim(60, 100)
a.set_xlabel("Block applications per generated path")
a.set_ylabel("Success on held-out pairs [%]")
a.set_title("(a) Without detours: same training time", fontsize=8, loc="left", color=INK)
a.grid(axis="y", color=GRID, lw=0.8)
a.legend(frameon=False, fontsize=6.6, loc="lower right", handlelength=1.4, borderaxespad=0.2)

# (b) what fits into the budget: training steps in 2.5 h
names = [("MDM, no loop", MDM, ORANGE), ("D, fixed 4 loops", D_FIX, BLUE), ("D, random loops", D_RND, AQUA),
         ("Insertion, no loop", INS_D, ORANGE), ("Insertion, looped", INS_L, BLUE)]
ys = range(len(names))[::-1]
for y, (lab, n, col) in zip(ys, names):
    s = runs[n]["steps_done"] / 1000
    b.barh(y, s, height=0.62, color=col, edgecolor="white", linewidth=1)
    b.text(s + 0.4, y, f"{s:.1f}k", va="center", fontsize=7, color=INK)
b.set_yticks(list(ys), [l for l, _, _ in names])
b.set_xlim(0, 28)
b.set_xlabel("Training steps in 2.5 h (Apple M4)")
b.set_title("(b) Steps that fit into the budget", fontsize=8, loc="left", color=INK)
b.grid(axis="x", color=GRID, lw=0.8)
b.set_axisbelow(True)
b.tick_params(axis="y", length=0)

# (c) generation by insertion, with detours: success per K
ks = ["2", "7", "12"]
for n, col, lab, dx in ((INS_L, BLUE, "Looped (4.5M)", -0.08), (INS_D, ORANGE, "No loop (8.8M)", 0.08)):
    vals = [100 * runs[n]["results"][k]["ins-16"]["success"] for k in ks]
    c.plot([i + dx for i in range(3)], vals, ls="", marker="o", ms=6, color=col, mec="white", mew=1.2, label=lab)
c.set_xticks(range(3), [f"K={k}" for k in ks])
c.set_xlim(-0.5, 2.5)
c.set_ylim(95, 100.4)
c.set_ylabel("Success with detours [%]")
c.set_title("(c) Insertion", fontsize=8, loc="left", color=INK)
c.grid(axis="y", color=GRID, lw=0.8)
c.legend(frameon=False, fontsize=6.8, loc="lower left", handletextpad=0.2)

fig.tight_layout(w_pad=1.2)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"budget.{ext}"), dpi=200)
print("written", OUT)
