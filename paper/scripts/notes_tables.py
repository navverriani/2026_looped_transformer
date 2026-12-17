#!/usr/bin/env python3
"""Tables, text values and one plot from the result tables of experiment_notes/*.md in git (no number is written here)."""

import os
import re
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(HERE)
KUMA = ("origin/main", "experiment_notes/oleksandr.md")
MAZE = ("origin/maze", "experiment_notes/taha.md")
FLEX = ("origin/maze", "experiment_notes/taha_flexmaze.md")
INK2, GRID, AXIS = "#666666", "#e7e7e7", "#c2c2c2"


def main():
    vals = {}
    kuma(md_tables(*KUMA), vals)
    flexmaze(md_tables(*FLEX), vals)
    maze(md_tables(*MAZE), vals)
    out = ["\\newcommand{\\nval}[3]{\\ifcsname nval@#1@#2@#3\\endcsname\\csname nval@#1@#2@#3\\endcsname\\else\\textbf{??}\\fi}"]
    out += [f"\\expandafter\\def\\csname nval@{t}@{r}@{c}\\endcsname{{{v}}}" for (t, r, c), v in sorted(vals.items())]
    open(f"{HERE}/notes-values.tex", "w").write("\n".join(out) + "\n")
    print(f"  ok   notes-values.tex ({len(vals)} values)")


def md_tables(ref, path):
    text = subprocess.run(["git", "-C", REPO, "show", f"{ref}:{path}"], capture_output=True, text=True, check=True).stdout
    tables, lines, i = [], text.splitlines(), 0
    while i < len(lines):
        if lines[i].startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s\-|:]+\|$", lines[i + 1]):
            anchor = next((l for l in reversed(lines[:i]) if l.strip()), "")
            j = i + 2
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            cells = lambda l: [c.strip() for c in l.strip().strip("|").split("|")]
            tables.append((anchor, cells(lines[i]), [cells(l) for l in lines[i + 2 : j]]))
            i = j
        else:
            i += 1
    return tables


def find(tables, anchor=None, header=None):
    hits = [t for t in tables if (anchor is None or anchor in t[0]) and (header is None or header in " | ".join(t[1]))]
    assert len(hits) == 1, (anchor, header, len(hits))
    return hits[0]


def tex(s):
    s = s.replace("`", "").replace("%", "\\%").replace("_", "\\_").replace("&", "\\&")
    return re.sub(r"(\d)-(\d)", r"\1--\2", s)


def write(name, align, head, rows):
    out = [f"\\begin{{tabular}}{{{align}}}", "\\toprule", *head, "\\midrule"]
    out += [r if r == "\\midrule" else " & ".join(r) + " \\\\" for r in rows]
    out += ["\\bottomrule", "\\end{tabular}"]
    open(f"{HERE}/tables/{name}.tex", "w").write("\n".join(out) + "\n")
    print(f"  ok   {name}.tex")


def kuma(tables, vals):
    _, _, rows = find(tables, header="AED resc. dev-other")
    cols = ["model", "n_ep", "hours", "ctc_dev_clean", "ctc_dev_other", "ctc_test_clean", "ctc_test_other"]
    cols += ["resc_dev_other", "resc_test_other", "aed_dev_other", "aed_test_other"]
    labels = {
        "conformer-L16 (baseline)": ("base", "Conformer, 16 blocks (baseline)"),
        "loop-P2-S4x3-C2": ("loop", "Loop $2 + 4 \\times 3 + 2$"),
        "loop-P2-S4x3-C2 -inj": ("inj", "\\quad + prelude injection"),
        "loop-P2-S4x3-C2 -selfcond": ("selfcond", "\\quad + self-conditioning"),
        "loop-P2-S4x3-C2 -larm": ("larm", "\\quad + injection, feedback, depth FiLM (LARM)"),
        "loop-P2-S4x3-C2 -larm-rndLoops": ("rnd", "\\quad\\quad + random number of passes"),
    }
    body = []
    for r in rows:
        key, label = labels[r[0].replace("`", "")]
        vals.update({("kuma", key, c): tex(v.replace(" h", "")) for c, v in zip(cols, r)})
        body.append([label, r[1], tex(r[2].replace(" h", "")), *[tex(v) for v in r[3:]]])
    assert len(body) == len(labels)
    head = [
        " & & Train & \\multicolumn{4}{c}{Greedy CTC} & \\multicolumn{2}{c}{AED rescoring} & \\multicolumn{2}{c}{AED+CTC} \\\\",
        "\\cmidrule(lr){4-7}\\cmidrule(lr){8-9}\\cmidrule(l){10-11}",
        "Encoder & Ep. & time [h] & dev-clean & dev-other & test-clean & test-other & dev-other & test-other & dev-other & test-other \\\\",
    ]
    write("notes-kuma", "@{}l cc cccc cc cc@{}", head, body)

    _, _, rows = find(tables, header="layers applied")
    for r in rows:
        vals.update({("kuma-passes", r[0], c): tex(v) for c, v in zip(["passes", "appl", "dev_clean", "dev_other", "test_clean", "test_other"], r)})
    head = ["Passes & Block appl. & dev-clean & dev-other & test-clean & test-other \\\\"]
    write("notes-kuma-passes", "@{}cc cccc@{}", head, [[tex(v) for v in r] for r in rows])


def flexmaze(tables, vals):
    _, head, rows = find(tables, anchor="one block = one Transformer layer on the whole sequence", header="K=2")
    labels = [
        ("Looped (1 prelude", "A", "Looped, $1 + 2 \\times 4 + 1$ (A)"),
        ("Looped + self-conditioning", "B", "\\quad + self-conditioning, random passes in training (B)"),
        ("MDM (10 blocks), 1 sampling step", "mdm1", "MDM, 10 blocks, 1 sampling step"),
        ("MDM, 8 steps", "mdm8", "MDM, 8 steps"),
        ("MDM, 256 steps", "mdm256", "MDM, 256 steps"),
        ("B trained as diffusion", "D", "B trained with the masking of MDM (D), 16 passes"),
        ("D, hard decisions", "Dw8", "\\quad hard decisions in one loop, 8 steps"),
        ("D, warm1-32", "Dw32", "\\quad hard decisions in one loop, 32 steps"),
        ("Paper: MDM / FlexMDM", "paper", "Reported in the FlexMDM paper: MDM / FlexMDM"),
    ]
    body = []
    for start, key, label in labels:
        (r,) = [r for r in rows if r[0].startswith(start)]
        for c, v in zip(["appl", "k2", "k7", "k12"], r[1:]):
            vals[("flexmaze", key, c)] = tex(v.split(" (")[0])
        cells = [re.sub(r"\((.*?)\)", r"{\\footnotesize(\1)}", tex(v)) for v in r[2:]]
        body.append([label, tex(r[1]) or "", *cells])
        if key in ("B", "mdm256", "Dw32"):
            body.append("\\midrule")
    head = ["Model & Block appl. & $K = 2$ & $K = 7$ & $K = 12$ \\\\"]
    write("notes-flexmaze", "@{}l c ccc@{}", head, body)


def maze(tables, vals):
    models = [
        ("loop", "`loop` (0.79M params):", "Loop, $1 + 2 \\times 4 + 1$"),
        ("inj", "`loop-inj` (0.79M params):", "\\quad + prelude injection"),
        ("norm", "`inj-norm` (exact match in %):", "\\quad + RMSNorm on the state after every pass"),
        ("local", "`local-norm` (trained with k=10, exact match in %):", "\\quad + local attention, 10 passes in training"),
    ]
    show = ["1", "2", "4", "8", "16", "32", "64", "128"]
    data, body = {}, []
    for key, anchor, label in models:
        _, head, rows = find(tables, anchor=anchor)
        for r in rows:
            side = r[0]
            for k, v in zip(head[1:], r[1:]):
                data[(key, side, k)] = float(v)
                vals[("maze", f"{key} {side}", k)] = tex(v)
        body.append([f"\\multicolumn{{{len(show) + 1}}}{{@{{}}l}}{{\\textit{{{label}}}}}"])
        for side in ["11", "15", "19", "25"]:
            body.append([f"\\quad side {side}", *[tex(f"{data[(key, side, k)]:.1f}") if (key, side, k) in data else "" for k in show]])
        body.append("\\midrule")
    head = [f"Passes at test time & {' & '.join(show)} \\\\"]
    write("notes-maze", "@{}l " + "r" * len(show) + "@{}", head, body[:-1])

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 7.5,
                         "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.4, 2.45))
    colors = {"11": "#84b9f3", "15": "#338ced", "19": "#0f4a96", "25": "#191919"}
    for key, ls in [("local", "-"), ("norm", ":")]:
        for side, c in colors.items():
            pts = sorted((int(k), v) for (m, s, k), v in data.items() if m == key and s == side)
            label = f"{side} x {side}" + (" (training size)" if side == "11" else "") if key == "local" else None
            ax.plot(*zip(*pts), ls, color=c, lw=1.4 if key == "local" else 1.0, marker="o" if key == "local" else None,
                    ms=3.5, mec="white", mew=0.6, label=label)
    ax.plot([], [], ":", color=INK2, lw=1.0, label="dotted: global attention")
    ax.axvline(10, color=AXIS, lw=0.8, ls="--")
    ax.text(10, 105, "10 passes in training", color=INK2, va="bottom", ha="center", fontsize=6.5, clip_on=False)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128])
    ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64", "128"])
    ax.set_xlabel("Passes over the shared blocks at test time")
    ax.set_ylabel("Mazes solved exactly [%]")
    ax.set_ylim(-3, 103)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=2, width=0.6)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.legend(frameon=False, loc="lower center", ncol=3, labelcolor=INK2, fontsize=6.5, columnspacing=1.2, handlelength=1.8)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(f"{HERE}/figures/maze-loops.pdf")
    plt.close(fig)
    print("  ok   figures/maze-loops.pdf")


if __name__ == "__main__":
    main()
