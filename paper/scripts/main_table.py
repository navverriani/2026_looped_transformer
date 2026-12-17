#!/usr/bin/env python3
"""Main table of the 4-page report from tables-data/ (no number is written here): tables/main.tex."""

import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PENDING = "---"

ROWS = [
    (None, "Conformer without loops"),
    ("Conformer (baseline)", "Conformer (baseline)", 0),
    (r"\enspace + CTC every 2 blocks", "No loop, 8 CTC losses", 0),
    (r"\quad\enspace + self-conditioning", "+ self-cond., no loop", 0),
    ("Conformer, full RoPE", "Conformer, full RoPE", 0),
    (None, "One loop over eight blocks"),
    (False, "Loop", 3),
    (True, "Loop, CTC after every pass", 3),
    (True, "+ self-conditioning", 3),
    (True, "+ prelude injection", 3),
    (True, "+ pass embedding", 3),
    (True, "Loop, two passes", 2),
    (None, "Two successive loops over four blocks each"),
    (False, "Two loops", 3),
    (True, "Two loops, CTC every pass", 3),
    (True, "+ self-cond., two loops", 3),
    (True, "+ prelude inj., two loops", 3),
    (True, "+ pass emb., two loops", 3),
    (True, "Two loops, two passes", 2),
]
LS = ["n_ep", "ctc_dev_other", "ctc_test_other", "aed_dev_other", "aed_test_other"]
LOQ = ["n_ep", "ctc_dev", "ctc_test", "aed_dev", "aed_test"]


def main():
    ls = {r["model"]: r for r in load("loops")}
    full = load("baselines")[2]
    assert full["pos"] == "RoPE, full" and full["enc"] == "Conformer" and full["blocks"] == 16
    ls["Conformer, full RoPE"] = full
    loq = {r["model"]: r for r in load("loq-loops") + load("loq-baselines")}
    names = [r[1] for r in ROWS if r[0] is not None]
    best = {}
    for data, keys, tag in [(ls, LS, "ls"), (loq, LOQ, "loq")]:
        for k in keys[1:]:
            vals = [data[n][k] for n in names if isinstance(data[n].get(k), (int, float))]
            best[(tag, k)] = min(vals) if len(vals) == len(names) else None
    out = [
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l*{16}{c}@{}}",
        r"\toprule",
        r"\multicolumn{7}{c}{\textbf{Encoder configuration}} & \multicolumn{5}{c}{\textbf{LibriSpeech} (dev-other / test-other)} & \multicolumn{5}{c}{\textbf{Loquacious} (dev / test)} \\",
        r"\cmidrule(r){1-7}\cmidrule(lr){8-12}\cmidrule(l){13-17}",
        r"\multirow{2}{*}{Model} & Passes & Block & CTC Loss & Self- & Prelude & Pass & & \multicolumn{2}{c}{Greedy CTC} & \multicolumn{2}{c}{AED+CTC} & Sub- & \multicolumn{2}{c}{Greedy CTC} & \multicolumn{2}{c}{AED+CTC} \\",
        r" & Per Loop & appl. & Every Pass & cond. & injection & emb. & Epochs & Dev & Test & Dev & Test & epochs & Dev & Test & Dev & Test \\",
    ]
    for row in ROWS:
        if row[0] is None:
            out.append(r"\midrule")
            group = row[1]
            continue
        setting, name, passes = row
        if passes:
            model = count = depth = ""
            if not setting:
                title = (r"One loop\\8 blocks" if group.startswith("One")
                         else r"Two loops\\4 blocks each")
                model = r"\multirow{6}{*}{\makecell[l]{" + title + "}}"
                count, depth = r"\multirow{5}{*}{3}", r"\multirow{5}{*}{32}"
            elif passes == 2:
                out.append(r"\cmidrule(l){2-17}")
                count, depth = "2", "24"
            cols = [model, count, depth, r"\cmark" if setting else r"\textcolor{inktwo}{--}"]
        else:
            cols = [setting, "--", "16", "--"]
        flags = [r"\cmark" if ls[name].get(k) == r"\cmark" else r"\textcolor{inktwo}{--}"
                 for k in ("fb", "inj", "emb")]
        cols.extend(flags)
        for data, keys, tag in [(ls, LS, "ls"), (loq, LOQ, "loq")]:
            cols.append(fmt(data[name].get(keys[0]), "{:.0f}"))
            cols += [fmt(data[name].get(k), "{:.2f}", best[(tag, k)]) for k in keys[1:]]
        out.append(" & ".join(cols) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular*}"]
    open(f"{HERE}/tables/main.tex", "w").write("\n".join(out) + "\n")
    print("  ok   main.tex")


def load(name):
    return json.load(open(f"{HERE}/tables-data/{name}.data.json"))


def fmt(v, f, best=None):
    if not isinstance(v, (int, float)):
        return PENDING
    s = f.format(v)
    return f"\\textbf{{{s}}}" if best is not None and v == best else s


if __name__ == "__main__":
    main()
