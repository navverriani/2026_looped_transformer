#!/usr/bin/env python3
"""Numbers for the text from tables-data/: values.tex defines \\val{<model>}{<column>}, pending gives ---."""

import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    dec, loops, base, depth = (load(n) for n in ["decoding", "loops", "baselines", "ctc-depth"])
    names = [r["model"] for r in dec]
    assert names == [r["model"] for r in depth]
    vals = {}
    in_loops = [r["model"] for r in loops]
    base_names = names[:1] + [n for n in names[1:] if n not in in_loops]
    assert len(base_names) == len(base) == 6 and base_names[3] == "Transformer++"
    for name, row in list(zip(base_names, base)) + [(r["model"], r) for r in loops + dec + depth]:
        for k, v in row.items():
            if k not in ("model", "enc", "pos", "ctc", "fb", "inj", "emb"):
                vals[(name, k)] = fmt(k, v)
    var_names = ["all additions", "every norm", "zero", "no coda", "last pass", "zero, last pass"]
    variants = load("variants")
    assert len(variants) == len(var_names) and "zero" in variants[2]["init"] and "last pass" in variants[4]["bp"]
    for name, row, depth_row in zip(var_names, variants, load("variants-depth")):
        cells = {k: v for k, v in {**row, **depth_row}.items() if k not in ("groups", "cond", "init", "bp")}
        vals.update({(f"variant {name}", k): fmt(k, v) for k, v in cells.items()})
    done = [r for r in loops[1:] if isinstance(r["aed_test_other"], float)]
    best = min(done, key=lambda r: r["aed_test_other"])["model"]
    vals.update({("best loop", k): v for (m, k), v in list(vals.items()) if m == best})
    vals[("best loop", "name")] = best.lstrip("+ ")
    skip = ("model", "enc", "pos", "ctc", "fb", "inj", "emb", "groups", "cond", "init", "bp")
    loq_var = load("loq-variants")
    assert len(loq_var) == len(var_names) and "zero" in loq_var[2]["init"] and "last pass" in loq_var[4]["bp"]
    loq_rows = [(r["model"], r) for r in load("loq-loops") + load("loq-baselines") + load("loq-sources-ctc")]
    loq_rows += [(f"variant {n}", r) for n, r in zip(var_names, loq_var)]
    for name, row in loq_rows:
        vals.update({(f"loq {name}", k): fmt(k, v) for k, v in row.items() if k not in skip})
    for name in names:
        n, h = (vals.get((name, k), "---") for k in ["n_ep", "hours"])
        vals[(name, "min")] = "---" if "---" in (n, h) else f"{float(h) * 60 / int(n):.1f}"
    out = ["\\newcommand{\\val}[2]{\\ifcsname val@#1@#2\\endcsname\\csname val@#1@#2\\endcsname\\else\\textbf{??}\\fi}"]
    out += [f"\\expandafter\\def\\csname val@{m}@{k}\\endcsname{{{v}}}" for (m, k), v in sorted(vals.items())]
    open(f"{HERE}/values.tex", "w").write("\n".join(out) + "\n")
    print(f"  ok   values.tex ({len(vals)} values)")


def load(name):
    return json.load(open(f"{HERE}/tables-data/{name}.data.json"))


def fmt(k, v):
    if not isinstance(v, (int, float)):
        return "---"
    if k == "n_ep" or k in ("blocks", "dim"):
        return f"{v:.0f}"
    if k in ("hours", "params"):
        return f"{v:.1f}"
    return f"{v:.3f}" if k.startswith("ctc_") and k[4:].isdigit() or k == "ce" else f"{v:.2f}"


if __name__ == "__main__":
    main()
