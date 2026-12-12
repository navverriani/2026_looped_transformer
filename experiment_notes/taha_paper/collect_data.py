"""
Collects the means over seeds 0-2 for the figures of the report from the run outputs (results.json of the training
runs, analysis json of analyze.py) into fig_data.json. The run outputs are Kaggle outputs, not in the repo.

    python collect_data.py <dir with the Kaggle outputs> <scratch dir with runs/dd and out_a>
"""
import json
import sys

kaggle, scratch = sys.argv[1], sys.argv[2]
KS = ("2", "7", "12")


def load(paths):
    return [json.load(open(p)) for p in paths]


def mean_results(runs, variant):
    if not all(variant in r["results"]["2"] for r in runs):
        return None
    return [sum(100 * r["results"][k][variant]["success"] for r in runs) / len(runs) for k in KS]


def mean_analysis(runs, variant):
    return [sum(100 * r["variants"][variant][k]["kinds"]["success"] for r in runs) / len(runs) for k in KS]


B = load([f"{kaggle}/results_2026-11-30/runs/maze_runs/flex-loop-xy-reg-sc-rndk-dd-s{s}/results.json" for s in range(3)])
D = load([f"{kaggle}/results_albert_2026-11-30/maze_runs/flex-loopdiff-xy-reg-sc-rndk-dd-s{s}/results.json"
          for s in range(3)])
M = load([f"{scratch}/runs/dd/flex-mdm-xy-reg-dd-s{s}/results.json" for s in range(3)])
DA = load([f"{scratch}/out_a/analysis_ddD/flex-loopdiff-xy-reg-sc-rndk-dd-s{s}.json" for s in range(3)])
MA = load([f"{scratch}/out_a/analysis_ddM/flex-mdm-xy-reg-dd-s{s}.json" for s in range(3)])

series = {}
# one pass with k loops: prelude + 2 shared blocks x k + coda
series["B, one pass"] = [(2 * k + 2, mean_results(B, str(k))) for k in (1, 2, 3, 4, 6, 8, 16, 32, 64)
                         if mean_results(B, str(k))]
series["D, one pass"] = [(2 * k + 2, mean_results(D, str(k))) for k in (1, 2, 3, 4, 6, 8, 16, 32, 64)
                         if mean_results(D, str(k))]
series["MDM, random order"] = [(10 * s, mean_results(M, f"argmax-{s}")) for s in (1, 2, 4, 8, 16, 32, 64, 256)]
series["D, warm1"] = [(4 * s, mean_results(D, f"warm1-{s}")) for s in (4, 8, 16, 32, 64)]
series["MDM, re-noising"] = [(10 * s, mean_analysis(MA, f"confrn-{s}")) for s in (8, 16, 32)]
series["D, cold4, re-noising"] = [(10 * s, mean_analysis(DA, f"cold4rn-{s}")) for s in (8, 16, 32)]
for name, pts in series.items():
    assert all(v is not None for _, v in pts), name
json.dump({"K": KS, "series": series}, open("fig_data.json", "w"), indent=1)
for name, pts in series.items():
    print(name, [(x, [round(v, 1) for v in y]) for x, y in pts])
