# Taha's part: status for Davyd (2026-12-12, a larger maze added 2026-12-15, a fixed training time 2026-12-17)

Short version of `taha_flexmaze.md` (all runs, tables and details are there, the newest sections at the end). All
runs are finished, the last ones (every model with the same fixed training time) on 2026-12-17. A report in the format of your status report:
`taha_paper/main.pdf`. The report PDF `taha_flexmaze_report.pdf` is from 2026-11-30 and outdated in places (see
"Corrections" below).

## In seven points

1. **Albert's idea works.** The looped model trained with the masking objective of MDM (we call it D) and decoded
   step by step is the best model at low compute: as good as MDM with the paper's sampler with 20x fewer block
   applications (3 seeds, at 20k and at 40k training steps).
2. **With the best decoder for both, D = MDM at equal compute, with half the parameters** (4.5M vs 8.8M). The best
   decoder is Albert's other suggestion: re-noising during decoding (97.5-98% at K=2 after 40k steps, the best in the
   project). So the 20x is a statement about the sampler, not the model. Fits the ASR result: looped is about as good
   as non-looped with half the parameters.
3. **A random number of loops in training does not add accuracy.** D with a fixed 4 loops is as good as D with random
   2-12 loops. Random loops only help when one pass runs more loops than trained (depth extrapolation).
4. **The paper's hard setting (detours, several valid paths per pair) needs a flexible length, and then it is
   solved.** All fixed-length models (MDM, D) skip subgoals at K=7/12 and stay at 50-65%, where FlexMDM reports 90%;
   re-noising adds about 10 points, a unique training target (canonical targets) a bit more, neither is enough. A
   looped model that generates the path by insertion (from the subgoals, the middle cell of every gap per pass)
   reaches 100 / 99.7 / 100% (3 seeds) with about 5 passes, almost always the shortest path through the subgoals.
5. **Caveat on compute:** D needs 1.4x the training time per step of MDM, so "equal compute" above means equal compute
   at generation time, not in training. Point 7 compares at the same training time.
6. **On a larger maze (61x61, one run per model) the fixed-canvas models drop, insertion does not.** D and MDM lose
   7-10 points at K=2 without detours and 14-22 points at K=12 with detours; D stays at least as good as MDM (equal
   with re-noising, 6-19 points better with warm1-128 at a fifth of the compute of MDM with 256 steps). Insertion stays
   at 97.6-100%. Part of the drop is probably the training budget (same 20k steps for a maze with twice the cells).
7. **At the same training time the conclusions hold** (2.5 h per model on my Mac, the protocol of the ASR report:
   one run per model, four numbers = one pass and 32 steps with re-noising, each on dev and test). D (4.5M) and MDM
   (8.8M) are equal with re-noising (96.9 / 96.2 vs. 97.2 / 96.2%), although MDM does 26% more steps; in one pass
   D with fixed loops is 4-5 points better (73.2 / 75.3 vs. 68.9 / 70.2%, one run, less sure). Random loops in
   training cost 17% of the steps and 6-10 points in one pass. Insertion stays at 99% with detours, looped = no loop.
   Results and figure: last section of `taha_flexmaze.md`, `taha_budget_results/`, `taha_paper/figs/budget.pdf`.

## Setup in one paragraph

FlexMDM benchmark (Kim et al. 2025, arXiv 2509.01025, Sec. 5.1.2 / App. F.2), as you suggested on Slack: one fixed
41x41 maze (not given to the model), K = 2 / 7 / 12 subgoals as input, the model outputs the path as a sequence of
cells on a canvas (padded with PAD). Metric: success rate (every cell free, consecutive cells adjacent, subgoals
visited in order) on held-out start-goal pairs that never occur in training. One model for all K, 20k training steps
unless stated. "Block applications" = Transformer layers applied over the whole sequence per generated path, our
measure of generation compute.

Models:

- **A**: looped Transformer, 1 prelude + 2 shared blocks x 4 loops + 1 coda, input injection, RMSNorm on the state.
- **B**: A + self-conditioning (the prediction fed back into the loop) + random number of loops in training.
- **MDM**: masked diffusion baseline, 10 blocks, not looped (8.8M parameters, twice A/B/D).
- **D** (Albert, 2026-11-22): B trained like MDM (masked inputs). Decoders:
  - `warm1-S`: S steps, each 1 loop on the running state, then the most confident cells are fixed.
  - `cold4r-S`: S steps, each a fresh pass with 4 loops, cells fixed in random order.
  - `cold4rn-S`: as cold4r, with re-noising (Albert, 2026-11-23): every step re-predicts all cells and masks a random
    part again (the kept share grows linearly to 100%), so a decided cell can still change. For MDM: `confrn-S`.

## Results

Without detours (BFS shortest paths), success in %, K = 2 / 7 / 12, mean over seeds 0-2:

| Model, decoding | Block applications | 20k steps | 40k steps |
|---|---|---|---|
| A, 4 loops | 10 | 46.6 / 66.2 / 71.6 | - |
| B, 4 loops | 10 | 60.2 / 76.9 / 80.8 | 76.7 / 88.7 / 94.0 (seed 0) |
| MDM, 1 step | 10 | 50.2 / 73.2 / 78.4 | 72.7 / 90.1 / 94.1 |
| D, 4 loops, one pass | 10 | 55.3 / 81.6 / 86.0 | 77.9 / 95.5 / 97.2 |
| D, warm1-32 | 128 | 87.5 / 95.8 / 97.2 | 94.9 / 98.4 / 99.6 |
| MDM, 32 steps (the paper's sampler) | 320 | 83.6 / 94.1 / 96.4 | 93.0 / 97.7 / 99.1 |
| MDM, 256 steps | 2560 | 86.3 / 95.6 / 96.9 | 94.0 / 98.6 / 99.2 |
| **D, cold4rn-32 (re-noising)** | 320 | 93.2 / 98.5 / 99.0 | 97.5 / 99.8 / 99.7 |
| **MDM, confrn-32 (re-noising)** | 320 | 94.0 / 97.8 / 99.0 | 98.0 / 99.4 / 99.7 |

With detours (the paper's setting; our reconstruction of the "controlled detours" from xlm-core: up to 10 paths of
different lengths per pair, any valid path counts), 20k steps, mean over seeds 0-2:

| Model, decoding | Block applications | K=2 | K=7 | K=12 |
|---|---|---|---|---|
| B, 4 loops (seed 0) | 10 | 0.1 | 0.3 | 0.9 |
| MDM, 256 steps | 2560 | 77.7 | 41.4 | 33.5 |
| MDM, confrn-64 | 640 | 88.6 | 52.9 | 44.4 |
| D, cold4rn-64 | 640 | 87.9 | 57.1 | 50.9 |
| D, warm1-128 | 512 | 91.4 | 64.8 | 60.0 |
| D, canonical targets, cold4rn-64 (seed 0) | 640 | 91.7 | 62.5 | 55.3 |
| MDM, canonical targets, confrn-64 (seed 0) | 640 | 91.7 | 65.1 | 59.3 |
| **Insertion, looped (A + self-cond.)** | 45-63 | **100.0** | **99.7** | **100.0** |
| Insertion, 10 blocks, no loop (seed 0) | about the same | 100.0 | 99.3 | 100.0 |
| Paper: MDM | | 68.4 | 29.3 | 24.2 |
| Paper: FlexMDM | | 92.3 | 90.4 | 90.0 |

- Our MDM shows the pattern of the paper's MDM (good at K=2, bad at K=7/12), so the reconstruction of the detours
  seems to give the same difficulty.
- One pass fails with detours (B: about 0%): the prediction is a mixture of several paths. The step-by-step decisions
  pick one path.
- Errors with detours: jumps (the path breaks) and, new, contiguous paths that skip subgoals (26-30% at K=7/12 even
  with re-noising). Our explanation: on a fixed canvas the position of each subgoal depends on the lengths of all
  segments before it, so the model must commit to the lengths in advance. With a unique target (canonical targets,
  one run each) the skipped subgoals drop only from 26 / 34% to 18 / 21% (MDM), so several valid paths are only a part
  of the problem.
- Insertion: the generation sees only the subgoals and its own partial path (checked in the code), and its outputs are
  almost always the shortest path through the subgoals (80 / 90 / 94% exactly, mean 0-2% longer). Without detours it
  is also the best model (98.4 / 99.9 / 99.7, one run). The loop does not matter here: the deep insertion model is as
  good, with twice the parameters.

Error analysis without detours: almost only jumps, never walls or wrong order. With step-by-step decoding the remaining
errors are mostly paths of the wrong length (the length is fixed early by the PAD positions). Re-noising repairs both
the breaks and part of the wrong lengths, because decided cells can change.

## Generation by insertion (notebook C, finished 2026-12-12 15:50)

- **Insertion model** (`flexmaze/insert.py`, `--exp insert`), as in the Insertion Transformer (Stern et al. 2019):
  start from the subgoals; in every pass the model predicts, for every gap between two consecutive cells, the middle
  cell of the missing segment or "nothing", all gaps in parallel; stop when nothing is inserted (about log2 of the path
  length passes, here 4.5-6.3 on average). Looped (A + self-conditioning, fixed 4 loops, 4.5M) and a deep baseline
  (10 blocks as MDM, 8.8M), with detours (`det`, looped: seeds 0-2) and without (`dd`, seed 0).
- **Canonical targets** (`--exp canon`, seed 0): detour data, but the training target is the unique shortest path
  through the subgoals. Helps the fixed-canvas models only partly (see the detour table).
- Training on a T4: looped insertion 96-98 min, deep 78 min (so insertion costs about as much as D per step).

## A larger maze, 61x61 (finished 2026-12-15)

`--exp big`: the same benchmark on a 61x61 grid (2465 free cells instead of 1092, longest shortest path 117 instead
of 79, canvas 117 / 192 with detours), same data sizes, steps and models (D and insertion 6.1M, MDM 9.8M parameters
from the larger vocabulary). MDM and insertion seeds 0-1 on Kaggle, D seed 0 on my Mac (see problems). Success in %,
K = 2 / 7 / 12, seed 0 (the same data for all models; seed 1 of MDM within 5 points, of insertion within 0.4):

| Model, decoding | Block applications | Without detours | With detours |
|---|---|---|---|
| D, one pass, 64 loops | 130 | 31.6 / 52.7 / 67.1 | 0.1 / 0.4 / 0.0 |
| MDM, 256 steps | 2560 | 67.9 / 80.4 / 84.0 | 55.9 / 25.6 / 19.7 |
| D, warm1-128 | 512 | 76.7 / 86.1 / 89.6 | 65.5 / 43.5 / 38.4 |
| MDM, confrn-64 | 640 | 84.3 / 91.9 / 93.9 | 74.5 / 38.8 / 30.7 |
| D, cold4rn-64 | 640 | 86.0 / 93.5 / 95.5 | 71.7 / 39.1 / 29.9 |
| **Insertion, looped** | 47-72 | **97.6 / 99.2 / 99.9** | **99.5 / 99.1 / 100.0** |
| 41x41 for comparison: D cold4rn (32 / 64 steps) | 320 / 640 | 93.2 / 98.5 / 99.0 | 87.9 / 57.1 / 50.9 |

- The fixed-canvas models (D, MDM) lose a lot, insertion does not (4.7-7.2 passes on average, about one more than on 41x41).
- D >= MDM as on 41x41; the advantage of warm1 over MDM's sampler is larger here (with detours 18-19 points at K=7/12).
- MDM with one step drops from 50-78% to 12-28%, and the training loss is higher at the end: 20k steps are less
  converged on the larger maze. Longer training did not fit into the GPU quota.

## Problems, limitations, corrections

- **Bug, fixed (2026-12-13):** D's evaluation with `decode_at` kept the self-conditioning logits of all 64 loops in
  memory (not needed without `return_intermediate`). On 41x41 it fit, on 61x61 (larger vocabulary) it ran out of GPU
  memory after the training, and the checkpoint was only saved after the evaluation, so all 4 D runs of the larger
  maze were lost on Kaggle. Fixed in `model.py` (logits only kept when returned) and `train.py` (`model.pt` saved
  before the evaluation). Results on 41x41 are not affected (same outputs, only memory).
- **Kaggle GPU quota:** the weekly 30 h were used up after the larger-maze notebooks, so D on 61x61 was trained on my
  Mac (Apple M4, same code and configuration, seed 0 only). Seed 1 of D is missing.

- **Correction (2026-12-12):** the notes and the PDF said every success is the BFS path. Wrong for the runs with
  clean held-out pairs: the maze has loops and the metric counts any valid path, and 4-6% of the successes at K=2 are
  other valid paths (about half of the longer ones go into a dead end and back, which the paper's metric allows). The
  conclusions do not change; the re-noising gain is mostly the BFS path itself.
- **Earlier problem, fixed:** in the first runs held-out pairs could also occur in training (other direction or other
  K). Since `dedup_val` they cannot; all tables above are clean.
- Training compute is not equal (D 1.4x MDM per step); a compute-matched MDM run (about 57k steps vs D at 40k) was not
  done.
- 20k steps are not converged (40k adds a lot to every model).
- Not described in the paper, so ours may differ: paths, input encoding, training budget, the detours. Our absolute
  numbers are therefore not directly comparable to the paper's, the patterns are.
- Seed 0 only: B at 40k, B with detours, the local tests of the decoders.
- The Sisyphus/RETURNN recipe is tested only on tiny data and has neither the detours, nor D, nor the new decoders. All
  results come from the plain PyTorch script (Kaggle 2x T4 and an Apple M4). The Kaggle notebooks are built by a small
  local helper script that embeds the code (not in the repo).
- `GROUPS["loopdiff-pilot"]` in `train.py` (a 2x2 random/fixed loops x with/without aux loss, 10k steps) is defined
  but was not run; the `fixed` runs answer the main question.

## My first part (own maze task, `taha.md`, `src/looped_transformer_2026/maze/`)

A new random maze per example as input, the path as a mask on the grid, trained on side 11, tested on larger mazes
with more loops. RMSNorm on the loop state removes "overthinking" (100% at 16x the trained loops). With local
attention, more loops extrapolate to larger mazes (side 15 / 19 / 25: 85 / 54 / 31%; global attention: at most 17 / 1
/ 0%). Open: a non-looped baseline with local attention, so it is not shown that the extrapolation comes from the
loop. Kept short in the report as motivation, the focus is the FlexMDM part.

## Files and how to run

- Code: `src/looped_transformer_2026/flexmaze/` (`data.py`, `model.py`, `train.py`, `analyze.py`, `insert.py`).
- Run a group or single experiments: `PYTHONPATH=src python -m looped_transformer_2026.flexmaze.train --exp <name>`,
  for example `--exp fixed`, `long2`, `insert`, `canon`, `big` (the larger maze: these runs set
  `FLEXMAZE_CELLS=30` themselves, in a new process), `budget` (the same fixed training time for every model). Error analysis: `python -m
  looped_transformer_2026.flexmaze.analyze --runs <dir> --names <run> --variants cold4rn-32 --out <dir>`.
- Tests: `PYTHONPATH=src python -m pytest tests/test_flexmaze.py` (34 pass).
- The result files and checkpoints are not in the repo (Kaggle outputs), ask me if you need them. Exception: the
  results of the fixed-time test, `taha_budget_results/` (`results.json` per run).
