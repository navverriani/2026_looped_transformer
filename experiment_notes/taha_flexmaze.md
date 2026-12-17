# Experiments: Taha, maze benchmark of FlexMDM

Davyd (Slack, 2026-11-27): "for maze, take setup from here": FlexMDM, Kim et al. 2025, "Any-Order Flexible Length
Masked Diffusion", arXiv 2509.01025, Section 5.1.2 and Appendix F.2. Same benchmark as the paper, so that the looped
Transformer can be compared with (flexible length) masked diffusion models.

Separate from the first maze experiments (`taha.md`, `src/looped_transformer_2026/maze/`): there a new maze per
example is given as input and the path is a mask on the grid; here one fixed maze, not given to the model, and the
path is a sequence.

## Summary (2026-11-29, updated 2026-11-30)

State 2026-12-15 (re-noising, D with fixed loops, 40k steps with 3 seeds, insertion, a larger maze, a correction):
`taha_flexmaze_README.md` and the last four sections. In short: the "as good as MDM with 20x fewer block
applications" below holds against the paper's sampler; with re-noising for both, D and MDM are equal at equal block
applications, D with half the parameters. Insertion solves the detours; on a 61x61 maze D and MDM drop, insertion
does not.

Setup as the paper as far as it is described: one 41x41 maze, K = 2 / 7 / 12 subgoals, 15k start-goal pairs per K,
5% held out, success rate. Not described in the paper, so ours differs: the paths (BFS shortest path; the paper's
"controlled detours" only in the detour runs, in our reconstruction), the input encoding, the training budget. One
model for all K.

Success in % on the held-out pairs (clean: no held-out pair in training), K = 2 / 7 / 12, 20k training steps. Mean
(min-max) over seeds 0-2 (Kaggle, 2026-11-30), A: seed 0 on the Mac, seeds 1-2 on Kaggle. Block applications: per
generated path, one block = one Transformer layer on the whole sequence:

| Model | Block applications | K=2 | K=7 | K=12 |
|---|---|---|---|---|
| Looped (1 prelude + 2 shared x 4 loops + 1 coda), A | 10 | 46.6 (39.1-50.8) | 66.2 (60.4-73.6) | 71.6 (65.7-76.1) |
| Looped + self-conditioning + random loops in training (B), 4 loops | 10 | 60.2 (57.9-62.1) | 76.9 (75.7-78.8) | 80.8 (78.1-83.5) |
| MDM (10 blocks), 1 sampling step | 10 | 50.2 (49.6-50.9) | 73.2 (71.7-74.0) | 78.4 (76.5-80.0) |
| MDM, 8 steps | 80 | 76.3 (74.8-78.4) | 90.4 (89.7-90.8) | 93.6 (93.2-94.1) |
| MDM, 256 steps | 2560 | 86.3 (86.0-86.7) | 95.6 (94.5-96.9) | 96.9 (96.5-97.1) |
| B trained as diffusion (D, Albert's idea), 16 loops | 34 | 65.6 (62.9-68.1) | 91.1 (90.5-92.1) | 95.2 (95.1-95.3) |
| D, hard decisions in one loop, 8 steps (warm1-8) | 32 | 77.9 (76.8-78.7) | 92.8 (91.6-93.9) | 95.9 (94.8-96.8) |
| D, warm1-32 | 128 | 87.5 (85.6-88.7) | 95.8 (94.8-97.1) | 97.2 (95.1-98.3) |
| Paper: MDM / FlexMDM | | 68.4 / 92.3 | 29.3 / 90.4 | 24.2 / 90.0 |

With detours (the paper's setting in our reconstruction, mean over seeds 0-2): MDM with 256 steps 77.7 / 41.4 / 33.5
(the pattern of the paper's MDM), D warm1-64 (256 blocks) 79.0 / 59.7 / 56.6, D warm1-128 (512 blocks) 91.4 / 64.8 /
60.0; B (seed 0) 0.1 / 0.4 / 1.7. With 40k instead of 20k steps (seed 0, no detours): B 76.7 / 88.7 / 94.0, MDM with
1 step 71.2 / 89.9 / 93.1, with 256 steps 93.6 / 99.1 / 99.2, D warm1-32 (128 blocks) 95.2 / 99.5 / 99.9.

- Self-conditioning (feeding the prediction back into the loop) is the main gain of B over A: +14 / +11 / +9 points
  (mean over seeds; seed 0 alone overstated it: +16-21).
- At equal compute B beats MDM with 1 step, with half the parameters (4.5M vs 8.8M), but the gap shrinks with K:
  +10.0 / +3.7 / +2.4 points at 20k steps, +5.5 / -1.2 / +0.9 at 40k (seed 0). MDM with 8 or more steps is clearly
  better than B with any number of loops; B converges to a fixed point after 4-6 loops.
- 20k steps are far from converged: 40k steps add 12-20 points to B and to MDM with 1 step (seed 0). The table is at
  20k steps; at 40k the ranking is the same (seed 0).
- Albert's idea (D): B trained with the masking of MDM. Its loops keep helping up to about 16, and with hard decisions
  in one continuous loop (warm1: per step one loop, then the most confident cells are fixed) it is the best model at
  20k and at 40k steps: as good as MDM with 2.5-20x fewer block applications (warm1-32 with 128 = MDM with 256 steps =
  2560), about 2-16x if the output layer and the self-conditioning feedback are counted too. Without the masked
  training the hard decisions fail (B: 0-2%). In the continuous loop the most confident cells must be fixed first
  (random positions: 16 instead of 78% at K=2 with 8 steps); with a new pass per step random positions are better.
- With detours (several valid paths per pair) one pass fails (B, MDM with 1 step: 0-3%), and MDM shows the pattern of
  the paper (good at K=2, bad at K=7/12). D with hard decisions is better than MDM (3 seeds) with a tenth to a fifth
  of the block applications; at K=2 with 128 steps as good as FlexMDM (91.4 vs 92.3), at K=7/12 far from it (65 / 60
  vs about 90). With detours a new error appears: contiguous paths that skip subgoals (17-39% at K=7/12).
- Errors (no detours, all models): almost only jumps (the path breaks somewhere), never a wall, subgoals never out of
  order. With many MDM steps the remaining errors at K=2 are mostly paths of the wrong length.
- Open: more seeds at 40k; why the detours make K=7/12 hard (skipped subgoals) and what would help. The
  Sisyphus/RETURNN recipe (below) is tested only on tiny data and has neither the detours nor D yet.

Details of every run and of the problems found (e.g. the held-out overlap): the sections below. The same as a report
with figures (state 2026-11-30, 10 pages): `experiment_notes/taha_flexmaze_report.pdf`.

Code: `src/looped_transformer_2026/flexmaze/` (data.py, model.py, train.py, analyze.py), tests:
`tests/test_flexmaze.py`. Run:

```shell
PYTHONPATH=src python -m looped_transformer_2026.flexmaze.train --exp flex-loop,flex-deep
```

All results below come from this plain PyTorch script, run locally on an Apple M4 (MPS), not from Sisyphus/RETURNN.

Sisyphus/RETURNN version (2026-11-29), for the cluster: the same experiments (`train.EXPERIMENTS`) as a Sisyphus
graph, with the training by RETURNN (PyTorch backend, the same model class):

```shell
python ./sis manager recipe/looped_transformer_2026/sis_recipe/flexmaze_taha.py
```

- `flexmaze/jobs.py`: `FlexMazeDataJob` (training set as HDF, held-out pairs), `FlexMazeEvalJob` (success rate per
  K of a checkpoint, `results.json` as from `train.py`).
- `flexmaze/returnn_train.py`: `get_model`, `train_step`, LR schedule for the RETURNN config; `flexmaze/sis.py`:
  the graph (data -> `ReturnnTrainingJob` -> eval).
- `sis_recipe/flexmaze_taha.py`: the groups `final` (3 seeds) and `long` (40k steps).
- Small differences to `train.py` (see `returnn_train.py`): epochs over the data in random order instead of batches
  drawn with replacement (number of epochs for about the same number of steps, LR schedule over the epochs), EMA
  updated at the start of each step. So the Sisyphus results are not identical to the local ones.
- Tested locally end to end with tiny data (data job, RETURNN training of the looped model and MDM, eval job). On
  macOS, RETURNN hangs in its GPU check at startup (the subprocess of `diagnose_gpu.timeout`); the local test used a
  wrapper `rnn.py` without it. Not an issue on Linux.

## Task

| | From the paper | Chosen here (not stated in the paper) |
|---|---|---|
| Maze | one fixed 41x41 grid, recursive division with extra doors (their Listing 1, copied unchanged) | m = n = 20 cells, the defaults seed 2025, extra_door_frac 0.5 |
| Input | subgoals (g_1, ..., g_K), K in {2, 7, 12}, maze not given | one token per grid position (row * 41 + col) |
| Pairs | 15,000 start-goal pairs per K, 95% train, 5% held out | start, goal: two distinct valid cells, uniformly |
| Path | BFS shortest path, K-2 subgoals uniformly along "a chosen path", plus "controlled detours" (up to 10 paths per pair) | the BFS shortest path, no detours (procedure not described), so the target is unique |
| Metric | success rate: all visited cells valid, path connects the subgoals consecutively in order | starts at g_1, ends at g_K, neighbors in a row, subgoals in order; also: share of exactly the BFS path |
| Results | MDM 68.4 / 29.3 / 24.2, FlexMDM 92.3 / 90.4 / 90.0 % (Easy / Medium / Hard; the table does not name K, the text implies K = 2 / 7 / 12: "As K increases, MDM performance degrades markedly ... a gap of up to 60% at K = 12") | |

Known flaw (found 2026-11-28/29): the held-out pairs are not deduplicated against the training pairs. The BFS target
path of a start-goal pair is the same for all K, so what counts is the pair in training of any K, in either direction:
50 / 55 / 54 of the 750 held-out pairs (about 7%; within the same K and direction: 8 / 12 / 8). This inflates all
success rates, by up to about 2 points (7% x the gap between training and held-out pairs), similarly for all runs,
so the comparisons hold. Fixed with `dedup_val=True` (drops the 168 training examples with a held-out pair), used by
the groups `final` and `long`.

The maze: 1092 valid cells of 1681, many loops. Longest shortest path 79 cells, random pairs: mean 28, max 71.

## Model

Non-autoregressive: input 12 subgoal slots (unused: PAD), SEP, a canvas of 79 MASK tokens. Output per canvas
position a cell or PAD (end of the path). Cross-entropy against the BFS path. Global attention, 1D RoPE.

| Name | What | Params |
|---|---|---|
| `flex-loop` | 1 prelude + 2 shared blocks x 4 loops + 1 coda, input injection, RMSNorm on the state after every loop | 4.0M |
| `flex-deep` | 10 distinct blocks, no looping (same compute) | |

Dim 256, 8 heads (as the paper's DiT: dim 256, 8 heads, 8 layers, 8.5M params). One model for all three K (training
pairs mixed). AdamW, LR 1e-3, warmup 500, cosine, 20k steps, batch 64 (the paper: LR 1e-4, batch 256, up to 100
epochs, 4 A100). ~0.7 s/step on the M4, so ~4 h per model. Eval: success rate per K on the 750 held-out pairs, for
1 to 32 loops.

## Results

`flex-loop` (trained with 4 loops, 20k steps, 2.5 h on the M4), success rate in % on the 750 held-out pairs per K:

| K | 1 | 2 | 3 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| 2 | 0.0 | 12.1 | 41.9 | 46.9 | 45.2 | 44.7 | 44.5 |
| 7 | 0.0 | 19.1 | 61.1 | 65.1 | 65.5 | 65.6 | 65.7 |
| 12 | 0.0 | 24.9 | 61.7 | 67.5 | 67.1 | 66.9 | 66.9 |

- Every success is exactly the BFS path (the model never finds another valid path; trained only on BFS paths).
- More loops than in training: no gain, but also no loss (state norm).
- Generalization gap: success on 750 of the training pairs (k=4): K=2: 96.3, K=7: 95.3, K=12: 98.4, vs 46.9,
  65.1, 67.5 on held-out pairs. Partly memorized pairs instead of planning: more pairs or regularization (the paper:
  dropout 0.1, EMA, LR 1e-4) should help.
- More subgoals are easier here (they pin the path), for the paper's MDM harder.

Rough comparison with the paper (Easy / Medium / Hard = K 2 / 7 / 12, see above; rough, since our targets are the
shortest paths, without the paper's detours):

| | K=2 | K=7 | K=12 |
|---|---|---|---|
| MDM (paper) | 68.4 | 29.3 | 24.2 |
| FlexMDM (paper) | 92.3 | 90.4 | 90.0 |
| `flex-loop` (ours, k=4) | 46.9 | 65.1 | 67.5 |

Failures of `flex-loop` on held-out pairs (k=4), in % of all pairs:

| | K=2 | K=7 | K=12 |
|---|---|---|---|
| wrong path length | 28.3 | 16.0 | 14.4 |
| jump (consecutive cells not neighbors) | 24.5 | 18.9 | 18.1 |
| through a wall, subgoal missed | ~0 | 0 | 0 |

Success by path length (K=2): < 15 cells: 19%, 45+ cells: 62%. By number of shortest paths (K=2): unique: 20%,
> 100: 61%. So not the ties between shortest paths are hard, but short routes through narrow passages, where the
exact walls and doors of the maze matter (open regions are easy).

`flex-deep` (10 distinct blocks, 8.73M params, 2.0 h): K=2: 47.2, K=7: 64.7, K=12: 69.9. The same as `flex-loop`
(4.01M params, k=4: 46.9, 65.1, 67.5) within the noise (750 pairs: about +-3.5 points): looping gives the same
accuracy with less than half the parameters at the same compute, but no gain from more loops on this task.

### Improvements and the masked diffusion baseline (`--exp improve`)

| Name | Change | Against |
|---|---|---|
| `flex-loop-xy-reg` | cell vectors = free + row + column vector (input, output, feedback), dropout 0.1, EMA 0.999 of the weights for eval, LR 5e-4 | jumps, wrong lengths (no notion of neighbors), memorizing pairs |
| `flex-loop-xy-reg-sc` | + self-conditioning: after every loop the softmax of the current prediction (output layer on the state, no coda) is fed back into the canvas; aux loss 0.2 x mean CE of these predictions | jumps, wrong lengths (no chance to see and correct its own draft) |
| `flex-mdm-xy-reg` | masked diffusion, same data, budget, embeddings, regularization; 10 distinct blocks (8.8M params, the paper's DiT 8.5M); mask prob t ~ U(0.02, 1), CE on masked tokens; no time conditioning; sampling with 256 steps (random order, token sampled or argmax) | the comparison with the paper: if it reproduces the paper's MDM numbers, our setup is equivalent |

No official code of the paper (searched 2026-11-28; only third-party reimplementations, e.g. xlm-core). The team's
diffusion repo (rwth-i6/2026-diffusion-lm, MDLM/DUO for ASR) has no maze or flexible-length setup.

The detours, sources (searched 2026-11-30). The authors describe them nowhere in more detail than F.2:

- FlexMDM paper, v1 (2025-08-31) and v2 (2025-09-07), the only versions: one sentence ("compute the shortest path for
  each pair via breadth-first search, and then add controlled detours to obtain up to 10 distinct valid paths per
  pair"). The MDM template there is the same as ours: (g_1, ..., g_K) [SEP] Path, prompt not masked.
- Official code (github.com/brianlck/FlexMDM, linked from flexmdm.github.io): text, brackets, GSM8K, code infilling;
  no maze code in any of its 88 files or 104 commits.
- ICLR 2026 reviews (OpenReview forum ttuNnMRI6H): the reviewers call the maze task insufficient / "somewhat
  contrived", the authors answer it is "a conceptual testbed"; nothing on the detours.
- Later paper of the same group (arXiv 2607.26504, Kim, Du, Kakade, Chen et al.): no maze experiment.
- Zhang et al. 2026, "Variational Learning for Insertion-based Generation" (arXiv 2606.02133, other authors),
  App. D.1, "follows the setting used by FlexMDM": BFS shortest path, then "up to a fixed number of alternative simple
  paths by replacing a segment with a longer detour"; subgoals: the endpoints plus k-2 uniformly sampled interior
  points of the path. No code, number of paths not given.
- xlm-core (github.com/dhruvdcoder/xlm-core, `src/xlm/tasks/maze/generate.py`), a reconstruction of 2606.02133
  ("The papers do not publish generation code, datasets, exact difficulty-tier parameters, or a precise detour
  algorithm"): shortest path P (BFS, random neighbor order); up to 9 alternatives in at most 500 attempts: random
  positions i < j (j >= i + 2) on P, all other cells of P blocked, D = BFS path from P_i to P_j; accepted if D is
  longer than P_i..P_j and P_0..P_{i-1} + D + P_{j+1}.. visits no cell twice and is new. Each path is one example,
  its subgoals sampled on that path; endpoint pairs disjoint between the splits.

`flex-loop-xy-reg` (A), success in % on held-out pairs:

| K | 2 | 3 | 4 | 8 | 32 |
|---|---|---|---|---|---|
| 2 | 9.2 | 36.7 | 45.9 | 41.3 | 40.5 |
| 7 | 17.6 | 54.5 | 60.5 | 55.5 | 55.1 |
| 12 | 20.0 | 59.1 | 67.9 | 61.6 | 61.3 |

No improvement over `flex-loop` (46.9, 65.1, 67.5), and now a bit worse with more loops than trained.

Failures and generalization gap at the trained k (held-out: success / wrong length / jump; train pairs: success):

| | K=2 | K=7 | K=12 |
|---|---|---|---|
| `flex-loop` | 46.9 / 28.3 / 24.5; train 96.3 | 65.1 / 16.0 / 18.9; train 95.3 | 67.5 / 14.4 / 18.1; train 98.4 |
| `flex-deep` | 47.2 / 27.9 / 24.4; train 97.7 | 64.7 / 19.1 / 15.6; train 96.9 | 69.9 / 16.0 / 12.9; train 98.3 |
| `flex-loop-xy-reg` | 45.9 / 23.7 / 30.1; train 82.9 | 60.5 / 14.7 / 24.3; train 88.0 | 67.9 / 16.4 / 15.2; train 89.3 |
| `flex-loop-xy-reg-sc` | 61.3 / 16.7 / 22.0; train 94.1 | 79.2 / 7.3 / 13.5; train 93.5 | 83.9 / 6.4 / 9.6; train 97.3 |

Regularization lowered the success on the training pairs (96-98 -> 83-89) without raising it on new pairs: the gap
is not plain overfitting, the models do not have a general procedure for unseen pairs. The row/column vectors did
not reduce the jumps.

`flex-loop-xy-reg-sc` (B, 4.51M params, 2.8 h on the M4), success in % on held-out pairs:

| K | 1 | 2 | 3 | 4 | 6 | 8 | 32 |
|---|---|---|---|---|---|---|---|
| 2 | 1.5 | 33.2 | 55.3 | 61.3 | 62.3 | 60.3 | 58.8 |
| 7 | 3.6 | 49.9 | 74.3 | 79.2 | 76.5 | 74.8 | 74.1 |
| 12 | 3.9 | 57.1 | 79.1 | 83.9 | 82.9 | 81.3 | 79.9 |

The first change that helps on new pairs: +14 to +16 points over `flex-loop` and `flex-deep` at k=4 (noise about
+-3.5 points). Compared with A (the same without the feedback): wrong lengths 23.7 / 14.7 / 16.4 -> 16.7 / 7.3 / 6.4,
jumps 30.1 / 24.3 / 15.2 -> 22.0 / 13.5 / 9.6; the gap between training and held-out pairs shrank from 30-49 points
(`flex-loop`) to 13-33. So the loops are now used as refinement steps: the model sees its own draft of the path and
corrects it. Since A alone did not help, the gain is from the feedback with its aux loss (the two not separated, one
run). More loops than trained: slightly worse (K=12: 83.9 at 4, 79.9 at 32; trained with 4 loops only). Now a few
successes are valid paths other than the BFS path (at most 2 of 750).

`flex-mdm-xy-reg` (C, 8.78M params, 20k steps: 2.8 h of training, 3.9 h on the clock with a 67 min pause; eval
37 min), success in % on held-out pairs with 256 sampling steps (exactly the BFS path in brackets):

| K | sample | argmax |
|---|---|---|
| 2 | 78.8 (69.2) | 86.3 (79.3) |
| 7 | 89.1 (86.1) | 95.3 (94.1) |
| 12 | 92.3 (89.7) | 97.1 (95.2) |

| | K=2 | K=7 | K=12 |
|---|---|---|---|
| MDM (paper) | 68.4 | 29.3 | 24.2 |
| FlexMDM (paper) | 92.3 | 90.4 | 90.0 |
| `flex-mdm-xy-reg` (ours, MDM, argmax) | 86.3 | 95.3 | 97.1 |
| `flex-loop-xy-reg-sc` (ours, looped, k=4) | 61.3 | 79.2 | 83.9 |

- The calibration fails: our MDM reproduces neither the numbers nor the trend of the paper's MDM (here more subgoals
  are easier, also for MDM); it is as good as the paper's FlexMDM. So our task differs from the paper's in exactly
  what makes it hard for MDM. Most likely the detours: in the paper up to 10 paths per pair, so the length of the
  target and the canvas positions of the subgoals are not fixed by the input, and a fixed-length model has to commit
  to them early (the paper's argument for FlexMDM); here the target is the unique shortest path. The paper's numbers
  are not comparable with ours, only runs on the same data are.
- On our data, MDM beats the best looped model by 13-25 points. But it uses 256 forward passes of 10 blocks (2560
  block applications) against 10 for the looped model at k=4, and 8.8M vs 4.5M params. With one sampling step, the
  MDM predicts all positions at once, as `flex-deep`.
- argmax is better than sampling (the target is unique). 1-10% of the pairs (most for K=2) are solved with a valid
  path other than the BFS path (looped models: at most 2 of 750).

Comparison at the same compute: C with fewer sampling steps (argmax, results in
`~/maze_runs/flex-mdm-xy-reg/steps_sweep.json`; 256: from the training eval), success in % on held-out pairs. One
step = one forward pass of 10 blocks:

| K | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 47.7 | 55.9 | 64.5 | 74.8 | 80.0 | 84.7 | 84.4 | 86.3 | 86.3 |
| 7 | 74.0 | 81.5 | 87.9 | 91.2 | 93.3 | 94.4 | 95.2 | 96.1 | 95.3 |
| 12 | 78.0 | 83.5 | 89.9 | 93.5 | 95.2 | 97.1 | 96.8 | 96.5 | 97.1 |

- At the same compute (10 block applications: one MDM step, the looped models at k=4, `flex-deep`), the looped
  model with self-conditioning is the best: 61.3 / 79.2 / 83.9 vs MDM 47.7 / 74.0 / 78.0 (with half the params).
  MDM needs 2-4 steps (2-4x the compute) to catch up.
- MDM turns more compute into accuracy up to about 32 steps (320 block applications); the looped models do not
  (more loops than trained: no gain).
- MDM with one step is better than `flex-deep` for K=7 and K=12 (74.0 / 78.0 vs 64.7 / 69.9), the same for K=2:
  training on all masking levels (the path given parts of it) also helps the prediction from nothing.

### Random number of loops (`flex-loop-xy-reg-sc-rndk`)

B with a random number of loops per training step, k uniform in 2..12, gradients only through the last 4 loops (the
loops before run without autograd), aux loss on the intermediate predictions of these 4 loops. Goal: the model
improves its draft in every loop, so that more loops at test time help, as more sampling steps do for MDM. Eval up
to 64 loops (130 block applications, as MDM with 13 steps). 20k steps, 3.5 h of training. Success in % on held-out
pairs:

| K | 1 | 2 | 3 | 4 | 6 | 12 | 32 | 64 |
|---|---|---|---|---|---|---|---|---|
| 2 | 2.4 | 43.2 | 55.6 | 61.3 | 61.9 | 62.5 | 61.7 | 61.7 |
| 7 | 5.2 | 60.1 | 74.5 | 78.1 | 78.8 | 78.8 | 78.5 | 78.5 |
| 12 | 5.6 | 63.7 | 80.0 | 83.1 | 82.9 | 82.9 | 83.1 | 82.9 |

- Stable now: no loss with more loops (B at 32 loops: 58.8 / 74.1 / 79.9), and better with 2 loops (B: 33.2 / 49.9 /
  57.1). The iteration converges to a fixed point after about 4-6 loops.
- But no gain from more loops either: the plateau (62.5 / 78.8 / 83.1) is B's best. More compute does not help,
  unlike MDM (with 13 steps, about the same 130 block applications: 75-80 / 91-93 / 94-95).
- Interpretation: the soft feedback converges to a fixed point z* = F(z*), and further loops add no information.
  MDM commits tokens in every step (hard decisions that change its input), so later steps condition on decisions.
  Next candidate: hard commitments in the loop (fix the most confident cells, as MDM unmasking).

### Clean repetitions (`--exp final`, seed 0, `dedup_val=True`)

The three main runs again, without the held-out pairs in training (2026-11-29, 00:51-09:16 local, 20k steps each).
Success in % on held-out pairs (750 per K, standard error about 1.5-1.8 points); old = the same run with leakage:

| Run | K=2 | K=7 | K=12 | old |
|---|---|---|---|---|
| A (`flex-loop-xy-reg`), 4 loops | 39.1 | 60.4 | 65.7 | 45.9 / 60.5 / 67.9 |
| B random loops (`-sc-rndk`), 4 loops | 59.3 | 76.7 | 81.9 | 61.3 / 78.1 / 83.1 |
| B random loops, plateau (6-64 loops) | 61.1 | 76.4 | 81.6 | 62.5 / 78.8 / 83.1 |
| MDM argmax, 1 step | 46.8 | 69.3 | 74.0 | 47.7 / 74.0 / 78.0 |
| MDM argmax, 8 steps | 73.3 | 89.5 | 93.5 | 74.8 / 91.2 / 93.5 |
| MDM argmax, 32 steps | 81.3 | 93.3 | 97.2 | 84.7 / 94.4 / 97.1 |
| MDM argmax, 256 steps | 84.7 | 96.0 | 97.1 | 86.3 / 95.3 / 97.1 |

- The conclusions hold: at equal compute (10 block applications) B beats MDM by 7-13 points; MDM scales with steps,
  B plateaus after 4-6 loops (stable up to 64).
- Most changes are within 1-2 points, as the leakage estimate predicted. Larger: A at K=2 (-6.8) and MDM with
  1 step at K=7/12 (-4.7 / -4.0). The leakage can explain at most about 2 points, so the rest is variance between
  training runs (the batches change with the training set). More seeds are needed for differences below about 5 points.
- A degrades after 4 loops (39.1 -> 35.9 at K=2, 60.4 -> 55.3 at K=7), B with random loops does not.

### Seeds 0-2 on Kaggle (`--exp final`, B and MDM, 2026-11-29/30)

The same script and configs (`flex-loop-xy-reg-sc-rndk-dd-s{0,1,2}`, `flex-mdm-xy-reg-dd-s{0,1,2}`, 20k steps,
`dedup_val=True`) on a Kaggle notebook with 2x Tesla T4 (PyTorch 2.11, CUDA), B on one GPU and MDM on the other.
Training time per run: B 70 min, MDM 50 min (Mac M4: about 3.5 h / 2.5 h). Seed 0 again, to see the hardware effect.

Success in % on held-out pairs, K = 2 / 7 / 12:

| Run | seed 0 (Mac) | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|---|
| B, 4 loops | 59.3 / 76.7 / 81.9 | 57.9 / 76.3 / 80.8 | 60.7 / 75.7 / 78.1 | 62.1 / 78.8 / 83.5 | 60.2 / 76.9 / 80.8 |
| B, 64 loops | | | | | 61.9 / 77.8 / 81.2 |
| MDM, 1 step | 46.8 / 69.3 / 74.0 | 50.9 / 74.0 / 76.5 | 50.0 / 74.0 / 78.5 | 49.6 / 71.7 / 80.0 | 50.2 / 73.2 / 78.4 |
| MDM, 8 steps | 73.3 / 89.5 / 93.5 | | | | 76.3 / 90.4 / 93.6 |
| MDM, 256 steps | 84.7 / 96.0 / 97.1 | | | | 86.3 / 95.6 / 96.9 |

B minus MDM with 1 step (equal compute), per seed: seed 0 +7.0 / +2.3 / +4.3, seed 1 +10.7 / +1.7 / -0.4,
seed 2 +12.5 / +7.1 / +3.5.

- Same seed, other hardware: B within 1.4 points of the Mac run, MDM with 1 step 2.5-4.7 points better. The GPU
  rounding changes the training trajectory, so a run on other hardware acts like a new training seed (same data and
  batches). The Mac MDM-1 value is below the Kaggle range of all 3 seeds, i.e. it was an unlucky run.
- The conclusion from seed 0 holds only partly: B is clearly better than MDM at equal compute for K=2 (+10 points)
  and slightly for K=7 (+4), at K=12 the difference (+2.4) is within the seed spread. MDM with 8 or more steps is
  clearly better than B with any number of loops.
- The ranking MDM-256 > MDM-8 > B > MDM-1 holds in every seed and K, except seed 1 at K=12 (B 78.1, MDM-1 78.5).

### Detours (`--exp detours`, Kaggle 2026-11-30)

Goal: the task of the paper, where the input does not fix the target path (several paths per pair, of different
lengths), the case in which the paper's MDM fails and FlexMDM does not. Procedure: xlm-core's reconstruction (see
"The detours, sources" above), in `data.make_example_groups` / `data.detour_paths`; option
`TrainConfig(paths_per_pair=10, max_path_len=128)`, without it the data is unchanged.

- Per start-goal pair: the BFS shortest path and up to 9 detours, each path one training example with subgoals
  sampled on it. Held out by pair (with `dedup_val`: no held-out pair in training, either direction, any K); the eval
  uses one random path of each held-out pair (750 per K, as before). "bfs_path" in `results.json` is then the share
  of exactly this target path.
- Measured on our maze (1000 pairs per K): 9.8-10 paths per pair; a detour adds 12 cells on average (median 8,
  90%: 28-30, max 134); the paths have 40 cells on average, 99.5% at most 128 (canvas 128 instead of 79, longer
  paths dropped). About 430k training examples instead of 43k.
- Runs: `flex-loop-xy-reg-sc-rndk-det-s0` (B) and `flex-mdm-xy-reg-det-s0`, 20k steps as before.
- The Sisyphus/RETURNN recipe does not have the detours yet (`FlexMazeDataJob` builds the default data).

Started with them (same Kaggle session): `flex-loop-xy-reg-sc-rndk-dd-40k`, `flex-mdm-xy-reg-dd-40k` (40k steps,
does B's plateau come from too little training?) and `flex-loop-xy-reg-dd-s1`, `-s2` (A, seeds 1-2).

Results (seed 0, 20k steps; B 112 min, MDM 82 min training, D 116 min in the Albert session; success in % on the
held-out pairs, K = 2 / 7 / 12, any valid path through the subgoals counts):

| Model, decoding | Block applications | K=2 | K=7 | K=12 |
|---|---|---|---|---|
| B, 4 / 64 loops | 10 / 130 | 0.1 / 0.1 | 0.3 / 0.4 | 0.9 / 1.7 |
| MDM, 1 step | 10 | 2.5 | 1.3 | 0.8 |
| MDM, 8 steps | 80 | 43.1 | 23.6 | 18.3 |
| MDM, 32 steps | 320 | 69.6 | 38.0 | 27.5 |
| MDM, 256 steps | 2560 | 76.8 | 38.9 | 32.5 |
| D (Albert's idea, below), 64 loops, one pass | 130 | 4.1 | 4.3 | 6.7 |
| D, cold4-32 / cold4r-32 | 320 | 66.5 / 66.1 | 42.0 / 41.3 | 37.2 / 35.6 |
| D, warm1-32 | 128 | 60.4 | 45.2 | 46.3 |
| D, warm1-64 | 256 | 79.2 | 58.3 | 53.7 |
| Paper: MDM / FlexMDM | | 68.4 / 92.3 | 29.3 / 90.4 | 24.2 / 90.0 |

- One pass fails (B, MDM with 1 step, D without hard decisions: at most 7%). When the input allows several paths, the
  prediction at each position is a mixture of them, and its argmax is not a path. The hard decisions of the iterative
  generation choose one path step by step.
- MDM shows the pattern of the paper's MDM: good at K=2, bad at K=7/12 (76.8 / 38.9 / 32.5 vs 68.4 / 29.3 / 24.2). So
  our reconstruction of the detours gives the effect that the paper reports and that FlexMDM's insertions solve.
  Interpretation (not tested): with detours, the canvas position of a subgoal depends on the lengths of all segments
  before it, which a fixed-length canvas has to fix in advance; more subgoals, more such choices.
- D with hard decisions is better than MDM at all K with a tenth of the block applications (warm1-64 vs MDM with 256
  steps: +2.4 / +19.4 / +21.2), and still improves from 32 to 64 steps. Far from FlexMDM (about 90).
- `bfs_path` (exactly the held-out target path): MDM 256 steps 3.1 / 6.7 / 8.9, D warm1-64 4.4 / 11.7 / 18.4. The
  models mostly find other valid paths.
- Seed 0 only.

### 40k steps and A seeds 1-2 (Kaggle 2026-11-30, the same session as the detours)

Seed 0, no detours, 40k steps, otherwise as the seed runs (B 139 min, MDM 102 min training). Success in %, K = 2 / 7
/ 12, beside seed 0 at 20k steps (Kaggle):

| Model, decoding | Block applications | 40k steps | 20k steps |
|---|---|---|---|
| B, 4 loops | 10 | 76.7 / 88.7 / 94.0 | 57.9 / 76.3 / 80.8 |
| B, 64 loops | 130 | 78.8 / 90.4 / 93.1 | 60.4 / 76.1 / 82.3 |
| MDM, 1 step | 10 | 71.2 / 89.9 / 93.1 | 50.9 / 74.0 / 76.5 |
| MDM, 8 steps | 80 | 86.7 / 96.1 / 98.1 | 74.8 / 90.7 / 93.5 |
| MDM, 256 steps | 2560 | 93.6 / 99.1 / 99.2 | 86.1 / 96.9 / 97.1 |

- 20k steps are far from converged: +12 to +20 points for B and for MDM with 1 step. The comparisons at 20k steps are
  between undertrained models.
- At 40k, B with 4 loops beats MDM with 1 step only at K=2 (+5.5 / -1.2 / +0.9). B still converges, after about 8
  loops. MDM with 256 steps is above the paper's FlexMDM (on our task without detours).
- D, the best model at 20k steps, has no 40k run yet.

A (no self-conditioning, 4 loops), seeds 1-2: 50.8 / 64.7 / 72.8 and 50.0 / 73.6 / 76.1; with seed 0 (Mac, 39.1 /
60.4 / 65.7) the mean is 46.6 / 66.2 / 71.6. The gain of B over A is +14 / +11 / +9 points; seed 0 alone overstated
it. A degrades after 4 loops in all seeds (seeds 1-2 at 8 loops: 46.4 / 66.4 / 72.4).

### Albert's idea: the looped model trained as a diffusion model (`--exp albert`, Kaggle 2026-11-30)

Albert (Slack #all-looped-transformer, 2026-11-22): a looped Transformer trained with the forward process of a
diffusion LM, but with several iterations per training step; in generation "we just loop until we finish", on
continuous vectors, maybe with labels as input. Here (D, `flex-loopdiff-xy-reg-sc-rndk`, `mode="loopdiff"`):

- Training: B (self-conditioning, random loops 2..12, gradients through the last 4), but the input canvas masked as
  for MDM (every target token masked with probability t ~ U(0.02, 1)), cross-entropy on the masked positions.
- Evaluation: from the empty canvas with k loops (as B), and the generation with hard decisions
  (`model.generate`): every step some loops, then the most confident still masked positions are fixed to their
  argmax tokens (the same number per step, all fixed after the last step) and are input of the next step (embedding,
  prelude, injected). `warm<l>-<S>`: one continuous loop (state and feedback go on, l loops per step, 2l + 2 block
  applications per step); `cold<l>-<S>`: every step a new pass of l loops (cold4: 10 per step, as an MDM step);
  `r`: random positions instead of the most confident ones. MDM can now also be evaluated in confidence order
  (`conf-<S>`, `mdm_conf_steps`), with the same schedule.
- Runs: seeds 0-2 on the clean data (72 min training each on a T4), seed 0 with detours (in the detour section).

Results (seeds 0-2, 20k steps; success in % on the held-out pairs, mean (min-max), K = 2 / 7 / 12; B and MDM: the
seed runs above):

| Model, decoding | Block applications | K=2 | K=7 | K=12 |
|---|---|---|---|---|
| B, 4 loops | 10 | 60.2 (57.9-62.1) | 76.9 (75.7-78.8) | 80.8 (78.1-83.5) |
| D, 4 loops (one pass) | 10 | 55.3 (53.5-57.3) | 81.6 (81.3-81.9) | 86.0 (83.1-88.1) |
| MDM, 1 step | 10 | 50.2 (49.6-50.9) | 73.2 (71.7-74.0) | 78.4 (76.5-80.0) |
| D, 16 loops | 34 | 65.6 (62.9-68.1) | 91.1 (90.5-92.1) | 95.2 (95.1-95.3) |
| D, 64 loops | 130 | 66.4 (64.0-68.9) | 91.0 (90.3-92.3) | 95.2 (94.8-95.5) |
| B, 64 loops | 130 | 61.9 (60.4-62.7) | 77.8 (76.1-79.2) | 81.2 (78.1-83.1) |
| D, warm1-8 | 32 | 77.9 (76.8-78.7) | 92.8 (91.6-93.9) | 95.9 (94.8-96.8) |
| MDM, 4 steps | 40 | 69.7 (67.9-71.5) | 84.8 (82.9-86.0) | 89.6 (88.7-91.1) |
| D, warm1-16 | 64 | 85.1 (82.5-86.5) | 94.8 (92.9-96.1) | 97.2 (95.1-98.4) |
| D, cold4-8 (most confident positions) | 80 | 71.0 (69.9-71.9) | 86.8 (85.5-87.5) | 92.1 (89.5-94.1) |
| D, cold4r-8 (random positions) | 80 | 77.6 (76.7-79.3) | 92.9 (92.7-93.2) | 95.2 (95.1-95.6) |
| MDM, 8 steps (random order) | 80 | 76.3 (74.8-78.4) | 90.4 (89.7-90.8) | 93.6 (93.2-94.1) |
| D, warm1-32 | 128 | 87.5 (85.6-88.7) | 95.8 (94.8-97.1) | 97.2 (95.1-98.3) |
| MDM, 16 steps | 160 | 81.6 (81.1-82.5) | 92.7 (91.3-93.9) | 94.4 (93.5-95.2) |
| D, warm1-64 | 256 | 89.0 (86.7-90.7) | 96.2 (95.9-96.5) | 97.7 (96.7-98.4) |
| D, cold4-32 | 320 | 76.4 (73.7-80.3) | 88.6 (86.8-89.9) | 92.0 (90.0-94.9) |
| D, cold4r-32 | 320 | 84.8 (84.1-85.7) | 96.6 (96.0-97.2) | 98.0 (97.5-98.5) |
| MDM, 32 steps | 320 | 83.6 (82.1-84.5) | 94.1 (92.0-95.2) | 96.4 (95.7-97.2) |
| MDM, 256 steps | 2560 | 86.3 (86.0-86.7) | 95.6 (94.5-96.9) | 96.9 (96.5-97.1) |

- The masked training makes the loops useful: D improves up to about 16 loops, B stops after 4-6. With few loops D is
  weaker than B (K=2 with 1 / 2 / 3 loops: 0.4 / 25.4 / 45.2 vs 2.4 / 37.1 / 54.3), and at K=2 also with many. At
  K=7/12, D with 8 loops (18 block applications: 90.5 / 94.4) is as good as MDM with 8-16 steps (80-160).
  Interpretation: in training D sees canvases with some correct cells and learns to complete a partial path; the
  self-conditioning feedback then acts as a soft partial path from the previous loop.
- Hard decisions in one continuous loop (warm1: the state and the feedback go on, every step one loop, then the most
  confident cells fixed) are the best: as good as MDM with 2.5-20x fewer block applications (warm1-8 vs MDM 8 steps,
  warm1-16 vs 32 steps, warm1-32 vs 256 steps), with half the parameters. The block applications leave out the
  output layer (1682 classes on the canvas, 0.44 blocks) and the self-conditioning feedback (output layer and
  feedback table, 0.89 blocks). A warm1 step needs both once: 5.3 blocks instead of 4, an MDM step 10.4 instead of
  10. Counted so, the factor is 2-16x.
- A new pass per step (cold4, i.e. MDM sampling with D as the denoiser, 10 blocks per step): with random positions
  slightly better than MDM at the same number of steps (+1.2 to +2.5 points at 8 and 32 steps; but 13.1 vs 10.4
  blocks per step with the self-conditioning). With the most confident positions it is worse than with random ones
  (K=2: -6.6 at 8 steps, -8.4 at 32), while in the continuous loop (warm1) the confidence order works. MDM in
  confidence order is not better than in random order either (error analysis below).
- Without the masked training the hard decisions do not work: B with cold4/warm1 0-2% (error analysis below).

Error analysis (`flexmaze/analyze.py`, no training) of the Kaggle runs of seeds 0-2 (B, MDM), in the same session:
kinds of errors (wall, jump, wrong ends, subgoals missing or out of order), length of the predicted vs. the target
path; also B with hard decisions (without diffusion training) and MDM in confidence order.

Results (mean over seeds 0-2, % of the held-out pairs, K = 2 / 7 / 12). "jump": two consecutive cells that are not
neighbors; "ends": does not start at g_1 or does not end at g_K. "wall" and "order" (subgoals missed or out of order)
are at most 0.2 everywhere; "empty" is 0 except for B with hard decisions. Length: same as, shorter or longer than
the target path:

| Model, decoding | success | jump | ends | same length | shorter | longer |
|---|---|---|---|---|---|---|
| B, 4 loops | 60.2 / 76.9 / 80.8 | 37.2 / 21.4 / 17.1 | 2.6 / 1.7 / 2.1 | 81.6 / 89.6 / 91.0 | 8.3 / 5.3 / 4.4 | 10.1 / 5.2 / 4.6 |
| MDM, 1 step | 50.2 / 73.2 / 78.4 | 45.9 / 21.6 / 16.0 | 4.0 / 5.2 / 5.5 | 81.5 / 88.4 / 89.7 | 9.9 / 6.7 / 6.2 | 8.6 / 5.0 / 4.1 |
| MDM, 8 steps | 75.4 / 89.4 / 93.0 | 22.7 / 8.9 / 5.6 | 1.9 / 1.6 / 1.4 | 86.7 / 93.6 / 94.9 | 7.6 / 4.0 / 2.9 | 5.7 / 2.4 / 2.2 |
| MDM, 64 steps | 86.2 / 94.8 / 96.7 | 12.7 / 4.2 / 2.7 | 1.1 / 1.0 / 0.6 | 87.3 / 95.0 / 96.5 | 6.7 / 3.0 / 2.0 | 6.0 / 2.0 / 1.5 |
| MDM, 8 steps, confidence order | 73.4 / 89.9 / 92.4 | 23.7 / 8.5 / 6.1 | 2.9 / 1.6 / 1.3 | 83.6 / 93.9 / 95.8 | 14.1 / 5.4 / 3.3 | 2.3 / 0.8 / 0.9 |
| B, cold4-8 (no masked training) | 0.1 / 0.1 / 0.0 | 78.1 / 86.4 / 86.4 | 4.5 / 1.7 / 1.0 | 4.2 / 7.0 / 10.4 | 93.2 / 90.7 / 84.9 | 2.6 / 2.3 / 4.6 |

- The models know the maze and the order of the subgoals: no cell on a wall, and every contiguous path with the right
  ends visits all subgoals in order. The errors are jumps: the path breaks somewhere.
- Length: in one pass 82% (K=2) to 91% (K=12) of the paths have the length of the target path. B at K=2: 18% have
  the wrong length, so at least 21% have the right length and still break. More MDM steps remove the jumps (45.9 ->
  12.7 at K=2) but fix the length only a little (81.5 -> 87.3% right): the remaining errors are mostly the length (a
  path shorter than the target is always wrong: 6.7% at 64 steps). This is the problem FlexMDM addresses: the length
  is built by insertions instead of fixed by the PAD positions.
- Confidence order makes MDM's paths more often too short (14.1 vs 7.6% at K=2, 8 steps). Probably the PAD positions
  at the end of the canvas are the most confident, and fixing them early fixes the length too early.
- B with hard decisions: the paths are far too short or empty (up to 21% without any cell). B never saw fixed tokens
  in its input.
- The analysis samples other random orders for MDM than the evaluation at the end of training (8 steps: 75.4 / 89.4 /
  93.0 here, 76.3 / 90.4 / 93.6 there): about 1 point of sampling noise.
- D: analyzed in the next session (`albert2`), see "Error analysis of D without detours" below.

### D at 40k steps, detours with seeds 1-2, error analysis of D (`--exp albert2`, Kaggle 2026-11-30)

- `flex-loopdiff-xy-reg-sc-rndk-dd-40k`: D with 40k steps (seed 0), against B and MDM at 40k (above): does D's
  advantage hold when all models are trained longer?
- `flex-loopdiff-xy-reg-sc-rndk-det-s1`, `-s2` and `flex-mdm-xy-reg-det-s1`, `-s2`: the detours with seeds 1-2.
- The new D runs evaluate the continuous loop also in random order (`warm1r-<S>`) and with 128 steps
  (`train._GEN_EVAL_2`); the first D runs get these variants from the analysis.
- Error analysis (`analyze.py`, default variants by mode, `LOOPDIFF_VARIANTS` for D) of the D runs (seeds 0-2, and
  seed 0 with detours), of MDM with detours (seed 0), and of B and MDM at 40k steps.

Kaggle 2x T4, started 09:35 after an hour in the queue, 6.4 h in total. Training: D at 40k 145 min, D with detours
112-117 min, MDM with detours 78 min; the analysis 1.3 h. Success in % on the held-out pairs, K = 2 / 7 / 12.

D at 40k steps (seed 0; B and MDM at 40k from the section "40k steps"):

| Model, decoding | Block applications | K=2 | K=7 | K=12 |
|---|---|---|---|---|
| B, 4 loops | 10 | 76.7 | 88.7 | 94.0 |
| D, 4 loops | 10 | 76.8 | 95.5 | 97.1 |
| MDM, 1 step | 10 | 71.2 | 89.9 | 93.1 |
| D, 16 loops | 34 | 86.1 | 98.4 | 99.3 |
| D, warm1-8 | 32 | 89.7 | 98.7 | 99.5 |
| MDM, 8 steps | 80 | 86.7 | 96.1 | 98.1 |
| D, cold4r-8 | 80 | 88.1 | 98.7 | 99.3 |
| D, warm1-32 | 128 | 95.2 | 99.5 | 99.9 |
| D, warm1r-32 (random positions) | 128 | 60.8 | 68.0 | 64.9 |
| MDM, 32 steps | 320 | 92.1 | 97.7 | 98.9 |
| MDM, 32 steps, confidence order (analysis) | 320 | 92.5 | 98.7 | 98.8 |
| MDM, 256 steps | 2560 | 93.6 | 99.1 | 99.2 |

- D's advantage holds at 40k: warm1-8 beats MDM with 8 steps (2.5x fewer block applications), warm1-32 beats MDM with
  256 steps (20x fewer). In one pass, D with 4 loops equals B at K=2 and is better at K=7/12. Seed 0 only.
- warm1 saturates at about 64 steps (96.0 / 99.6 / 99.9 at 64 and at 128 steps).
- MDM in confidence order is as good as in random order at 40k (at 20k slightly worse).

The order of the hard decisions (D at 20k, seeds 0-2, from the analysis, mean (min-max)):

| Decoding | Block applications | K=2 | K=7 | K=12 |
|---|---|---|---|---|
| warm1-8, most confident first | 32 | 77.9 (76.8-78.7) | 92.8 (91.6-93.9) | 95.9 (94.8-96.8) |
| warm1r-8, random positions | 32 | 16.0 (14.0-19.3) | 18.1 (14.7-23.3) | 16.2 (13.3-21.5) |
| warm1-128 | 512 | 89.0 (86.7-90.8) | 96.2 (95.5-96.7) | 97.4 (96.1-98.1) |
| warm1r-128 | 512 | 68.7 (66.0-71.9) | 74.7 (72.3-76.9) | 77.9 (75.3-79.5) |
| cold4-8, most confident first | 80 | 71.0 (69.9-71.9) | 86.8 (85.5-87.5) | 92.1 (89.5-94.1) |
| cold4r-8, random positions | 80 | 77.1 (75.9-77.7) | 93.2 (92.4-94.0) | 95.2 (94.5-95.9) |

- In the continuous loop the most confident positions must be fixed first; with random positions the paths break
  (jumps 76-82% with 8 steps). With a new pass per step it is the other way round. Interpretation (not tested): in
  warm1 there is only one loop between two decisions, so a random position is often not settled yet, and the wrong
  token stays in the input of all later steps; after a new pass of 4 loops the positions are settled, and the most
  confident ones are the PAD positions and the ends, which fix the length too early (as for MDM at 20k).

Detours, seeds 0-2 (D seed 0: the variants that its training run did not evaluate from the analysis), mean (min-max):

| Model, decoding | Block applications | K=2 | K=7 | K=12 |
|---|---|---|---|---|
| MDM, 8 steps | 80 | 42.7 (39.6-45.5) | 23.8 (22.5-25.3) | 19.8 (18.3-20.7) |
| MDM, 32 steps | 320 | 69.4 (67.6-70.9) | 38.0 (36.4-39.6) | 29.7 (27.5-31.7) |
| MDM, 256 steps | 2560 | 77.7 (76.4-80.0) | 41.4 (38.9-42.9) | 33.5 (32.5-34.7) |
| D, 64 loops, one pass | 130 | 3.1 (2.5-4.1) | 4.8 (4.3-5.7) | 7.6 (6.3-9.7) |
| D, cold4r-32 | 320 | 70.8 (67.6-73.7) | 44.0 (40.4-46.1) | 38.0 (32.7-41.5) |
| D, warm1-64 | 256 | 79.0 (75.3-82.5) | 59.7 (58.3-60.7) | 56.6 (53.7-58.3) |
| D, warm1-128 | 512 | 91.4 (87.5-96.3) | 64.8 (63.6-66.5) | 60.0 (58.8-61.6) |
| D, warm1r-128 (random positions) | 512 | 68.7 (66.8-70.7) | 42.6 (42.4-42.9) | 36.0 (34.8-36.8) |
| Paper: MDM / FlexMDM | | 68.4 / 92.3 | 29.3 / 90.4 | 24.2 / 90.0 |

- Seeds 1-2 confirm seed 0. MDM has the pattern of the paper's MDM. D with warm1-128 is better than MDM at every K in
  every seed, with a fifth of the block applications; with warm1-64 (a tenth) at K=7/12 the worst D seed is at least
  15 points above the best MDM seed, at K=2 they are about equal. At K=2 D with 128 steps is as good as FlexMDM (91.4
  vs 92.3), at K=7/12 far from it (64.8 / 60.0 vs about 90).
- With detours warm1 still improves from 64 to 128 steps (without detours it saturates at 64).

Error analysis with detours (seed 0, % of the held-out pairs, K = 2 / 7 / 12; "order": a contiguous path from g_1 to
g_K that skips subgoals or visits them out of order; the target length says little here, the paths of a pair differ
in length):

| Model, decoding | success | jump | ends | order |
|---|---|---|---|---|
| MDM, 64 steps | 74 / 40 / 31 | 22 / 32 / 37 | 3 / 4 / 4 | 0 / 24 / 27 |
| MDM, 32 steps, confidence order | 58 / 34 / 32 | 32 / 26 / 26 | 10 / 6 / 3 | 0 / 33 / 39 |
| D, cold4r-32 | 68 / 40 / 33 | 30 / 39 / 42 | 3 / 3 / 3 | 0 / 18 / 23 |
| D, warm1-128 | 91 / 64 / 59 | 9 / 19 / 16 | 1 / 1 / 2 | 0 / 17 / 23 |

- With detours a new kind of error appears: skipped subgoals ("order", 17-39% at K=7/12; without detours 0). With
  the jumps, this is why K=7/12 are hard: the more subgoals, the more chances to skip one. FlexMDM reaches 90% at
  K=12, so it does not have this problem.

Without detours: D has the same error structure as B and MDM (almost only jumps, no walls, no skipped subgoals). B at
40k with hard decisions: 0-2%, as at 20k. MDM at 40k with 64 steps: 91 / 98 / 99 success and 92 / 99 / 99% of the
paths with the target length, so at K=2 the remaining errors are again mostly the length.

### Error analysis of D without detours (seeds 0-2, 20k steps)

From the `albert2` analysis files (`analysis/flex-loopdiff-xy-reg-sc-rndk-dd-s{0,1,2}.json`, Kaggle 2026-11-30), mean
over seeds 0-2, % of the held-out pairs, K = 2 / 7 / 12. "wall", "order" and "empty" are 0 for all variants. Length:
of the predicted path against the BFS target path. MDM for comparison from the table above (20k steps).

| Model, decoding | success | jump | ends | same length | shorter | longer |
|---|---|---|---|---|---|---|
| D, 4 loops (one pass) | 55.3 / 81.6 / 86.0 | 41.5 / 14.8 / 9.2 | 3.2 / 3.6 / 4.8 | 82.2 / 92.0 / 92.0 | 10.4 / 4.3 / 4.7 | 7.4 / 3.7 / 3.3 |
| D, 16 loops (one pass) | 65.6 / 91.1 / 95.2 | 32.3 / 7.4 / 3.6 | 2.1 / 1.5 / 1.2 | 88.0 / 96.4 / 97.4 | 6.8 / 2.2 / 1.6 | 5.2 / 1.4 / 1.0 |
| D, warm1-8 | 77.9 / 92.8 / 95.9 | 20.3 / 5.6 / 3.1 | 1.8 / 1.5 / 1.0 | 88.0 / 95.3 / 97.0 | 7.9 / 3.3 / 1.9 | 4.1 / 1.3 / 1.1 |
| D, warm1-32 | 87.5 / 95.8 / 97.2 | 11.1 / 3.3 / 2.0 | 1.4 / 0.8 / 0.8 | 89.6 / 96.0 / 97.2 | 6.5 / 2.3 / 1.6 | 3.9 / 1.7 / 1.2 |
| D, warm1-128 | 89.0 / 96.2 / 97.4 | 9.4 / 3.0 / 2.0 | 1.6 / 0.7 / 0.5 | 89.0 / 95.0 / 96.9 | 5.7 / 2.0 / 1.2 | 5.2 / 3.0 / 1.9 |
| D, cold4r-32 | 84.8 / 96.8 / 97.7 | 13.9 / 2.6 / 1.8 | 1.3 / 0.6 / 0.4 | 86.2 / 96.7 / 97.3 | 8.4 / 1.7 / 1.4 | 5.4 / 1.6 / 1.3 |
| D, warm1r-32 (random positions) | 42.2 / 50.4 / 49.3 | 52.0 / 44.3 / 44.7 | 5.7 / 5.2 / 6.0 | 60.9 / 68.5 / 69.4 | 26.3 / 20.8 / 19.5 | 12.8 / 10.7 / 11.1 |
| MDM, 64 steps | 86.2 / 94.8 / 96.7 | 12.7 / 4.2 / 2.7 | 1.1 / 1.0 / 0.6 | 87.3 / 95.0 / 96.5 | 6.7 / 3.0 / 2.0 | 6.0 / 2.0 / 1.5 |

- Correction (2026-12-12): not every success is the BFS path. The maze has loops (`extra_door_frac=0.5`), and the
  paper's metric counts any valid path through the subgoals in order. Breakdown of D warm1-32, seed 0, K=2 (local
  diagnostic, the successes split by path, the failures by length): 88.8% success = 84.4 BFS path + 2.9 another path
  of the target length + 1.5 a longer valid path (0.7 of them revisit cells); failures: 4.1 of the target length, 6.5
  shorter, 0.5 longer. In the `dedup_val` runs `bfs_path` is 4-6 points below the success rate at K=2 (D warm1-32:
  87.5 vs 82.6, MDM with 256 steps: 86.3 vs 79.6, seeds 0-2); the "at most 2 of 750" above is from the runs without
  `dedup_val`.
- So "same length" minus "success" is only a lower bound for the paths of the right length that still fail: 26.9 /
  10.4 / 6.0 for D with 4 loops, 2.1 / 0.2 / 0.0 for warm1-32 (measured with seed 0 at K=2: 4.1).
- More loops and hard decisions fix the breaks inside paths of the right length, but the length only a little (82.2
  -> 89.6% right at K=2). With warm1-32 most failures at K=2 are paths of the wrong length (seed 0: 7.0 of 11.2), and
  almost all at K=7/12 (96.0 vs 95.8, 97.2 vs 97.2).
- Since longer valid paths are rare (1.5% at K=2), the share of paths with the target length is almost an upper bound
  for the fixed-length models, and D with warm1 reaches it: 89-90 / 95-96 / 97 for D, 87 / 95 / 97 for MDM with 64
  steps. More steps in the same decoding cannot go beyond it (warm1 saturates at 32-64 steps). This is the case for a
  flexible length, by insertions and deletions as in FlexMDM and in Albert's proposal (2026-11-22): the length of our
  canvas output is fixed by the PAD positions in one pass. Re-noising during decoding (next section) gets past the
  bound without a flexible length.
- D has the same error structure as MDM with 64 steps, with 2-16x fewer block applications (warm1-32): the hard
  decisions in the loop do not add a new kind of error.
- Random positions in the continuous loop (warm1r) break the paths and fix the length wrongly: 26% too short at K=2
  (warm1: 6.5%). The positions decided first are not settled after one loop (see the order of the hard decisions above).
- Not separable with these runs: whether D needs the random number of loops in training (D always has it, k in
  2..12). The ablation with fixed 4 loops is in the next section: it does not.

### Re-noising during decoding, D with fixed loops (notebook A, Kaggle 2026-12-12)

New decoders (`model.generate(remask=..., pad_last=...)`, `model.remask_step`, `train.mdm_sample_confident`):

- `rn`, Albert's suggestion (2026-11-23: "add noise again"): in every step the model predicts all positions (the
  masked ones newly, the others keep their token), then a random subset is masked again. The number of positions kept
  grows linearly with the step until all are kept at the last step. Decided tokens can therefore still change. D:
  `cold4rn-<S>` (a new pass of 4 loops per step), MDM: `confrn-<S>`.
- `mp`, Mask-Predict (Ghazvininejad et al. 2019): the same, but the least confident positions are masked again.
- `pl`: PAD decided last (its confidence lowered by 2), against too early fixed lengths.

Local tests (seed 0, 20k steps, success in % K = 2 / 7 / 12): `mp` changes little (D warm1mp-32 88 / 96 / 97 vs
warm1-32 89 / 97 / 98; MDM confmp-32 88 / 97 / 97 vs conf-32 85 / 96 / 96). `pl` is worse (D warm1pl-32 69 / 89 / 92,
MDM confpl-32 83 / 85 / 85). `rn` in the continuous loop fails (warm1rn-32 9 / 8 / 8: one loop between two steps does
not settle the positions, as for warm1r), with a new pass per step it is the best (D cold4rn-32 94 / 99 / 99, MDM
confrn-32 94 / 99 / 99). Why `pl` cannot help (D seed 0, warm1-32, the canvas after every step): the early steps
decide mostly PAD, but behind the path (correct); the PADs that cut a path too short come late (steps 17-32).

Notebook A (2x T4, 06:28-08:06): the analysis with the `rn` decoders of the existing D and MDM runs (seeds 0-2, with
and without detours), and `flex-loopdiff-xy-reg-sc-dd-s{0,1,2}`: D with fixed 4 loops in training (`_D_FIXED`,
otherwise as D; 64 min training per run, D with random loops 72 min, MDM 50 min).

Without detours, seeds 0-2, mean (min-max), success in % on the held-out pairs (`rn` rows from the analysis; D has
4.5M, MDM 8.8M parameters):

| Model, decoding | Block applications | K=2 | K=7 | K=12 |
|---|---|---|---|---|
| MDM, 32 steps (random order) | 320 | 83.6 | 94.1 | 96.4 |
| MDM, 256 steps | 2560 | 86.3 | 95.6 | 96.9 |
| MDM, confrn-8 | 80 | 86.0 (84.3-87.6) | 95.0 (94.0-96.1) | 97.4 (96.9-97.6) |
| MDM, confrn-16 | 160 | 91.0 (89.9-92.3) | 97.6 (97.1-98.0) | 98.1 (97.7-98.5) |
| MDM, confrn-32 | 320 | 94.0 (93.5-94.8) | 97.8 (96.7-98.5) | 99.0 (98.8-99.2) |
| D, warm1-32 | 128 | 87.5 | 95.8 | 97.2 |
| D, cold4r-32 | 320 | 84.8 | 96.6 | 98.0 |
| D, cold4rn-8 | 80 | 85.2 (84.7-85.6) | 96.4 (96.3-96.4) | 98.0 (97.3-98.4) |
| D, cold4rn-16 | 160 | 90.8 (90.1-91.3) | 98.1 (97.7-98.7) | 98.9 (98.8-99.2) |
| D, cold4rn-32 | 320 | 93.2 (92.7-93.6) | 98.5 (97.7-99.2) | 99.0 (98.7-99.5) |

- Re-noising gets past the length bound of the previous section: with 32 steps +5.7 / +2.7 / +1.8 for D over warm1-32
  and +10.4 / +3.7 / +2.6 for MDM over random order, in every seed and at every K. With 16 steps both are already
  above every earlier decoder at 20k steps (MDM with 256 steps included).
- At equal block applications D and MDM are equal (cold4rn-32 vs confrn-32: -0.8 / +0.7 / 0.0, within the seed
  spread), D with half the parameters. The earlier "D with 20x fewer block applications than MDM" holds against the
  paper's sampler (random order, no re-noising), not against MDM with the best decoder.
- Where the gain comes from (seed 0, K=2, local diagnostic as in the correction above; cold4r-32 is the same decoding
  without re-noising):

| Model, decoding | success | = BFS path | + other path, target length | + longer valid path | failures: target length | shorter | longer |
|---|---|---|---|---|---|---|---|
| D, warm1-32 | 88.8 | 84.4 | 2.9 | 1.5 | 4.1 | 6.5 | 0.5 |
| D, cold4r-32 | 86.5 | 80.5 | 2.5 | 3.5 | 5.2 | 7.9 | 0.4 |
| D, cold4rn-32 | 93.3 | 86.8 | 2.9 | 3.6 | 1.3 | 5.2 | 0.1 |
| MDM, conf-32 | 85.3 | 80.8 | 2.7 | 1.9 | 5.1 | 8.4 | 1.2 |
| MDM, confrn-32 | 94.1 | 87.3 | 3.2 | 3.6 | 1.6 | 4.1 | 0.1 |

- The gain is mostly the BFS path itself (+6.3 for D against cold4r-32), not longer paths (3.5 -> 3.6). Re-noising
  repairs the breaks in paths of the right length (5.2 -> 1.3) and part of the wrong lengths (too short 7.9 -> 5.2).
  So a token decided early can still change, which is what the commit-only decoders lack. About 5% too short paths
  remain at K=2.
- About half of the longer valid paths revisit cells (go into a dead end and back); the paper's metric allows it.

D with fixed vs. random number of loops in training (seeds 0-2, mean (min-max)):

| Decoding | Block applications | D, fixed 4 loops | D, random 2-12 loops |
|---|---|---|---|
| 4 loops, one pass | 10 | 58.0 / 84.8 / 91.8 | 55.3 / 81.6 / 86.0 |
| 64 loops, one pass | 130 | 59.8 / 86.7 / 92.4 | 66.4 / 91.0 / 95.2 |
| warm1-8 | 32 | 78.8 / 92.4 / 96.0 | 77.9 / 92.8 / 95.9 |
| warm1-32 | 128 | 87.4 / 94.6 / 97.4 | 87.5 / 95.8 / 97.2 |
| cold4r-32 | 320 | 85.8 / 96.7 / 98.4 | 84.8 / 96.6 / 98.0 |
| cold4rn-32 | 320 | 93.6 (92.8-94.3) / 98.7 (98.4-98.9) / 99.4 (99.1-100.0) | 93.2 (92.7-93.6) / 98.5 (97.7-99.2) / 99.0 (98.7-99.5) |

- With hard decisions the random number of loops does not matter (all differences within the seed spread). It only
  helps when one pass runs more loops than trained (64 loops: +6.6 / +4.3 / +2.8), which the iterative decoding does
  not need. With fixed 4 loops more loops in one pass do not hurt either (the state norm). Together with B
  (`flex-loop-xy-reg-sc-rndk`: the same peak, more stable over the loops): the random number of loops buys depth
  extrapolation, not accuracy. D with fixed loops trains 11% faster.

Detours, seeds 0-2, mean (min-max), success in % (old rows from the `albert2` section):

| Model, decoding | Block applications | K=2 | K=7 | K=12 |
|---|---|---|---|---|
| MDM, 256 steps | 2560 | 77.7 | 41.4 | 33.5 |
| MDM, confrn-32 | 320 | 84.1 (83.2-84.8) | 50.4 (48.9-51.5) | 41.8 (38.9-45.2) |
| MDM, confrn-64 | 640 | 88.6 (87.2-90.7) | 52.9 (52.5-53.3) | 44.4 (41.1-46.9) |
| D, cold4r-32 | 320 | 70.8 | 44.0 | 38.0 |
| D, cold4rn-32 | 320 | 84.1 (82.1-86.3) | 53.6 (51.2-55.7) | 48.2 (43.3-51.5) |
| D, cold4rn-64 | 640 | 87.9 (86.0-90.1) | 57.1 (56.1-58.5) | 50.9 (43.3-55.7) |
| D, warm1-128 | 512 | 91.4 | 64.8 | 60.0 |
| Paper: MDM / FlexMDM | | 68.4 / 92.3 | 29.3 / 90.4 | 24.2 / 90.0 |

- Re-noising helps with detours too: +13 / +10 / +10 for D at 320 block applications, and MDM with 64 `rn` steps beats
  MDM with 256 steps by 11 / 12 / 11 points with a quarter of the block applications. D's best decoder stays warm1-128.
- The skipped subgoals remain: "order" 26 / 27% at K=7/12 for D cold4rn-64, 27 / 30% for MDM confrn-64 (D warm1-128,
  seed 0: 17 / 23%), jumps 17-25%. Re-noising does not solve the detours; this needs a flexible length (insertions,
  notebook C).

### 40k steps with seeds 1-2 (notebook B, Kaggle 2026-12-12)

`flex-loopdiff-xy-reg-sc-rndk-dd-40k-s{1,2}` and `flex-mdm-xy-reg-dd-40k-s{1,2}` (seed 0 from the sessions of
2026-11-30), with the `rn` decoders (the seed-0 runs and MDM from the analysis). 2x T4, about 5 h; training D 137-145
min, MDM 95-102 min per run. Success in % on the held-out pairs, seeds 0-2, mean (min-max):

| Model, decoding | Block applications | K=2 | K=7 | K=12 |
|---|---|---|---|---|
| MDM, 1 step | 10 | 72.7 (70.3-76.5) | 90.1 (89.3-91.1) | 94.1 (93.1-94.9) |
| D, 4 loops, one pass | 10 | 77.9 (76.5-80.4) | 95.5 (94.4-96.5) | 97.2 (96.7-97.7) |
| D, warm1-8 | 32 | 90.0 (87.3-92.8) | 98.0 (97.3-98.7) | 99.3 (98.8-99.6) |
| MDM, 8 steps | 80 | 88.1 (86.7-91.1) | 96.8 (96.1-97.5) | 98.6 (98.1-98.9) |
| D, cold4rn-8 | 80 | 93.6 (92.5-94.4) | 99.2 (98.8-99.5) | 99.6 (99.3-99.9) |
| MDM, confrn-8 | 80 | 93.9 (93.1-95.5) | 98.7 (98.4-99.2) | 99.4 (99.1-99.6) |
| D, warm1-32 | 128 | 94.9 (92.5-97.1) | 98.4 (97.1-99.5) | 99.6 (99.3-99.9) |
| MDM, 32 steps | 320 | 93.0 (92.1-93.7) | 97.7 (96.8-98.5) | 99.1 (98.9-99.3) |
| D, cold4r-32 | 320 | 93.2 (91.7-94.8) | 99.3 (98.7-99.7) | 99.6 (99.5-99.7) |
| D, cold4rn-32 | 320 | 97.5 (97.3-97.6) | 99.8 (99.6-99.9) | 99.7 (99.6-100.0) |
| MDM, confrn-32 | 320 | 98.0 (97.2-98.9) | 99.4 (99.3-99.6) | 99.7 (99.6-99.9) |
| MDM, 256 steps | 2560 | 94.0 (93.3-95.2) | 98.6 (98.4-99.1) | 99.2 (99.1-99.5) |

- The seed-0 picture of 40k holds with 3 seeds: against the paper's sampler D with warm1-32 is as good as MDM with
  256 steps (+0.9 / -0.2 / +0.4) with 20x fewer block applications, and D in one pass beats MDM with 1 step (+5.2 /
  +5.4 / +3.1).
- With re-noising D and MDM are equal again (cold4rn-32 vs confrn-32: -0.5 / +0.4 / 0.0), as at 20k. Re-noising still
  adds at 40k (K=2: D +2.6 over warm1-32, MDM +5.0 over 32 steps); 97.5-98% at K=2 is the best of the project.
- 20k -> 40k: cold4rn-32 93.2 -> 97.5 (D), confrn-32 94.0 -> 98.0 (MDM) at K=2; K=7/12 are at 99-100 for both.
- Training compute is not equal: D needs 1.4x the time per step of MDM (4.5M vs 8.8M parameters, but the shared
  blocks run in a loop, plus the self-conditioning pass). In training time D at 40k (142 min) compares to MDM at about
  57k steps, which was not run.

### Generation by insertion and canonical targets (notebook C, Kaggle 2026-12-12)

`--exp insert` and `--exp canon` (code: `flexmaze/insert.py`, `TrainConfig(mode="insert")`,
`TrainConfig.canonical_targets`). 2x T4, 09:17-15:50. Training: looped insertion model with detours 96-98 min, deep
insertion model 78 min, looped without detours 60 min, D with canonical targets 116 min, MDM 79 min.

- Insertion model (Insertion Transformer, Stern et al. 2019, balanced binary tree order): the canvas holds a partial
  path, then PAD. Generation starts from the subgoals; each pass predicts, at the position of every cell but the last,
  the middle cell of the missing segment up to the next cell, or PAD if nothing is missing; all gaps in parallel;
  stops when nothing is inserted (`ins-<S>`: at most S passes). Training states: with probability 0.5 the path after
  0-7 rounds of perfect middle insertion from the subgoals, else every cell kept with a random probability; the
  subgoals always kept; cross-entropy on the gaps. `flex-insert-loop`: A + self-conditioning, fixed 4 loops (4.5M
  params); `flex-insert-deep`: 10 blocks, no loop (8.8M).
- Canonical targets: the detour data, but the training target is the shortest path through the given subgoals
  (`data.through_subgoals`), unique per input; the evaluation unchanged (one random path of each held-out pair).

Success in % on the held-out pairs (with detours unless stated; insertion with 16 passes at most, 8 or 12 give the
same within 0.1 except K=7 with 8: 99.6):

| Model, decoding | Runs | Block applications | K=2 | K=7 | K=12 |
|---|---|---|---|---|---|
| Insertion, looped | seeds 0-2 | 45-63 (4.5-6.3 passes) | 100.0 (99.9-100.0) | 99.7 (99.6-100.0) | 100.0 (99.9-100.0) |
| Insertion, deep (10 blocks) | seed 0 | about the same | 100.0 | 99.3 | 100.0 |
| Insertion, looped, without detours | seed 0 | 39-62 | 98.4 | 99.9 | 99.7 |
| D, canonical targets, warm1-128 | seed 0 | 512 | 89.1 | 61.2 | 50.0 |
| D, canonical targets, cold4rn-64 | seed 0 | 640 | 91.7 | 62.5 | 55.3 |
| MDM, canonical targets, 256 steps | seed 0 | 2560 | 79.9 | 51.6 | 41.2 |
| MDM, canonical targets, confrn-64 | seed 0 | 640 | 91.7 | 65.1 | 59.3 |
| D, detour targets, warm1-128 (seed 0) | seed 0 | 512 | 91 | 64 | 59 |
| D, detour targets, cold4rn-64 (seed 0) | seed 0 | 640 | 86.0 | 56.7 | 43.3 |
| MDM, detour targets, 256 steps (seed 0) | seed 0 | 2560 | 76.8 | 38.9 | 32.5 |
| MDM, detour targets, confrn-64 (seed 0) | seed 0 | 640 | 90.7 | 52.8 | 41.1 |
| Paper: MDM / FlexMDM | | | 68.4 / 92.3 | 29.3 / 90.4 | 24.2 / 90.0 |

- Insertion solves the detours: 99.6-100% at every K in every seed, above the paper's FlexMDM (90%), with fewer block
  applications than any other decoder (passes per path: mean 6.3 / 5.1 / 4.5 at K = 2 / 7 / 12, at most 11). The loop
  does not matter here: the deep insertion model is as good (one run), the looped one has half the parameters.
- Checked: the generation sees only the subgoals and its own partial path (`insert_generate`), not the target. The
  outputs are almost always the shortest path through the subgoals (local diagnostic `path_lengths.py`, seed 0, the
  successes: equal to it 80 / 90 / 94%, mean length ratio 1.02 / 1.01 / 1.00, 90% quantile 1.08 / 1.02 / 1.00; D with
  warm1-128 at K=2: 58%, ratio 1.05). They are longer than the evaluated target path at K=2 (28 vs. 39 cells on
  average), because that target is a random one of up to 10 paths, mostly a detour. 15-17% of the outputs at K=7/12
  revisit cells, as does the shortest path through such subgoals when one lies in a dead end. Interpretation: the
  argmax of the middle cell is the most common choice over the training paths, which is that of the shortest path.
- Without detours insertion is also the best (98.4 / 99.9 / 99.7, one run; D cold4rn-32: 93.2 / 98.5 / 99.0, 3 seeds).
- Canonical targets (one run each): a unique target helps MDM at K=7/12 (+13 / +9 points with 256 steps, +12 / +18
  with re-noising), D partly (cold4rn-64 +6 / +12, warm1-128 -3 / -9), but all fixed-canvas models stay at 50-65%
  at K=7/12, and skip subgoals in 18 / 21% (MDM confrn-64; with detour targets 26 / 34%). So several valid targets per
  input are only a part of the problem. The rest: with subgoals on detours the shortest path through them is a chain
  of shortest segments, and the canvas position of each subgoal is the sum of the segment lengths before it, which a
  fixed canvas has to get exactly right (interpretation, not tested). Insertion never needs a position.

### A larger maze, 61x61 (notebooks big-e/f on Kaggle 2026-12-12/13, D on the Mac 2026-12-14/15)

`--exp big` (`GROUPS["big"]`), `FLEXMAZE_CELLS=30` (`TrainConfig.maze_cells=30`; the token ids are fixed at import,
so `main` runs such an experiment in a new process with the variable set). The same benchmark on a 61x61 grid (30x30
cells) instead of 41x41: 2465 free cells instead of 1092, the longest shortest path 117 instead of 79 cells; canvas
117 without detours and 192 with (99.5% of the detour paths have at most 179 cells; at 41x41: 125 of 128). Everything
else as before (15k pairs per K, 5% held out, `dedup_val`, 20k steps, the same models); the larger vocabulary makes
the models larger: D and insertion 6.11M parameters, MDM 9.84M. Seed 0 and 1 for MDM and insertion (Kaggle 2x T4);
D only seed 0, trained on the Mac (Apple M4, MPS) with the same code and configuration, because:

- **D crashed on Kaggle** (all 4 runs, after the training): CUDA out of memory in the evaluation. `forward(decode_at=
  ...)` kept the self-conditioning logits of every loop although only `return_intermediate` needs them: with 64 loops,
  63 x 128 x 192 x 3722 floats, about 14 GB. Fixed (`model.py`: kept only with `return_intermediate`; `train.py`:
  `model.pt` saved before the evaluation, so a crash there does not lose the training). The same evaluation now needs
  about 4 GB. At 41x41 it fit (about 4 GB before the fix).
- The rerun on Kaggle was refused: the weekly GPU quota (30 h) was used up by notebooks A, B, C, big-e and big-f.

Training time: on the T4, MDM 77-78 min without / 125-126 min with detours, insertion 112-114 / 178-181 min, D (the
crashed runs) 134 / 216-222 min, so D needs 1.7x the time per step of MDM here (1.4x at 41x41). On the Mac D took 7.8 h
(of which about 1 h asleep) / 9.5 h. Data generation with detours: 8 min.

Success in % on the held-out pairs, K = 2 / 7 / 12, seed 0 for every model (the same data per seed; MDM and insertion
seed 1 in brackets). Block applications per generated path as before:

Without detours:

| Model, decoding | Block applications | K=2 | K=7 | K=12 |
|---|---|---|---|---|
| MDM, 1 step | 10 | 12.3 (12.9) | 20.7 (24.4) | 21.9 (27.7) |
| D, one pass, 64 loops | 130 | 31.6 | 52.7 | 67.1 |
| D, warm1-32 | 128 | 68.4 | 79.6 | 81.3 |
| MDM, 32 steps | 320 | 61.2 (61.9) | 74.7 (73.9) | 76.3 (81.3) |
| D, cold4r-32 | 320 | 66.9 | 80.0 | 84.5 |
| D, warm1-128 | 512 | 76.7 | 86.1 | 89.6 |
| MDM, 256 steps | 2560 | 67.9 (69.7) | 80.4 (81.1) | 84.0 (84.3) |
| MDM, confrn-32 | 320 | 83.2 (80.3) | 88.7 (90.9) | 90.7 (92.4) |
| D, cold4rn-32 | 320 | 83.9 | 92.1 | 93.7 |
| MDM, confrn-64 | 640 | 84.3 (84.1) | 91.9 (91.9) | 93.9 (92.7) |
| D, cold4rn-64 | 640 | 86.0 | 93.5 | 95.5 |
| **Insertion, looped** | 47-72 (4.7-7.2 passes) | **97.6** (97.7) | **99.2** (99.1) | **99.9** (99.7) |
| 41x41, 3 seeds: D cold4rn-32 / MDM confrn-32 / insertion (seed 0) | 320 / 320 / 39-62 | 93.2 / 94.0 / 98.4 | 98.5 / 97.8 / 99.9 | 99.0 / 99.0 / 99.7 |

With detours:

| Model, decoding | Block applications | K=2 | K=7 | K=12 |
|---|---|---|---|---|
| D, one pass, 64 loops | 130 | 0.1 | 0.4 | 0.0 |
| MDM, 32 steps | 320 | 46.7 (44.7) | 20.0 (24.3) | 19.6 (14.4) |
| D, cold4r-32 | 320 | 50.0 | 25.6 | 22.0 |
| D, warm1-64 | 256 | 37.3 | 32.7 | 30.7 |
| D, warm1-128 | 512 | 65.5 | 43.5 | 38.4 |
| MDM, 256 steps | 2560 | 55.9 (55.5) | 25.6 (27.5) | 19.7 (21.1) |
| MDM, confrn-32 | 320 | 65.3 (65.3) | 36.7 (34.8) | 28.7 (22.7) |
| D, cold4rn-32 | 320 | 66.8 | 34.3 | 29.5 |
| MDM, confrn-64 | 640 | 74.5 (73.3) | 38.8 (35.9) | 30.7 (25.6) |
| D, cold4rn-64 | 640 | 71.7 | 39.1 | 29.9 |
| **Insertion, looped** | 50-72 (5.0-7.2 passes) | **99.5** (99.5) | **99.1** (99.2) | **100.0** (99.6) |
| 41x41, 3 seeds: D cold4rn-64 / MDM confrn-64 / D warm1-128 | 640 / 640 / 512 | 87.9 / 88.6 / 91.4 | 57.1 / 52.9 / 64.8 | 50.9 / 44.4 / 60.0 |

- **The fixed-canvas models lose much on the larger maze, insertion does not.** Without detours the best decoder of
  D and MDM drops from 93-94 to 84-86% at K=2; with detours from 44-51 to 30% at K=12. Insertion stays at 97.6-100%
  with and without detours (4.7-7.2 passes on average, fewer at larger K; about one more than at 41x41 (3.9-6.3); a few paths at K=2/7 hit the limit of 16 passes).
- Insertion with detours (seed 0, local `path_lengths.py`): the successes are exactly the shortest path through the
  subgoals in 73 / 86 / 91% (41x41: 80 / 90 / 94%), on average 3 / 1 / 0% longer; the evaluated target is 38% longer
  at K=2. As before it finds the shortest path through the subgoals, not the sampled detour.
- **D is at least as good as MDM.** With re-noising at equal block applications D is 1.6-1.7 points above MDM seed 0
  without detours (within the seed range of MDM, 0-3 points) and equal with detours. Without re-noising the gap is
  larger than at 41x41: D warm1-128 (512 block applications) is 6-9 points above MDM with 256 steps (2560) without
  detours and 10-19 points with detours. With detours D warm1-128 is the best fixed-canvas decoder at K=7/12 (43.5 /
  38.4 vs. at most 38.8 / 30.7 for MDM), as at 41x41. One seed of D only.
- **20k steps are less converged here.** MDM with 1 step: 12-28% (41x41: 50-78%); the training loss at the end
  (one batch, noisy) MDM 0.011-0.020 without detours vs. 0.003 at 41x41, D 0.006-0.012 (T4 and Mac). The models have
  to learn a maze with 2.3x the cells from paths alone (the maze is not an input) in the same number of steps. Part of
  the drop is therefore probably training budget, not the method; not tested (longer training did not fit in the
  GPU quota).
- D seed 0 was trained on another device than the others (Mac vs. T4); the crashed T4 runs of D had training losses
  like the Mac run, so a large hardware effect is unlikely, but it is not measured.
- Results: `~/Documents/looped_transformer/kaggle/results_big_2026-12-13/` (Kaggle) and
  `results_big_local_2026-12-14/` (D), with checkpoints, not in the repo.

### Final test with a fixed training time (`--exp budget`, on my Mac, started 2026-12-16 17:14)

All comparisons above are at an equal number of training steps (20k or 40k), but a training step of D takes 1.4x
the time of one of MDM. The ASR report compares every model at the same training budget instead (25 h on one H100).
This test applies the same protocol to the maze benchmark, for the main comparisons of looped models against models
without a loop. Kaggle was not possible (weekly GPU quota used up until 2026-12-19), so everything runs on the GPU of
my Mac (Apple M4, MPS), one run after the other.

Protocol, as in the ASR report:

- **The same fixed training time for every model: 2.5 h** on the same GPU. The learning rate schedule (500 warm-up
  steps, then cosine to 0) is stretched over the time instead of the steps; the number of steps is what fits into
  the budget (`TrainConfig.budget_seconds`). Difference to the ASR report: there the epochs were set from the
  measured time of one epoch, and the trainings then took 19.5-24.2 h; here the time itself is the limit, so every
  model trains exactly 2.5 h. A short measurement would overestimate the speed here, because the MacBook Air has no
  fan and slows down under sustained load. The training clock is `time.monotonic()` (on macOS `mach_absolute_time`,
  which stops while the computer sleeps), so a closed lid pauses a run without using its time. A first start (15:44)
  was stopped after 1.5 h for this reason: the lid was closed for 36 min and the wall clock counted it.
- The same hyperparameters as all earlier runs of the same model, no tuning per model; evaluated with the EMA
  weights at the end of the training (no checkpoint selection).
- Every model is trained once, all with the same data: seed 3, so held-out pairs that no earlier decision has seen.
- **Four numbers per model**, as greedy CTC and AED+CTC on dev and test in the ASR report: two decoders x two halves
  of the held-out pairs (dev: even positions, test: odd positions; their order is random; about 375 pairs per K and
  half, pooled over K = 2 / 7 / 12). The decoders are fixed in advance, at the same generation compute for the
  looped model and MDM: one pass (10 block applications: D with 4 loops, MDM with 1 step) and 32 steps with
  re-noising (320: D `cold4rn-32`, MDM `confrn-32`). Insertion: at most 8 and 16 passes. All other evaluated
  decoders per K in a second table.

Runs (`GROUPS["budget"]`), in this order:

| Run | Data | Model | Parameters | Seconds per step (first minute) |
|---|---|---|---|---|
| `flex-insert-loop-det-budget` | with detours | insertion, looped (A + self-cond., 4 loops) | 4.5M | 0.70 |
| `flex-insert-deep-det-budget` | with detours | insertion, 10 blocks, no loop | 8.8M | 0.56 |
| `flex-loopdiff-xy-reg-sc-rndk-dd-budget` | without detours | D (random 2-12 loops in training) | 4.5M | 0.49 |
| `flex-mdm-xy-reg-dd-budget` | without detours | MDM, 10 blocks, no loop | 8.8M | 0.35 |
| `flex-loopdiff-xy-reg-sc-dd-budget` | without detours | D with fixed 4 loops in training | 4.5M | 0.45 |

At these speeds about 13k / 16k / 18k / 26k / 20k steps fit into 2.5 h (fewer if the Mac slows down).

Code: `TrainConfig.budget_seconds`, `evaluate` (dev and test halves), `budget_table` and `GROUPS["budget"]` in
`train.py`; a restart skips the runs that are done. Run: `PYTHONPATH=src python -m
looped_transformer_2026.flexmaze.train --exp budget --device mps --out <dir>` (I ran each run in its own process
with a frozen copy of `src/`, identical to the committed code). Results in the repo:
`experiment_notes/taha_budget_results/` (`results.json` per run, `budget_table.md`); figure
`taha_paper/figs/budget.pdf` from `taha_paper/plot_budget.py`.

#### Results (all five runs finished 2026-12-17 09:41)

Every run trained exactly 2.50 h. Success in %, pooled over K = 2 / 7 / 12; dev and test have 1125 held-out pairs each
(375 per K). One pass = 10 block applications, 32 steps with re-noising = 320 (the same for D and MDM).

Four numbers per model, without detours:

| Model | Parameters | Steps in 2.5 h | Seconds per step | One pass: dev / test | 32 steps, re-noising: dev / test |
|---|---|---|---|---|---|
| D, fixed 4 loops in training | 4.5M | 18989 | 0.47 | **73.2 / 75.3** | 96.9 / 96.2 |
| D, random 2-12 loops in training | 4.5M | 15828 | 0.57 | 66.7 / 65.6 | 95.1 / 96.1 |
| MDM, 10 blocks, no loop | 8.8M | 23891 | 0.38 | 68.9 / 70.2 | **97.2** / 96.2 |

Insertion, with detours (at most 8 / 16 passes, both reach the same):

| Model | Parameters | Steps in 2.5 h | Seconds per step | 8 passes: dev / test | 16 passes: dev / test |
|---|---|---|---|---|---|
| Insertion, looped (4 loops) | 4.5M | 10957 | 0.82 | 99.5 / 98.6 | 99.5 / 98.6 |
| Insertion, 10 blocks, no loop | 8.8M | 13940 | 0.65 | 99.1 / 99.0 | 99.2 / 99.0 |

All decoders per K (dev and test together, 750 pairs per K), success in %, K = 2 / 7 / 12:

| Model, decoding | Block applications | D, fixed loops | D, random loops | MDM |
|---|---|---|---|---|
| One pass (D: 4 loops, MDM: 1 step) | 10 | 53.7 / 82.8 / 86.1 | 44.4 / 72.8 / 81.2 | 51.7 / 75.3 / 81.6 |
| D: one pass, 16 loops | 34 | 58.1 / 82.9 / 89.5 | 53.3 / 85.1 / 92.4 | |
| D: one pass, 64 loops | 130 | 58.1 / 82.5 / 89.5 | 53.3 / 85.2 / 92.1 | |
| 8 steps, re-noising | 80 | 84.4 / 95.7 / 97.2 | 80.7 / 93.7 / 97.1 | 85.7 / 96.1 / 96.8 |
| D: warm1-32 (32 steps of one loop) | 128 | 87.7 / 95.6 / 96.5 | 83.6 / 96.4 / 97.6 | |
| 16 steps, re-noising | 160 | 91.7 / 97.7 / 98.8 | 90.7 / 95.7 / 96.8 | 92.3 / 96.9 / 98.7 |
| 32 steps, re-noising | 320 | 93.6 / 97.3 / 98.7 | 91.3 / 96.8 / 98.7 | 92.8 / 98.3 / 98.9 |
| MDM: 32 steps, the paper's sampler | 320 | | | 85.2 / 94.7 / 95.7 |
| D: warm1-128 | 512 | 90.8 / 95.6 / 97.1 | 85.9 / 96.3 / 98.1 | |
| MDM: 256 steps, the paper's sampler | 2560 | | | 86.8 / 95.1 / 97.7 |

Insertion per K (16 passes): looped 99.1 / 98.1 / 99.9, no loop 99.2 / 98.8 / 99.3.

What it shows, and how sure it is (one run per model, so the dev / test halves show the noise of the evaluation, not
of the training; the standard error of one half is about 0.6 points at 96% and 1.4 points at 70%):

- **At the same training time the looped model (4.5M) is as good as MDM (8.8M) with re-noising**: 96.9 / 96.2 vs.
  97.2 / 96.2 at 320 block applications, although MDM does 26% more steps in the 2.5 h. The differences are within
  the evaluation noise and within the spread over seeds of the earlier runs (1-3 points). Sure.
- **At low generation compute D is as good as MDM with the paper's sampler at 20x fewer block applications**: D with
  warm1-32 (128) 93.3% pooled, MDM with 256 steps (2560) 93.2%. Sure, as in the step-based runs above.
- **In one pass D with fixed loops is 4-5 points better than MDM** on both halves (73.2 / 75.3 vs. 68.9 / 70.2).
  Less sure: one run each, and one-pass numbers varied up to 11 points between seeds earlier (A).
- **Random loops in training do not pay off at a fixed time**: a step costs 20% more (0.57 vs. 0.47 s), so 17% fewer
  steps; one pass is 6-10 points lower, with re-noising 0-2 points lower (within the noise). More loops at test
  time (16) help the model trained with random loops more (to 76.9% pooled, about equal to fixed loops with 16),
  as expected from the earlier runs. Fairly sure for one pass.
- **Insertion solves the case with detours also at a fixed time**: 98.6-99.5% for both. Looped (4.5M) and no loop
  (8.8M) are equal within 1 point, although the looped model does 21% fewer steps. At the ceiling, so this cannot
  separate the two.
- Caveats: the MacBook Air has no fan, the seconds per step at the end are 5-17% above those of the first minute
  (the slowdown is not the same for every run); part of the runs were on battery power. The lid was closed during
  the run of D with random loops (23:11-02:06); the monotonic clock paused, the run still trained 2.50 h.
