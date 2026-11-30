# Experiments: Taha, maze benchmark of FlexMDM

Davyd (Slack, 2026-11-27): "for maze, take setup from here": FlexMDM, Kim et al. 2025, "Any-Order Flexible Length
Masked Diffusion", arXiv 2509.01025, Section 5.1.2 and Appendix F.2. Same benchmark as the paper, so that the looped
Transformer can be compared with (flexible length) masked diffusion models.

Separate from the first maze experiments (`taha.md`, `src/looped_transformer_2026/maze/`): there a new maze per
example is given as input and the path is a mask on the grid; here one fixed maze, not given to the model, and the
path is a sequence.

## Summary (2026-11-29, updated 2026-11-30)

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
- D was not analyzed yet (its runs were in the same session).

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
