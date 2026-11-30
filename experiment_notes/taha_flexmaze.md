# Experiments: Taha, maze benchmark of FlexMDM

Davyd (Slack, 2026-11-27): "for maze, take setup from here": FlexMDM, Kim et al. 2025, "Any-Order Flexible Length
Masked Diffusion", arXiv 2509.01025, Section 5.1.2 and Appendix F.2. Same benchmark as the paper, so that the looped
Transformer can be compared with (flexible length) masked diffusion models.

Separate from the first maze experiments (`taha.md`, `src/looped_transformer_2026/maze/`): there a new maze per
example is given as input and the path is a mask on the grid; here one fixed maze, not given to the model, and the
path is a sequence.

## Summary (2026-11-29)

Setup as the paper as far as it is described: one 41x41 maze, K = 2 / 7 / 12 subgoals, 15k start-goal pairs per K,
5% held out, success rate. Not described in the paper, so ours differs: the paths (we use the BFS shortest path, the
paper adds "controlled detours"), the input encoding, the training budget. One model for all K.

Success in % on the held-out pairs (clean: no held-out pair in training), K = 2 / 7 / 12. Looped B and MDM: mean
(min-max) over seeds 0-2 (Kaggle, 2026-11-30); A: seed 0 only (Mac):

| Model | Block applications | K=2 | K=7 | K=12 |
|---|---|---|---|---|
| Looped (1 prelude + 2 shared x 4 loops + 1 coda), A, seed 0 | 10 | 39.1 | 60.4 | 65.7 |
| Looped + self-conditioning + random loops in training (B), 4 loops | 10 | 60.2 (57.9-62.1) | 76.9 (75.7-78.8) | 80.8 (78.1-83.5) |
| MDM (10 blocks), 1 sampling step | 10 | 50.2 (49.6-50.9) | 73.2 (71.7-74.0) | 78.4 (76.5-80.0) |
| MDM, 8 steps | 80 | 76.3 (74.8-78.4) | 90.4 (89.7-90.8) | 93.6 (93.2-94.1) |
| MDM, 256 steps | 2560 | 86.3 (86.0-86.7) | 95.6 (94.5-96.9) | 96.9 (96.5-97.1) |
| Paper: MDM / FlexMDM | | 68.4 / 92.3 | 29.3 / 90.4 | 24.2 / 90.0 |

- Self-conditioning (feeding the prediction back into the loop) is the main gain: +16-21 points over A (seed 0).
- At equal compute the looped model beats MDM, with half the parameters (4.5M vs 8.8M), but the gap shrinks with K:
  +10.0 / +3.7 / +2.4 points (mean over seeds); per seed B wins at K=2 and K=7 in all 3 seeds, at K=12 in 2 of 3.
  Seed 0 alone (Mac) overstated the gap (7-13 points).
- MDM improves with more sampling steps; the looped model converges to a fixed point after 4-6 loops (stable up to
  64 loops: 61.9 / 77.8 / 81.2, no further gain). Next idea: hard commitments in the loop (fix the most confident
  cells, as MDM does).
- Not comparable to the paper: our MDM is about as good as their FlexMDM, probably because our task has no detours.
- Open: A only seed 0; 40k steps planned. Seed 0 on the Mac, seeds 0-2 on Kaggle (plain PyTorch script both); the
  Sisyphus/RETURNN recipe (below) is tested only on tiny data.

Details of every run and of the problems found (e.g. the held-out overlap): the sections below.

Code: `src/looped_transformer_2026/flexmaze/` (data.py, model.py, train.py), tests: `tests/test_flexmaze.py`. Run:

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
