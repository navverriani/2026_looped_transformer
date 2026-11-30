# Experiments: Taha

## Mazes

Code: `src/looped_transformer_2026/maze/` (plain PyTorch, no RETURNN / Sisyphus, runs locally on CPU or Apple MPS).
Tests: `tests/test_maze.py`. Run, from the repo root:

```shell
PYTHONPATH=src python -m looped_transformer_2026.maze.train --exp all
```

Results go to `~/maze_runs/<exp>/results.json`.

### Why mazes

The same question as for the ASR encoders (does iterating one block help?), on a task where the needed number of
steps is known: a longer path needs more propagation steps. Train on one maze size, test on larger ones with more
loops: if the looped model learned an iterative algorithm, more loops should solve larger mazes.
(Bansal et al. 2022, "End-to-end algorithm synthesis with recurrent networks", 2202.05826, do this with recurrent
conv nets.)

### Task

- Maze of n x n cells, grid of side 2n+1. Randomized depth-first search, so a spanning tree: exactly one path
  between any two cells. Start and goal are two random cells.
- Input: one token per grid position (wall, free, start, goal). Target: per position, on the path or not.
- Metric: exact match, all positions right.
- Training: n = 5 (side 11), 100k mazes. Eval: 500 mazes each for n = 5, 7, 9, 12 (side 11, 15, 19, 25).

### Model

As the looped ASR encoders: prelude blocks, a shared group applied `num_loops` times, coda blocks.
Pre-RMSNorm Transformer blocks, dim 128, 4 heads, squared-ReLU FF, no biases. 2D RoPE (half of the rotated pairs by
row, half by column), so positions are relative and the model runs on larger grids.

| Name | What | Distinct blocks |
|---|---|---|
| `deep` | 1 prelude + 8 distinct blocks + 1 coda, no looping | 10 |
| `loop` | 1 prelude + 2 shared blocks x 4 loops + 1 coda | 4 |
| `loop-inj` | + prelude output added again before loops 2, 3, 4 | 4 |
| `loop-inj-rnd` | + random number of loops in training, uniform 1..7 (mean 4), gradients through the last 4 | 4 |

All have 10 block applications (in training on average for `rnd`). AdamW, LR 1e-3, warmup 300, cosine,
6000 steps, batch 64.

### Results (2026-11-27, Apple M4, MPS, ~20 min per model)

Exact match in %, rows: maze size (grid side), columns: number of loops in eval. Trained on side 11.

`deep` (1.97M params, only 1 "loop"): 11: 99.8, 15: 9.8, 19: 1.2, 25: 0.0

`loop` (0.79M params):

| side | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|
| 11 | 2.6 | 17.4 | 90.6 | 100.0 | 84.8 | 48.4 | 23.8 | 12.6 |
| 15 | 0.0 | 4.6 | 8.6 | 11.6 | 11.4 | 10.0 | 6.6 | 4.2 |
| 19 | 0.0 | 0.6 | 0.8 | 1.2 | 1.2 | 1.2 | 1.4 | 0.4 |
| 25 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

`loop-inj` (0.79M params):

| side | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|
| 11 | 2.8 | 24.0 | 86.6 | 99.4 | 98.6 | 94.4 | 72.2 | 52.4 |
| 15 | 1.2 | 2.2 | 8.6 | 12.8 | 16.8 | 16.2 | 6.2 | 3.2 |
| 19 | 0.4 | 0.4 | 0.2 | 0.2 | 0.2 | 0.4 | 0.0 | 0.0 |
| 25 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

`loop-inj-rnd` (0.79M params), not converged: final train loss 0.12, the others ~0:

| side | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|
| 11 | 21.2 | 30.6 | 39.0 | 44.4 | 50.2 | 51.0 | 29.2 | 14.0 |
| 15 | 5.0 | 6.0 | 6.2 | 6.4 | 5.4 | 4.6 | 2.8 | 2.4 |
| 19 | 1.2 | 1.0 | 0.8 | 0.4 | 0.0 | 0.0 | 0.0 | 0.2 |
| 25 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Observations:

- Same accuracy on the training size with 2.5x fewer params; slightly better than `deep` on side 15.
- `loop` is best at exactly the trained 4 loops and degrades with more ("overthinking").
- Injection makes more loops much less harmful (94.4 at 8 loops vs 48.4), and on side 15 the best is 6 loops > 4.
- `rnd`: already 21% with 1 loop (others ~3%), and accuracy grows with loops up to 8 (~ the max of 7 in training),
  then degrades. Under-trained after 6000 steps, needs a longer run for a fair comparison.
- No model generalizes to side 19 or 25.

### Randomizations, each alone on `loop-inj`, 12k steps (`--exp rand`)

| Name | What is random in training |
|---|---|
| `inj-12k` | nothing (reference) |
| `inj-rndk-12k` | number of loops, uniform 1..7, gradients through the last 4 |
| `inj-wnoise-12k` | Gaussian noise on the weight matrices of the shared blocks in every loop, std 0.05 x std of the matrix |
| `inj-snoise-12k` | Gaussian noise on the state before loop i of k, std 0.5 x (1 - i/k) x RMS of the state (Albert's idea) |

Eval without noise.

`inj-12k`: side 11: 100.0 at k=4, 97.8 at 8, 68.8 at 16; side 15: best 10.4 at k=8 (`loop-inj` at 6k steps: 16.8).
Longer training: more stable for more loops, but worse on the larger maze.

`inj-rndk-12k`: does not fit the training data (train loss ~0.15 at 12k steps), side 11 best 41.4.

`inj-wnoise-12k`: side 11: 100.0 at k=4, 97.8 at 8, 73.0 at 16 (a bit more stable than `inj-12k`); side 15: best
10.0 at k=12; sides 19, 25: ~0. Weight noise: no effect on the larger mazes.

`inj-snoise-12k`: side 11: 89.8 at k=4, 63.6 at 8, 24.4 at 16; side 15: best 6.0 at k=4; sides 19, 25: ~0. Final
train loss 0.004 (the others ~0). State noise (without state norm) makes it worse: a lower peak and more
overthinking than `inj-12k`.

### Diagnostics (on `inj-12k`, script in the session scratchpad, numbers below)

Path length (path positions) per side: 11: mean 15, max 43; 15: mean 27; 19: mean 43; 25: mean 68, 90% 135.
Dead-end filling (local 4-neighborhood algorithm) needs up to 40 iterations on side 11, up to 206 on side 25.

A. The learned step does not transfer to larger grids, independent of the path length. Side-11 test mazes in the
center (corner) of a grid of walls, k=4: canvas 11: 100, 15: 94.3 (75.7), 19: 39.3 (23.3), 25: 11.3 (5.7).
On side 15, even short paths (< 15 positions) are only solved 31-37%, longer ones ~0%, for any k up to 64.
Global attention: more keys in the softmax and relative offsets never seen in training (up to 24, trained up to 10).

B. Overthinking is a scale drift: the state norm grows linearly with the loops (|z_k| = 259, 543, 1089, 4162 at
k = 4, 8, 16, 64), z_k ~ k v + O(1), so the direction "converges" without a fixed point, and the coda's update
relative to |z_k| falls from 2.2 (k=4) to 0.1 (k=64). Exact match 100, 97, 66, 11.

C. Random k from 1: with 1-2 loops most mazes are not solvable, and one coda has to decode states whose norms differ
by ~7x between k=1 and k=7.

### Fixes, each on `loop-inj`, 6k steps (`--exp fix`)

| Name | Change | Against |
|---|---|---|
| `inj-norm` | RMSNorm on the state after every loop | B |
| `inj-norm-rndk` | + random k only in 4..10, gradients through the last 4 | C |
| `local-norm` | + local attention (Chebyshev radius 3), 10 loops in training, eval up to 128 | A |

New in the eval: padding test (`pad25`: the side-11 eval mazes in the center of a 25x25 grid of walls), more loops
(one pass, decoded after every k in the list).

`inj-norm` (exact match in %):

| side | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| 11 | 8.6 | 49.4 | 100.0 | 100.0 | 99.8 | 99.8 | 100.0 |
| 15 | 0.0 | 4.0 | 8.8 | 9.8 | 10.8 | 11.2 | 11.6 |
| 19 | 0.0 | 0.0 | 0.2 | 0.2 | 0.2 | 0.2 | 0.2 |
| 25 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| pad25 | 0.0 | 2.2 | 1.0 | 0.4 | 0.4 | 0.4 | 0.4 |

B fixed: no overthinking any more, 100% on side 11 up to k=64 (16x the trained loops), and on side 15 the accuracy
grows monotonically with k. A not fixed: the padding test fails (global attention).

`local-norm` (trained with k=10, exact match in %):

| side | 2 | 4 | 8 | 10 | 16 | 24 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|---|
| 11 | 5.0 | 32.6 | 96.2 | 99.6 | 99.8 | 99.8 | 99.6 | 99.6 | 99.6 |
| 15 | 0.4 | 2.8 | 41.6 | 59.2 | 82.8 | 85.4 | 85.2 | 85.4 | 85.6 |
| 19 | 0.0 | 0.4 | 13.0 | 25.2 | 48.2 | 52.0 | 53.4 | 53.6 | 53.6 |
| 25 | 0.0 | 0.0 | 4.6 | 12.8 | 27.0 | 30.4 | 31.2 | 31.2 | 31.4 |
| pad25 | 5.0 | 32.0 | 70.4 | 72.8 | 74.4 | 74.2 | 75.4 | 75.0 | 74.8 |

Best of all global-attention models: side 15: 16.8, 19: 1.4, 25: 0.0, pad25: 11.3.

- Extrapolation with more loops: on the larger mazes the accuracy grows with k far beyond the trained 10, and stays
  there up to 128 (no overthinking, state norm). Saturates at k ~ 24-32.
- Training curve: plateau at loss ~0.17 for ~3000 steps, then a sudden drop (0.21 at 3000, 0.036 at 3500).
- Path recall falls with k (side 25: 0.65 at k=4, 0.31 at k=128) and ends close to the exact match (0.314 vs 0.314,
  side 19: 0.557 vs 0.536): mazes are either solved or the path is (almost) all removed. As in dead-end filling with
  one wrong removal, which then removes the whole path. So the limit on large mazes is the reliability of the step,
  not the number of loops.
- Padding test 75%, not ~100%: in training, the attention windows at the grid border are cut off, in the padded grid
  not, and the difference spreads inward over the loops. (In the real larger mazes the border is the same as in
  training.)

Next: train on several sizes and with random wall margins (border), random k in a solvable range (10..20), longer.

`inj-norm-rndk` (random k in 4..10, exact match in %):

| side | 1 | 2 | 4 | 6 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|---|
| 11 | 1.6 | 39.0 | 98.4 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 15 | 0.0 | 1.6 | 4.6 | 4.8 | 5.6 | 6.0 | 6.0 | 6.0 |
| 19, 25, pad25 | ~0 | ~0 | ~0 | ~0 | ~0 | ~0 | ~0 | ~0 |

C confirmed: with k only in a solvable range, the training fits (loss ~0, unlike `inj-rndk-12k` with k from 1).
But with global attention, random k does not help on larger mazes (side 15: 6.0 vs 11.6 for `inj-norm`).
