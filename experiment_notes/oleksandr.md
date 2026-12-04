# Experiments: Oleksandr

## Baselines

Recipe: `sis_recipe/aed_base.py`. Run:

```shell
python ./sis manager recipe/looped_transformer_2026/sis_recipe/aed_base.py
```

The baseline is Albert's LibriSpeech CTC+AED setup, single GPU on RZ: `train_ls_base` in
`i6_experiments/users/zeyer/experiments/exp2026_05_28_tts_encoder.py`. AED model, Conformer encoder with 16 layers
and dim 1024, aux CTC losses on layers 4, 10, 16, Transformer decoder with 6 layers (RMSNorm, gated FF, RoPE).

| Name | What | Code |
|---|---|---|
| `base-ls` | his baseline | his `train_ls_base`, called as it is |
| `base-ls-muon` | + Muon, peak LR 5e-3 | his `train_ls_base`, called as in his `exp2026_05_28_tts_encoder_rz.py` |
| `base-ls-muon-packed-graphc` | + packed tensors, CUDA graphs | his `train_ls_base`, see below |
| `base-muon-wd63e_4-prope-drop0` | `base-ls-muon` + WD 0.0063, partial RoPE, no dropout | `train_aed` |

His results for the first two (dev-other, joint AED+CTC first-pass): 4.06 and 4.28. The first two have the same job
hashes as his, so they are not trained again if his jobs are in the work dir.

`base-ls-muon-packed-graphc` has the config of his `asr-base-mgpu-logmel-muon-lr5e3-wdbl-nep38-packed-graphc` run
in `exp2026_05_28_tts_encoder_fzj.py`, without the multi-GPU part.

`train_aed` is `train_ls_base` with Muon, with the encoder and some options exposed. With the default options it
passes exactly the same arguments to the training as `base-ls-muon` (checked).

Every model gets two recogs of the last epoch:

- `aed+ctc`: his joint AED+CTC recog, as in `train_ls_base`.
- `ctc`: only the CTC output of layer 16, with the baseline CTC recog. This is the main measure in this project.

### What is from where

From Albert's list, already in his code and used from there: the Conformer AED+CTC setup, the decoder, squared ReLU
in the feed-forward, Muon, packed tensors and CUDA graphs.

Not in his code, so set or written here:

- Partial RoPE: `rope_attention.py`. RETURNN only has full RoPE, and I found no partial RoPE in the rwth-i6 repos.
  It uses the RoPE of RETURNN, and it gives the same attention scores as the partial rotary embedding of
  x-transformers (`tests/test_partial_rope_x_transformers.py`).
- No dropout: only options (`dropout`, `att_dropout`, `input_dropout`) of his encoder and decoder.
- WD 0.0063 is from his message. His recipes have 0.01.

### Tested / not tested

Tested on CPU: partial RoPE (`pytest tests/` with RETURNN and the recipe dir in `PYTHONPATH`), and that the
recipe builds all training arguments and models.

Not tested, because it needs the cluster: the Sisyphus graph of the recipe, the trainings, the recogs.

### Open points

- Number of epochs (100) is from `train_ls_base`. It is not yet adjusted to the 25h budget.
- `base-ls-muon-packed-graphc`: his run was on 4 GPUs. I only removed the multi-GPU option, nothing is tuned.
  Partial RoPE is not yet combined with packed tensors.
- Not done from his list: tuning the max number of seqs per batch.

## Looped encoder

Recipe: `sis_recipe/looped_transformer_oleksandr.py`. Run:

```shell
python ./sis manager recipe/looped_transformer_2026/sis_recipe/looped_transformer_oleksandr.py
```

All on David's 25h budget training (`train.py`, `configs.py`), as his baseline
`conformer-L16-D1024-spm10k-aedctc-25h` in `looped_transformer_david.py`: same model config, training config, task
and LR schedule. Only the encoder and the layers of the aux CTC losses differ. The number of epochs is what fits
into 25h, measured per model.

All models apply 16 layers, as the baseline: 2 prelude + 4 shared x 3 loops + 2 coda layers. That is 8 layers,
196M encoder params instead of 389M.

The encoder is David's `LoopEncoder` (`encoder.py`) with `groups=[(2, 1), (4, 3), (2, 1)]`. Exception:
`...-larm-rndLoops` is on `LoopedConformerEncoder`, because `LoopEncoder` has no random number of loops and no
option for the number of loops in recog. With the same weights both encoders give the same outputs
(`tests/test_loop_encoder.py`).

| Name | What | Ported from |
|---|---|---|
| `loop-P2-S4x3-C2-D1024-spm10k-aedctc-25h` | looped, aux CTC losses after every loop and on the last layer | - |
| `...-inj` | + prelude output added again before loops 2, 3 | LARM |
| `...-selfcond` | + CTC posteriors of the previous loop added (self-conditioned CTC) | ESPnet |
| `...-larm` | + input injection, CTC posterior feedback, depth FiLM | LARM |
| `...-larm-rndLoops` | + random number of loops per batch in training | Geiping et al. |

With posterior feedback (`selfcond`, `larm`), all aux CTC losses share one CTC output layer, which is also used
for the feedback. Else they have separate output layers, as in the baseline.

Every model gets two recogs: `aed+ctc` (joint, as in David's recipe) and `ctc` (only the CTC output of layer 16).
`...-larm-rndLoops` also gets CTC recogs with 1 to 6 loops (`ctc-loops<N>`, config option `looped_num_loops`).

`...-larm-rndLoops` trains without `torch_cuda_graph`: one captured graph has a fixed number of loops.
So its time per epoch is not comparable to the others, and it gets fewer epochs in 25h.

New code:

- `looped_encoder.py`: `LoopedConformerEncoder`, a `ConformerEncoder` with prelude layers, a looped block, coda
  layers.
- `looped_aed_model.py`: `looped_aed_model_def`, the baseline `aed_model_def` plus the CTC posterior feedback.
  The recipe uses David's `loop_aed_model_def` now, which does the same.
- `looped_ctc_model.py` and `train_ctc_model` in the recipe: the same for the CTC model with aux AED decoder
  (`ctc.py`). Not used currently, the baseline is the AED model.

### Relation to other code

- LARM (https://github.com/idiap/LARM): the loop is a port of `LARM.loop` with the flags of their main experiment
  (`--learn_alpha_beta --rep_feedback_mode prev_frame --rep_feedback_separate_weights --depth_mode film
  --init_with_clock_depth`). With no prelude and no coda layers and the same weights, it gives the same CTC logits
  after every loop (difference 1e-7), also with other numbers of loops (`tests/test_larm_equivalence.py`, runs when
  `LARM_REPO` points to a clone).
- Self-conditioned CTC: as `interctc_use_conditioning` in the ESPnet Conformer encoder: the projection (with bias)
  of the CTC posteriors is added, no scale, no shift. Not compared numerically with ESPnet.
- Random number of loops: port of `randomized_iteration_sampler` and `iterate_forward` of Geiping et al.
  (https://github.com/seal-rg/recurrent-pretraining). Number of loops = Poisson with a log-normal rate (sigma 0.5)
  plus 1, gradients only through the last loops. They use mean 32 with 8 loops with gradient; here mean 3 with 3.
  Not taken from them: the state starts from noise, and the input goes in via a linear layer on the concatenation.
- Plain looping with prelude and coda is the setup of the Recursive-Transformer paper (2606.09357).
  I found no code for it, also not for the folded encoders paper (2202.08474).

Differences of our setup to LARM, on purpose, to stay comparable to our baseline:

- The layers are our Conformer layers, with prelude and coda layers, and 3 loops instead of 12.
- CTC loss after every loop (LARM: after every 4th), so `clock_period` is not used. It is implemented.
- The losses are summed as in the baseline training (LARM: mean over the CTC losses), plus the AED loss.

### Tested / not tested

Tested on CPU with tiny dims against current RETURNN and i6_experiments (`pytest tests/`): the encoder, the number
of loops, the feedback variants, and full train steps of the looped AED model and the looped CTC model through the
baseline `aed_training` and `ctc_training`. Also that the recipe builds all models, and that it calls David's
`train` with his config (only `aux_loss_layers` differs, and `torch_cuda_graph` for `...-larm-rndLoops`).

Not tested, because it needs the cluster: the Sisyphus graph of the recipe, the trainings, the recogs.
Also not tested: the looped encoders with packed tensors and the CUDA graph (the tests run without both).

### Open points

- With a random number of loops, only the first loop and the last layer have an aux CTC loss, because the baseline
  training needs the outputs of all layers with aux loss, and only those always exist.
- Random number of loops with the CUDA graph: RETURNN has `torch_cuda_graph` `variants` for this (one graph per
  number of passes, selected by the train step). Our sampler is not connected to it.
- Albert feeds the CTC probs of the prelude into the first loop, and of the previous loop into the next ones.
  `LoopEncoder` has both, but not together: `self_cond` has nothing in the first loop, `prelude` gives the prelude
  probs to every loop.
- `recog()` in `train.py` passes no config. With shared CTC output layers the recog needs `aux_loss_layers` as in
  training, so the recipe calls the recog function directly.
- Not implemented: halting, per-loop LoRA, the comparison with the Flex Diffusion LM.
- Closest related work: LARM (https://arxiv.org/abs/2606.04678), folded encoders
  (https://arxiv.org/abs/2202.08474), self-conditioned CTC (https://arxiv.org/abs/2104.02724).

## EPFL Kuma, one L40S per training

Recipe `looped_transformer_oleksandr_kuma.py`: David's baseline and the looped experiments on one L40S (46 GB),
because the course account cannot use the H100 nodes. Started on 2026-11-28.

Against the single H100 setup (`config_aed_packed_muon`): half the batch (frames, labels, seqs per batch), and
55h instead of 25h. The 55h are an estimate (L40S taken as 2.2 times slower than a H100), not measured: there is
no H100 time per epoch to compare with yet.

Measured by the timing runs (`pace`, time between the checkpoints of epoch 1 and 2), and the number of epochs
which the budget training took from it. GPU memory and sec/step are from the training log, first epochs.

| Model (`...-l40s-55h`)          | min/epoch | epochs | sec/step | GPU mem |
| ------------------------------- | --------- | ------ | -------- | ------- |
| conformer-L16 (baseline)        | 40.5      | 81     | 0.36     | 21.0 GB |
| loop-P2-S4x3-C2                 | 37.2      | 88     | 0.33     | 19.0 GB |
| loop-P2-S4x3-C2 -inj            | 37.1      | 88     | 0.33     | 19.3 GB |
| loop-P2-S4x3-C2 -selfcond       | 38.6      | 85     | 0.34     | 20.5 GB |
| loop-P2-S4x3-C2 -larm           | 39.0      | 84     | 0.34     | 20.8 GB |
| loop-P2-S4x3-C2 -larm-rndLoops  | 86.5      | 38     | 0.63     | 30.3 GB |

- One epoch is about 6300 steps (full 960h, half batch).
- `-larm-rndLoops` runs without the CUDA graph, so it is 2.2 times slower and gets less than half the epochs in
  the same budget.
- The half batch uses less than half of the GPU memory. The full batch of the H100 config was not tried.

### Results

All trainings finished on 2026-11-30 without errors. WER [%] of the last epoch (no checkpoint averaging), from the
result files in `output/looped-transformer/aed/<name>/` on Kuma. One training run per model.

- CTC: greedy, CTC output after the last layer (`ctc-res.txt`). The main measure.
- AED resc.: AED rescoring of the CTC n-best list (`aed+ctc/rescore-res.txt`).
- AED+CTC: joint first-pass search, AED scale tuned on dev-other (`aed+ctc/recog-1stpass-res.txt`).
- Train time: `train_time_hours`. Less than 55h, because the timing run measured more time per epoch than the
  training then needed.

| Model (`...-l40s-55h`)          | epochs | train time | CTC dev-clean | dev-other | test-clean | test-other | AED resc. dev-other | test-other | AED+CTC dev-other | test-other |
| ------------------------------- | ------ | ---------- | ------------- | --------- | ---------- | ---------- | ------------------- | ---------- | ----------------- | ---------- |
| conformer-L16 (baseline)        | 81     | 52.8 h     | 2.22          | 4.89      | 2.44       | 5.22       | 4.21                | 4.54       | 4.13              | 4.44       |
| loop-P2-S4x3-C2                 | 88     | 51.7 h     | 2.40          | 5.02      | 2.40       | 5.35       | 4.40                | 4.65       | 4.27              | 4.57       |
| loop-P2-S4x3-C2 -inj            | 88     | 51.8 h     | 2.27          | 5.08      | 2.54       | 5.49       | 4.41                | 4.69       | 4.29              | 4.58       |
| loop-P2-S4x3-C2 -selfcond       | 85     | 51.9 h     | 2.26          | 5.01      | 2.41       | 5.31       | 4.48                | 4.68       | 4.38              | 4.61       |
| loop-P2-S4x3-C2 -larm           | 84     | 51.5 h     | 2.26          | 4.91      | 2.44       | 5.25       | 4.37                | 4.60       | 4.28              | 4.52       |
| loop-P2-S4x3-C2 -larm-rndLoops  | 38     | 48.8 h     | 2.76          | 6.02      | 2.90       | 6.24       | 5.06                | 5.31       | 4.87              | 5.03       |

`-larm-rndLoops` with other numbers of loops in recog, CTC greedy (`ctc-loops<N>-res.txt`):

| Loops | layers applied | dev-clean | dev-other | test-clean | test-other |
| ----- | -------------- | --------- | --------- | ---------- | ---------- |
| 1     | 8              | 2.95      | 7.13      | 3.14       | 7.19       |
| 2     | 12             | 2.77      | 6.07      | 2.92       | 6.30       |
| 3     | 16             | 2.76      | 6.02      | 2.90       | 6.24       |
| 4     | 20             | 2.75      | 6.03      | 2.89       | 6.21       |
| 5     | 24             | 2.72      | 6.03      | 2.90       | 6.22       |
| 6     | 28             | 2.74      | 6.06      | 2.89       | 6.21       |

- With the same number of applied layers and half the layer parameters, the looped encoders are close to the
  baseline with greedy CTC: 4.91 to 5.08 against 4.89 on dev-other. `-larm` is the closest. Differences of this
  size are small for single runs.
- With the decoder the baseline is ahead on dev-other: 4.21 against 4.37 to 4.48 with AED rescoring, 4.13
  against 4.27 to 4.38 with the joint search.
- Among the looped variants on dev-other with greedy CTC: input injection alone does not help (5.08 against
  5.02), self-conditioning alone neither (5.01), the LARM combination is the best (4.91).
- `-larm-rndLoops` is about 1.1 absolute worse than `-larm` (6.02 against 4.91 on dev-other). It had 38 instead
  of 84 epochs, so this does not separate the random number of loops from the shorter training.
- Number of loops in recog: the second loop gives most of the gain (7.13 to 6.07), the third a little
  (6.02), more than three change nothing (6.03 to 6.06). More loops do not hurt, and do not help either.
- For comparison, David's baseline on a H100 with the full batch (25h budget, 82 epochs) has 4.81 on dev-other
  with greedy CTC (his status report of 2026-11-30). Ours has 4.89 with 81 epochs and half the batch.
