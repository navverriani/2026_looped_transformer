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
