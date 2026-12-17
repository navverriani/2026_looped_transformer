# What happens between the passes: feedback and state variants

Six variants of David's best looped encoder. No results yet: nothing here has been trained.

**Question.** Two loops with self-conditioning and prelude injection have 4.41 WER on dev-other with greedy CTC,
against 4.81 of the baseline. All of that model's changes are in what one pass hands to the next one.
Can a better hand-over improve it further?

**Base model.** `loopconformer-4-4x3-4x3-4-selfcond-inj-D1024-spm10k-aedctc-25h` from `looped_transformer_david.py`:
4 blocks, 4 blocks x 3 passes, 4 blocks x 3 passes, 4 blocks, so 16 blocks and 32 block applications.
After every pass but the last one, the CTC prediction is projected and added to the input of the next pass
(7 feedbacks), and the prelude output is added again before passes 2 and 3 of each loop.

## What to run

On the RWTH cluster (one H100, 25 h per model), in the setup directory, with this branch checked out in
`repos/2026_looped_transformer`:

```shell
python ./sis manager recipe/looped_transformer_2026/sis_recipe/looped_transformer_oleksandr_feedback.py
```

This starts 6 trainings (6 x 25 h, plus the epoch timing and the recogs). The base model is also in the recipe, for the
comparison. Its job is the one of `looped_transformer_david.py`
(checked: both graphs have `TrainBudgetJob.p13jyeW0rZSC`), so in David's setup it is not trained again.

To run only some of them, remove the others from `variants` in the recipe. They are in the order of priority:

| # | Name (`loopconformer-4-4x3-4x3-4-selfcond-inj-...`) | Option of `LoopEncoder` | Source |
|---|---|---|---|
| 1 | `distill` | `pass_distill=1.0` | own idea, loss as in CR-CTC |
| 2 | `noisesample03` | `feedback_noise="sample", feedback_noise_start=0.3` | InterAug, weaker noise |
| 3 | `rectified` | `rectified=True` | Rectified Looped Transformer |
| 4 | `commit` | `feedback_commit=True` | own version of committing as in masked diffusion |
| 5 | `noisemask` | `feedback_noise="mask"` | Albert: noise from 1 to 0 over the passes |
| 6 | `noisesample` | `feedback_noise="sample"` | the same with sampled labels |

If there is time for three only: 1, 2, 3. They test three different things (loss, feedback, state).
5 and 6 start with a first feedback that is all noise, which is the more risky setting.

## The variants

1. **`distill`: passes learn from the last pass.** Every pass has a CTC loss, but the passes do not see that the last
   one knows better. Here every earlier prediction also gets a per-frame KL loss to the prediction of the last pass
   (no gradient into the last pass). A better early prediction is a better feedback for the passes after it.
   The last pass costs nothing extra, it is computed anyway.
   CR-CTC (2410.05101) uses such a loss between two augmented views of the same audio. The scale 1.0 is per frame,
   the CTC losses are per label, and with about 5 frames per label this is close to their 0.2. This is a guess,
   not tuned.
2. **`noisesample03`: noise on the feedback.** In training, some frames of the fed back prediction are replaced by one
   label sampled from it. The share of these frames falls linearly from 0.3 to 0 over the 7 feedbacks. The model
   should learn to correct a wrong prediction instead of copying it. InterAug (2204.00174) does this for
   self-conditioned CTC, sampling was its best variant. The 0.3 is our choice.
3. **`rectified`: averaged state.** The state of a loop moves only a part of the way to the output of each pass:
   `state += (output - state) / (passes - k)` for `k = 0, 1, ...`, so a third, then half. The output of the last pass is
   used as it is. CTC losses and feedback stay on the pass outputs. From 2611.16265, formula checked against their
   code (github.com/Liusuthu/Rectified-Looped-Transformer). Not taken from them: their time conditioning.
   Their gain is for LMs with 2 to 8 loops, ours has only 3 passes per loop.
4. **`commit`: hard labels for confident frames.** A frame whose best label has at least the probability `1 - k / 7`
   in feedback `k = 1, ..., 7` is fed back as this label alone. The last feedback is all hard. A later pass can change
   the label again. Also in recog. Difference to `commit_step` of Taha (branch `maze`): there a fixed share of the
   positions is committed. That needs a sort over time, which packed tensors do not support directly.
5. **`noisemask`**: as 2, but the frames are zero instead of sampled, and the share falls from 1 to 0.
6. **`noisesample`**: as 2, the share falls from 1 to 0.

All options are off by default, and then `LoopEncoder` computes what it did before. They have no parameters.

## Where the results are

In `output/looped-transformer/aed/<name>-D1024-spm10k-aedctc-25h/`, as for David's models:

- `ctc-greedy-res.txt`: greedy CTC of the last block, the main measure.
- `aed+ctc/recog-1stpass-res.txt` and `aed+ctc/rescore-res.txt`: joint search and rescoring.
- `ctc-greedy-noise-res.txt` (noise variants only): greedy CTC with the noise also in recog, as in diffusion sampling
  (config option `looped_feedback_noise`). It is random, so differences of a few hundredths mean nothing.
- `n_ep`, `train_time_hours`, `train_scores`: the last one has the dev CTC loss after every pass.

Compare on dev-other with greedy CTC: base 4.41 (test-other 4.84), baseline Conformer 4.81 (5.12), from
`paper/tables/loops.tex`. All are single runs. Adding the pass embedding to the base gave 4.65, so a difference of 0.1 to
0.2 between two similar models is not clear evidence. A variant that looks better should get a second seed.

Also check `train_scores`: if `distill` works, the dev CTC losses of the early passes should go down first.
And check `n_ep`: a variant that is slower per epoch gets fewer epochs in the 25 h.

## Test first on Kuma

`looped_transformer_oleksandr_feedback_test.py` trains the same six models for half an hour each on one L40S, with
half the batch and 1/20 of the data per epoch, then runs the greedy recog. It only shows that all variants train with
packed tensors, compile and the CUDA graph. The WERs mean nothing.

Not run yet: Kuma was down for maintenance on 2026-12-18. The branch has to be checked out in
`repos/2026_looped_transformer` there first.

```shell
ssh <gaspar>@kuma1.hpc.epfl.ch
cd ~/setups/looped-transformer && . ./env.sh
python ./sis manager recipe/looped_transformer_2026/sis_recipe/looped_transformer_oleksandr_feedback_test.py -r
```

The test passed if every model has a `ctc-greedy-res.txt`. If a training fails, look at `log.run.1` in its job directory
(`alias/looped-transformer/test/<name>/train`).

- Out of memory on the L40S is no problem for the H100: 32 block applications with the half batch were not measured there.
- `epoch 2 computing time ..., data loading bound` in the `pace` job comes from the short epochs of the test.

## Tested / not tested

Tested on 2026-12-18, on CPU, with the RETURNN master of 2026-12-15:

- `pytest tests/`: schedules, formulas, and a train step of the AED model with every option.
- The Sisyphus graphs of both recipes build (Linux container). All jobs of `looped_transformer_david.py` and
  `looped_transformer_oleksandr_kuma.py` have the same hashes as on `main`, so nothing there is trained again.
- The RETURNN configs of all trainings can be written and loaded, and give models with the right options
  (vocabulary file replaced by a dummy).
- Packed against padded, with the Conformer blocks of the config, small dims, with and without bfloat16: same output and
  same losses. The new operations need no slow fallback of the packed backend (attention and convolution were allowed
  to use it, their fast versions need CUDA).
- The noise and the hard labels can be traced with static shapes, with new noise in every call.

Not tested, needs a GPU: the CUDA graph with compile, GPU memory, time per epoch, the trainings, the recogs.
`noisesample` and `noisesample03` draw one random number per frame and label (10k) for every feedback, and `distill`
keeps more tensors for the backward pass, so these three need the most extra memory.

## Not done

- Combinations of the variants. First see which single one helps.
- CR-CTC itself (two augmented views per sequence). It is the strongest CTC result of the papers we read, but it
  doubles the batch, so it halves the epochs in the 25 h.
- Gaussian noise on the prediction (also mentioned by Albert): the strength is one more thing to tune.
