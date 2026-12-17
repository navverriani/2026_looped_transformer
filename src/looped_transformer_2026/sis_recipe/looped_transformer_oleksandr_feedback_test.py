"""
Short test of looped_transformer_oleksandr_feedback.py on one L40S of EPFL Kuma: does every variant train and decode?

The same models, with half the batch, 1/20 of the data per epoch and half an hour per model. The WERs mean nothing.
"""

from __future__ import annotations

import functools

from i6_experiments.users.zeyer.datasets.librispeech import get_librispeech_task_raw_v2
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.configs import _get_cfg_lrlin_oclr_by_bs_nep_v4
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.recog_ext.aed_ctc import model_recog_ctc_greedy
from i6_experiments.users.zeyer.recog import recog_model
from i6_experiments.users.zeyer.utils.sis_setup import get_setup_prefix_for_module
from sisyphus import tk

from looped_transformer_2026.sis_recipe.looped_transformer_oleksandr_feedback import feedback_experiments
from looped_transformer_2026.sis_recipe.looped_transformer_oleksandr_kuma import config_aed_packed_muon_l40s


def py():
    prefix = get_setup_prefix_for_module(__name__)
    task = get_librispeech_task_raw_v2(
        vocab="spm10k",
        train_vocab_opts={"other_opts": {"class": "SamplingBytePairEncoding", "breadth_prob": 0.01}},
        train_epoch_split=20,
        train_epoch_wise_filter=None,
        extra_args={"seq_ordering": "random"},
    )
    lr = functools.partial(_get_cfg_lrlin_oclr_by_bs_nep_v4, peak_lr=5e-3)
    opts = dict(task=task, config=config_aed_packed_muon_l40s, lr=lr, hours=0.5, budget="test")
    feedback_experiments(prefix=f"{prefix}/test/", recog=greedy_recog, **opts)


def greedy_recog(name, model, *, task, ctc_layer, extra_config, prefix):
    res = recog_model(task, model, model_recog_ctc_greedy, config={"aux_loss_layers": [ctc_layer]})
    tk.register_output(f"{prefix}{name}/ctc-greedy-res.txt", res.output)
