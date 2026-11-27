from __future__ import annotations

import functools
import os

from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.configs import _get_cfg_lrlin_oclr_by_bs_nep_v4
from i6_experiments.users.zeyer.datasets.librispeech import get_librispeech_task_raw_v2
from i6_experiments.users.zeyer.utils.dict_update import dict_update_deep
from i6_experiments.users.zeyer.utils.sis_setup import get_setup_prefix_for_module

from looped_transformer_2026.configs import (
    config_aed_packed_muon,
    model_aed_dec6,
    enc_conformer_l16,
    enc_conformer_relpos_l16,
    enc_conformer_ropefull_l16,
    enc_trafopp_l16,
    enc_trafopp_l30,
    enc_trafopp_l16_d1408,
)
from looped_transformer_2026.train import train, recog


def py():
    prefix = get_setup_prefix_for_module(__name__)
    # random order instead of laplace (the dataset sets seq_ordering itself, the config batching cannot)
    task = get_librispeech_task_raw_v2(
        vocab="spm10k",
        train_vocab_opts={"other_opts": {"class": "SamplingBytePairEncoding", "breadth_prob": 0.01}},
        train_epoch_split=1,
        train_epoch_wise_filter=None,
        extra_args={"seq_ordering": "random"},
    )
    # Albert's piecewise-linear LR schedule with his Muon peak, the training job calls it with its epochs
    lr = functools.partial(_get_cfg_lrlin_oclr_by_bs_nep_v4, peak_lr=5e-3)
    # RZ: one H100 per training, Albert's 25 h plan; losses to Weights & Biases offline, uploaded from the login node
    config = {**config_aed_packed_muon, "__wandb": {"project": "looped-transformer", "mode": "offline", "dir": os.getcwd()}}

    name = "conformer-L16-D1024-spm10k-aedctc-25h"
    model_config = {**model_aed_dec6, "enc_build_dict": enc_conformer_l16}
    model = train(name, model_config, config, lr=lr, task=task, prefix=f"{prefix}/aed/")
    recog(name, model, task=task, prefix=f"{prefix}/aed/")

    name = "conformer-relpos-L16-D1024-spm10k-aedctc-25h"
    model_config = {**model_aed_dec6, "enc_build_dict": enc_conformer_relpos_l16}
    model = train(name, model_config, config, lr=lr, task=task, prefix=f"{prefix}/aed/")
    recog(name, model, task=task, prefix=f"{prefix}/aed/")

    name = "conformer-ropefull-L16-D1024-spm10k-aedctc-25h"
    model_config = {**model_aed_dec6, "enc_build_dict": enc_conformer_ropefull_l16}
    model = train(name, model_config, config, lr=lr, task=task, prefix=f"{prefix}/aed/")
    recog(name, model, task=task, prefix=f"{prefix}/aed/")

    name = "trafopp-L16-D1024-spm10k-aedctc-25h"
    model_config = {**model_aed_dec6, "enc_build_dict": enc_trafopp_l16}
    model = train(name, model_config, config, lr=lr, task=task, prefix=f"{prefix}/aed/")
    recog(name, model, task=task, prefix=f"{prefix}/aed/")

    # the two Transformer++ of the Conformer's size, the deep one with a CTC loss on its last block as well
    name = "trafopp-L30-D1024-spm10k-aedctc-25h"
    model_config = {**model_aed_dec6, "enc_build_dict": enc_trafopp_l30}
    deep = dict_update_deep(config, {"aux_loss_layers": [4, 10, 16, 30]})
    model = train(name, model_config, deep, lr=lr, task=task, prefix=f"{prefix}/aed/")
    recog(name, model, task=task, ctc_layer=30, prefix=f"{prefix}/aed/")

    name = "trafopp-L16-D1408-spm10k-aedctc-25h"
    model_config = {**model_aed_dec6, "enc_build_dict": enc_trafopp_l16_d1408}
    model = train(name, model_config, config, lr=lr, task=task, prefix=f"{prefix}/aed/")
    recog(name, model, task=task, prefix=f"{prefix}/aed/")
