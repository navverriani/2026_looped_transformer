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
    enc_loop_conformer_4_8x3_4,
    enc_loop_conformer_4_8x3_4_selfcond,
    enc_loop_conformer_4_8x3_4_selfcond_inj,
    enc_loop_conformer_4_8x3_4_selfcond_inj_pass,
    enc_loop_conformer_4_4x3_4x3_4,
)
from looped_transformer_2026.encoder import loop_ctc_layers
from looped_transformer_2026.loop_aed_model import loop_aed_model_def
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

    # fast Transformer++: the synchronous batch copy-in (~30 ms/step) cost them 95 % computing, pinned in a thread
    pinned = {"torch_dataloader_opts": {"num_workers": 1, "pin_memory": True, "prefetch_factor": 4}}

    name = "trafopp-L16-D1024-spm10k-aedctc-25h"
    model_config = {**model_aed_dec6, "enc_build_dict": enc_trafopp_l16}
    model = train(name, model_config, config, lr=lr, config_updates=pinned, task=task, prefix=f"{prefix}/aed/")
    recog(name, model, task=task, prefix=f"{prefix}/aed/")

    # the two Transformer++ of the Conformer's size, the deep one with a CTC loss on its last block as well
    name = "trafopp-L30-D1024-spm10k-aedctc-25h"
    model_config = {**model_aed_dec6, "enc_build_dict": enc_trafopp_l30}
    deep = dict_update_deep(config, {"aux_loss_layers": [4, 10, 16, 30]})
    model = train(name, model_config, deep, lr=lr, task=task, prefix=f"{prefix}/aed/")
    recog(name, model, task=task, ctc_layer=30, prefix=f"{prefix}/aed/")

    name = "trafopp-L16-D1408-spm10k-aedctc-25h"
    model_config = {**model_aed_dec6, "enc_build_dict": enc_trafopp_l16_d1408}
    model = train(name, model_config, config, lr=lr, config_updates=pinned, task=task, prefix=f"{prefix}/aed/")
    recog(name, model, task=task, prefix=f"{prefix}/aed/")

    # the Conformer's 16 blocks looped to 32 applications, 25 h each as the Conformer above; one CTC head for all losses
    groups = enc_loop_conformer_4_8x3_4["groups"]
    at_loops = {"aux_loss_layers": loop_ctc_layers(groups, every_pass=False)}
    at_passes = {"aux_loss_layers": loop_ctc_layers(groups)}
    for name, enc, ctc, model_def in [
        # the loop, CTC after the prelude, the loop and the coda: 4, 28, 32
        ("loopconformer-4-8x3-4", enc_loop_conformer_4_8x3_4, at_loops, None),
        # CTC after every pass as well: 4, 12, 20, 28, 32
        ("loopconformer-4-8x3-4-ctcpass", enc_loop_conformer_4_8x3_4, at_passes, None),
        # these predictions fed back (self-conditioned CTC)
        ("loopconformer-4-8x3-4-selfcond", enc_loop_conformer_4_8x3_4_selfcond, at_passes, loop_aed_model_def),
        # and the prelude output before passes 2 and 3
        ("loopconformer-4-8x3-4-selfcond-inj", enc_loop_conformer_4_8x3_4_selfcond_inj, at_passes, loop_aed_model_def),
        # and a learned vector per pass
        (
            "loopconformer-4-8x3-4-selfcond-inj-pass",
            enc_loop_conformer_4_8x3_4_selfcond_inj_pass,
            at_passes,
            loop_aed_model_def,
        ),
        # the middle as two loops of 4 blocks, CTC after the prelude, each loop and the coda: 4, 16, 28, 32
        (
            "loopconformer-4-4x3-4x3-4",
            enc_loop_conformer_4_4x3_4x3_4,
            {"aux_loss_layers": loop_ctc_layers(enc_loop_conformer_4_4x3_4x3_4["groups"], every_pass=False)},
            None,
        ),
    ]:
        name = f"{name}-D1024-spm10k-aedctc-25h"
        model_config = {**model_aed_dec6, "enc_build_dict": enc, "enc_aux_logits_share_weights": True}
        opts = dict(model_def=model_def) if model_def else {}
        model = train(name, model_config, config, lr=lr, config_updates=ctc, task=task, prefix=f"{prefix}/aed/", **opts)
        recog(name, model, task=task, ctc_layer=32, prefix=f"{prefix}/aed/")
