from __future__ import annotations

import functools
import os

from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.configs import _get_cfg_lrlin_oclr_by_bs_nep_v4
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.ctc import _batch_size_factor
from i6_experiments.users.zeyer.datasets.librispeech import get_librispeech_task_raw_v2
from i6_experiments.users.zeyer.utils.dict_update import dict_update_deep
from i6_experiments.users.zeyer.utils.sis_setup import get_setup_prefix_for_module

from looped_transformer_2026.configs import (
    config_aed_packed_muon,
    model_aed_dec6,
    enc_conformer_l16,
    enc_loop_conformer_2_4x3_2,
    enc_loop_conformer_2_4x3_2_selfcond,
)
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
    lr = functools.partial(_get_cfg_lrlin_oclr_by_bs_nep_v4, peak_lr=5e-3)
    # Kuma: 4 L40S of 48 GB, half the batch per GPU twice per update = the effective batch of the JUPITER runs
    config = dict_update_deep(
        config_aed_packed_muon,
        {
            "__num_processes": 4,
            "__cpu_rqmt": 8,
            "__mem_rqmt": 44,
            "__gpu_mem": 48,
            "torch_distributed": {"reduce_type": "grad_explicit"},
            "accum_grad_multiple_step": 2,
            "packed_batch_size": {"data": 16_640 * 3 * _batch_size_factor, "classes": 2_176},
            "max_seqs": 64,
            "torch_cuda_graph.batch_size_bound": 64,
        },
    )
    config["__wandb"] = {"project": "looped-transformer", "mode": "offline", "dir": os.getcwd()}

    # baseline Conformer and its blocks looped, on the same hardware and budget
    name = "conformer-L16-D1024-spm10k-aedctc-l40s4-20h"
    model_config = {**model_aed_dec6, "enc_build_dict": enc_conformer_l16}
    model = train(name, model_config, config, lr=lr, task=task, hours=20, prefix=f"{prefix}/aed/")
    recog(name, model, task=task, ctc_layer=16, prefix=f"{prefix}/aed/")

    # both loops: one CTC head shared by all CTC losses, the losses at the ends of the 3 passes and the last block
    loop = {"aux_loss_layers": [6, 10, 14, 16]}
    name = "loopconformer-2-4x3-2-D1024-spm10k-aedctc-l40s4-20h"
    model_config = {**model_aed_dec6, "enc_build_dict": enc_loop_conformer_2_4x3_2, "enc_aux_logits_share_weights": True}
    model = train(name, model_config, config, lr=lr, config_updates=loop, task=task, hours=20, prefix=f"{prefix}/aed/")
    recog(name, model, task=task, ctc_layer=16, prefix=f"{prefix}/aed/")

    name = "loopconformer-2-4x3-2-selfcond-D1024-spm10k-aedctc-l40s4-20h"
    model_config = {
        **model_aed_dec6,
        "enc_build_dict": enc_loop_conformer_2_4x3_2_selfcond,
        "enc_aux_logits_share_weights": True,
    }
    model = train(
        name,
        model_config,
        config,
        lr=lr,
        config_updates=loop,
        task=task,
        hours=20,
        model_def=loop_aed_model_def,
        prefix=f"{prefix}/aed/",
    )
    recog(name, model, task=task, ctc_layer=16, prefix=f"{prefix}/aed/")
