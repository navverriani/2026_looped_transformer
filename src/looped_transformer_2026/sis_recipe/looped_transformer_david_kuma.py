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

    # 1: the baseline Conformer, Albert's CTC losses at 4, 10, 16 with their own heads
    name = "conformer-L16-D1024-spm10k-aedctc-l40s4-20h"
    model_config = {**model_aed_dec6, "enc_build_dict": enc_conformer_l16}
    model = train(name, model_config, config, lr=lr, task=task, hours=20, prefix=f"{prefix}/aed/")
    recog(name, model, task=task, ctc_layer=16, prefix=f"{prefix}/aed/")

    # 2-7: the same 16 blocks with 32 applications, 20 h each, one CTC head for all CTC losses
    groups = enc_loop_conformer_4_8x3_4["groups"]
    at_loops = {"aux_loss_layers": loop_ctc_layers(groups, every_pass=False)}
    at_passes = {"aux_loss_layers": loop_ctc_layers(groups)}
    for name, enc, ctc, model_def in [
        # 2: the loop, CTC after the prelude, the loop and the coda: 4, 28, 32
        ("loopconformer-4-8x3-4", enc_loop_conformer_4_8x3_4, at_loops, None),
        # 3: CTC after every pass as well: 4, 12, 20, 28, 32
        ("loopconformer-4-8x3-4-ctcpass", enc_loop_conformer_4_8x3_4, at_passes, None),
        # 4: these predictions fed back (self-conditioned CTC)
        ("loopconformer-4-8x3-4-selfcond", enc_loop_conformer_4_8x3_4_selfcond, at_passes, loop_aed_model_def),
        # 5: and the prelude output before passes 2 and 3
        ("loopconformer-4-8x3-4-selfcond-inj", enc_loop_conformer_4_8x3_4_selfcond_inj, at_passes, loop_aed_model_def),
        # 6: and a learned vector per pass
        (
            "loopconformer-4-8x3-4-selfcond-inj-pass",
            enc_loop_conformer_4_8x3_4_selfcond_inj_pass,
            at_passes,
            loop_aed_model_def,
        ),
        # 7: the middle as two loops of 4 blocks, CTC after the prelude, each loop and the coda: 4, 16, 28, 32
        (
            "loopconformer-4-4x3-4x3-4",
            enc_loop_conformer_4_4x3_4x3_4,
            {"aux_loss_layers": loop_ctc_layers(enc_loop_conformer_4_4x3_4x3_4["groups"], every_pass=False)},
            None,
        ),
    ]:
        name = f"{name}-D1024-spm10k-aedctc-l40s4-20h"
        model_config = {**model_aed_dec6, "enc_build_dict": enc, "enc_aux_logits_share_weights": True}
        opts = dict(model_def=model_def) if model_def else {}
        model = train(
            name, model_config, config, lr=lr, config_updates=ctc, task=task, hours=20, prefix=f"{prefix}/aed/", **opts
        )
        recog(name, model, task=task, ctc_layer=32, prefix=f"{prefix}/aed/")
