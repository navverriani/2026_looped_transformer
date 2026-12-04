from __future__ import annotations

import functools
import os

from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.configs import _get_cfg_lrlin_oclr_by_bs_nep_v4
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.recog_ext.aed_ctc_batched import (
    aed_ctc_timesync_recog_recomb_auto_scale_batched,
    ctc_greedy_recog_batched,
)
from i6_experiments.users.zeyer.datasets.librispeech import get_librispeech_task_raw_v2
from i6_experiments.users.zeyer.datasets.loquacious import get_loquacious_task_raw_v2
from i6_experiments.users.zeyer.utils.dict_update import dict_update_deep
from i6_experiments.users.zeyer.utils.sis_setup import get_setup_prefix_for_module
from i6_experiments.users.schmitt.experiments.exp2026_08_27_aed_llm_vocab.sis_recipe.loquacious_aed_packed import (
    _with_train_dataset_opts,
)

from looped_transformer_2026.configs import (
    config_aed_packed_muon,
    config_aed_packed_muon_loquacious,
    model_aed_dec6,
    enc_conformer_l16,
    enc_conformer_relpos_l16,
    enc_conformer_ropefull_l16,
    enc_conformer_l16_ctc2,
    enc_conformer_l16_ctc2_selfcond,
    enc_trafopp_l16,
    enc_trafopp_l30,
    enc_trafopp_l16_d1408,
    enc_loop_conformer_4_8x3_4,
    enc_loop_conformer_4_8x3_4_selfcond,
    enc_loop_conformer_4_8x3_4_selfcond_inj,
    enc_loop_conformer_4_8x3_4_selfcond_inj_pass,
    enc_loop_conformer_4_4x3_4x3_4,
    enc_loop_conformer_4_4x3_4x3_4_selfcond,
    enc_loop_conformer_4_4x3_4x3_4_selfcond_inj,
    enc_loop_conformer_4_4x3_4x3_4_selfcond_inj_pass,
    enc_loop_conformer_4_8x2_4_selfcond_inj,
    enc_loop_conformer_4_4x2_4x2_4_selfcond_inj_pass,
)
from looped_transformer_2026.loop_aed_model import loop_aed_model_def
from looped_transformer_2026.train import train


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
    # JUPITER: the 4 GPUs of a node, one process each, the gradients are averaged over them before every update
    config = dict_update_deep(
        config_aed_packed_muon,
        {"__num_processes": 4, "__cpu_rqmt": 72, "torch_distributed": {"reduce_type": "grad_explicit"}},
    )
    # losses to Weights & Biases: written offline into wandb/ of the setup, uploaded from the login node (wandb sync)
    config["__wandb"] = {"project": "looped-transformer", "mode": "offline", "dir": os.getcwd()}

    name = "conformer-L16-D1024-spm10k-aedctc-mgpu4-9h"
    model_config = {**model_aed_dec6, "enc_build_dict": enc_conformer_l16}
    model = train(name, model_config, config, lr=lr, task=task, hours=9, prefix=f"{prefix}/aed/")
    aed_ctc_timesync_recog_recomb_auto_scale_batched(
        prefix=f"{prefix}/aed/{name}/aed+ctc", task=task, aed_ctc_model=model, aux_ctc_layer=16, num_shards=8
    )

    name = "conformer-relpos-L16-D1024-spm10k-aedctc-mgpu4-9h"
    model_config = {**model_aed_dec6, "enc_build_dict": enc_conformer_relpos_l16}
    model = train(name, model_config, config, lr=lr, task=task, hours=9, prefix=f"{prefix}/aed/")
    aed_ctc_timesync_recog_recomb_auto_scale_batched(
        prefix=f"{prefix}/aed/{name}/aed+ctc", task=task, aed_ctc_model=model, aux_ctc_layer=16, num_shards=8
    )

    name = "conformer-ropefull-L16-D1024-spm10k-aedctc-mgpu4-9h"
    model_config = {**model_aed_dec6, "enc_build_dict": enc_conformer_ropefull_l16}
    model = train(name, model_config, config, lr=lr, task=task, hours=9, prefix=f"{prefix}/aed/")
    aed_ctc_timesync_recog_recomb_auto_scale_batched(
        prefix=f"{prefix}/aed/{name}/aed+ctc", task=task, aed_ctc_model=model, aux_ctc_layer=16, num_shards=8
    )

    name = "trafopp-L16-D1024-spm10k-aedctc-mgpu4-9h"
    model_config = {**model_aed_dec6, "enc_build_dict": enc_trafopp_l16}
    model = train(name, model_config, config, lr=lr, task=task, hours=9, prefix=f"{prefix}/aed/")
    aed_ctc_timesync_recog_recomb_auto_scale_batched(
        prefix=f"{prefix}/aed/{name}/aed+ctc", task=task, aed_ctc_model=model, aux_ctc_layer=16, num_shards=8
    )

    # the two Transformer++ of the Conformer's size, the deep one with a CTC loss on its last block as well
    name = "trafopp-L30-D1024-spm10k-aedctc-mgpu4-9h"
    model_config = {**model_aed_dec6, "enc_build_dict": enc_trafopp_l30}
    deep = dict_update_deep(config, {"aux_loss_layers": [4, 10, 16, 30]})
    model = train(name, model_config, deep, lr=lr, task=task, hours=9, prefix=f"{prefix}/aed/")
    aed_ctc_timesync_recog_recomb_auto_scale_batched(
        prefix=f"{prefix}/aed/{name}/aed+ctc", task=task, aed_ctc_model=model, aux_ctc_layer=30, num_shards=8
    )

    name = "trafopp-L16-D1408-spm10k-aedctc-mgpu4-9h"
    model_config = {**model_aed_dec6, "enc_build_dict": enc_trafopp_l16_d1408}
    model = train(name, model_config, config, lr=lr, task=task, hours=9, prefix=f"{prefix}/aed/")
    aed_ctc_timesync_recog_recomb_auto_scale_batched(
        prefix=f"{prefix}/aed/{name}/aed+ctc", task=task, aed_ctc_model=model, aux_ctc_layer=16, num_shards=8
    )


def loquacious():
    # all trainings of the RZ recipe on Loquacious large, 9 h on a node; train files split over the 4 ranks (Robin)
    prefix = get_setup_prefix_for_module(__name__)
    lr = functools.partial(_get_cfg_lrlin_oclr_by_bs_nep_v4, peak_lr=5e-3)
    task = get_loquacious_task_raw_v2(vocab="spm10k", train_seq_ordering="random", multi_proc=4)
    task = _with_train_dataset_opts(task, {"distrib_shard_files": True, "sharding_fix": True})
    # Robin's node limits: 4 data workers and 200 GB per process; the file cache evicts used shards (RAM-backed tmp)
    node = {"__num_processes": 4, "__cpu_rqmt": 72, "__mem_rqmt": 200}
    node["torch_distributed"] = {"reduce_type": "grad_explicit"}
    loq = dict_update_deep(config_aed_packed_muon_loquacious, node)
    loq["__post_config"] = {"file_cache_opts": {"cleanup_files_wanted_older_than_days": 1.0 / (24 * 60)}}
    loq["__wandb"] = {"project": "looped-transformer-loquacious", "mode": "offline", "dir": os.getcwd()}
    aed = f"{prefix}/loquacious/aed/"
    hours = 9

    # baseline: Conformer, 16 blocks, RoPE on half of each head (of the baselines only this one, David)
    name = f"conformer-L16-D1024-spm10k-aedctc-mgpu4-{hours}h"
    model_config = {**model_aed_dec6, "enc_build_dict": enc_conformer_l16}
    model = train(name, model_config, loq, lr=lr, task=task, hours=hours, prefix=aed)
    recog_batched(name, model, task=task, prefix=aed)

    # single loop: the middle 8 blocks 3 times, 4 + 8 x 3 + 4 = 32 applications, each row adds one change
    every = [4, 12, 20, 28, 32]
    for loop, enc, ctc in [
        ("4-8x3-4", enc_loop_conformer_4_8x3_4, [4, 28, 32]),
        ("4-8x3-4-ctcpass", enc_loop_conformer_4_8x3_4, every),
        ("4-8x3-4-selfcond", enc_loop_conformer_4_8x3_4_selfcond, every),
        ("4-8x3-4-selfcond-inj", enc_loop_conformer_4_8x3_4_selfcond_inj, every),
        ("4-8x3-4-selfcond-inj-pass", enc_loop_conformer_4_8x3_4_selfcond_inj_pass, every),
        # two passes instead of three
        ("4-8x2-4-selfcond-inj", enc_loop_conformer_4_8x2_4_selfcond_inj, [4, 12, 20, 24]),
    ]:
        name = f"loopconformer-{loop}-D1024-spm10k-aedctc-mgpu4-{hours}h"
        model_config = {**model_aed_dec6, "enc_build_dict": enc, "enc_aux_logits_share_weights": True}
        # the fed back models need the loop model def and their CTC head in the AED rescoring forwards as well
        fed_back = "feedback" in enc
        opts = {"model_def": loop_aed_model_def} if fed_back else {}
        model = train(name, model_config, loq, lr=lr, config_updates={"aux_loss_layers": ctc}, task=task,
                      hours=hours, prefix=aed, **opts)
        recog_batched(name, model, task=task, ctc_layer=ctc[-1], prefix=aed,
                      extra_config={"aux_loss_layers": [ctc[-1]]} if fed_back else None)

    # two loops: the middle as two loops of 4 blocks, 4 + 4 x 3 + 4 x 3 + 4 = 32 applications, the same changes
    every = [4, 8, 12, 16, 20, 24, 28, 32]
    for loop, enc, ctc in [
        ("4-4x3-4x3-4", enc_loop_conformer_4_4x3_4x3_4, [4, 16, 28, 32]),
        ("4-4x3-4x3-4-ctcpass", enc_loop_conformer_4_4x3_4x3_4, every),
        ("4-4x3-4x3-4-selfcond", enc_loop_conformer_4_4x3_4x3_4_selfcond, every),
        ("4-4x3-4x3-4-selfcond-inj", enc_loop_conformer_4_4x3_4x3_4_selfcond_inj, every),
        ("4-4x3-4x3-4-selfcond-inj-pass", enc_loop_conformer_4_4x3_4x3_4_selfcond_inj_pass, every),
        # two passes each instead of three
        ("4-4x2-4x2-4-selfcond-inj-pass", enc_loop_conformer_4_4x2_4x2_4_selfcond_inj_pass, every[:6]),
    ]:
        name = f"loopconformer-{loop}-D1024-spm10k-aedctc-mgpu4-{hours}h"
        model_config = {**model_aed_dec6, "enc_build_dict": enc, "enc_aux_logits_share_weights": True}
        fed_back = "feedback" in enc
        opts = {"model_def": loop_aed_model_def} if fed_back else {}
        model = train(name, model_config, loq, lr=lr, config_updates={"aux_loss_layers": ctc}, task=task,
                      hours=hours, prefix=aed, **opts)
        recog_batched(name, model, task=task, ctc_layer=ctc[-1], prefix=aed,
                      extra_config={"aux_loss_layers": [ctc[-1]]} if fed_back else None)

    # controls without a loop: the Conformer with the CTC losses of the two loops, after every 2 blocks, one head
    ctc = [2, 4, 6, 8, 10, 12, 14, 16]
    for selfcond, enc in [("", enc_conformer_l16_ctc2), ("-selfcond", enc_conformer_l16_ctc2_selfcond)]:
        name = f"conformer-L16-ctc2{selfcond}-D1024-spm10k-aedctc-mgpu4-{hours}h"
        model_config = {**model_aed_dec6, "enc_build_dict": enc, "enc_aux_logits_share_weights": True}
        fed_back = "feedback" in enc
        opts = {"model_def": loop_aed_model_def} if fed_back else {}
        model = train(name, model_config, loq, lr=lr, config_updates={"aux_loss_layers": ctc}, task=task,
                      hours=hours, prefix=aed, **opts)
        recog_batched(name, model, task=task, ctc_layer=ctc[-1], prefix=aed,
                      extra_config={"aux_loss_layers": [ctc[-1]]} if fed_back else None)


def recog_batched(name, model, *, task, ctc_layer=None, extra_config=None, prefix):
    # greedy CTC and joint AED+CTC, sharded over the 4 GPUs of a node, same outputs as recog() of train.py
    ctc_layer = ctc_layer or model.definition.config["enc_build_dict"]["num_layers"]
    opts = dict(task=task, aed_ctc_model=model, aux_ctc_layer=ctc_layer, num_shards=8, extra_config=extra_config)
    ctc_greedy_recog_batched(prefix=f"{prefix}{name}", **opts)
    return aed_ctc_timesync_recog_recomb_auto_scale_batched(prefix=f"{prefix}{name}/aed+ctc", **opts)
