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
    enc_trafopp_l16,
    enc_trafopp_l30,
    enc_trafopp_l16_d1408,
)
from looped_transformer_2026.train import train
from looped_transformer_2026.sis_recipe.looped_transformer_david import experiments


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
    loq = dict_update_deep(config_aed_packed_muon_loquacious, {**node, "torch_distributed": {"reduce_type": "grad_explicit"}})
    loq["__post_config"] = {"file_cache_opts": {"cleanup_files_wanted_older_than_days": 1.0 / (24 * 60)}}
    loq["__wandb"] = {"project": "looped-transformer-loquacious", "mode": "offline", "dir": os.getcwd()}
    # of the baselines only the Conformer with RoPE on half of each head (David), all loops and Conformer controls
    opts = dict(hours=9, budget="mgpu4-9h", recog=recog_batched, variants=False)
    experiments(task, loq, lr, f"{prefix}/loquacious", **opts)


def recog_batched(name, model, *, task, ctc_layer=None, extra_config=None, prefix):
    # greedy CTC and joint AED+CTC, sharded over the 4 GPUs of a node, same outputs as recog() of train.py
    ctc_layer = ctc_layer or model.definition.config["enc_build_dict"]["num_layers"]
    opts = dict(task=task, aed_ctc_model=model, aux_ctc_layer=ctc_layer, num_shards=8, extra_config=extra_config)
    ctc_greedy_recog_batched(prefix=f"{prefix}{name}", **opts)
    return aed_ctc_timesync_recog_recomb_auto_scale_batched(prefix=f"{prefix}{name}/aed+ctc", **opts)
