"""Training with a fixed budget of hours: the epochs come from the measured time of one epoch of the exact config."""

from __future__ import annotations

import copy
import functools

from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.aed import aed_model_def, aed_training
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.configs import post_config
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.recog_ext.aed_ctc import (
    aed_ctc_timesync_recog_recomb_auto_scale,
    model_recog_ctc_greedy,
)
from i6_experiments.users.zeyer.datasets.utils.multi_proc import multi_proc_dataset_opts, multi_proc_eval_datasets_opts
from i6_experiments.users.zeyer.model_interfaces import ModelDefWithCfg, ModelWithCheckpoint, backend_post_config_opts
from i6_experiments.users.zeyer.recog import SharedPostConfig, recog_model
from i6_experiments.users.zeyer.returnn.global_startup_callback import maybe_add_global_startup_callback_to_post_config
from i6_experiments.users.zeyer.serialization_v2 import ReturnnConfigWithNewSerialization
from i6_experiments.users.zeyer.train_v4 import _returnn_get_model, _returnn_train_step, _train_hours
from i6_experiments.users.zeyer.utils.dict_update import dict_update_deep
from sisyphus import tk, gs

from looped_transformer_2026.jobs.epoch_time import EpochTimeJob
from looped_transformer_2026.jobs.train_budget import TrainBudgetJob


def train(
    name,
    model_config,
    config,
    *,
    lr,
    config_updates=None,
    task,
    hours=25,
    model_def=aed_model_def,
    train_def=aed_training,
    prefix,
):
    # lr(n_ep) gives the LR schedule settings for n_ep epochs, 100 here is a placeholder until the job knows them
    model_def = ModelDefWithCfg(model_def, model_config)
    config = dict_update_deep({**config, **lr(100)}, config_updates)
    # __num_processes in the config: that many GPUs of one node, one process each, synced as torch_distributed says
    n = config.get("__num_processes")
    # __wandb in the config: options of wandb.init, the training (not the pace run) then logs to Weights & Biases
    wandb = config.pop("__wandb", None)
    config, rqmt = returnn_config(task, model_def, train_def, config)
    # the pace of this config: two real epochs, the second one is timed with its evaluation and checkpoint
    pace = EpochTimeJob(config, rqmt={**rqmt, "time": 3}, num_processes=n)
    pace.add_alias(f"{prefix}{name}/pace")
    tk.register_output(f"{prefix}{name}/minutes_per_epoch", pace.out_minutes)
    if wandb:
        config.post_config["wandb_opts"] = {**wandb, "name": name}
    job = TrainBudgetJob(config, lr=lr, minutes=pace.out_minutes, hours=hours, rqmt=rqmt, num_processes=n)
    job.add_alias(f"{prefix}{name}/train")
    for j in (pace, job):
        j.set_env("TMPDIR", gs.DEFAULT_ENVIRONMENT_SET["TMPDIR"])
        j.set_env("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    tk.register_output(f"{prefix}{name}/n_ep", job.out_n_ep)
    tk.register_output(f"{prefix}{name}/train_scores", job.out_learning_rates)
    tk.register_output(f"{prefix}{name}/train_time_hours", _train_hours(job))
    return ModelWithCheckpoint(definition=model_def, checkpoint=job.out_checkpoint)


def returnn_config(task, model_def, train_def, config):
    # the RETURNN config as Albert's aed.train_exp and train_v4.train build it
    need = ["max_seq_length_default_input", "max_seq_length_default_target", "__cpu_rqmt", "__mem_rqmt", "__gpu_mem"]
    assert not [k for k in need if k not in config], f"config needs {[k for k in need if k not in config]}"
    config = config.copy()
    # __post_config in the config: extra post_config entries (not hashed), e.g. the file cache on JUPITER
    extra_post = config.pop("__post_config", {})
    data = copy.copy(task.train_dataset)
    if "__train_audio_preprocess" in config:
        data.train_audio_preprocess = config.pop("__train_audio_preprocess")
    config.pop("__num_epochs", None)
    # cpu and mem are per process, as in ReturnnTrainingJob
    n = config.pop("__num_processes", None) or 1
    cpu = config.pop("__cpu_rqmt")
    rqmt = {"gpu": n, "cpu": n * cpu, "mem": n * config.pop("__mem_rqmt"), "time": 80}
    rqmt["gpu_mem"] = config.pop("__gpu_mem")
    # as in train_v4: MultiProcDataset around the data, except for the dataset types which load in parallel themselves
    train, dev = data.get_train_dataset(), data.get_eval_datasets()
    if train["class"] not in {"LmDataset", "DistributeFilesDataset", "MultiProcDataset", "HuggingFaceDataset"}:
        # data workers from the CPUs of one process (2 left for training and loader), so the data never limits the GPU
        opts = dict(num_workers=min(12, cpu - 2), buffer_size=20)
        train, dev = multi_proc_dataset_opts(train, **opts), multi_proc_eval_datasets_opts(dev, **opts)
    base = dict(
        backend=model_def.backend,
        behavior_version=model_def.behavior_version,
        default_input=data.get_default_input(),
        target=data.get_default_target(),
        extern_data=data.get_extern_data(),
        train=train,
        eval_datasets=dev,
        newbob_multi_num_epochs=task.train_epoch_split or 1,
        get_model=functools.partial(_returnn_get_model, model_def=model_def.model_def),
        learning_rate_control_error_measure=train_def.learning_rate_control_error_measure,
        train_step=functools.partial(_returnn_train_step, train_def=train_def),
    )
    config = dict_update_deep(dict_update_deep(base, config), model_def.config)
    limits = {
        data.get_default_target(): config.pop("max_seq_length_default_target"),
        data.get_default_input(): config.pop("max_seq_length_default_input"),
    }
    # None: no limit on that stream
    config["max_seq_length"] = {k: v for k, v in limits.items() if v is not None}
    post = dict(
        log_batch_size=True,
        cleanup_old_models=True,
        **backend_post_config_opts(config["backend"]),
        watch_memory=True,
        use_train_proc_manager=True,
        stop_for_resubmission_when_low_time_left=True,
    )
    # only the last 3 checkpoints stay, instead of the last 5 plus the 4 best per score of the shared post_config
    cleanup = {"keep": [], "keep_best_n": 0, "keep_last_n": 3}
    post = dict_update_deep(post, {**post_config, "log_grad_norm": True, "cleanup_old_models": cleanup, **extra_post})
    post.update({k: v for k, v in SharedPostConfig.items() if k not in config and k not in post})
    # a key the experiment sets in its config (e.g. torch_dataloader_opts) wins over the base post_config
    post = {k: v for k, v in post.items() if k not in config}
    res = ReturnnConfigWithNewSerialization(config, post_config=post)
    maybe_add_global_startup_callback_to_post_config(res.config, res.post_config)
    return res, rqmt


def recog(name, model, *, task, ctc_layer=None, extra_config=None, prefix):
    # greedy CTC and joint AED+CTC recognition, with the CTC head of the last encoder layer unless ctc_layer is given
    ctc_layer = ctc_layer or model.definition.config["enc_build_dict"]["num_layers"]
    greedy = recog_model(task, model, model_recog_ctc_greedy, config={"aux_loss_layers": [ctc_layer]})
    tk.register_output(f"{prefix}{name}/ctc-greedy-res.txt", greedy.output)
    return aed_ctc_timesync_recog_recomb_auto_scale(
        prefix=f"{prefix}{name}/aed+ctc",
        task=task,
        aed_ctc_model=model,
        aux_ctc_layer=ctc_layer,
        **({"extra_config": extra_config} if extra_config else {}),
    )
