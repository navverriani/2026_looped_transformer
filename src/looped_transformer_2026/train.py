"""Training with a fixed budget of GPU hours: the epochs come from the measured step time of the exact config."""

from __future__ import annotations

import copy
import functools

from i6_core.returnn.training import ReturnnTrainingJob
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.aed import aed_model_def, aed_training
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.configs import post_config
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.recog_ext.aed_ctc import (
    aed_ctc_timesync_recog_recomb_auto_scale,
)
from i6_experiments.users.zeyer.experiments.exp2026_05_23_returnn import TrainStepBenchmarkJob
from i6_experiments.users.zeyer.datasets.utils.extract_seq_list import ExtractNumSeqsFromReturnnDatasetJob
from i6_experiments.users.zeyer.datasets.utils.multi_proc import multi_proc_dataset_opts, multi_proc_eval_datasets_opts
from i6_experiments.users.zeyer.model_interfaces import ModelDefWithCfg, ModelWithCheckpoint, backend_post_config_opts
from i6_experiments.users.zeyer.recog import SharedPostConfig
from i6_experiments.users.zeyer.returnn.global_startup_callback import maybe_add_global_startup_callback_to_post_config
from i6_experiments.users.zeyer.serialization_v2 import ReturnnConfigWithNewSerialization
from i6_experiments.users.zeyer.train_v4 import _returnn_get_model, _returnn_train_step, _train_hours
from i6_experiments.users.zeyer.utils.dict_update import dict_update_deep
from sisyphus import tk, gs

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
    config, rqmt = returnn_config(task, model_def, train_def, config)
    # step time of this config, run as a training job with one epoch would run it
    ref = ReturnnTrainingJob.create_returnn_config(
        config,
        log_verbosity=5,
        device="gpu",
        num_epochs=1,
        save_interval=1,
        keep_epochs=None,
        horovod_num_processes=None,
    )
    bench = TrainStepBenchmarkJob(returnn_config=ref, mode="as_is", num_steps=500)
    tk.register_output(f"{prefix}{name}/bench.json", bench.out_results)
    # number of train sequences, counted on the dataset itself, not on a MultiProcDataset around it
    data = config.config["train"]
    num_seqs = ExtractNumSeqsFromReturnnDatasetJob(
        returnn_dataset=data.get("dataset", data), returnn_dataset_ext_non_hashed={"use_cache_manager": False}
    ).out_num_seqs
    job = TrainBudgetJob(config, lr=lr, bench=bench.out_results, hours=hours, num_seqs=num_seqs, rqmt=rqmt)
    job.add_alias(f"{prefix}{name}/train")
    job.set_env("TMPDIR", gs.DEFAULT_ENVIRONMENT_SET["TMPDIR"])
    job.set_env("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    tk.register_output(f"{prefix}{name}/n_ep", job.out_n_ep)
    tk.register_output(f"{prefix}{name}/train_scores", job.out_learning_rates)
    tk.register_output(f"{prefix}{name}/train_time_hours", _train_hours(job))
    return ModelWithCheckpoint(definition=model_def, checkpoint=job.out_checkpoint)


def returnn_config(task, model_def, train_def, config):
    # the RETURNN config as Albert's aed.train_exp and train_v4.train build it
    need = ["max_seq_length_default_input", "max_seq_length_default_target", "__cpu_rqmt", "__mem_rqmt", "__gpu_mem"]
    assert not [k for k in need if k not in config], f"config needs {[k for k in need if k not in config]}"
    config = config.copy()
    data = copy.copy(task.train_dataset)
    if "__train_audio_preprocess" in config:
        data.train_audio_preprocess = config.pop("__train_audio_preprocess")
    config.pop("__num_epochs", None)
    rqmt = {"gpu": 1, "cpu": config.pop("__cpu_rqmt"), "mem": config.pop("__mem_rqmt"), "time": 80}
    rqmt["gpu_mem"] = config.pop("__gpu_mem")
    # as in train_v4: MultiProcDataset around the data, except for the dataset types which load in parallel themselves
    train, dev = data.get_train_dataset(), data.get_eval_datasets()
    if train["class"] not in {"LmDataset", "DistributeFilesDataset", "MultiProcDataset", "HuggingFaceDataset"}:
        train, dev = multi_proc_dataset_opts(train), multi_proc_eval_datasets_opts(dev)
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
    config["max_seq_length"] = {
        data.get_default_target(): config.pop("max_seq_length_default_target"),
        data.get_default_input(): config.pop("max_seq_length_default_input"),
    }
    post = dict(
        log_batch_size=True,
        cleanup_old_models=True,
        **backend_post_config_opts(config["backend"]),
        watch_memory=True,
        use_train_proc_manager=True,
        stop_for_resubmission_when_low_time_left=True,
    )
    post = dict_update_deep(post, {**post_config, "log_grad_norm": True})
    post.update({k: v for k, v in SharedPostConfig.items() if k not in config and k not in post})
    res = ReturnnConfigWithNewSerialization(config, post_config=post)
    maybe_add_global_startup_callback_to_post_config(res.config, res.post_config)
    return res, rqmt


def recog(name, model, *, task, ctc_layer=None, prefix):
    # joint AED+CTC recognition, with the CTC head of the last encoder layer unless ctc_layer is given
    return aed_ctc_timesync_recog_recomb_auto_scale(
        prefix=f"{prefix}{name}/aed+ctc",
        task=task,
        aed_ctc_model=model,
        aux_ctc_layer=ctc_layer or model.definition.config["enc_build_dict"]["num_layers"],
    )
