"""
Sisyphus graph of the maze benchmark: data job, RETURNN training (PyTorch backend), evaluation job, for the
experiments of ``train.EXPERIMENTS``. Used by ``sis_recipe/flexmaze_taha.py``.
"""

from __future__ import annotations

import functools
from typing import Dict, Tuple

from i6_core.returnn.training import ReturnnTrainingJob
from i6_experiments.users.zeyer.serialization_v2 import ReturnnConfigWithNewSerialization
from sisyphus import tk

from . import returnn_train
from .data import KS, MAX_SUBGOALS, NUM_OUT, VOCAB, diameter, get_maze
from .jobs import FlexMazeDataJob, FlexMazeEvalJob, train_cfg_dict
from .model import SeqModelConfig
from .train import TrainConfig

_data_jobs: Dict[Tuple, FlexMazeDataJob] = {}


@functools.lru_cache()
def canvas_len() -> int:
    return diameter(get_maze())


def data_job(cfg: TrainConfig) -> FlexMazeDataJob:
    key = (cfg.seed, cfg.pairs_per_k, cfg.val_frac, cfg.dedup_val)
    if key not in _data_jobs:
        _data_jobs[key] = FlexMazeDataJob(seed=cfg.seed, pairs_per_k=cfg.pairs_per_k, val_frac=cfg.val_frac,
                                          dedup_val=cfg.dedup_val)
    return _data_jobs[key]


def num_epochs(cfg: TrainConfig) -> int:
    """Full passes over the training data for about ``cfg.steps`` steps (the size before dedup, at most 0.5% more)."""
    num_train = len(KS) * (cfg.pairs_per_k - int(round(cfg.val_frac * cfg.pairs_per_k)))
    return max(1, round(cfg.steps * cfg.batch_size / num_train))


def returnn_config(model_cfg: SeqModelConfig, cfg: TrainConfig, data: FlexMazeDataJob) -> ReturnnConfigWithNewSerialization:
    seq_len = MAX_SUBGOALS + 1 + canvas_len()
    n_ep = num_epochs(cfg)
    config = dict(
        backend="torch",
        behavior_version=24,
        default_input="data",
        target="classes",
        extern_data={
            "data": {"dim": VOCAB, "sparse": True, "dtype": "int32"},
            "classes": {"dim": NUM_OUT, "sparse": True, "dtype": "int32"},
        },
        train={"class": "HDFDataset", "files": [data.out_train_hdf], "seq_ordering": "random",
               "use_cache_manager": False},
        # all sequences have the same length: exactly batch_size sequences per step
        batch_size=cfg.batch_size * seq_len,
        max_seqs=cfg.batch_size,
        get_model=functools.partial(returnn_train.get_model, model_cfg=model_cfg.to_dict(),
                                    canvas_len=canvas_len(), ema_decay=cfg.ema_decay),
        train_step=functools.partial(
            returnn_train.train_step, mode=cfg.mode, aux_weight=cfg.aux_weight,
            min_train_loops=cfg.min_train_loops, max_train_loops=cfg.max_train_loops,
            num_backprop=cfg.num_backprop, mdm_t_min=cfg.mdm_t_min, seed=cfg.seed,
        ),
        optimizer={"class": "adamw", "weight_decay": cfg.weight_decay,
                   "weight_decay_custom_include_check": returnn_train.weight_decay_all},
        learning_rate=cfg.lr,
        dynamic_learning_rate=functools.partial(
            returnn_train.dynamic_learning_rate, warmup_steps=cfg.warmup_steps,
            warmup_frac=cfg.warmup_steps / cfg.steps, num_epochs=n_ep,
        ),
        gradient_clip_global_norm=cfg.grad_clip,
        random_seed=cfg.seed,
    )
    post_config = dict(log_batch_size=True, cleanup_old_models=True, torch_log_memory_usage=False)
    return ReturnnConfigWithNewSerialization(config, post_config=post_config)


def train_exp(name: str, model_cfg: SeqModelConfig, cfg: TrainConfig, *, prefix: str, time_rqmt: float = 8,
              device: str = "gpu") -> FlexMazeEvalJob:
    """Training and evaluation of one experiment; registers ``<prefix><name>/results.json``."""
    data = data_job(cfg)
    n_ep = num_epochs(cfg)
    train = ReturnnTrainingJob(returnn_config(model_cfg, cfg, data), num_epochs=n_ep, keep_epochs=[n_ep],
                               log_verbosity=5, device=device, time_rqmt=time_rqmt, mem_rqmt=8, cpu_rqmt=2)
    train.add_alias(f"{prefix}{name}/train")
    tk.register_output(f"{prefix}{name}/learning_rates", train.out_learning_rates)
    ev = FlexMazeEvalJob(checkpoint=train.out_checkpoints[n_ep], held_out=data.out_held_out,
                         model_cfg=model_cfg.to_dict(), train_cfg=train_cfg_dict(cfg), name=name, device=device)
    ev.add_alias(f"{prefix}{name}/eval")
    tk.register_output(f"{prefix}{name}/results.json", ev.out_results)
    return ev
