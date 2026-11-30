"""
Sisyphus jobs of the maze benchmark: the data (training set as HDF for RETURNN, the held-out pairs per K) and the
evaluation of a trained checkpoint (success rate per K, over loops or MDM sampling steps).
"""

from __future__ import annotations

import json
import pickle
import sys
from dataclasses import asdict
from typing import Any, Dict, Optional

from sisyphus import Job, Task, gs, tk


class FlexMazeDataJob(Job):
    """
    The data of ``train.build_data``: ``out_train_hdf`` with ``data`` (the encoded input) and ``classes`` (the
    target, same length as the input: zeros, then the target canvas), ``out_held_out`` (pickle: {K: [(subgoals,
    path)]}).
    """

    def __init__(self, *, seed: int = 0, pairs_per_k: int = 15_000, val_frac: float = 0.05, dedup_val: bool = False,
                 returnn_root: Optional[tk.Path] = None):
        self.seed = seed
        self.pairs_per_k = pairs_per_k
        self.val_frac = val_frac
        self.dedup_val = dedup_val
        self.returnn_root = returnn_root
        self.out_train_hdf = self.output_path("train.hdf")
        self.out_held_out = self.output_path("held_out.pkl")
        self.out_num_train = self.output_var("num_train")
        self.rqmt = {"cpu": 1, "mem": 4, "time": 1}

    @classmethod
    def hash(cls, kwargs):
        return super().hash({k: v for k, v in kwargs.items() if k != "returnn_root"})

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        import numpy as np

        sys.path.insert(0, (self.returnn_root or tk.Path(gs.RETURNN_ROOT)).get_path())
        from returnn.datasets.hdf import SimpleHDFWriter

        from .data import NUM_OUT, VOCAB
        from .train import TrainConfig, build_data

        cfg = TrainConfig(pairs_per_k=self.pairs_per_k, val_frac=self.val_frac, dedup_val=self.dedup_val,
                          seed=self.seed)
        _, _, (inp, tgt), val = build_data(cfg)
        classes = np.zeros_like(inp)
        classes[:, -tgt.shape[1] :] = tgt
        writer = SimpleHDFWriter(self.out_train_hdf.get_path(), dim=VOCAB, ndim=1,
                                 extra_type={"classes": (NUM_OUT, 1, "int32")})
        for i in range(0, len(inp), 1000):
            n = len(inp[i : i + 1000])
            writer.insert_batch(inp[i : i + n].astype("int32"), seq_len=[inp.shape[1]] * n,
                                seq_tag=[f"maze-{j}" for j in range(i, i + n)],
                                extra={"classes": classes[i : i + n].astype("int32")})
        writer.close()
        with open(self.out_held_out.get_path(), "wb") as f:
            pickle.dump(val, f)
        self.out_num_train.set(len(inp))


class FlexMazeEvalJob(Job):
    """
    Success rate per K on the held-out pairs (``train.evaluate``), with the EMA weights if the model has them.
    ``out_results``: json as ``results.json`` of ``train.py``.
    """

    def __init__(self, *, checkpoint, held_out: tk.Path, model_cfg: Dict[str, Any], train_cfg: Dict[str, Any],
                 name: str = "", device: str = "gpu"):
        self.checkpoint = checkpoint
        self.held_out = held_out
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.name = name
        self.device = device
        self.out_results = self.output_path("results.json")
        self.rqmt = {"cpu": 2, "mem": 8, "time": 2, "gpu": 1 if device == "gpu" else 0}

    @classmethod
    def hash(cls, kwargs):
        return super().hash({k: v for k, v in kwargs.items() if k not in ("name", "device")})

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        import time

        import torch

        from .data import KS, diameter, get_maze
        from .returnn_train import ReturnnMazeModel
        from .train import TrainConfig, default_device, evaluate, print_table

        device = default_device() if self.device == "gpu" else "cpu"
        cfg = TrainConfig(**self.train_cfg)
        grid = get_maze()
        canvas_len = diameter(grid)
        with open(self.held_out.get_path(), "rb") as f:
            val = pickle.load(f)
        model = ReturnnMazeModel(self.model_cfg, canvas_len, cfg.ema_decay)
        state = torch.load(self.checkpoint.path.get_path(), map_location="cpu")
        model.load_state_dict(state["model"])
        if cfg.ema_decay:
            model.apply_ema()
        net = model.net.to(device)
        start = time.time()
        results = {str(k): evaluate(net, grid, val[k], canvas_len, cfg, device) for k in KS}
        summary = {
            "name": self.name,
            "num_params": sum(p.numel() for p in net.parameters()),
            "epoch": state.get("epoch"),
            "step": state.get("step"),
            "eval_seconds": time.time() - start,
            "canvas_len": canvas_len,
            "model": self.model_cfg,
            "train": self.train_cfg,
            "results": results,
        }
        with open(self.out_results.get_path(), "w") as f:
            json.dump(summary, f, indent=2)
        print_table(summary)


def train_cfg_dict(cfg) -> Dict[str, Any]:
    """A ``TrainConfig`` as plain dict (tuples as lists), for job arguments."""
    return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(cfg).items()}
