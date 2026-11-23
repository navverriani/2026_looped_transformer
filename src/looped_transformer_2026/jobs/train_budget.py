from __future__ import annotations

import json

from i6_core.returnn.training import ReturnnTrainingJob, PtCheckpoint
from i6_core.util import instanciate_delayed


class TrainBudgetJob(ReturnnTrainingJob):
    # RETURNN training with as many epochs as fit into the hours, from the step time measured in bench
    def __init__(self, returnn_config, *, lr, bench, hours, num_seqs, rqmt, log_verbosity=5):
        # lr(n_ep) gives the LR schedule settings for n_ep epochs, the ones in returnn_config get replaced
        super().__init__(returnn_config, log_verbosity=log_verbosity)
        self.lr = lr
        self.bench = bench
        self.hours = hours
        self.num_seqs = num_seqs
        self.rqmt = dict(rqmt)
        self.out_checkpoint = PtCheckpoint(self.output_path("models/final.pt"))
        self.out_n_ep = self.output_var("n_ep")

    @classmethod
    def hash(cls, kwargs):
        keys = ("returnn_config", "bench", "hours", "num_seqs")
        return super(ReturnnTrainingJob, cls).hash({k: kwargs[k] for k in keys})

    def n_ep(self):
        # as many epochs of the num_seqs train sequences as fit into the hours of training
        res = json.load(open(self.bench.get_path()))
        steps = instanciate_delayed(self.num_seqs) / res["mean_num_seqs"]
        return int(self.hours * 3600 / (res["median_sec_per_step"] * steps))

    def create_files(self):
        n_ep = self.n_ep()
        self.returnn_config.config.update(self.lr(n_ep))
        self.returnn_config.config.pop("__num_epochs", None)
        self.returnn_config.post_config["num_epochs"] = n_ep
        super().create_files()

    def run(self):
        super().run()
        n_ep = self.n_ep()
        self._relink(f"{self.out_model_dir.get_path()}/epoch.{n_ep:03d}.pt", self.out_checkpoint.path.get_path())
        self.out_n_ep.set(n_ep)

    def info(self):
        ep = self._max_available_epoch()
        return None if ep is None else f"ep {ep}"

    def completed_fraction(self):
        return None
