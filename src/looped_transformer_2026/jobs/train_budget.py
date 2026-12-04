from __future__ import annotations

from i6_core.returnn.training import ReturnnTrainingJob, PtCheckpoint

from looped_transformer_2026.jobs.epoch_time import one_thread


class TrainBudgetJob(ReturnnTrainingJob):
    # RETURNN training with as many epochs as fit into the hours, from the measured minutes of one epoch
    def __init__(self, returnn_config, *, lr, minutes, hours, rqmt, num_processes=None, log_verbosity=5):
        # lr(n_ep) gives the LR schedule settings for n_ep epochs, the ones in returnn_config get replaced
        super().__init__(
            returnn_config,
            log_verbosity=log_verbosity,
            horovod_num_processes=num_processes,
            distributed_launch_cmd="torchrun",
        )
        self.lr = lr
        self.minutes = minutes
        self.hours = hours
        self.rqmt = dict(rqmt)
        self.out_checkpoint = PtCheckpoint(self.output_path("models/final.pt"))
        self.out_n_ep = self.output_var("n_ep")

    @classmethod
    def hash(cls, kwargs):
        keys = ("returnn_config", "minutes", "hours")
        return super(ReturnnTrainingJob, cls).hash({k: kwargs[k] for k in keys})

    def n_ep(self):
        return int(self.hours * 60 / self.minutes.get())

    def create_files(self):
        n_ep = self.n_ep()
        self.returnn_config.config.update(self.lr(n_ep))
        self.returnn_config.config.pop("__num_epochs", None)
        self.returnn_config.post_config["num_epochs"] = n_ep
        super().create_files()

    def run(self):
        one_thread(self)
        super().run()
        n_ep = self.n_ep()
        self._relink(f"{self.out_model_dir.get_path()}/epoch.{n_ep:03d}.pt", self.out_checkpoint.path.get_path())
        self.out_n_ep.set(n_ep)

    def info(self):
        ep = self._max_available_epoch()
        return None if ep is None else f"ep {ep}"

    def completed_fraction(self):
        return None
