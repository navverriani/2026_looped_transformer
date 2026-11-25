from __future__ import annotations

import glob
import os

from i6_core.returnn.training import ReturnnTrainingJob


class EpochTimeJob(ReturnnTrainingJob):
    # RETURNN training of two epochs, to time the second one together with its evaluation and checkpoint
    def __init__(self, returnn_config, *, rqmt, num_processes=None, log_verbosity=5):
        super().__init__(
            returnn_config,
            log_verbosity=log_verbosity,
            num_epochs=2,
            horovod_num_processes=num_processes,
            distributed_launch_cmd="torchrun",
        )
        self.rqmt = dict(rqmt)
        self.out_minutes = self.output_var("minutes")

    @classmethod
    def hash(cls, kwargs):
        keys = ("returnn_config", "num_processes")
        return super(ReturnnTrainingJob, cls).hash({k: kwargs.get(k) for k in keys})

    def run(self):
        super().run()
        models = self.out_model_dir.get_path()
        # one checkpoint is written at the end of each epoch, so the time between the two is one whole epoch
        start, end = (os.path.getmtime(f"{models}/epoch.{i:03d}.pt") for i in (1, 2))
        self.out_minutes.set((end - start) / 60)
        # the checkpoints of these two epochs are not used by anything
        for f in glob.glob(f"{models}/epoch.*"):
            os.remove(f)
