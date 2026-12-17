from __future__ import annotations

import collections
import copy
import glob
import json
import os
import re
import shutil

from i6_core.returnn.training import ReturnnTrainingJob

profile = {
    "exit_after_profile": False,
    "once": True,
    "ranks": "all",
    "profile_memory": False,
    "record_shapes": False,
    "with_stack": False,
    "with_flops": False,
    "schedule": {"skip_first": 300, "wait": 1, "warmup": 2, "active": 5, "repeat": 1},
}


class EpochTimeJob(ReturnnTrainingJob):
    def __init__(self, returnn_config, *, rqmt, num_processes=None, min_computing=0.95, log_verbosity=5):
        returnn_config = copy.deepcopy(returnn_config)
        returnn_config.config["torch_profile"] = profile
        super().__init__(
            returnn_config,
            log_verbosity=log_verbosity,
            num_epochs=2,
            horovod_num_processes=num_processes,
            distributed_launch_cmd="torchrun",
        )
        self.rqmt = dict(rqmt)
        self.min_computing = min_computing
        self.out_minutes = self.output_var("minutes")
        self.out_profile = self.output_path("profile", directory=True)

    @classmethod
    def hash(cls, kwargs):
        keys = ("returnn_config", "num_processes")
        return super(ReturnnTrainingJob, cls).hash({k: kwargs.get(k) for k in keys})

    def run(self):
        one_thread(self)
        super().run()
        models = self.out_model_dir.get_path()
        start, end = (os.path.getmtime(f"{models}/epoch.{i:03d}.pt") for i in (1, 2))
        for f in glob.glob(f"{models}/epoch.*"):
            os.remove(f)
        out = self.out_profile.get_path()
        lines = []
        for f in sorted(glob.glob("torch_profile*.json")):
            shutil.copy(f, out)
            lines += [f"== {f}"] + profile_summary(f)
        with open(f"{out}/summary.txt", "w") as s:
            s.write("\n".join(lines or ["no torch_profile*.json written"]) + "\n")
        print("\n".join(lines))
        log = "".join(open(f).read() for f in sorted(glob.glob("returnn*.log")))
        computing = [float(p) / 100 for p in re.findall(r"Epoch 2: Trained .*?\(([\d.]+)% computing time", log)]
        assert computing, "no epoch 2 summary in the RETURNN logs"
        assert min(computing) >= self.min_computing, f"epoch 2 computing time {min(computing):.1%}, data loading bound"
        self.out_minutes.set((end - start) / 60)


def profile_summary(filename, top=6):
    events = [e for e in json.load(open(filename))["traceEvents"] if e.get("ph") == "X"]
    steps = sorted((e["ts"], e["ts"] + e["dur"]) for e in events if e["name"].startswith("ProfilerStep#"))
    kernels = sorted((e["ts"], e["ts"] + e["dur"]) for e in events if e.get("cat") == "kernel")
    lines = []
    for a, b in steps + ([(steps[0][0], steps[-1][1])] if steps else []):
        busy, end = 0.0, a
        for s, e in kernels:
            s, e = max(s, end), min(e, b)
            if e > s:
                busy, end = busy + e - s, e
        lines.append(f"{'step' if (a, b) in steps else 'all '} {(b - a) / 1e3:8.1f} ms, GPU busy {busy / (b - a):6.1%}")
    for cat in ("kernel", "cpu_op"):
        total = collections.Counter()
        for e in events:
            if e.get("cat") == cat:
                total[e["name"][:80]] += e["dur"] / 1e3
        lines += [f"top {cat} (ms over all steps):"] + [f"  {v:9.1f}  {k}" for k, v in total.most_common(top)]
    return lines


def one_thread(job):
    job.rqmt = {**job.rqmt, "cpu": 1}
