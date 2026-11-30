"""
The baseline and the looped experiments (looped_transformer_oleksandr.py) on EPFL Kuma, one L40S (46 GB) per training.

The course account cannot use the H100 nodes. Against the single H100 setup (``config_aed_packed_muon``):

- Half the batch, because of half the GPU memory. So twice the updates per epoch.
- More hours, because the GPU is slower. See ``hours``.
"""

from __future__ import annotations

from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.ctc import _batch_size_factor
from i6_experiments.users.zeyer.utils.dict_update import dict_update_deep
from i6_experiments.users.zeyer.utils.sis_setup import get_setup_prefix_for_module

from .aed_base import ctc_recog
from .looped_transformer_oleksandr import experiments, librispeech_task_and_lr
from ..configs import config_aed_packed_muon, model_aed_dec6, enc_conformer_l16
from ..train import train, recog

# config_aed_packed_muon with half the batch: half the frames, labels and seqs per batch.
config_aed_packed_muon_l40s = dict_update_deep(
    config_aed_packed_muon,
    {
        "packed_batch_size": {"data": 8_320 * 6 * _batch_size_factor, "classes": 2_176},
        "max_seqs": 64,
        "torch_cuda_graph.batch_size_bound": 64,
    },
)

# Estimate for 25h on a H100: the L40S is taken as 2.2 times slower. Not measured.
hours = 55


def py():
    prefix = get_setup_prefix_for_module(__name__)
    task, lr = librispeech_task_and_lr()
    tag = f"l40s-{hours}h"

    # WER on dev-other, greedy CTC of the last layer, last epoch (2026-11-30). More in experiment_notes/oleksandr.md.
    # conformer-L16 (baseline):  4.89 (81 epochs)
    # loop-P2-S4x3-C2:           5.02 (88 epochs)
    # ... -inj:                  5.08 (88 epochs)
    # ... -selfcond:             5.01 (85 epochs)
    # ... -larm:                 4.91 (84 epochs)
    # ... -larm-rndLoops:        6.02 (38 epochs, no CUDA graph). With 1 to 6 loops in recog:
    #                            7.13, 6.07, 6.02, 6.03, 6.03, 6.06
    name = f"conformer-L16-D1024-spm10k-aedctc-{tag}"
    model_config = {**model_aed_dec6, "enc_build_dict": enc_conformer_l16}
    model = train(
        name, model_config, config_aed_packed_muon_l40s, lr=lr, task=task, hours=hours, prefix=f"{prefix}/aed/"
    )
    recog(name, model, task=task, prefix=f"{prefix}/aed/")
    ctc_recog(model, name=name, task=task, prefix=prefix)

    experiments(config=config_aed_packed_muon_l40s, hours=hours, tag=tag, task=task, lr=lr, prefix=prefix)
