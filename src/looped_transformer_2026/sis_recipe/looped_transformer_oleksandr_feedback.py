"""
What happens between the passes of the loop, on one H100 with 25h per model.

All on David's two loops with self-conditioning and prelude injection (looped_transformer_david.py, his best model),
with his training and recog, so the results go next to his. What to run and why: experiment_notes/oleksandr_feedback.md.
"""

from __future__ import annotations

from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.recog_ext.aed_ctc import model_recog_ctc_greedy
from i6_experiments.users.zeyer.recog import recog_model
from i6_experiments.users.zeyer.utils.sis_setup import get_setup_prefix_for_module
from sisyphus import tk

from looped_transformer_2026.configs import config_aed_packed_muon, enc_loop_conformer
from looped_transformer_2026.encoder import loop_ctc_layers
from looped_transformer_2026.sis_recipe.looped_transformer_david import train_loop
from looped_transformer_2026.sis_recipe.looped_transformer_oleksandr import librispeech_task_and_lr

base_name = "loopconformer-4-4x3-4x3-4-selfcond-inj"
base = {
    **enc_loop_conformer,
    "groups": [(4, 1), (4, 3), (4, 3), (4, 1)],
    "feedback": "every_pass",
    "injection": True,
}
# in the order of priority
variants = {
    "distill": {"pass_distill": 1.0},
    "noisesample03": {"feedback_noise": "sample", "feedback_noise_start": 0.3},
    "rectified": {"rectified": True},
    "commit": {"feedback_commit": True},
    "noisemask": {"feedback_noise": "mask"},
    "noisesample": {"feedback_noise": "sample"},
}


def py():
    prefix = get_setup_prefix_for_module(__name__)
    task, lr = librispeech_task_and_lr()
    hours = 25
    opts = dict(task=task, config=config_aed_packed_muon, lr=lr, hours=hours, budget=f"{hours}h")
    # the same job as in looped_transformer_david.py, not trained again in his setup
    train_loop(base_name, base, loop_ctc_layers(base["groups"]), prefix=f"{prefix}/aed/", **opts)
    feedback_experiments(prefix=f"{prefix}/aed/", **opts)


def feedback_experiments(*, prefix, budget, task, **opts):
    ctc = loop_ctc_layers(base["groups"])
    for suffix, enc_opts in variants.items():
        name = f"{base_name}-{suffix}"
        model = train_loop(name, {**base, **enc_opts}, ctc, task=task, prefix=prefix, budget=budget, **opts)
        if "feedback_noise" in enc_opts:
            config = {"aux_loss_layers": [ctc[-1]], "looped_feedback_noise": True}
            res = recog_model(task, model, model_recog_ctc_greedy, config=config)
            tk.register_output(f"{prefix}{name}-D1024-spm10k-aedctc-{budget}/ctc-greedy-noise-res.txt", res.output)
