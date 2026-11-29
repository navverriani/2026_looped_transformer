"""
Taha: the FlexMDM maze benchmark (``looped_transformer_2026.flexmaze``) as Sisyphus graph with RETURNN training.

    python ./sis manager recipe/looped_transformer_2026/sis_recipe/flexmaze_taha.py

Groups of ``flexmaze.train.GROUPS``: "final" (A, looped with self-conditioning and random loops, MDM; seeds 0-2,
clean held-out pairs) and "long" (40k steps). Results: ``output/<prefix>/<name>/results.json``.
"""

from __future__ import annotations

from i6_experiments.users.zeyer.utils.sis_setup import get_setup_prefix_for_module

from looped_transformer_2026.flexmaze.sis import train_exp
from looped_transformer_2026.flexmaze.train import EXPERIMENTS, GROUPS


def py():
    prefix = get_setup_prefix_for_module(__name__)
    for name in GROUPS["final"] + GROUPS["long"]:
        model_cfg, cfg = EXPERIMENTS[name]
        train_exp(name, model_cfg, cfg, prefix=f"{prefix}/", time_rqmt=16 if cfg.steps > 20_000 else 8)
