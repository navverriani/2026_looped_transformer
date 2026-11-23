"""
Compare the loop of :class:`LoopedLayers` with the original LARM code, with the same weights.

Needs a clone of https://github.com/idiap/LARM, with the env var ``LARM_REPO`` pointing to it. Skipped otherwise.
"""

from __future__ import annotations
import os
import importlib.util
import pytest
import torch
from torch import nn
from returnn.config import Config, global_config_ctx
from returnn.tensor import Tensor, Dim
import returnn.frontend as rf

from looped_transformer_2026.looped_encoder import LoopedLayers

rf.select_backend_torch()


@pytest.mark.skipif(not os.environ.get("LARM_REPO"), reason="LARM_REPO not set")
def test_same_as_larm_loop():
    spec = importlib.util.spec_from_file_location("larm_models", os.environ["LARM_REPO"] + "/larm/models/models.py")
    larm_models = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(larm_models)

    torch.manual_seed(1)
    num_loops, clock_period = 5, 2
    batch_dim, time_dim = Dim(2, name="batch"), Dim(6, name="time")
    feat_dim, vocab_dim = Dim(8, name="feat"), Dim(5, name="vocab")

    class Arm(nn.Module):
        """Stands in for the LARM frontend, block stack and CTC output layer."""

        def __init__(self):
            super().__init__()
            self.d_model, self.vocab_tau = feat_dim.dimension, 1.0
            self.vocab_head = nn.Linear(feat_dim.dimension, vocab_dim.dimension)
            self.block = nn.Linear(feat_dim.dimension, feat_dim.dimension)

        # noinspection PyMethodMayBeStatic
        def encode_frontend(self, features, attn_mask):
            return features, attn_mask, None

        def block_stack(self, z, attn_mask=None, film_params=None):
            return torch.tanh(self.block(z))

    arm = Arm()
    larm = larm_models.LARM(  # the flags of scripts/main_exp/run_libri_960h_d384_full.sh
        arm,
        K=num_loops,
        alpha=0.5,
        beta=0.5,
        learn_alpha_beta=True,
        rep_feedback_mode="prev_frame",
        rep_feedback_separate_weights=True,
        clock_period=clock_period,
        depth_mode="film",
        init_with_clock_depth=True,
    )
    with torch.no_grad():  # away from the initial values
        for param in [larm.alpha, larm.beta, larm.rep_feedback_weight, *larm.depth_film.parameters()]:
            param.add_(torch.randn_like(param) * 0.3)
    larm.eval()

    class Layer(rf.Module):
        out_dim = feat_dim

        def __call__(self, x_: Tensor, *, spatial_dim: Dim) -> Tensor:
            return Tensor("y", x_.dims, x_.dtype, raw_tensor=arm.block_stack(x_.raw_tensor))

    def _feedback(x_: Tensor) -> Tensor:
        probs = torch.softmax(arm.vocab_head(x_.raw_tensor), dim=-1)
        return Tensor("feedback", x_.dims, x_.dtype, raw_tensor=probs @ larm.rep_feedback_weight)

    layers = LoopedLayers(
        [Layer()],
        num_prelude_layers=0,
        num_coda_layers=0,
        num_loops=num_loops,
        input_injection=True,
        posterior_feedback=True,
        clock_period=clock_period,
        depth_film=True,
    )
    layers.feedback = _feedback
    film1, film2 = larm.depth_film.net[0], larm.depth_film.net[2]
    with torch.no_grad():
        layers.input_injection_scale.raw_tensor.copy_(larm.beta)
        layers.feedback_scale.raw_tensor.copy_(larm.alpha)
        layers.clock_embedding.weight.raw_tensor.copy_(larm.clock_emb.weight)
        layers.depth_film.linear1.weight.raw_tensor.copy_(film1.weight.T)
        layers.depth_film.linear1.bias.raw_tensor.copy_(film1.bias)
        layers.depth_film.linear2.weight.raw_tensor.copy_(film2.weight.T)
        layers.depth_film.linear2.bias.raw_tensor.copy_(film2.bias)

    x = torch.randn(batch_dim.dimension, time_dim.dimension, feat_dim.dimension)
    for num_loops_ in [num_loops, 3, 8]:  # also other numbers of loops than in training
        with torch.no_grad(), global_config_ctx(Config({"looped_num_loops": num_loops_})):
            _, larm_logits, *_ = larm.loop(x, K=num_loops_)
            rf.init_train_step_run_ctx(train_flag=False)
            outputs = {}
            x_rf = Tensor("x", [batch_dim, time_dim, feat_dim], "float32", raw_tensor=x)
            layers(x_rf, spatial_dim=time_dim, collected_outputs=outputs)
        assert len(outputs) == len(larm_logits) == num_loops_
        for i in range(num_loops_):
            logits = arm.vocab_head(outputs[str(i)].raw_tensor)
            assert torch.allclose(logits, larm_logits[i], atol=1e-5), (num_loops_, i)
