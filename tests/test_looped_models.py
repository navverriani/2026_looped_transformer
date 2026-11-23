"""
Tests for the looped AED and CTC models with the baseline training code, on CPU with tiny dims.

Needs RETURNN and the recipe dir (with i6_experiments, i6_core, looped_transformer_2026) in PYTHONPATH.
"""

from __future__ import annotations
import pytest
import torch
from returnn.config import Config, global_config_ctx
from returnn.tensor import Dim
import returnn.frontend as rf
from returnn.frontend.decoder.transformer import TransformerDecoder

from test_looped_encoder import enc_build_dict, seq_lens_dim, batch_dim

target_dim = Dim(10, name="vocab")


def _train_steps(model: rf.Module, train_def, *, num_steps: int):
    """:return: set of the loss names of each step. Checks the gradients of the loop parts."""
    time_dim = seq_lens_dim("time", [16000, 12000])
    audio = rf.random_normal([batch_dim, time_dim])
    targets_dim = seq_lens_dim("targets", [5, 3])
    targets = rf.random_uniform([batch_dim, targets_dim], sparse_dim=target_dim, dtype="int32")
    layers = model.encoder.layers
    losses_seen = set()
    for _ in range(num_steps):
        rf.init_train_step_run_ctx(train_flag=True)
        train_def(model=model, data=audio, data_spatial_dim=time_dim, targets=targets, targets_spatial_dim=targets_dim)
        losses = rf.get_run_ctx().losses
        losses_seen.add(tuple(sorted(losses)))
        total = sum(loss.get_summed_loss().raw_tensor for loss in losses.values() if not loss.as_error)
        for p in model.parameters():
            p.raw_tensor.grad = None
        total.backward()
        assert torch.isfinite(total)
        if layers.num_loops_train_mean is None:  # else there might be only one loop
            assert model.feedback_proj.weight.raw_tensor.grad.abs().sum() > 0
            assert layers.input_injection_scale.raw_tensor.grad.abs() > 0
            if layers.posterior_feedback == "larm":
                assert layers.feedback_scale.raw_tensor.grad.abs() > 0
    return losses_seen


def _check_feedback_proj(model: rf.Module, ctc_output_layer: rf.Linear):
    num_params = sum(p.num_elements() for p in model.parameters())
    num_params_named = sum(p.num_elements() for _, p in model.named_parameters())
    assert num_params == num_params_named  # the feedback does not register anything twice
    if model.encoder.layers.posterior_feedback == "larm":
        # The feedback projection starts as the transposed CTC output layer.
        assert model.feedback_proj.bias is None
        assert torch.equal(model.feedback_proj.weight.raw_tensor, ctc_output_layer.weight.raw_tensor.T)
    else:
        assert model.feedback_proj.bias is not None


# 2 shared layers, 3 loops, no coda: 6 unrolled layers, loop ends are 2, 4, 6.
@pytest.mark.parametrize(
    "posterior_feedback,loop_opts,aux_loss_layers",
    [
        # The last one is the final output. The model uses its CTC output layer for the recog and the feedback.
        ("larm", {"depth_film": True}, [2, 4, 6]),
        ("self_cond", {}, [2, 4, 6]),
        # Random number of loops: only the first loop end and the final output always exist.
        ("larm", {"num_loops_train_mean": 1.5, "num_loops_backprop": 2}, [2, 6]),
    ],
)
def test_looped_aed_model_training(posterior_feedback, loop_opts, aux_loss_layers):
    from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.aed import Model, aed_training
    from looped_transformer_2026.looped_aed_model import attach_posterior_feedback_to_aed_model

    config = Config({"aux_loss_layers": aux_loss_layers})
    with global_config_ctx(config):
        model = Model(
            enc_build_dict=enc_build_dict(
                num_shared_layers=2,
                num_loops=3,
                input_injection=True,
                posterior_feedback=posterior_feedback,
                **loop_opts,
            ),
            dec_build_dict=rf.build_dict(TransformerDecoder, num_layers=1, model_dim=32, dropout=0.0, att_dropout=0.0),
            target_dim=target_dim,
            blank_idx=10,
            bos_idx=0,
            eos_idx=0,
            enc_aux_logits=aux_loss_layers,
            enc_aux_logits_share_weights=True,
        )
        attach_posterior_feedback_to_aed_model(model)
        assert model.enc_aux_logits_2 is model.enc_aux_logits_6
        _check_feedback_proj(model, model.enc_aux_logits_6)
        losses_seen = _train_steps(model, aed_training, num_steps=3)
        assert losses_seen == {tuple(sorted(["ce", "fer"] + [f"ctc_{i}" for i in aux_loss_layers]))}

    # The baseline CTC recog works with any number of loops: the final output keeps its key.
    time_dim = seq_lens_dim("time", [16000, 12000])
    audio = rf.random_normal([batch_dim, time_dim])
    log_probs = {}
    for num_loops in [2, 3, 5]:
        with global_config_ctx(Config({"aux_loss_layers": aux_loss_layers, "looped_num_loops": num_loops})):
            rf.init_train_step_run_ctx(train_flag=False)
            log_probs_, _, enc_spatial_dim = model.encode_and_get_ctc_log_probs(audio, in_spatial_dim=time_dim)
            log_probs[num_loops] = log_probs_.copy_compatible_to_dims_raw(
                [batch_dim, enc_spatial_dim, model.wb_target_dim]
            )
            assert torch.isfinite(log_probs[num_loops]).all()
    assert not torch.allclose(log_probs[2], log_probs[3], atol=1e-4)
    assert not torch.allclose(log_probs[3], log_probs[5], atol=1e-4)


@pytest.mark.parametrize(
    "posterior_feedback,loop_opts,aux_loss_layers",
    [
        ("larm", {"depth_film": True}, [2, 4]),
        ("self_cond", {}, [2, 4]),
        ("larm", {"num_loops_train_mean": 1.5, "num_loops_backprop": 2}, [2]),
    ],
)
def test_looped_ctc_model_training(posterior_feedback, loop_opts, aux_loss_layers):
    from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.ctc import ctc_training
    from looped_transformer_2026.looped_ctc_model import LoopedCtcModel

    config = Config(
        {
            "aux_loss_layers": aux_loss_layers,
            "enc_aux_logits_share_weights": True,
            "aux_attention_decoder": {"num_layers": 1, "model_dim": 32, "dropout": 0.0, "att_dropout": 0.0},
        }
    )
    with global_config_ctx(config):
        model = LoopedCtcModel(
            Dim(80, name="logmel"),
            enc_build_dict=enc_build_dict(
                num_shared_layers=2,
                num_loops=3,
                input_injection=True,
                posterior_feedback=posterior_feedback,
                **loop_opts,
            ),
            target_dim=target_dim,
            blank_idx=10,
            bos_idx=0,
            eos_idx=0,
            enc_aux_logits=aux_loss_layers,
            enc_aux_logits_share_weights=True,
        )
        assert model.enc_aux_logits_2 is model.enc_logits
        _check_feedback_proj(model, model.enc_logits)
        losses_seen = _train_steps(model, ctc_training, num_steps=3)
        assert losses_seen == {tuple(sorted(["aed_ce", "aed_fer", "ctc"] + [f"ctc_{i}" for i in aux_loss_layers]))}
