"""
Test for the looped CTC model with the baseline training code, on CPU with tiny dims.

Needs RETURNN and the recipe dir (with i6_experiments, i6_core, looped_transformer_2026) in PYTHONPATH.
"""

from __future__ import annotations
import torch
from returnn.config import Config, global_config_ctx
from returnn.tensor import Dim
import returnn.frontend as rf

from test_looped_encoder import enc_build_dict, seq_lens_dim, batch_dim


def test_looped_ctc_model_training():
    from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.ctc import ctc_training
    from looped_transformer_2026.looped_ctc_model import LoopedCtcModel

    target_dim = Dim(10, name="vocab")
    aux_loss_layers = [2, 4, 6]  # the loop ends, for up to 3 loops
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
                num_loops_train_mean=1.5,
                input_injection=True,
                posterior_feedback=True,
                depth_film=True,
            ),
            target_dim=target_dim,
            blank_idx=10,
            bos_idx=0,
            eos_idx=0,
            enc_aux_logits=aux_loss_layers,
            enc_aux_logits_share_weights=True,
        )
        assert model.enc_aux_logits_2 is model.enc_logits
        num_params = sum(p.num_elements() for p in model.parameters())
        num_params_named = sum(p.num_elements() for _, p in model.named_parameters())
        assert num_params == num_params_named  # the feedback does not register anything twice
        # The feedback projection starts as the transposed CTC output layer.
        assert torch.equal(model.feedback_proj.weight.raw_tensor, model.enc_logits.weight.raw_tensor.T)

        time_dim = seq_lens_dim("time", [16000, 12000])
        audio = rf.random_normal([batch_dim, time_dim])
        targets_dim = seq_lens_dim("targets", [5, 3])
        targets = rf.random_uniform([batch_dim, targets_dim], sparse_dim=target_dim, dtype="int32")

        losses_seen = set()
        for _ in range(12):
            rf.init_train_step_run_ctx(train_flag=True)
            ctc_training(
                model=model, data=audio, data_spatial_dim=time_dim, targets=targets, targets_spatial_dim=targets_dim
            )
            losses = rf.get_run_ctx().losses
            losses_seen.add(tuple(sorted(losses)))
            total = sum(loss.get_summed_loss().raw_tensor for loss in losses.values() if not loss.as_error)
            for p in model.parameters():
                p.raw_tensor.grad = None
            total.backward()
            assert torch.isfinite(total)
            assert model.encoder.layers.depth_film.linear2.bias.raw_tensor.grad.abs().sum() > 0
            if len(model.encoder.layers) > 2:  # more than one loop
                assert model.feedback_proj.weight.raw_tensor.grad.abs().sum() > 0
                assert model.encoder.layers.feedback_scale.raw_tensor.grad.abs() > 0
                assert model.encoder.layers.input_injection_scale.raw_tensor.grad.abs() > 0
        # E.g. 2 loops: 4 unrolled layers, so no loss on layer 6.
        assert losses_seen <= {
            ("aed_ce", "aed_fer", "ctc", "ctc_2"),
            ("aed_ce", "aed_fer", "ctc", "ctc_2", "ctc_4"),
            ("aed_ce", "aed_fer", "ctc", "ctc_2", "ctc_4", "ctc_6"),
        }
        assert len(losses_seen) >= 2
