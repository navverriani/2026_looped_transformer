"""
Tests for the looped encoder, on CPU with tiny dims. Needs RETURNN and the recipe dir in PYTHONPATH.
"""

from __future__ import annotations
import torch
import torch._dynamo
from returnn.config import Config, global_config_ctx
from returnn.tensor import Tensor, Dim
import returnn.frontend as rf
from returnn.frontend.encoder.conformer import ConformerConvSubsample, ConformerEncoderLayer

from looped_transformer_2026.looped_encoder import LoopedConformerEncoder
from looped_transformer_2026.rope_attention import PartialRotaryPosSelfAttention

rf.select_backend_torch()
torch._dynamo.config.suppress_errors = True  # RoPE kernel: fall back to eager without a C++ compiler
batch_dim = Dim(2, name="batch")


def enc_build_dict(**opts):
    return rf.build_dict(
        LoopedConformerEncoder,
        input_layer=rf.build_dict(
            ConformerConvSubsample,
            out_dims=[4, 4, 4],
            filter_sizes=[(3, 3), (3, 3), (3, 3)],
            pool_sizes=[(1, 2)],
            strides=[(1, 1), (3, 1), (2, 1)],
        ),
        out_dim=32,
        encoder_layer=rf.build_dict(
            ConformerEncoderLayer, self_att=rf.build_dict(PartialRotaryPosSelfAttention), num_heads=2
        ),
        dropout=0.0,
        att_dropout=0.0,
        input_dropout=0.0,
        **opts,
    )


def seq_lens_dim(name: str, seq_lens) -> Dim:
    return Dim(Tensor(name, [batch_dim], dtype="int32", raw_tensor=torch.tensor(seq_lens, dtype=torch.int32)))


def _num_params(module: rf.Module) -> int:
    return sum(p.num_elements() for p in module.parameters())


def _features(in_dim: Dim):
    time_dim = seq_lens_dim("time", [60, 43])
    return rf.random_normal([batch_dim, time_dim, in_dim]), time_dim


def test_looped_encoder():
    in_dim = Dim(8, name="in")
    opts = dict(num_prelude_layers=1, num_shared_layers=2, num_coda_layers=1)
    opts.update(input_injection=True, clock_period=2, depth_film=True)
    enc = rf.build_from_dict(enc_build_dict(num_loops=3, **opts), in_dim)
    enc_more_loops = rf.build_from_dict(enc_build_dict(num_loops=6, **opts), in_dim)
    assert _num_params(enc_more_loops) == _num_params(enc)  # loops add no params

    x, time_dim = _features(in_dim)
    with global_config_ctx(Config()):
        rf.init_train_step_run_ctx(train_flag=False)
        collected = {}
        y, out_time_dim = enc(x, in_spatial_dim=time_dim, collected_outputs=collected)
        assert y.dims_set == {batch_dim, out_time_dim, enc.out_dim}
        assert len(enc.layers) == 1 + 2 * 3 + 1 and sorted(collected, key=int) == [str(i) for i in range(8)]
        assert torch.equal(collected["7"].raw_tensor, y.raw_tensor)
        y_ = enc(x, in_spatial_dim=time_dim)[0]
        assert torch.allclose(y.raw_tensor, y_.raw_tensor, atol=1e-5)

    # More loops in recog via config.
    with global_config_ctx(Config({"looped_num_loops": 5})):
        collected = {}
        y5, _ = enc(x, in_spatial_dim=time_dim, collected_outputs=collected)
        assert len(enc.layers) == len(collected) == 1 + 2 * 5 + 1
        assert not torch.allclose(y5.raw_tensor, y.raw_tensor, atol=1e-5)


def test_looped_encoder_train_random_num_loops():
    in_dim = Dim(8, name="in")
    enc = rf.build_from_dict(
        enc_build_dict(num_shared_layers=1, num_loops=3, num_loops_train_mean=2, num_loops_backprop=2), in_dim
    )
    x, time_dim = _features(in_dim)
    with global_config_ctx(Config()):
        rf.init_train_step_run_ctx(train_flag=True)
        num_loops = []
        for _ in range(300):
            num_loops_no_grad, num_loops_with_grad = enc.layers.get_num_loops()
            assert num_loops_with_grad == min(2, num_loops_no_grad + num_loops_with_grad)
            num_loops.append(num_loops_no_grad + num_loops_with_grad)
        assert min(num_loops) == 1 and 2.5 < sum(num_loops) / len(num_loops) < 3.5  # mean is 2 + 1
        enc(x, in_spatial_dim=time_dim)
        assert len(enc.layers) >= 1
        rf.init_train_step_run_ctx(train_flag=False)
        enc(x, in_spatial_dim=time_dim)
        assert len(enc.layers) == 3


def test_looped_encoder_backprop_last_loops():
    # Without input injection, the prelude only gets gradients through the first loop.
    in_dim = Dim(8, name="in")
    for num_loops_backprop, prelude_has_grad in [(None, True), (3, True), (2, False)]:
        enc = rf.build_from_dict(
            enc_build_dict(
                num_prelude_layers=1, num_shared_layers=1, num_loops=3, num_loops_backprop=num_loops_backprop
            ),
            in_dim,
        )
        x, time_dim = _features(in_dim)
        with global_config_ctx(Config()):
            rf.init_train_step_run_ctx(train_flag=True)
            y, _ = enc(x, in_spatial_dim=time_dim)
        y.raw_tensor.sum().backward()
        prelude_grads = [p.raw_tensor.grad for p in enc.layers.prelude.parameters()]
        shared_grads = [p.raw_tensor.grad for p in enc.layers.shared.parameters()]
        assert any(g is not None and g.abs().sum() > 0 for g in shared_grads)
        assert any(g is not None and g.abs().sum() > 0 for g in prelude_grads) == prelude_has_grad


def test_depth_film_initially_identity():
    from looped_transformer_2026.looped_encoder import DepthFiLM

    feat_dim = Dim(5, name="feat")
    x = rf.random_normal([batch_dim, feat_dim])
    y = DepthFiLM(feat_dim)(x, depth=0.5)
    assert torch.allclose(y.copy_compatible_to_dims_raw(x.dims), x.raw_tensor)
