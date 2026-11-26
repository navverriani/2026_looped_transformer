"""Tests for the encoder with looped groups, on CPU with tiny sizes. Needs RETURNN and the recipe dir in PYTHONPATH."""

from __future__ import annotations

import torch
import returnn.frontend as rf
from returnn.config import Config, global_config_ctx
from returnn.tensor import Dim
from returnn.frontend.decoder.transformer import FeedForwardGated, TransformerDecoder
from returnn.frontend.encoder.conformer import ConformerConvSubsample, ConformerEncoder, ConformerEncoderLayer
from returnn.frontend.encoder.transformer import TransformerEncoderLayer

from looped_transformer_2026.encoder import FinalNormEncoder, LoopEncoder
from test_looped_encoder import seq_lens_dim, batch_dim

vocab = Dim(10, name="vocab")
norm = rf.build_dict(rf.RMSNorm)
conformer = rf.build_dict(ConformerEncoderLayer, num_heads=2)
trafo = rf.build_dict(
    TransformerEncoderLayer,
    ff=rf.build_dict(FeedForwardGated),
    self_att=rf.build_dict(rf.RotaryPosSelfAttention, with_bias=False),
    norm=norm,
    num_heads=2,
)


def enc_dict(cls, layer, **opts):
    conv = rf.build_dict(
        ConformerConvSubsample,
        out_dims=[4, 4, 4],
        filter_sizes=[(3, 3), (3, 3), (3, 3)],
        pool_sizes=[(1, 2)],
        strides=[(1, 1), (3, 1), (2, 1)],
    )
    return rf.build_dict(
        cls, input_layer=conv, out_dim=32, encoder_layer=layer, dropout=0.0, att_dropout=0.0, input_dropout=0.0, **opts
    )


def run(model, x, time):
    with global_config_ctx(Config()):
        rf.init_train_step_run_ctx(train_flag=False)
        out = {}
        y, _ = model(x, in_spatial_dim=time, collected_outputs=out)
    return y.raw_tensor, {k: v.raw_tensor for k, v in out.items()}


def features():
    # a new feature dim per test, with one shared dim object a later test fails in the frontend
    feat, time = Dim(8, name="in"), seq_lens_dim("time", [60, 43])
    return feat, rf.random_normal([batch_dim, time, feat]), time


def copy_params(src, dst, name):
    # name: parameter name in dst -> parameter name in src
    params = dict(src.named_parameters())
    for n, p in dst.named_parameters():
        p.raw_tensor.data.copy_(params[name(n)].raw_tensor.data)


def test_groups():
    # passes add block applications, not parameters
    feat, x, time = features()
    a = rf.build_from_dict(enc_dict(LoopEncoder, conformer, groups=[(1, 1), (2, 3), (1, 2)]), feat)
    b = rf.build_from_dict(enc_dict(LoopEncoder, conformer, groups=[(1, 1), (2, 1), (1, 1)]), feat)
    assert len(a.layers) == 1 + 2 * 3 + 1 * 2 and len(b.layers) == 4
    assert sum(p.num_elements() for p in a.parameters()) == sum(p.num_elements() for p in b.parameters())
    y, out = run(a, x, time)
    assert sorted(out, key=int) == [str(i) for i in range(9)]
    assert torch.equal(out["8"], y)


def test_same_as_unrolled():
    # the looped encoder computes what a plain encoder with the blocks copied to every application computes
    feat, x, time = features()
    groups = [(1, 1), (2, 3), (1, 1)]
    loop = rf.build_from_dict(enc_dict(LoopEncoder, conformer, groups=groups), feat)
    plain = rf.build_from_dict(enc_dict(ConformerEncoder, conformer, num_layers=8), feat)
    blocks = [f"groups.{g}.{k}" for g, (n, passes) in enumerate(groups) for _ in range(passes) for k in range(n)]

    def name(n):
        parts = n.split(".")
        return n if parts[0] != "layers" else ".".join(["layers", blocks[int(parts[1])], *parts[2:]])

    copy_params(loop, plain, name)
    y, out = run(loop, x, time)
    y_plain, out_plain = run(plain, x, time)
    assert sorted(out) == sorted(out_plain)
    for k in out:
        assert torch.allclose(out[k], out_plain[k], atol=1e-5), k
    assert torch.allclose(y, y_plain, atol=1e-5)


def test_final_norm():
    # Transformer++ blocks: one group with one pass is the encoder with the final norm
    feat, x, time = features()
    loop = rf.build_from_dict(enc_dict(LoopEncoder, trafo, groups=[(3, 1)], norm=norm), feat)
    plain = rf.build_from_dict(enc_dict(FinalNormEncoder, trafo, num_layers=3, norm=norm), feat)
    copy_params(loop, plain, lambda n: n.replace("layers.", "layers.groups.0.", 1) if n.startswith("layers.") else n)
    y, out = run(loop, x, time)
    y_plain, out_plain = run(plain, x, time)
    assert torch.allclose(y, y_plain, atol=1e-5)
    # the last output is the normed one, the others are block outputs
    assert torch.equal(out["2"], y) and torch.allclose(out["1"], out_plain["1"], atol=1e-5)
    assert rf.build_from_dict(enc_dict(LoopEncoder, conformer, groups=[(3, 1)]), feat).final_layer_norm is None


def test_aed_train_step():
    # Albert's AED training with CTC losses at the end of every pass, all encoder parameters get a gradient
    from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.aed import Model, aed_training

    aux = [3, 5, 6]
    with global_config_ctx(Config({"aux_loss_layers": aux})):
        model = Model(
            enc_build_dict=enc_dict(LoopEncoder, trafo, groups=[(1, 1), (2, 2), (1, 1)], norm=norm),
            dec_build_dict=rf.build_dict(TransformerDecoder, num_layers=1, model_dim=32, dropout=0.0, att_dropout=0.0),
            target_dim=vocab,
            blank_idx=10,
            bos_idx=0,
            eos_idx=0,
            enc_aux_logits=aux,
        )
        time = seq_lens_dim("time", [16000, 12000])
        audio = rf.random_normal([batch_dim, time])
        targets_dim = seq_lens_dim("targets", [5, 3])
        targets = rf.random_uniform([batch_dim, targets_dim], sparse_dim=vocab, dtype="int32")
        rf.init_train_step_run_ctx(train_flag=True)
        aed_training(model=model, data=audio, data_spatial_dim=time, targets=targets, targets_spatial_dim=targets_dim)
        losses = rf.get_run_ctx().losses
        assert sorted(losses) == sorted(["ce", "fer"] + [f"ctc_{i}" for i in aux])
        total = sum(loss.get_summed_loss().raw_tensor for loss in losses.values() if not loss.as_error)
        total.backward()
        assert torch.isfinite(total)
        assert all(p.raw_tensor.grad is not None for p in model.encoder.parameters())
