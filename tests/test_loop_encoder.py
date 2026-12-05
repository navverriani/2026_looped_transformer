"""Tests for the encoder with looped groups, on CPU with tiny sizes. Needs RETURNN and the recipe dir in PYTHONPATH."""

from __future__ import annotations

import pytest
import torch
import returnn.frontend as rf
from returnn.config import Config, global_config_ctx
from returnn.tensor import Dim
from returnn.frontend.decoder.transformer import FeedForwardGated, TransformerDecoder
from returnn.frontend.encoder.conformer import ConformerConvSubsample, ConformerEncoder, ConformerEncoderLayer
from returnn.frontend.encoder.transformer import TransformerEncoderLayer

from looped_transformer_2026.encoder import FinalNormEncoder, LoopEncoder, LoopLayers, loop_ctc_layers
from looped_transformer_2026.looped_encoder import LoopedConformerEncoder, attach_posterior_feedback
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


class Identity(rf.Module):
    # a block which changes nothing, to follow by hand what happens between the passes
    def __init__(self, out_dim):
        super().__init__()
        self.out_dim = out_dim

    def __call__(self, x, *, spatial_dim):
        return x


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


def run(model, x, time, train=False):
    with global_config_ctx(Config()):
        rf.init_train_step_run_ctx(train_flag=train)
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


def train_step(model, aux):
    # one step of Albert's AED training, the CTC losses are on the block applications in aux
    from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.aed import aed_training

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


def aed_model(aux, **opts):
    from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.aed import Model

    return Model(
        enc_build_dict=enc_dict(LoopEncoder, trafo, groups=[(1, 1), (2, 2), (1, 1)], norm=norm, **opts),
        dec_build_dict=rf.build_dict(TransformerDecoder, num_layers=1, model_dim=32, dropout=0.0, att_dropout=0.0),
        target_dim=vocab,
        blank_idx=10,
        bos_idx=0,
        eos_idx=0,
        enc_aux_logits=aux,
        enc_aux_logits_share_weights=bool(opts),
    )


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


def test_loop_ctc_layers():
    # prelude, the 3 passes, the last block; or only the last pass of each group
    assert loop_ctc_layers([(2, 1), (4, 3), (2, 1)]) == [2, 6, 10, 14, 16]
    assert loop_ctc_layers([(2, 1), (4, 3), (2, 1)], every_pass=False) == [2, 14, 16]
    assert loop_ctc_layers([(1, 1), (2, 3), (1, 2)]) == [1, 3, 5, 7, 8, 9]
    # the positions are block applications of the encoder: the last one is its last output
    feat, x, time = features()
    enc = rf.build_from_dict(enc_dict(LoopEncoder, conformer, groups=[(1, 1), (2, 3), (1, 2)]), feat)
    assert loop_ctc_layers([(1, 1), (2, 3), (1, 2)])[-1] == len(enc.layers)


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


@pytest.mark.parametrize(
    "opts",
    [
        dict(injection=True),
        dict(feedback="self_cond"),
        dict(feedback="larm", injection=True),
        dict(clock=2, film=True),
        dict(injection=True, feedback="larm", clock=2, film=True),
    ],
)
def test_same_as_looped_conformer_encoder(opts):
    # with one looped group, every option computes what LoopedConformerEncoder computes with the same weights
    feat, x, time = features()
    loop = rf.build_from_dict(enc_dict(LoopEncoder, conformer, groups=[(1, 1), (2, 3), (1, 1)], **opts), feat)
    ref_opts = dict(num_prelude_layers=1, num_shared_layers=2, num_loops=3, num_coda_layers=1)
    ref_opts.update(input_injection=opts.get("injection", False), posterior_feedback=opts.get("feedback"))
    ref_opts.update(clock_period=opts.get("clock"), depth_film=opts.get("film", False))
    ref = rf.build_from_dict(enc_dict(LoopedConformerEncoder, conformer, **ref_opts), feat)
    for n, p in loop.named_parameters():
        if ".inputs." in n:
            # away from the initial values, FiLM starts as the identity
            p.raw_tensor.data.add_(0.1 * torch.randn_like(p.raw_tensor))
    names = {
        "layers.prelude.": "layers.groups.0.",
        "layers.shared.": "layers.groups.1.",
        "layers.coda.": "layers.groups.2.",
        "layers.input_injection_scale": "layers.inputs.group1.injection",
        "layers.feedback_scale": "layers.inputs.group1.feedback_scale",
        "layers.clock_embedding.": "layers.inputs.group1.clock.",
        "layers.depth_film.": "layers.inputs.group1.film.",
    }

    def name(n):
        return next((b + n[len(a) :] for a, b in names.items() if n.startswith(a)), n)

    copy_params(loop, ref, name)
    assert sum(p.num_elements() for p in loop.parameters()) == sum(p.num_elements() for p in ref.parameters())
    if opts.get("feedback"):
        loop.layers.feedback = ref.layers.feedback = lambda v: v * 0.3
    y, out = run(loop, x, time)
    y_ref, out_ref = run(ref, x, time)
    assert sorted(out) == sorted(out_ref)
    for k in out:
        assert torch.allclose(out[k], out_ref[k], atol=1e-5), k
    assert torch.allclose(y, y_ref, atol=1e-5)


def test_two_looped_groups():
    # every looped group has its own parameters between the passes, and all of them are trained
    feat, x, time = features()
    # three passes each: with two, both passes get clock entry 0 and depth 0, as the first two passes in LARM
    groups = [(1, 3), (2, 3), (1, 1)]
    opts = dict(injection=True, feedback="larm", clock=2, film=True)
    enc = rf.build_from_dict(enc_dict(LoopEncoder, conformer, groups=groups, **opts), feat)
    enc.layers.feedback = lambda v: v * 0.3
    between = [n for n, _ in enc.named_parameters() if ".inputs." in n]
    assert {n.split(".")[2] for n in between} == {"group0", "group1"}
    with global_config_ctx(Config()):
        rf.init_train_step_run_ctx(train_flag=True)
        out = {}
        y, _ = enc(x, in_spatial_dim=time, collected_outputs=out)
    assert len(out) == 1 * 3 + 2 * 3 + 1
    y.raw_tensor.sum().backward()
    params = dict(enc.named_parameters())
    for g in ("group0", "group1"):
        for n in ("injection", "feedback_scale", "clock.weight", "film.linear2.weight"):
            assert params[f"layers.inputs.{g}.{n}"].raw_tensor.grad.abs().sum() > 0, (g, n)


def test_prelude_feedback():
    # the prediction of the first group is added before every pass of the looped groups after it, and stays the same
    feat, time = Dim(3, name="feat"), Dim(5, name="time")
    layers = LoopLayers([Identity(feat) for _ in range(3)], groups=[(1, 1), (1, 3), (1, 2)], feedback="prelude")
    layers.feedback = lambda v: v * 2.0
    x = rf.random_normal([time, feat])
    y = layers(x, spatial_dim=time)
    # the first group gives x, so the prediction is 2x, added in each of the 3 + 2 passes
    assert torch.allclose(y.raw_tensor, x.raw_tensor * 11.0)
    # "self_cond" for comparison: the prediction follows the previous pass, and the first pass gets none
    layers = LoopLayers([Identity(feat) for _ in range(3)], groups=[(1, 1), (1, 3), (1, 2)], feedback="self_cond")
    layers.feedback = lambda v: v * 2.0
    assert torch.allclose(layers(x, spatial_dim=time).raw_tensor, x.raw_tensor * 27.0)


def test_pass_embedding():
    # zero at the start: the plain loop; each pass its own vector, all three trained
    feat, x, time = features()
    groups = [(1, 1), (2, 3), (1, 1)]
    plain = rf.build_from_dict(enc_dict(LoopEncoder, conformer, groups=groups), feat)
    emb = rf.build_from_dict(enc_dict(LoopEncoder, conformer, groups=groups, pass_embedding=True), feat)
    params = dict(plain.named_parameters())
    for n, p in emb.named_parameters():
        if n in params:
            p.raw_tensor.data.copy_(params[n].raw_tensor.data)
    assert torch.allclose(run(emb, x, time)[0], run(plain, x, time)[0], atol=1e-5)
    with global_config_ctx(Config()):
        rf.init_train_step_run_ctx(train_flag=True)
        y, _ = emb(x, in_spatial_dim=time)
    y.raw_tensor.square().sum().backward()
    grad = emb.layers.inputs["group1"].pass_embedding.raw_tensor.grad
    assert grad.shape[0] == 3 and all(grad[i].abs().sum() > 0 for i in range(3))
    # once trained away from zero, the vectors change the output
    emb.layers.inputs["group1"].pass_embedding.raw_tensor.data.copy_(torch.randn(3, 32))
    assert not torch.allclose(run(emb, x, time)[0], run(plain, x, time)[0], atol=1e-3)


def test_pass_norm():
    # zero at the start: the plain loop; a scale and shift per pass in the 5 norms of the looped blocks only
    feat, x, time = features()
    groups = [(1, 1), (2, 3), (1, 1)]
    plain = rf.build_from_dict(enc_dict(LoopEncoder, conformer, groups=groups), feat)
    ada = rf.build_from_dict(enc_dict(LoopEncoder, conformer, groups=groups, pass_norm=True), feat)
    params = dict(plain.named_parameters())
    tables = {n: p for n, p in ada.named_parameters() if ".pass_s" in n}
    assert len(tables) == 2 * 5 * 2 and all(n.startswith("layers.groups.1.") for n in tables)
    for n, p in ada.named_parameters():
        if n not in tables:
            p.raw_tensor.data.copy_(params[n.replace("_norm.norm.", "_norm.")].raw_tensor.data)
    assert torch.allclose(run(ada, x, time)[0], run(plain, x, time)[0], atol=1e-5)
    with global_config_ctx(Config()):
        rf.init_train_step_run_ctx(train_flag=True)
        y, _ = ada(x, in_spatial_dim=time)
    y.raw_tensor.square().sum().backward()
    for n, p in tables.items():
        grad = p.raw_tensor.grad
        assert grad.shape[0] == 3 and all(grad[i].abs().sum() > 0 for i in range(3)), n
    # once trained away from zero, the passes differ
    for p in tables.values():
        p.raw_tensor.data.copy_(0.5 * torch.randn(3, 32))
    assert not torch.allclose(run(ada, x, time)[0], run(plain, x, time)[0], atol=1e-3)


def test_every_pass_feedback():
    # the prediction is fed back after every pass of every group but the last: before passes 1, 2, 3 and the coda
    feat, time = Dim(3, name="feat"), Dim(5, name="time")
    layers = LoopLayers([Identity(feat) for _ in range(3)], groups=[(1, 1), (1, 3), (1, 1)], feedback="every_pass")
    layers.feedback = lambda v: v * 2.0
    x = rf.random_normal([time, feat])
    assert torch.allclose(layers(x, spatial_dim=time).raw_tensor, x.raw_tensor * 3.0**4)
    # with injection: the pure prelude output x (not x + its prediction), 0.5 x before passes 2 and 3
    blocks = [Identity(feat) for _ in range(3)]
    layers = LoopLayers(blocks, groups=[(1, 1), (1, 3), (1, 1)], feedback="every_pass", injection=True)
    layers.feedback = lambda v: v * 2.0
    assert torch.allclose(layers(x, spatial_dim=time).raw_tensor, x.raw_tensor * ((3 * 3 + 0.5) * 3 + 0.5) * 3)
    # a zero feedback is the plain loop
    layers.feedback = lambda v: v * 0.0
    plain = LoopLayers([Identity(feat) for _ in range(3)], groups=[(1, 1), (1, 3), (1, 1)], injection=True)
    assert torch.allclose(layers(x, spatial_dim=time).raw_tensor, plain(x, spatial_dim=time).raw_tensor)


def test_init_state():
    # the loop starts from zero, its input x comes by the injection before every pass: 0.5 x, x, 1.5 x
    feat, time = Dim(3, name="feat"), Dim(5, name="time")
    x = rf.random_normal([time, feat])
    groups = [(1, 1), (1, 3), (1, 1)]
    layers = LoopLayers([Identity(feat) for _ in range(3)], groups=groups, injection=True, init="zero")
    assert torch.allclose(layers(x, spatial_dim=time).raw_tensor, x.raw_tensor * 1.5)
    # with the prediction fed back (2 v): 2 x + 0.5 x, then 3 v + 0.5 x twice, then 3 v in the coda
    opts = dict(groups=groups, injection=True, init="zero", feedback="every_pass")
    layers = LoopLayers([Identity(feat) for _ in range(3)], **opts)
    layers.feedback = lambda v: v * 2.0
    assert torch.allclose(layers(x, spatial_dim=time).raw_tensor, x.raw_tensor * ((2.5 * 3 + 0.5) * 3 + 0.5) * 3)
    # "learned" starts as "zero", and its vector is trained
    layers = LoopLayers([Identity(feat) for _ in range(3)], groups=groups, injection=True, init="learned")
    y = layers(x, spatial_dim=time)
    assert torch.allclose(y.raw_tensor, x.raw_tensor * 1.5)
    y.raw_tensor.sum().backward()
    assert layers.inputs["group1"].init_state.raw_tensor.grad.abs().sum() > 0
    # "noise": a new state in every call, of the shape of the input
    layers = LoopLayers([Identity(feat) for _ in range(3)], groups=groups, injection=True, init="noise")
    a, b = layers(x, spatial_dim=time), layers(x, spatial_dim=time)
    assert a.raw_tensor.shape == x.raw_tensor.shape and not torch.allclose(a.raw_tensor, b.raw_tensor)
    # without a coda: the last pass of the last loop is the output of the encoder
    feat, x, time = features()
    enc = rf.build_from_dict(enc_dict(LoopEncoder, conformer, groups=[(2, 1), (1, 3), (1, 3)], injection=True), feat)
    y, out = run(enc, x, time)
    assert len(enc.layers) == 8 and torch.equal(out["7"], y)


def loss_backward(enc, x, time):
    with global_config_ctx(Config()):
        rf.init_train_step_run_ctx(train_flag=True)
        y, _ = enc(x, in_spatial_dim=time)
    y.raw_tensor.square().sum().backward()


def test_backprop_passes():
    # only the last pass of the loop gets gradients: the same output, the vectors of passes 1 and 2 are not trained
    feat, x, time = features()
    groups = [(1, 1), (2, 3), (1, 1)]
    opts = dict(groups=groups, injection=True, pass_embedding=True)
    full = rf.build_from_dict(enc_dict(LoopEncoder, conformer, **opts), feat)
    cut = rf.build_from_dict(enc_dict(LoopEncoder, conformer, backprop_passes=1, **opts), feat)
    copy_params(full, cut, lambda n: n)
    assert torch.allclose(run(cut, x, time)[0], run(full, x, time)[0], atol=1e-5)
    loss_backward(full, x, time)
    loss_backward(cut, x, time)
    grad = full.layers.inputs["group1"].pass_embedding.raw_tensor.grad
    assert all(grad[i].abs().sum() > 0 for i in range(3))
    grad = cut.layers.inputs["group1"].pass_embedding.raw_tensor.grad
    assert grad[2].abs().sum() > 0 and grad[:2].abs().sum() == 0
    # the prelude gets its gradient by the injection into the last pass, without the injection it gets none
    used = {n for n, p in full.named_parameters() if ".groups.0." in n and p.raw_tensor.grad is not None}
    assert used and all(p.raw_tensor.grad.abs().sum() > 0 for n, p in cut.named_parameters() if n in used)
    plain = rf.build_from_dict(enc_dict(LoopEncoder, conformer, groups=groups, backprop_passes=1), feat)
    loss_backward(plain, x, time)
    prelude = [p.raw_tensor.grad for n, p in plain.named_parameters() if ".groups.0." in n]
    assert prelude and all(g is None or g.abs().sum() == 0 for g in prelude)


def test_aed_train_step_backprop():
    # Albert's AED training with gradients only through the last pass, self-conditioned CTC at every position
    aux = [1, 3, 5, 6]
    with global_config_ctx(Config({"aux_loss_layers": aux})):
        opts = dict(feedback="every_pass", injection=True, pass_embedding=True, backprop_passes=1)
        model = aed_model(aux, **opts)
        attach_posterior_feedback(model, layers=model.encoder.layers, ctc_output_layer=model.enc_aux_logits_6)
        train_step(model, aux)


@pytest.mark.parametrize("init", ["zero", "learned", "noise"])
def test_aed_train_step_init(init):
    # Albert's AED training with the initial state, self-conditioned CTC and pass embedding: all parameters trained
    aux = [1, 3, 5, 6]
    with global_config_ctx(Config({"aux_loss_layers": aux})):
        model = aed_model(aux, feedback="every_pass", injection=True, pass_embedding=True, init=init)
        attach_posterior_feedback(model, layers=model.encoder.layers, ctc_output_layer=model.enc_aux_logits_6)
        train_step(model, aux)


def test_aed_train_step():
    # Albert's AED training with CTC losses at the end of every pass, all encoder parameters get a gradient
    aux = [3, 5, 6]
    with global_config_ctx(Config({"aux_loss_layers": aux})):
        train_step(aed_model(aux), aux)


@pytest.mark.parametrize(
    "feedback,aux",
    [
        ("self_cond", [3, 5, 6]),
        ("larm", [3, 5, 6]),
        ("prelude", [3, 5, 6]),
        ("prelude", [1, 3, 5, 6]),
        ("every_pass", [1, 3, 5, 6]),
    ],
)
def test_aed_train_step_feedback(feedback, aux):
    # the same with the CTC prediction fed back, one CTC head for all; "prelude" with and without a loss on the prelude
    with global_config_ctx(Config({"aux_loss_layers": aux})):
        model = aed_model(aux, feedback=feedback, injection=True)
        assert model.enc_aux_logits_3 is model.enc_aux_logits_6
        attach_posterior_feedback(model, layers=model.encoder.layers, ctc_output_layer=model.enc_aux_logits_6)
        train_step(model, aux)
        assert model.feedback_proj.weight.raw_tensor.grad.abs().sum() > 0
