"""
Tests for partial RoPE self-attention. Needs RETURNN and the recipe dir in PYTHONPATH.
"""

from __future__ import annotations
import torch
import torch._dynamo
from returnn.tensor import Tensor, Dim
import returnn.frontend as rf

from looped_transformer_2026.rope_attention import PartialRotaryPosSelfAttention

rf.select_backend_torch()
torch._dynamo.config.suppress_errors = True  # RoPE kernel: fall back to eager without a C++ compiler


def test_partial_rope():
    in_dim = Dim(16, name="in")
    time_dim = Dim(7, name="time")
    x = rf.random_normal([time_dim, in_dim])
    perm = torch.randperm(7)
    x_perm = Tensor("x_perm", x.dims, dtype=x.dtype, raw_tensor=x.raw_tensor[perm])
    opts = dict(in_dim=in_dim, proj_dim=None, key_dim_total=in_dim, value_dim_total=in_dim, num_heads=2)
    # Without positions, self-attention is permutation equivariant. With RoPE on some dims, it is not.
    for cls, cls_opts, equivariant in [
        (rf.SelfAttention, {}, True),
        (PartialRotaryPosSelfAttention, {}, False),
        (PartialRotaryPosSelfAttention, {"rope_fraction": 1.0}, False),
    ]:
        att = cls(**opts, att_dropout=0.0, **cls_opts)
        y, y_perm = att(x, axis=time_dim), att(x_perm, axis=time_dim)
        y, y_perm = (t.copy_transpose([time_dim, in_dim]).raw_tensor for t in (y, y_perm))
        assert torch.allclose(y[perm], y_perm, atol=1e-5) == equivariant, (cls, cls_opts)


def test_partial_rope_full_fraction_is_rope():
    in_dim = Dim(16, name="in")
    time_dim = Dim(7, name="time")
    x = rf.random_normal([time_dim, in_dim])
    opts = dict(in_dim=in_dim, proj_dim=None, key_dim_total=in_dim, value_dim_total=in_dim, num_heads=2)
    opts["att_dropout"] = 0.0
    rope, part = rf.RotaryPosSelfAttention(**opts), PartialRotaryPosSelfAttention(**opts, rope_fraction=1.0)
    part.qkv = rope.qkv
    assert torch.allclose(rope(x, axis=time_dim).raw_tensor, part(x, axis=time_dim).raw_tensor, atol=1e-5)
