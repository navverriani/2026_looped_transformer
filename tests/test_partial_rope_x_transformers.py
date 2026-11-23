"""
Compare partial RoPE with x-transformers (partial rotary embeddings, as in GPT-J): rotary on the first half of
the head dims, rest unrotated. Needs ``pip install x-transformers``. Skipped otherwise.
"""

from __future__ import annotations
import pytest
import torch
import torch._dynamo
from returnn.tensor import Tensor, Dim
import returnn.frontend as rf

from looped_transformer_2026.rope_attention import PartialRotaryPosSelfAttention

rf.select_backend_torch()
torch._dynamo.config.suppress_errors = True  # RoPE kernel: fall back to eager without a C++ compiler


def test_same_attention_scores_as_x_transformers():
    x_transformers = pytest.importorskip("x_transformers.x_transformers")

    num_heads, head_dim, time = 2, 16, 9
    rope_dim = head_dim // 2  # the x-transformers default: rotary_emb_dim = dim_head // 2
    in_dim, time_dim = Dim(num_heads * head_dim, name="in"), Dim(time, name="time")
    att = PartialRotaryPosSelfAttention(
        in_dim=in_dim, proj_dim=None, key_dim_total=in_dim, value_dim_total=in_dim, num_heads=num_heads
    )
    assert att.rope_dim.dimension == rope_dim

    q = torch.randn(time, num_heads, head_dim)
    k = torch.randn(time, num_heads, head_dim)
    dims = [time_dim, att.num_heads, att.key_dim_per_head]
    pos_enc = rf.sinusoidal_positional_encoding(
        spatial_dim=time_dim, feat_dim=att.rope_dim, base=10_000 ** (1 - 2 / rope_dim)
    )
    q_, k_ = (
        att._apply_partial_rope(Tensor("x", dims, "float32", raw_tensor=x), pos_enc).copy_compatible_to_dims_raw(dims)
        for x in (q, k)
    )
    scores = torch.einsum("thd,shd->hts", q_, k_)

    freqs, _ = x_transformers.RotaryEmbedding(rope_dim).forward_from_seq_len(time)
    q_xt, k_xt = (
        x_transformers.apply_rotary_pos_emb(x.transpose(0, 1)[None], freqs) for x in (q, k)
    )  # [1, heads, time, dim]
    scores_xt = torch.einsum("htd,hsd->hts", q_xt[0], k_xt[0])
    assert torch.allclose(scores, scores_xt, atol=1e-4)
