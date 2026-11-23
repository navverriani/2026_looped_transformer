"""
Partial RoPE self-attention.
"""

from __future__ import annotations

from returnn.tensor import Tensor, Dim
import returnn.frontend as rf
from returnn.frontend.attention import _apply_rope


class PartialRotaryPosSelfAttention(rf.SelfAttention):
    """
    Self-attention with rotary positional encoding (RoPE) on only a part of each head's query/key dims.
    The remaining dims are position-independent.

    With ``rope_fraction=1``, this is the same as :class:`rf.RotaryPosSelfAttention`.
    """

    def __init__(self, *args, rope_fraction: float = 0.5, **kwargs):
        """
        :param rope_fraction: fraction of the key dim per head on which RoPE is applied
        """
        super().__init__(*args, **kwargs)
        key_dim = self.key_dim_per_head.dimension
        rope_dim = int(key_dim * rope_fraction) // 2 * 2
        assert 0 < rope_dim <= key_dim
        if rope_dim < key_dim:
            self.rope_dim = Dim(rope_dim, name="rope")
            self.no_rope_dim = self.key_dim_per_head - self.rope_dim
        else:
            self.rope_dim = self.key_dim_per_head
            self.no_rope_dim = None

    def __call__(self, source: Tensor, *, axis: Dim) -> Tensor:
        """forward"""
        q, k, v = self.forward_qkv(source)
        # Same base as in rf.RotaryPosSelfAttention.
        pos_enc = rf.sinusoidal_positional_encoding(
            spatial_dim=axis, feat_dim=self.rope_dim, base=10_000 ** (1 - 2 / self.rope_dim.dimension)
        )
        q = self._apply_partial_rope(q, pos_enc)
        k = self._apply_partial_rope(k, pos_enc)
        kv_axis = Dim(None, name=f"{axis.name}-kv", bounded_by=axis)
        k, _ = rf.replace_dim(k, in_dim=axis, out_dim=kv_axis)
        v, _ = rf.replace_dim(v, in_dim=axis, out_dim=kv_axis)
        return self.attention(q, k, v, kv_axis=kv_axis)

    def _apply_partial_rope(self, x: Tensor, pos_enc: Tensor) -> Tensor:
        if not self.no_rope_dim:
            return _apply_rope(x, pos_enc, self.rope_dim)
        x_rope, x_rest = rf.split(x, axis=self.key_dim_per_head, out_dims=[self.rope_dim, self.no_rope_dim])
        x_rope = _apply_rope(x_rope, pos_enc, self.rope_dim)
        x, _ = rf.concat((x_rope, self.rope_dim), (x_rest, self.no_rope_dim), out_dim=self.key_dim_per_head)
        return x
