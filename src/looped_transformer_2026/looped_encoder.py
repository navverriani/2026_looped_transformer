"""
Looped (weight-shared) Conformer/Transformer encoder.

Only depends on RETURNN, so that it can be used with any model/training code around it.

What happens between the loops (input injection, posterior feedback, clock embedding, depth FiLM)
follows LARM (https://arxiv.org/abs/2606.04678), ported from ``LARM.loop`` in
https://github.com/idiap/LARM/blob/main/larm/models/models.py.
"""

from __future__ import annotations
from typing import Optional, Callable, Dict, Iterable, Tuple
import functools
import numpy

from returnn.tensor import Tensor, Dim
import returnn.frontend as rf
from returnn.frontend.encoder.conformer import ConformerEncoder


class LoopedConformerEncoder(ConformerEncoder):
    """
    :class:`ConformerEncoder` (same frontend, same layer building, same options),
    but the layers are applied as: prelude layers, then the shared layers ``num_loops`` times, then coda layers.

    ``encoder_layer`` can be any layer, e.g. the Conformer layer or a plain Transformer layer.

    ``collected_outputs`` and ``len(self.layers)`` refer to the unrolled layers,
    so aux losses on layer N mean: after N layer applications.

    LARM itself has no prelude and no coda layers.
    """

    def __init__(
        self,
        in_dim: Dim,
        out_dim: Dim = Dim(512, name="looped-enc-default-out-dim"),
        *,
        num_shared_layers: int,
        num_loops: int,
        num_prelude_layers: int = 0,
        num_coda_layers: int = 0,
        num_loops_train_range: Optional[Tuple[int, int]] = None,
        input_injection: bool = False,
        posterior_feedback: bool = False,
        posterior_feedback_prev_frame: bool = True,
        clock_period: Optional[int] = None,
        depth_film: bool = False,
        **kwargs,
    ):
        """
        :param in_dim:
        :param out_dim:
        :param num_shared_layers: number of (unique) layers in the looped block
        :param num_loops: how often the looped block is applied.
            In recog, this can be overwritten by the config option ``looped_num_loops``.
        :param num_prelude_layers: number of non-shared layers before the looped block
        :param num_coda_layers: number of non-shared layers after the looped block
        :param num_loops_train_range: (min, max), both inclusive.
            If given, in training, the number of loops is sampled uniformly from this range, per batch.
            (Not in LARM.)
        :param input_injection: add the looped block input again before every further loop,
            with a learned scale (LARM ``beta``)
        :param posterior_feedback: add a projection of the CTC posteriors of the previous loop output
            before every further loop, with a learned scale (LARM ``alpha``).
            Needs :attr:`LoopedLayers.feedback` to be set
            (the CTC output layer is part of the model, not of the encoder).
        :param posterior_feedback_prev_frame: shift the feedback by one frame (LARM ``prev_frame``)
        :param clock_period: add a learned embedding of (loop index modulo this) to the input of every loop.
            In LARM, this is the number of loops between two CTC losses.
        :param depth_film: scale and shift the input of every loop, depending on the relative loop index
        :param kwargs: passed to :class:`ConformerEncoder`
        """
        assert "num_layers" not in kwargs and "sequential" not in kwargs
        super().__init__(
            in_dim,
            out_dim,
            num_layers=num_prelude_layers + num_shared_layers + num_coda_layers,
            sequential=functools.partial(
                LoopedLayers,
                num_prelude_layers=num_prelude_layers,
                num_coda_layers=num_coda_layers,
                num_loops=num_loops,
                num_loops_train_range=num_loops_train_range,
                input_injection=input_injection,
                posterior_feedback=posterior_feedback,
                posterior_feedback_prev_frame=posterior_feedback_prev_frame,
                clock_period=clock_period,
                depth_film=depth_film,
            ),
            **kwargs,
        )


class LoopedLayers(rf.Module):
    """
    Replacement for :class:`rf.Sequential` over encoder layers, with a looped block in the middle.
    See :class:`LoopedConformerEncoder`.
    """

    def __init__(
        self,
        layers: Iterable[rf.Module],
        *,
        num_prelude_layers: int,
        num_coda_layers: int,
        num_loops: int,
        num_loops_train_range: Optional[Tuple[int, int]] = None,
        input_injection: bool = False,
        posterior_feedback: bool = False,
        posterior_feedback_prev_frame: bool = True,
        clock_period: Optional[int] = None,
        depth_film: bool = False,
    ):
        super().__init__()
        layers = list(layers)
        num_shared_layers = len(layers) - num_prelude_layers - num_coda_layers
        assert num_shared_layers > 0 and num_loops > 0
        self.prelude = rf.Sequential(layers[:num_prelude_layers])
        self.shared = rf.Sequential(layers[num_prelude_layers : num_prelude_layers + num_shared_layers])
        self.coda = rf.Sequential(layers[num_prelude_layers + num_shared_layers :])
        self.num_loops = num_loops
        if num_loops_train_range:
            assert 0 < num_loops_train_range[0] <= num_loops_train_range[1]
        self.num_loops_train_range = num_loops_train_range
        out_dim: Dim = layers[0].out_dim

        # LARM: learn_alpha_beta, with their default initial value.
        self.input_injection_scale = rf.Parameter([], initial=0.5) if input_injection else None
        self.posterior_feedback = posterior_feedback
        self.posterior_feedback_prev_frame = posterior_feedback_prev_frame
        self.feedback_scale = rf.Parameter([], initial=0.5) if posterior_feedback else None
        # Loop output -> same dims. To be set by the model. No module, to not have its parameters twice.
        self.feedback: Optional[Callable[[Tensor], Tensor]] = None

        self.clock_dim = None
        self.clock_embedding = None
        if clock_period:
            self.clock_dim = Dim(clock_period, name="clock")
            self.clock_embedding = rf.Embedding(self.clock_dim, out_dim)
        self.depth_film = DepthFiLM(out_dim) if depth_film else None

        self._last_num_loops = num_loops

    def __len__(self) -> int:
        """:return: number of unrolled layers, of the last call (the number of loops can vary)"""
        return len(self.prelude) + len(self.shared) * self._last_num_loops + len(self.coda)

    def get_num_loops(self) -> int:
        """:return: number of loops for the current call"""
        if rf.get_run_ctx().train_flag:
            if self.num_loops_train_range:
                lo, hi = self.num_loops_train_range
                return int(rf.random_uniform((), minval=lo, maxval=hi + 1, dtype="int32").raw_tensor)
            return self.num_loops
        from returnn.config import get_global_config

        return get_global_config(return_empty_if_none=True).int("looped_num_loops", self.num_loops)

    def __call__(
        self, x: Tensor, *, spatial_dim: Dim, collected_outputs: Optional[Dict[str, Tensor]] = None
    ) -> Tensor:
        """forward"""
        num_loops = self.get_num_loops()
        self._last_num_loops = num_loops
        layer_idx = 0

        def _layers(x_: Tensor, layers: rf.Sequential) -> Tensor:
            nonlocal layer_idx
            for layer in layers:
                x_ = layer(x_, spatial_dim=spatial_dim)
                if collected_outputs is not None:
                    collected_outputs[str(layer_idx)] = x_
                layer_idx += 1
            return x_

        def _depth_cond(x_: Tensor, loop_idx_: int) -> Tensor:
            if self.clock_embedding is not None:
                clock_idx = rf.convert_to_tensor(
                    loop_idx_ % self.clock_dim.dimension, dims=(), sparse_dim=self.clock_dim, device=x_.device
                )
                x_ = x_ + self.clock_embedding(clock_idx)
            if self.depth_film is not None:
                x_ = self.depth_film(x_, depth=loop_idx_ / max(num_loops - 1, 1))
            return x_

        x = _layers(x, self.prelude)
        x0 = x
        x = _depth_cond(x, 0)  # LARM: init_with_clock_depth
        for loop_idx in range(num_loops):
            x = _layers(x, self.shared)
            if loop_idx == num_loops - 1:
                break
            # Input of the next loop. LARM: z_agg.
            x_in = x
            if self.input_injection_scale is not None:
                x_in = x_in + self.input_injection_scale * x0
            if self.posterior_feedback:
                assert self.feedback, f"{self}: posterior_feedback needs the model to set feedback"
                feedback = self.feedback(x)
                if self.posterior_feedback_prev_frame:
                    feedback = rf.shift_right(feedback, axis=spatial_dim, pad_value=0.0)
                x_in = x_in + self.feedback_scale * feedback
            x = _depth_cond(x_in, loop_idx)
        x = _layers(x, self.coda)
        return x


class DepthFiLM(rf.Module):
    """
    FiLM conditioning on the relative depth (loop index), in [0, 1]:
    A small MLP on the depth gives a scale and a shift per feature dim. Initially, this is the identity.

    Port of ``DepthFiLM`` from LARM.
    """

    def __init__(self, out_dim: Dim, *, hidden_dim: int = 64):
        super().__init__()
        self.out_dim = out_dim
        self.depth_dim = Dim(1, name="depth")
        self.linear1 = rf.Linear(self.depth_dim, Dim(hidden_dim, name="film-hidden"))
        self.linear2 = rf.Linear(self.linear1.out_dim, 2 * out_dim)
        self.linear2.weight.initial = 0.0
        self.linear2.bias.initial = numpy.concatenate(
            [numpy.ones(out_dim.dimension, dtype="float32"), numpy.zeros(out_dim.dimension, dtype="float32")]
        )

    def __call__(self, x: Tensor, *, depth: float) -> Tensor:
        """forward"""
        depth_ = rf.convert_to_tensor([depth], dims=[self.depth_dim], dtype=x.dtype, device=x.device)
        scale_shift = self.linear2(rf.silu(self.linear1(depth_)))
        scale, shift = rf.split(scale_shift, axis=self.linear2.out_dim, out_dims=[self.out_dim] * 2)
        return x * scale + shift
