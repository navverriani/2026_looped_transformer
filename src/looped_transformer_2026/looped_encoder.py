"""
Looped (weight-shared) Conformer/Transformer encoder.

Only depends on RETURNN, so that it can be used with any model/training code around it.

What happens between the loops (input injection, posterior feedback, clock embedding, depth FiLM)
follows LARM (https://arxiv.org/abs/2606.04678), ported from ``LARM.loop`` in
https://github.com/idiap/LARM/blob/main/larm/models/models.py.

The posterior feedback also has the original variant, self-conditioned CTC (https://arxiv.org/abs/2104.02724),
as in ESPnet (``interctc_use_conditioning`` in
https://github.com/espnet/espnet/blob/master/espnet2/asr/encoder/conformer_encoder.py).

The random number of loops in training, with gradients only through the last loops,
follows Geiping et al. (https://arxiv.org/abs/2502.05171), ported from ``randomized_iteration_sampler``
and ``iterate_forward`` in
https://github.com/seal-rg/recurrent-pretraining/blob/main/recpre/raven_modeling_minimal.py.
"""

from __future__ import annotations
from typing import Optional, Callable, Dict, Iterable, Tuple
import functools
import math
import numpy

from returnn.tensor import Tensor, Dim
import returnn.frontend as rf
from returnn.frontend.encoder.conformer import ConformerEncoder


class LoopedConformerEncoder(ConformerEncoder):
    """
    :class:`ConformerEncoder` (same frontend, same layer building, same options),
    but the layers are applied as: prelude layers, then the shared layers ``num_loops`` times, then coda layers.

    ``encoder_layer`` can be any layer, e.g. the Conformer layer or a plain Transformer layer.

    ``collected_outputs`` and ``len(self.layers)`` refer to the unrolled layers with ``num_loops`` loops,
    so aux losses on layer N mean: after N layer applications. See :class:`LoopedLayers`.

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
        num_loops_train_mean: Optional[float] = None,
        num_loops_backprop: Optional[int] = None,
        input_injection: bool = False,
        posterior_feedback: Optional[str] = None,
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
        :param num_loops_train_mean: if given, in training, the number of loops is sampled per batch,
            as in Geiping et al.: Poisson with a log-normal rate with this mean, plus 1.
            So the mean number of loops is this plus 1.
        :param num_loops_backprop: in training, only the last loops, up to this many, get gradients,
            the loops before run without gradient (Geiping et al.: ``mean_backprop_depth``).
        :param input_injection: add the looped block input again before every further loop,
            with a learned scale (LARM ``beta``)
        :param posterior_feedback: add a projection of the CTC posteriors of the previous loop output
            before every further loop. Needs :func:`attach_posterior_feedback` by the model
            (the CTC output layer is part of the model, not of the encoder).
            "larm": with a learned scale (LARM ``alpha``), shifted by one frame (LARM ``prev_frame``).
            "self_cond": self-conditioned CTC as in ESPnet, i.e. just added.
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
                num_loops_train_mean=num_loops_train_mean,
                num_loops_backprop=num_loops_backprop,
                input_injection=input_injection,
                posterior_feedback=posterior_feedback,
                clock_period=clock_period,
                depth_film=depth_film,
            ),
            **kwargs,
        )


class LoopedLayers(rf.Module):
    """
    Replacement for :class:`rf.Sequential` over encoder layers, with a looped block in the middle.
    See :class:`LoopedConformerEncoder`.

    The keys in ``collected_outputs`` are the indices of the unrolled layers with ``num_loops`` loops,
    and ``len(self)`` is their number, also when the actual number of loops differs:
    The coda layers always have the same keys, and the last key is always the final output.
    With less loops, the keys of the missing loops are missing.
    With more loops, the further loops get the keys after the last key.
    """

    def __init__(
        self,
        layers: Iterable[rf.Module],
        *,
        num_prelude_layers: int,
        num_coda_layers: int,
        num_loops: int,
        num_loops_train_mean: Optional[float] = None,
        num_loops_backprop: Optional[int] = None,
        input_injection: bool = False,
        posterior_feedback: Optional[str] = None,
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
        self.num_loops_train_mean = num_loops_train_mean
        self.num_loops_backprop = num_loops_backprop
        out_dim: Dim = layers[0].out_dim

        # LARM: learn_alpha_beta, with their default initial value.
        self.input_injection_scale = rf.Parameter([], initial=0.5) if input_injection else None
        assert posterior_feedback in (None, "larm", "self_cond")
        self.posterior_feedback = posterior_feedback
        self.feedback_scale = rf.Parameter([], initial=0.5) if posterior_feedback == "larm" else None
        # Loop output -> same dims. Set by attach_posterior_feedback. No module, to not have its parameters twice.
        self.feedback: Optional[Callable[[Tensor], Tensor]] = None

        self.clock_dim = None
        self.clock_embedding = None
        if clock_period:
            self.clock_dim = Dim(clock_period, name="clock")
            self.clock_embedding = rf.Embedding(self.clock_dim, out_dim)
        self.depth_film = DepthFiLM(out_dim) if depth_film else None

    def __len__(self) -> int:
        """:return: number of unrolled layers, with ``num_loops`` loops"""
        return len(self.prelude) + len(self.shared) * self.num_loops + len(self.coda)

    def get_num_loops(self) -> Tuple[int, int]:
        """:return: number of loops for the current call: without gradient, with gradient"""
        if not rf.get_run_ctx().train_flag:
            from returnn.config import get_global_config

            return 0, get_global_config(return_empty_if_none=True).int("looped_num_loops", self.num_loops)
        num_loops = self.num_loops
        if self.num_loops_train_mean:
            import torch

            sigma = 0.5
            mu = math.log(self.num_loops_train_mean) - (sigma**2 / 2)
            rate = torch.zeros((1,)).log_normal_(mean=mu, std=sigma)
            num_loops = int(torch.poisson(rate)) + 1
        num_loops_with_grad = min(self.num_loops_backprop or num_loops, num_loops)
        return num_loops - num_loops_with_grad, num_loops_with_grad

    def __call__(
        self, x: Tensor, *, spatial_dim: Dim, collected_outputs: Optional[Dict[str, Tensor]] = None
    ) -> Tensor:
        """forward"""
        num_loops_no_grad, num_loops_with_grad = self.get_num_loops()
        num_loops = num_loops_no_grad + num_loops_with_grad

        def _layers(x_: Tensor, layers: rf.Sequential, layer_idx: int) -> Tensor:
            for i, layer in enumerate(layers):
                x_ = layer(x_, spatial_dim=spatial_dim)
                if collected_outputs is not None:
                    collected_outputs[str(layer_idx + i)] = x_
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

        def _loop(x_: Tensor, loop_idx_: int) -> Tensor:
            if loop_idx_ == 0:
                x_in = _depth_cond(x_, 0)  # LARM: init_with_clock_depth
            else:
                # Input of this loop from the output of the previous loop. LARM: z_agg.
                x_in = x_
                if self.input_injection_scale is not None:
                    x_in = x_in + self.input_injection_scale * x0
                if self.posterior_feedback:
                    assert self.feedback, f"{self}: posterior_feedback needs attach_posterior_feedback"
                    feedback = self.feedback(x_)
                    if self.posterior_feedback == "larm":
                        feedback = rf.shift_right(feedback, axis=spatial_dim, pad_value=0.0)
                        feedback = self.feedback_scale * feedback
                    x_in = x_in + feedback
                x_in = _depth_cond(x_in, loop_idx_ - 1)
            if loop_idx_ < self.num_loops:
                layer_idx = len(self.prelude) + loop_idx_ * len(self.shared)
            else:
                layer_idx = len(self) + (loop_idx_ - self.num_loops) * len(self.shared)
            return _layers(x_in, self.shared, layer_idx)

        x = _layers(x, self.prelude, 0)
        x0 = x
        with rf.stop_gradient_scope():
            for loop_idx in range(num_loops_no_grad):
                x = _loop(x, loop_idx)
        for loop_idx in range(num_loops_no_grad, num_loops):
            x = _loop(x, loop_idx)
        x = _layers(x, self.coda, len(self) - len(self.coda))
        if collected_outputs is not None:
            collected_outputs[str(len(self) - 1)] = x
        return x


def attach_posterior_feedback(model: rf.Module, *, layers: LoopedLayers, ctc_output_layer: rf.Linear):
    """
    Connect the CTC output layer of the model to the loop, for ``posterior_feedback``:
    The posteriors of the loop output, via the CTC output layer, are projected back to the encoder dim.
    The projection becomes ``model.feedback_proj``.

    "larm": projection without bias, initialized with the CTC output layer weights
    (LARM ``rep_feedback_separate_weights``).
    "self_cond": projection with bias (ESPnet ``conditioning_layer``).

    :param model:
    :param layers:
    :param ctc_output_layer: encoder dim -> labels with blank. The loop outputs should be trained with it.
    """
    wb_target_dim = ctc_output_layer.out_dim
    if layers.posterior_feedback == "larm":
        proj = rf.Linear(wb_target_dim, ctc_output_layer.in_dim, with_bias=False)
        proj.weight.initial = ctc_output_layer.weight.copy_compatible_to_dims_raw(proj.weight.dims).detach().clone()
    elif layers.posterior_feedback == "self_cond":
        proj = rf.Linear(wb_target_dim, ctc_output_layer.in_dim)
    else:
        raise ValueError(f"{layers}: invalid posterior_feedback {layers.posterior_feedback!r}")
    model.feedback_proj = proj
    layers.feedback = lambda x: proj(rf.softmax(ctc_output_layer(x), axis=wb_target_dim))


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
        # Not x.dtype: with mixed precision that is bfloat16, which convert_to_tensor (via NumPy) cannot create.
        depth_ = rf.convert_to_tensor(
            [depth], dims=[self.depth_dim], dtype=rf.get_default_float_dtype(), device=x.device
        )
        scale_shift = rf.cast(self.linear2(rf.silu(self.linear1(depth_))), x.dtype)
        scale, shift = rf.split(scale_shift, axis=self.linear2.out_dim, out_dims=[self.out_dim] * 2)
        return x * scale + shift
