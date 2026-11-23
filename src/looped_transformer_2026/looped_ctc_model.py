"""
CTC model with looped encoder. Use via the config option ``ctc_model_cls`` of the baseline ``ctc_model_def``.
"""

from __future__ import annotations

from returnn.tensor import Tensor
import returnn.frontend as rf
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.ctc import Model

from .looped_encoder import LoopedLayers


class LoopedCtcModel(Model):
    """
    The baseline CTC model, with :class:`LoopedConformerEncoder` as encoder (via ``enc_build_dict``).

    For ``posterior_feedback``, this connects the CTC output layer to the encoder loop:
    the posteriors of the loop output, via the final CTC output layer, are projected back to the encoder dim.
    As in LARM (``rep_feedback_separate_weights``), the projection is initialized with the CTC output layer weights.

    To train these intermediate posteriors with the usual aux CTC losses on the same output layer,
    use ``aux_loss_layers`` on the loop ends together with ``enc_aux_logits_share_weights``.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        layers = self.encoder.layers
        assert isinstance(layers, LoopedLayers)
        if layers.posterior_feedback:
            self.feedback_proj = rf.Linear(self.wb_target_dim, self.encoder.out_dim, with_bias=False)
            weight = self.feedback_proj.weight
            weight.initial = self.enc_logits.weight.copy_compatible_to_dims_raw(weight.dims).detach().clone()
            layers.feedback = self._feedback

    def _feedback(self, x: Tensor) -> Tensor:
        probs = rf.softmax(self.enc_logits(x), axis=self.wb_target_dim)
        return self.feedback_proj(probs)
