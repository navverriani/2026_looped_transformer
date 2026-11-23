"""
CTC model with looped encoder. Use via the config option ``ctc_model_cls`` of the baseline ``ctc_model_def``.
"""

from __future__ import annotations

from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.ctc import Model

from .looped_encoder import LoopedLayers, attach_posterior_feedback


class LoopedCtcModel(Model):
    """
    The baseline CTC model, with :class:`LoopedConformerEncoder` as encoder (via ``enc_build_dict``).

    For ``posterior_feedback``, this connects the final CTC output layer to the encoder loop.
    To train these intermediate posteriors with the usual aux CTC losses on the same output layer,
    use ``aux_loss_layers`` on the loop ends together with ``enc_aux_logits_share_weights``.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        layers = self.encoder.layers
        assert isinstance(layers, LoopedLayers)
        if layers.posterior_feedback:
            attach_posterior_feedback(self, layers=layers, ctc_output_layer=self.enc_logits)
