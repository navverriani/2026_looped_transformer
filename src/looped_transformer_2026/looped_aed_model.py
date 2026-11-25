"""
The baseline AED model (with aux CTC) with looped encoder.
"""

from __future__ import annotations

from returnn.tensor import Dim
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.aed import Model, aed_model_def
from i6_experiments.users.zeyer.model_interfaces import ModelDef

from .looped_encoder import LoopedLayers, attach_posterior_feedback


def looped_aed_model_def(*, epoch: int, in_dim: Dim, target_dim: Dim) -> Model:
    """
    The baseline ``aed_model_def``, with :class:`LoopedConformerEncoder` as encoder (via ``enc_build_dict``).

    For ``posterior_feedback``, this connects the CTC output layer of the last encoder layer to the encoder loop.
    To train the posteriors of the loop outputs with the aux CTC losses on that same output layer,
    use ``aux_loss_layers`` on the last layer and on the loop ends, together with ``enc_aux_logits_share_weights``.
    """
    model = aed_model_def(epoch=epoch, in_dim=in_dim, target_dim=target_dim)
    attach_posterior_feedback_to_aed_model(model)
    return model


looped_aed_model_def: ModelDef[Model]
looped_aed_model_def.behavior_version = aed_model_def.behavior_version
looped_aed_model_def.backend = aed_model_def.backend
looped_aed_model_def.batch_size_factor = aed_model_def.batch_size_factor


def attach_posterior_feedback_to_aed_model(model: Model):
    """see :func:`looped_aed_model_def`"""
    layers = model.encoder.layers
    assert isinstance(layers, LoopedLayers)
    if layers.posterior_feedback:
        attach_posterior_feedback(
            model, layers=layers, ctc_output_layer=getattr(model, f"enc_aux_logits_{len(layers)}")
        )
