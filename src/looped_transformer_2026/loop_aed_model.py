from __future__ import annotations

from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.aed import aed_model_def

from looped_transformer_2026.looped_encoder import attach_posterior_feedback


def loop_aed_model_def(*, epoch, in_dim, target_dim):
    # Albert's AED model with a LoopEncoder with feedback: the CTC head of the last block gives the fed back prediction
    model = aed_model_def(epoch=epoch, in_dim=in_dim, target_dim=target_dim)
    layers = model.encoder.layers
    attach_posterior_feedback(model, layers=layers, ctc_output_layer=getattr(model, f"enc_aux_logits_{len(layers)}"))
    return model


loop_aed_model_def.behavior_version = aed_model_def.behavior_version
loop_aed_model_def.backend = aed_model_def.backend
loop_aed_model_def.batch_size_factor = aed_model_def.batch_size_factor
