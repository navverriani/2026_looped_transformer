from __future__ import annotations

from typing import Callable, Dict, Tuple

import pytest
import returnn.frontend as rf
import torch
from returnn.config import Config, global_config_ctx
from returnn.frontend.run_ctx import Loss
from returnn.tensor import Dim, Tensor
from returnn.util.basic import BehaviorVersion

from i6_experiments.users.zeyer.nn_rf.decoder.streaming.base import StreamingModel
from i6_experiments.users.zeyer.nn_rf.decoder.streaming.framewise import framewise_training

from looped_transformer_2026.configs import model_dsm_dec6
from looped_transformer_2026.decoder import DsmDecoder, dsm_training
from test_dsm_decoder import _model, _time_dim

rf.select_backend_torch()

# the alignment delay of the DSM that the tests train, in frames
_DELAY_FRAMES = 2


def _raw(tensor: Tensor) -> torch.Tensor:
    """
    :param tensor: a tensor of the torch backend
    :return: its torch tensor
    """
    raw = tensor.raw_tensor
    assert isinstance(raw, torch.Tensor)

    return raw


def _batch(alignment_labels_dim: Dim) -> Tuple[Tensor, Dim, Tensor, Dim]:
    """
    :param alignment_labels_dim: the dim of the alignment labels. The blank is the last alignment label.
    :return: the audio of two utterances and its time dim, then their fixed alignments and the time dim of these
    """
    torch.manual_seed(0)
    batch_dim, audio_dim = Dim(2, name="batch"), Dim(1, name="audio")

    # half a second and 0.35 seconds of audio at 16 kHz
    samples_dim = _time_dim(batch_dim, [8_000, 5_600])
    audio_raw = torch.randn(2, 8_000, 1) * 0.1
    audio = rf.convert_to_tensor(audio_raw, dims=[batch_dim, samples_dim, audio_dim], feature_dim=audio_dim)

    # one alignment label per started frame of 60 ms, the blank in every frame without an output label
    frames_dim = _time_dim(batch_dim, [9, 6])
    assert alignment_labels_dim.dimension is not None
    alignment_raw = torch.full((2, 9), alignment_labels_dim.dimension - 1, dtype=torch.int32)
    alignment_raw[0, [1, 4, 6]] = torch.tensor([5, 9, 3], dtype=torch.int32)
    alignment_raw[1, [2, 4]] = torch.tensor([7, 12], dtype=torch.int32)
    alignment = rf.convert_to_tensor(alignment_raw, dims=[batch_dim, frames_dim], sparse_dim=alignment_labels_dim)

    return audio, samples_dim, alignment, frames_dim


def _losses(training: Callable[..., None], model: StreamingModel) -> Dict[str, Loss]:
    """
    :param training: a training function of the DSM
    :param model: the DSM
    :return: the losses that the training function marks on the batch. It runs without dropout and with label
        smoothing.
    """
    audio, samples_dim, alignment, frames_dim = _batch(model.target_dim_ext)

    with global_config_ctx(Config({"label_smoothing": 0.1})):
        rf.init_train_step_run_ctx(train_flag=False)
        training(
            model=model, data=audio, data_spatial_dim=samples_dim, targets=alignment, targets_spatial_dim=frames_dim
        )

        return dict(rf.get_run_ctx().losses)


def _total(loss: Loss) -> torch.Tensor:
    """
    :param loss: a loss of a training step
    :return: its sum over the batch
    """
    return _raw(loss.get_summed_loss())


def _num_targets(loss: Loss) -> int:
    """
    :param loss: a loss of a training step
    :return: the number that the training step divides the summed loss by
    """
    factor = loss.get_inv_norm_factor()

    return int(_raw(factor)) if isinstance(factor, Tensor) else factor


def _gradient(loss: Loss, weight: rf.Parameter) -> torch.Tensor:
    """
    :param loss: a loss of a training step
    :param weight: a parameter of the model
    :return: the gradient of the summed loss with respect to the parameter
    """
    (gradient,) = torch.autograd.grad(_total(loss), _raw(weight), retain_graph=True)

    return gradient


def test_the_training_of_the_dsm_marks_the_losses_of_the_framewise_training_and_two_per_auxiliary_decoder_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(BehaviorVersion, "_behavior_version", model_dsm_dec6["behavior_version"])
    model = _model(_DELAY_FRAMES, dec_aux_layers=[1], aux_ctc_layers=[1, 2], bos_idx=1)
    decoder = model.decoder
    assert isinstance(decoder, DsmDecoder)

    want, got = _losses(framewise_training, model), _losses(dsm_training, model)
    assert sorted(got) == sorted([*want, "ce_1", "fer_1"])

    for name, loss in want.items():
        assert (got[name].as_error, got[name].scale) == (loss.as_error, loss.scale), name
        assert got[name].use_normalized_loss == loss.use_normalized_loss, name
        assert _num_targets(got[name]) == _num_targets(loss), name
        torch.testing.assert_close(_total(got[name]), _total(loss), rtol=1e-5, atol=1e-5, msg=name)

    # the label smoothing changes only the gradient of a loss
    final_weight = decoder.transformer.backbone.logits.weight
    got_gradient, want_gradient = _gradient(got["ce"], final_weight), _gradient(want["ce"], final_weight)
    torch.testing.assert_close(got_gradient, want_gradient, rtol=1e-5, atol=1e-7)


def test_the_loss_of_an_auxiliary_decoder_head_is_computed_as_the_loss_of_the_final_decoder_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(BehaviorVersion, "_behavior_version", model_dsm_dec6["behavior_version"])
    model = _model(_DELAY_FRAMES, dec_aux_layers=[2])
    decoder = model.decoder
    assert isinstance(decoder, DsmDecoder)
    backbone = decoder.transformer.backbone

    # the auxiliary decoder head on the last layer gets the parameters of the final decoder head
    heads = (
        (backbone.final_layer_norm, backbone.dec_aux_final_layer_norm_2),
        (backbone.logits, backbone.dec_aux_logits_2),
    )
    with torch.no_grad():
        for final, auxiliary in heads:
            for (_, source), (_, target) in zip(final.named_parameters(), auxiliary.named_parameters()):
                _raw(target).copy_(_raw(source))

    losses = _losses(dsm_training, model)
    final_loss, auxiliary_loss = losses["ce"], losses["ce_2"]

    assert (auxiliary_loss.as_error, auxiliary_loss.scale) == (final_loss.as_error, final_loss.scale)
    assert auxiliary_loss.use_normalized_loss == final_loss.use_normalized_loss
    assert _num_targets(auxiliary_loss) == _num_targets(final_loss)
    torch.testing.assert_close(_total(auxiliary_loss), _total(final_loss), rtol=1e-5, atol=1e-5)

    # the label smoothing changes only the gradient of a loss
    want_gradient = _gradient(final_loss, backbone.logits.weight)
    got_gradient = _gradient(auxiliary_loss, backbone.dec_aux_logits_2.weight)
    torch.testing.assert_close(got_gradient, want_gradient, rtol=1e-5, atol=1e-7)


def test_the_frame_error_rate_of_every_decoder_head_counts_the_wrong_alignment_labels_of_that_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(BehaviorVersion, "_behavior_version", model_dsm_dec6["behavior_version"])
    model = _model(_DELAY_FRAMES, dec_aux_layers=[1], logits_with_bias=True)
    decoder = model.decoder
    assert isinstance(decoder, DsmDecoder)
    backbone = decoder.transformer.backbone

    # the final decoder head gives the blank at every alignment step and the auxiliary decoder head gives label 0
    with torch.no_grad():
        for head, alignment_label in ((backbone.logits, model.blank_idx), (backbone.dec_aux_logits_1, 0)):
            _raw(head.weight).zero_()
            _raw(head.bias).zero_()
            _raw(head.bias)[alignment_label] = 1.0

    losses = _losses(dsm_training, model)
    final_error, auxiliary_error = losses["fer"], losses["fer_1"]
    assert auxiliary_error.as_error
    assert _num_targets(auxiliary_error) == _num_targets(final_error)

    # the blank is wrong at the 5 output labels of the two fixed alignments
    assert int(_total(final_error)) == 5

    # label 0 is wrong at every alignment step
    assert int(_total(auxiliary_error)) == _num_targets(auxiliary_error)
