from __future__ import annotations

from typing import Any, Dict, Sequence

import pytest
import returnn.frontend as rf
import torch
from returnn.frontend.decoder.transformer import FeedForwardGated
from returnn.tensor import Dim, single_step_dim
from returnn.util.basic import BehaviorVersion

from i6_experiments.users.sheremeta.nn_rf.decoder.cached_self_attention import CachedRotaryPosCausalSelfAttention
from i6_experiments.users.sheremeta.nn_rf.decoder.transformer_decoder import TransformerDecoderV1
from i6_experiments.users.zeyer.nn_rf.decoder.streaming.base import StreamingModel
from i6_experiments.users.zeyer.nn_rf.decoder.streaming.framewise import model_recog
from i6_experiments.users.zeyer.utils.dict_update import dict_update_deep

from looped_transformer_2026.configs import enc_conformer_l16, model_aed_dec6
from looped_transformer_2026.decoder import DsmDecoder

rf.select_backend_torch()

_ENC_DIM, _MODEL_DIM, _HEADS = 24, 32, 2
# 17 output labels and the blank as the last alignment label
_NUM_ALIGNMENT_LABELS = 18
# RMS normalization, the gated feed-forward network and the rotary position encoding
_ROTARY: Dict[str, Any] = dict(
    norm=rf.RMSNorm,
    ff=FeedForwardGated,
    self_att=rf.build_dict(CachedRotaryPosCausalSelfAttention, with_bias=True),
    pos_enc=None,
)


@pytest.fixture(autouse=True)
def _evaluation_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Every test runs with the behavior version of the models of this repository. It runs without dropout and draws the
    same random numbers.

    :param monkeypatch: sets the behavior version for one test
    """
    monkeypatch.setattr(BehaviorVersion, "_behavior_version", model_aed_dec6["behavior_version"])
    rf.init_train_step_run_ctx(train_flag=False, step=0, epoch=1)
    torch.manual_seed(0)


def _time_dim(batch_dim: Dim, lens: Sequence[int]) -> Dim:
    """
    :param batch_dim: the dim of the utterances
    :param lens: the number of positions of every utterance
    :return: the dim of the positions
    """
    sizes = rf.convert_to_tensor(torch.tensor(lens, dtype=torch.int32), dims=[batch_dim])

    return Dim(None, name="time", dyn_size_ext=sizes)


def _transformer(**options: Any) -> Dict[str, Any]:
    """
    :param options: options of the Transformer decoder besides its sizes
    :return: the build dict of a Transformer decoder of two layers without dropout
    """
    return rf.build_dict(
        TransformerDecoderV1, model_dim=_MODEL_DIM, num_layers=2, num_heads=_HEADS, dropout=0.0, **options
    )


def _decoder(*, label_embedding_scale: float = 1.0, **options: Any) -> DsmDecoder:
    """
    :param label_embedding_scale: the factor on the embedded previous alignment label
    :param options: options of the Transformer decoder besides its sizes
    :return: a DSM decoder whose blank is the last alignment label. Every call with the same options builds the same
        parameters.
    """
    rf.set_random_seed(0)

    return DsmDecoder(
        encoder_dim=Dim(_ENC_DIM, name="encoder"),
        vocab_dim=Dim(_NUM_ALIGNMENT_LABELS, name="alignment_labels"),
        chunk_size=0,
        eoc_idx=_NUM_ALIGNMENT_LABELS - 1,
        transformer=_transformer(**options),
        label_embedding_scale=label_embedding_scale,
    )


def _model(
    delay_frames: int,
    *,
    dec_aux_layers: Sequence[int] = (),
    aux_ctc_layers: Sequence[int] = (),
    bos_idx: int = 0,
    logits_with_bias: bool = False,
) -> StreamingModel:
    """
    :param delay_frames: the alignment delay in frames
    :param dec_aux_layers: the decoder layers that get an auxiliary decoder head
    :param aux_ctc_layers: the encoder layers that get an auxiliary CTC head
    :param bos_idx: the index of the BOS label
    :param logits_with_bias: whether the output projection of every decoder head has a bias
    :return: a DSM with a small Conformer encoder of two layers and a DSM decoder with the rotary position encoding
    """
    small = {"input_layer.out_dims": [4, 4, 4], "num_layers": 2, "out_dim": _ENC_DIM, "encoder_layer.num_heads": _HEADS}
    transformer = _transformer(dec_aux_layers=list(dec_aux_layers), logits_with_bias=logits_with_bias, **_ROTARY)
    decoder = rf.build_dict(DsmDecoder, transformer=transformer, delay_frames=delay_frames)
    rf.set_random_seed(0)

    return StreamingModel(
        target_dim_ext=Dim(_NUM_ALIGNMENT_LABELS, name="alignment_labels"),
        chunk_size=0,
        enc_build_dict=dict_update_deep(enc_conformer_l16, small),
        dec_build_dict=decoder,
        enc_aux_logits=aux_ctc_layers,
        bos_idx=bos_idx,
    )


def test_the_dsm_builds_the_dsm_decoder_on_its_encoder_frames_and_its_alignment_labels() -> None:
    model = _model(delay_frames=2)
    decoder = model.decoder
    assert isinstance(decoder, DsmDecoder)

    # the adapter maps the encoder frames of the DSM to the decoder dimension
    assert decoder.adapter.in_dim is model.encoder.out_dim
    assert decoder.adapter.out_dim is decoder.transformer.model_dim

    # the embedding matrix and the logits have the alignment labels of the DSM
    assert decoder.transformer.target_dim is model.target_dim_ext
    assert decoder.transformer.out_dim is model.target_dim_ext

    # the training and decoding functions of the DSM apply the alignment delay and normalize the logits
    assert decoder.delay_frames == 2
    assert not decoder.returns_log_probs


def test_the_decoder_stepped_over_the_frames_gives_the_logits_of_its_call_over_all_frames() -> None:
    beam_dim, batch_dim = Dim(2, name="beam"), Dim(3, name="batch")
    labels_raw = torch.randint(_NUM_ALIGNMENT_LABELS, (2, 3, 7))
    frames_raw = torch.randn(3, 7, _ENC_DIM)

    for name, options in (("RETURNN's defaults", {}), ("rotary position encoding", _ROTARY)):
        decoder = _decoder(**options)
        vocab_dim, encoder_dim = decoder.transformer.target_dim, decoder.adapter.in_dim
        time_dim = _time_dim(batch_dim, [7, 7, 7])
        labels = rf.convert_to_tensor(labels_raw, dims=[beam_dim, batch_dim, time_dim], sparse_dim=vocab_dim)
        frames = rf.convert_to_tensor(frames_raw, dims=[batch_dim, time_dim, encoder_dim])

        # the hypotheses of an utterance have alignment labels of their own and the encoder frames of the utterance
        with torch.no_grad():
            state = decoder.default_initial_state(batch_dims=[beam_dim, batch_dim])
            logits, _state = decoder(labels, frames, spatial_dim=time_dim, state=state)
            want = logits.copy_compatible_to_dims_raw([beam_dim, batch_dim, time_dim, vocab_dim])

            state = decoder.default_initial_state(batch_dims=[beam_dim, batch_dim])
            for frame in range(7):
                label = rf.convert_to_tensor(labels_raw[:, :, frame], dims=[beam_dim, batch_dim], sparse_dim=vocab_dim)
                encoder_frame = rf.convert_to_tensor(frames_raw[:, frame], dims=[batch_dim, encoder_dim])
                logits, state = decoder(label, encoder_frame, spatial_dim=single_step_dim, state=state)
                got = logits.copy_compatible_to_dims_raw([beam_dim, batch_dim, vocab_dim])
                torch.testing.assert_close(got, want[:, :, frame], rtol=1e-4, atol=1e-4, msg=f"{name}, frame {frame}")


def test_the_logits_are_those_of_the_transformer_decoder_on_the_sum_at_the_decoder_input() -> None:
    # the Transformer decoder scales the sum at the decoder input
    decoder = _decoder(label_embedding_scale=3.0, input_embedding_scale=2.0, **_ROTARY)
    transformer, adapter = decoder.transformer, decoder.adapter
    vocab_dim, encoder_dim, model_dim = transformer.target_dim, adapter.in_dim, transformer.model_dim
    batch_dim = Dim(3, name="batch")
    time_dim = _time_dim(batch_dim, [6, 6, 6])
    labels_raw, frames_raw = torch.randint(_NUM_ALIGNMENT_LABELS, (3, 6)), torch.randn(3, 6, _ENC_DIM)
    labels = rf.convert_to_tensor(labels_raw, dims=[batch_dim, time_dim], sparse_dim=vocab_dim)
    frames = rf.convert_to_tensor(frames_raw, dims=[batch_dim, time_dim, encoder_dim])
    out_dims = [batch_dim, time_dim, vocab_dim]
    assert adapter.bias is not None

    with torch.no_grad():
        # the factor is on the embedded previous alignment label and not on the encoder frame after the adapter
        matrix = transformer.text_embedding.weight.copy_compatible_to_dims_raw([vocab_dim, model_dim])
        weight = adapter.weight.copy_compatible_to_dims_raw([encoder_dim, model_dim])
        bias = adapter.bias.copy_compatible_to_dims_raw([model_dim])
        summed_raw = 3.0 * matrix[labels_raw] + frames_raw @ weight + bias
        summed = rf.convert_to_tensor(summed_raw, dims=[*out_dims[:2], model_dim])
        want, _hidden, _aux = transformer(summed, spatial_dim=time_dim)

        state = decoder.default_initial_state(batch_dims=[batch_dim])
        got, _state = decoder(labels, frames, spatial_dim=time_dim, state=state)

    got_raw, want_raw = got.copy_compatible_to_dims_raw(out_dims), want.copy_compatible_to_dims_raw(out_dims)
    torch.testing.assert_close(got_raw, want_raw, rtol=1e-5, atol=1e-5)


def test_the_call_with_the_auxiliary_decoder_heads_gives_the_logits_of_every_decoder_head() -> None:
    decoder = _decoder(label_embedding_scale=3.0, dec_aux_layers=[1], **_ROTARY)
    transformer = decoder.transformer
    vocab_dim, encoder_dim = transformer.target_dim, decoder.adapter.in_dim
    batch_dim = Dim(3, name="batch")
    time_dim = _time_dim(batch_dim, [6, 6, 6])
    labels_raw, frames_raw = torch.randint(_NUM_ALIGNMENT_LABELS, (3, 6)), torch.randn(3, 6, _ENC_DIM)
    labels = rf.convert_to_tensor(labels_raw, dims=[batch_dim, time_dim], sparse_dim=vocab_dim)
    frames = rf.convert_to_tensor(frames_raw, dims=[batch_dim, time_dim, encoder_dim])
    out_dims = [batch_dim, time_dim, vocab_dim]

    with torch.no_grad():
        got, got_aux = decoder.call_with_aux(labels, frames, spatial_dim=time_dim)

        # the final decoder head as in the call from the decoder state before the first alignment step
        state = decoder.default_initial_state(batch_dims=[batch_dim])
        want, _state = decoder(labels, frames, spatial_dim=time_dim, state=state)

        # the auxiliary decoder head on the output of its layer
        decoder_input = 3.0 * transformer.embed_labels(labels) + decoder.adapter(frames)
        _hidden, layer_outputs = transformer.hidden(decoder_input, spatial_dim=time_dim, with_aux=True)
        want_aux = transformer.aux_logits(1, layer_outputs[1])

    assert list(got_aux) == [1]
    for name, got_logits, want_logits in (("final", got, want), ("auxiliary", got_aux[1], want_aux)):
        got_raw = got_logits.copy_compatible_to_dims_raw(out_dims)
        want_raw = want_logits.copy_compatible_to_dims_raw(out_dims)
        torch.testing.assert_close(got_raw, want_raw, rtol=1e-5, atol=1e-5, msg=f"{name} decoder head")


def test_the_greedy_decoding_of_the_dsm_runs_on_the_dsm_decoder() -> None:
    model = _model(delay_frames=2)
    batch_dim, audio_dim = Dim(2, name="batch"), Dim(1, name="audio")
    # half a second and 0.35 seconds of audio at 16 kHz
    time_dim = _time_dim(batch_dim, [8_000, 5_600])
    raw = torch.randn(2, 8_000, 1) * 0.1
    audio = rf.convert_to_tensor(raw, dims=[batch_dim, time_dim, audio_dim], feature_dim=audio_dim)

    with torch.no_grad():
        _labels, seq_log_prob, _spatial_dim, beam_dim = model_recog(model=model, data=audio, data_spatial_dim=time_dim)

    # one hypothesis per utterance with the log probability of its alignment
    assert beam_dim.dimension == 1
    log_prob = seq_log_prob.copy_compatible_to_dims_raw([beam_dim, batch_dim])
    assert bool(torch.isfinite(log_prob).all()) and bool((log_prob <= 0.0).all()), log_prob
