from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import returnn.frontend as rf
from returnn.tensor import Dim, Tensor

from i6_experiments.users.sheremeta.nn_rf.decoder.transformer_decoder import TransformerDecoderV1
from i6_experiments.users.zeyer.nn_rf.decoder.streaming.base import (
    StreamingModel,
    label_smoothed_log_probs,
    mark_frame_error,
    rna_targets_on_enc_spatial,
)


class DsmDecoder(rf.Module):
    """
    The decoder of the DSM. A Transformer decoder reads the sum at the decoder input. This sum is the embedded previous
    alignment label plus the encoder frame after the adapter.
    """

    def __init__(
        self,
        *,
        encoder_dim: Dim,
        vocab_dim: Dim,
        chunk_size: int,
        eoc_idx: int,
        transformer: Dict[str, Any],
        label_embedding_scale: float = 1.0,
        delay_frames: int = 0,
    ):
        """
        :param encoder_dim: the dim of the encoder frames
        :param vocab_dim: the dim of the alignment labels. The blank is the last alignment label.
        :param chunk_size: the number of encoder frames per chunk. The DSM passes it to every decoder. This decoder does
            not read it.
        :param eoc_idx: the index of the last alignment label. The DSM passes it to every decoder. This decoder does not
            read it.
        :param transformer: the build dict of a :class:`TransformerDecoderV1` without cross-attention and without delay
            conditioning. The decoder builds it with the alignment labels as ``target_dim``.
        :param label_embedding_scale: the factor on the embedded previous alignment label. The encoder frame after the
            adapter does not get it.
        :param delay_frames: the alignment delay in frames. The training and the decoding of the DSM read it.
        """
        super().__init__()
        del chunk_size, eoc_idx

        built = rf.build_from_dict(transformer, target_dim=vocab_dim)
        assert isinstance(built, TransformerDecoderV1), f"the build dict builds a {type(built).__name__}"

        self.transformer = built
        self.adapter = rf.Linear(encoder_dim, built.model_dim)
        self.label_embedding_scale = label_embedding_scale
        self.delay_frames = delay_frames
        self.returns_log_probs = False

    def default_initial_state(self, *, batch_dims: Sequence[Dim]) -> rf.State:
        """
        :param batch_dims: the batch dims of the alignment labels
        :return: the decoder state before the first alignment step
        """
        return self.transformer.default_initial_state(batch_dims=batch_dims)

    def _decoder_input(self, prev_alignment_labels: Tensor, encoder_frames: Tensor) -> Tensor:
        """
        :param prev_alignment_labels: the previous alignment label of every alignment step
        :param encoder_frames: the encoder frame of every alignment step
        :return: the sum at the decoder input
        """
        embedded = self.transformer.embed_labels(prev_alignment_labels) * self.label_embedding_scale

        return embedded + self.adapter(encoder_frames)

    def __call__(
        self, prev_alignment_labels: Tensor, encoder_frames: Tensor, *, spatial_dim: Dim, state: rf.State
    ) -> Tuple[Tensor, rf.State]:
        """
        :param prev_alignment_labels: the previous alignment label of every alignment step [..., steps] with the
            alignment labels as sparse dim. In one alignment step it has no dim of the steps.
        :param encoder_frames: the encoder frame of every alignment step [batch, steps, encoder dimension]. In one
            alignment step it has no dim of the steps.
        :param spatial_dim: the dim of the alignment steps. It is ``single_step_dim`` for one alignment step.
        :param state: the decoder state from :meth:`default_initial_state` or from an earlier call
        :return: the logits over the alignment labels and the new decoder state
        """
        decoder_input = self._decoder_input(prev_alignment_labels, encoder_frames)

        return self.transformer.call_with_state(decoder_input, spatial_dim=spatial_dim, state=state)

    def call_with_aux(
        self, prev_alignment_labels: Tensor, encoder_frames: Tensor, *, spatial_dim: Dim
    ) -> Tuple[Tensor, Dict[int, Tensor]]:
        """
        Runs the decoder over all alignment steps of every utterance. It starts from the decoder state before the first
        alignment step.

        :param prev_alignment_labels: the previous alignment label of every alignment step [batch, steps] with the
            alignment labels as sparse dim
        :param encoder_frames: the encoder frame of every alignment step [batch, steps, encoder dimension]
        :param spatial_dim: the dim of the alignment steps
        :return: the logits of the final decoder head over the alignment labels. Then the logits of every auxiliary
            decoder head under the number of its layer.
        """
        decoder_input = self._decoder_input(prev_alignment_labels, encoder_frames)
        logits, _hidden, aux = self.transformer(decoder_input, spatial_dim=spatial_dim, with_aux=True)

        return logits, {layer_idx: aux_logits for layer_idx, (aux_logits, _aux_hidden) in aux.items()}


def _log_probs(logits: Tensor, *, axis: Dim) -> Tensor:
    """
    :param logits: the logits of a decoder head
    :param axis: the dim of the alignment labels
    :return: the log probabilities of the alignment labels. Their gradient has the label smoothing of the config option
        ``label_smoothing``.
    """
    return label_smoothed_log_probs(rf.log_softmax(logits, axis=axis), axis=axis)


def dsm_training(
    *, model: StreamingModel, data: Tensor, data_spatial_dim: Dim, targets: Tensor, targets_spatial_dim: Dim
) -> None:
    """
    Marks the losses of a DSM on a fixed alignment. Every decoder head gets a cross-entropy loss and a frame error
    rate. Every auxiliary CTC head gets a CTC loss.

    :param model: the DSM. Its decoder is a :class:`DsmDecoder`.
    :param data: the audio of every utterance [batch, samples] or [batch, samples, 1]
    :param data_spatial_dim: the dim of the samples
    :param targets: the fixed alignment of every utterance [batch, frames] with one alignment label per encoder frame
    :param targets_spatial_dim: the dim of the frames of the fixed alignment
    """
    decoder = model.decoder
    assert isinstance(decoder, DsmDecoder), f"the training needs a DsmDecoder, the DSM has a {type(decoder).__name__}"

    label_dim, blank_idx = model.target_dim_ext, model.blank_idx
    assert blank_idx is not None, "the number of output labels is static"

    collected_outputs: Optional[Dict[str, Tensor]] = {} if model.enc_aux_logits else None
    enc, enc_spatial_dim = model.encode(data, in_spatial_dim=data_spatial_dim, collected_outputs=collected_outputs)
    alignment = rna_targets_on_enc_spatial(
        targets, in_spatial_dim=targets_spatial_dim, enc_spatial_dim=enc_spatial_dim, blank_idx=blank_idx
    )

    # the alignment delay puts zero frames after the encoder frames and blanks before the fixed alignment
    frames, steps_dim, delayed = enc, enc_spatial_dim, alignment
    if decoder.delay_frames > 0:
        delay = decoder.delay_frames
        frames, (steps_dim,) = rf.pad(enc, axes=[enc_spatial_dim], padding=[(0, delay)], value=0.0)
        delayed, _ = rf.pad(
            alignment, axes=[enc_spatial_dim], padding=[(delay, 0)], value=blank_idx, out_dims=[steps_dim]
        )

    prev_alignment_labels = rf.shift_right(delayed, axis=steps_dim, pad_value=model.bos_idx)
    logits, aux_logits = decoder.call_with_aux(prev_alignment_labels, frames, spatial_dim=steps_dim)

    # the names of the final decoder head have no suffix and those of an auxiliary decoder head end in _<layer>
    log_probs = {"": _log_probs(logits, axis=label_dim)}
    for layer_idx, head_logits in aux_logits.items():
        log_probs[f"_{layer_idx}"] = _log_probs(head_logits, axis=label_dim)

    losses: Dict[str, Tuple[Tensor, Dim]] = {}
    for suffix, head_log_probs in log_probs.items():
        mark_frame_error(head_log_probs, targets=delayed, axis=label_dim, name=f"fer{suffix}")

        cross_entropy = rf.cross_entropy(
            target=delayed, estimated=head_log_probs, estimated_type="log-probs", axis=label_dim
        )
        losses[f"ce{suffix}"] = (cross_entropy, steps_dim)

    # the transcript of every auxiliary CTC head is the output labels of the fixed alignment
    if model.enc_aux_logits:
        assert collected_outputs is not None

        output_labels, output_labels_dim = rf.masked_select(
            alignment, mask=alignment != blank_idx, dims=[enc_spatial_dim]
        )
        output_labels.sparse_dim = model.target_dim
        losses.update(
            model.aux_ctc_losses(
                collected_outputs=collected_outputs,
                raw_targets=output_labels,
                raw_spatial_dim=output_labels_dim,
                enc_spatial_dim=enc_spatial_dim,
            )
        )

    # every loss is divided by the number of its alignment steps or output labels in the batch
    for name, (loss, norm_dim) in losses.items():
        loss.mark_as_loss(
            name, custom_inv_norm_factor=norm_dim.get_size_tensor(device=loss.device), use_normalized_loss=True
        )


setattr(dsm_training, "learning_rate_control_error_measure", "ce")
