from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import returnn.frontend as rf
from returnn.tensor import Dim, Tensor

from i6_experiments.users.sheremeta.nn_rf.decoder.transformer_decoder import TransformerDecoderV1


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
