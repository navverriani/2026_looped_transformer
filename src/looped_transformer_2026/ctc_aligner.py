from __future__ import annotations

from typing import List, Tuple

from sisyphus import tk

from i6_experiments.users.sheremeta.alignment.ctc import ctc_align_dataset
from i6_experiments.users.zeyer.datasets.librispeech import LibrispeechOggZip, _raw_audio_opts
from i6_experiments.users.zeyer.datasets.loquacious import get_vocab_by_str
from i6_experiments.users.zeyer.datasets.utils.spm import SentencePieceModel
from i6_experiments.users.zeyer.experiments.exp2026_05_26_base_fzj import train
from i6_experiments.users.zeyer.model_interfaces import ModelWithCheckpoint
from i6_experiments.users.zeyer.utils.sis_setup import disable_register_output


def ctc_aligner_vocab() -> SentencePieceModel:
    """
    Builds the vocabulary of the CTC aligner and of its CTC alignments.

    :return: the vocabulary whose SentencePiece model is the output of the SentencePiece training on the Loquacious
        transcripts
    """
    # no output of the vocabulary function is registered, so only the SentencePiece training enters the graph
    with disable_register_output():
        vocab = get_vocab_by_str("spm10k")
    assert isinstance(vocab, SentencePieceModel)

    return vocab


def _ctc_aligner() -> Tuple[ModelWithCheckpoint, int]:
    """
    Takes the CTC aligner from the Loquacious training run ``base`` (``train`` in
    ``users/zeyer/experiments/exp2026_05_26_base_fzj.py``).

    :return: the model with the checkpoint of the last sub-epoch of the training run, and the number of the encoder
        layer whose auxiliary CTC head computes the CTC alignments
    """
    # no output of the training function is registered, so only the training job enters the graph
    with disable_register_output():
        training, _, ctc_layer = train("base", {})

    return training.get_last_fixed_epoch(), ctc_layer


def _librispeech(main_key: str) -> LibrispeechOggZip:
    """
    Builds the dataset that the CTC aligner aligns.

    :param main_key: the start of the names of the LibriSpeech subsets (``train`` or ``dev``)
    :return: the audio of every utterance of these subsets with its transcript in the vocabulary of the CTC aligner
    """
    # audio without peak normalization, as in the training of the CTC aligner
    audio = {**_raw_audio_opts, "peak_normalization": False}

    return LibrispeechOggZip(audio=audio, audio_dim=1, vocab=ctc_aligner_vocab(), main_key=main_key)


def librispeech_ctc_alignments(*, num_train_shards: int, alias: str) -> List[tk.Path]:
    """
    Aligns LibriSpeech with the CTC aligner.

    :param num_train_shards: number of forward jobs that align the training utterances
    :param alias: prefix for the names of the sisyphus aliases and outputs
    :return: the HDF with the CTC alignments of the training utterances, then the HDF of dev-clean and dev-other
    """
    model, ctc_layer = _ctc_aligner()

    return [
        ctc_align_dataset(
            _librispeech(main_key), model, aux_ctc_layer=ctc_layer, num_shards=num_shards, alias=f"{alias}/{main_key}"
        )
        for main_key, num_shards in (("train", num_train_shards), ("dev", 1))
    ]
