from __future__ import annotations

import math
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import pytest
import sentencepiece
import soundfile
from returnn.__main__ import load_data
from returnn.config import Config, global_config_ctx
from returnn.datasets.basic import Dataset, init_dataset
from returnn.datasets.util.vocabulary import Vocabulary
from returnn.tensor import Tensor
from returnn_common.datasets_old_2022_10.interface import DatasetConfigStatic
from sisyphus import tk

from i6_experiments.users.sheremeta.datasets.fixed_alignment import LABEL_ONSET
from i6_experiments.users.zeyer.datasets.utils.spm import SentencePieceModel
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.aed import aed_model_def, aed_training
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.ctc import speed_pert_librosa_config
from i6_experiments.users.zeyer.model_interfaces import ModelDefWithCfg
from i6_experiments.users.zeyer.utils.dict_update import dict_update_deep

from looped_transformer_2026.configs import config_aed_packed_muon, model_aed_dec6
from looped_transformer_2026.datasets import FixedAlignmentDataset
from looped_transformer_2026.train import returnn_config

_SAMPLE_RATE = 16000
_FRAME_LENGTH_MS = 60
# samples per frame at this frame length
_STRIDE = 960
# frames between the output labels of a CTC alignment
_SPACING = 3
_WORDS = "THE QUICK BROWN FOX JUMPS OVER LAZY DOG".split()
# the utterance whose CTC alignment has fewer frames than its transcript has output labels
_LONG = "long"


def _spm(tmp_path: Path) -> sentencepiece.SentencePieceProcessor:
    """
    Trains a small unigram model.

    :param tmp_path: directory for the corpus and the model
    :return: the processor of the model in ``spm.model``
    """
    corpus = tmp_path / "corpus.txt"
    rng = np.random.RandomState(0)
    corpus.write_text("".join(" ".join(rng.choice(_WORDS, 8)) + "\n" for _ in range(300)))
    sentencepiece.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(tmp_path / "spm"),
        vocab_size=60,
        model_type="unigram",
        character_coverage=1.0,
        hard_vocab_limit=False,
        minloglevel=2,
    )

    return sentencepiece.SentencePieceProcessor(model_file=str(tmp_path / "spm.model"))


def _texts() -> Dict[str, str]:
    """
    :return: a transcript of a few words by seq tag
    """
    rng = np.random.RandomState(1)
    texts = {f"seq_{index}": " ".join(rng.choice(_WORDS, 3 + index)) for index in range(4)}

    return {**texts, _LONG: " ".join(_WORDS)}


def _num_samples(sp: sentencepiece.SentencePieceProcessor, text: str) -> int:
    """
    :param sp: the processor of the output labels
    :param text: the transcript of an utterance
    :return: samples of audio that leave room for one output label per character at half the speed
    """
    num_frames = 2 * (_SPACING * len(sp.encode(text)) + len(text) + 3)

    return num_frames * _STRIDE - 100


def _reader(tmp_path: Path, sp: sentencepiece.SentencePieceProcessor, texts: Dict[str, str]) -> DatasetConfigStatic:
    """
    Writes a zip in the layout of RETURNN's OggZipDataset with one recording of noise per utterance.

    :param tmp_path: directory for the zip
    :param sp: the processor of the output labels
    :param texts: the transcript of every utterance by its seq tag
    :return: a reader of the zip for the training and for one evaluation dataset
    """
    entries: List[Dict[str, Any]] = []
    with zipfile.ZipFile(tmp_path / "audio.zip", "w") as zf:
        for index, (tag, text) in enumerate(texts.items()):
            num_samples = _num_samples(sp, text)
            noise = (np.random.RandomState(index).randn(num_samples) * 0.1).astype(np.float32)
            soundfile.write(tmp_path / f"{tag}.wav", noise, _SAMPLE_RATE)
            zf.write(tmp_path / f"{tag}.wav", f"audio/{tag}.wav")
            duration = num_samples / _SAMPLE_RATE
            entries.append({"text": text, "duration": duration, "file": f"{tag}.wav", "seq_name": tag})

        zf.writestr("audio.txt", repr(entries))

    opts: Dict[str, Any] = {
        "class": "OggZipDataset",
        "path": str(tmp_path / "audio.zip"),
        "audio": {"features": "raw", "sample_rate": _SAMPLE_RATE, "peak_normalization": False, "preemphasis": None},
        "targets": None,
    }
    evaluation = {**opts, "seq_ordering": "sorted_reverse"}

    return DatasetConfigStatic(
        main_name="dev",
        main_dataset=evaluation,
        extern_data={},
        train_dataset={**opts, "seq_ordering": "laplace:.1000"},
        eval_datasets={"dev": evaluation},
    )


def _ctc_alignment_hdf(tmp_path: Path, sp: sentencepiece.SentencePieceProcessor, texts: Dict[str, str]) -> tk.Path:
    """
    Writes CTC alignments in RETURNN's HDF layout with every output label on two frames after a blank one.

    :param tmp_path: directory for the file
    :param sp: the processor of the output labels
    :param texts: the transcript of every utterance by its seq tag
    :return: the file
    """
    alignments: Dict[str, np.ndarray] = {}
    for tag, text in texts.items():
        labels = sp.encode(text)
        alignment = np.full(_SPACING * len(labels) + 1, sp.vocab_size(), dtype=np.int32)
        for index, label in enumerate(labels):
            alignment[_SPACING * index + 1 : _SPACING * index + 3] = label

        alignments[tag] = alignment

    # three frames cannot hold the output labels of the long transcript
    alignments[_LONG] = alignments[_LONG][:3]

    with h5py.File(tmp_path / "alignments.hdf", "w") as f:
        f.create_dataset("inputs", data=np.concatenate(list(alignments.values())))
        f.create_dataset("seqLengths", data=np.array([[len(a)] for a in alignments.values()], dtype=np.int32))
        f.create_dataset("seqTags", data=np.array([tag.encode("utf-8") for tag in alignments]))

    return tk.Path(str(tmp_path / "alignments.hdf"))


def _dataset(
    tmp_path: Path,
    sp: sentencepiece.SentencePieceProcessor,
    texts: Dict[str, str],
    *,
    subword_sampling: bool = False,
    speed_factors: Optional[Sequence[float]] = None,
) -> FixedAlignmentDataset:
    """
    :param tmp_path: directory for the files of the dataset
    :param sp: the processor of the output labels
    :param texts: the transcript of every utterance by its seq tag
    :param subword_sampling: whether training samples the output labels of a transcript
    :param speed_factors: the speed factors of speed perturbation in training (None for no speed perturbation)
    :return: the dataset in the label-onset layout with two workers
    """
    model_file = tk.Path(str(tmp_path / "spm.model"))
    num_labels = sp.vocab_size()

    # every segmentation of a word is equally likely at alpha 0
    sampling = SentencePieceModel(num_labels, model_file, other_opts={"enable_sampling": True, "alpha": 0.0})

    # the vocabulary of the fixed alignment holds the blank after the output labels
    labels = {sp.id_to_piece(index): index for index in range(num_labels)}
    vocab_file = tmp_path / "alignment_vocab.txt"
    vocab_file.write_text(repr({**labels, "<blank>": num_labels}))

    return FixedAlignmentDataset(
        reader=_reader(tmp_path, sp, texts),
        ctc_alignment_hdfs=[_ctc_alignment_hdf(tmp_path, sp, texts)],
        vocab=SentencePieceModel(num_labels, model_file),
        alignment_vocab_options={"class": "Vocabulary", "vocab_file": str(vocab_file), "unknown_label": None},
        layout=LABEL_ONSET,
        sample_rate=_SAMPLE_RATE,
        frame_length_ms=_FRAME_LENGTH_MS,
        num_workers=2,
        buffer_size=2,
        train_vocab=sampling if subword_sampling else None,
        speed_factors=speed_factors,
    )


def _read(dataset: Dataset) -> Dict[str, Tuple[int, List[int]]]:
    """
    :param dataset: a dataset with the audio and the fixed alignment of every utterance
    :return: the samples of audio and the fixed alignment of every utterance by its seq tag
    """
    dataset.init_seq_order(epoch=1)
    utterances: Dict[str, Tuple[int, List[int]]] = {}
    index = 0
    while dataset.is_less_than_num_seqs(index):
        dataset.load_seqs(index, index + 1)
        audio = dataset.get_data(index, "data")
        assert audio.ndim == 2 and audio.shape[1] == 1, audio.shape

        utterances[dataset.get_tag(index)] = (audio.shape[0], dataset.get_data(index, "alignment").tolist())
        index += 1

    return utterances


def _fitting(sp: sentencepiece.SentencePieceProcessor, texts: Dict[str, str]) -> Dict[str, Tuple[int, List[int]]]:
    """
    Places every output label on the first frame of its segment with the size of the vocabulary as the blank id.

    :param sp: the processor of the output labels
    :param texts: the transcript of every utterance by its seq tag
    :return: the samples of audio and the fixed alignment of every utterance whose transcript fits its CTC alignment
    """
    utterances: Dict[str, Tuple[int, List[int]]] = {}
    for tag, text in texts.items():
        if tag == _LONG:
            continue

        num_samples = _num_samples(sp, text)
        alignment = [sp.vocab_size()] * math.ceil(num_samples / _STRIDE)
        for index, label in enumerate(sp.encode(text)):
            alignment[_SPACING * index + 1] = label

        utterances[tag] = (num_samples, alignment)

    return utterances


def test_training_reads_the_audio_with_the_fixed_alignment_of_every_utterance_that_fits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    sp, texts = _spm(tmp_path), _texts()
    dataset = _dataset(tmp_path, sp, texts)

    assert _read(init_dataset(dataset.get_train_dataset())) == _fitting(sp, texts)

    # the blank is the last label of the vocabulary that a model gets with the fixed alignment
    target = Tensor("alignment", **dataset.get_extern_data()[dataset.get_default_target()])
    assert target.sparse_dim is not None

    vocab = target.sparse_dim.vocab
    assert isinstance(vocab, Vocabulary) and vocab.num_labels == sp.vocab_size() + 1


def test_only_training_changes_the_speed_and_samples_the_output_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    sp, texts = _spm(tmp_path), _texts()
    blank = sp.vocab_size()
    dataset = _dataset(tmp_path, sp, texts, subword_sampling=True, speed_factors=[0.5])
    fitting = _fitting(sp, texts)

    # every evaluation dataset keeps the speed and the output labels of the vocabulary
    for opts in [dataset.get_main_dataset(), *dataset.get_eval_datasets().values()]:
        assert _read(init_dataset(opts)) == fitting

    # training halves the audio and spells a transcript in other output labels
    utterances = _read(init_dataset(dataset.get_train_dataset()))
    assert set(utterances) == set(fitting)

    sampled: Dict[str, List[int]] = {}
    for tag, (num_samples, alignment) in utterances.items():
        assert num_samples == fitting[tag][0] // 2, tag
        assert len(alignment) == math.ceil(num_samples / _STRIDE), tag

        sampled[tag] = [label for label in alignment if label != blank]
        assert sp.decode(sampled[tag]) == texts[tag], tag

    assert sampled != {tag: sp.encode(texts[tag]) for tag in fitting}


def test_the_training_config_loads_the_datasets_and_refuses_a_reader_that_perturbs_the_speed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    sp, texts = _spm(tmp_path), _texts()
    dataset = _dataset(tmp_path, sp, texts)

    # the two fields of a task that the training config takes
    task = SimpleNamespace(train_dataset=dataset, train_epoch_split=1)
    model_def = ModelDefWithCfg(aed_model_def, model_aed_dec6)

    # the settings of the AED training make the reader perturb the speed
    with pytest.raises(AssertionError, match="speed_factors"):
        returnn_config(task, model_def, aed_training, config_aed_packed_muon)

    reader_settings = ["__train_audio_preprocess", "speed_pert_discrete_values"]
    settings = dict_update_deep(config_aed_packed_muon, None, reader_settings)
    written, _ = returnn_config(task, model_def, aed_training, settings)

    # black is not installed where the tests run
    written.black_formatting = False
    written.write(str(tmp_path / "returnn.config"))

    # the datasets as a training loads them from its config file
    config = Config()
    config.load_file(str(tmp_path / "returnn.config"))
    with global_config_ctx(config):
        train, _ = load_data(config, 0, "train")
        assert train is not None

        dev = init_dataset(config.typed_value("eval_datasets")["dev"], default_kwargs={"name": "dev"})
        utterances = [_read(train), _read(dev)]

    assert utterances == [_fitting(sp, texts)] * 2

    # a reader that perturbs the speed by its own option is refused as well
    dataset.reader.get_train_dataset()["audio"]["pre_process"] = speed_pert_librosa_config
    with pytest.raises(AssertionError, match="reader"):
        dataset.get_train_dataset()
