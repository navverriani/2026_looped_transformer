from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from returnn.tensor import Dim, batch_dim
from returnn_common.datasets_old_2022_10.interface import DatasetConfig
from sisyphus import tk

from i6_experiments.users.sheremeta.datasets.fixed_alignment import ALIGNMENT_KEY, AUDIO_KEY, SEGMENT_FIRST
from i6_experiments.users.sheremeta.datasets.postprocessors.ctc import CtcAlignmentPostprocessorV1
from i6_experiments.users.zeyer.datasets.utils.spm import SentencePieceModel


class FixedAlignmentDataset(DatasetConfig):
    """
    Joins the audio of a reader with the fixed alignment that is built from the CTC alignment of every utterance.
    """

    def __init__(
        self,
        *,
        reader: DatasetConfig,
        ctc_alignment_hdfs: Sequence[tk.Path],
        vocab: SentencePieceModel,
        alignment_vocab_options: Dict[str, Any],
        layout: str,
        sample_rate: int,
        frame_length_ms: int,
        num_workers: int,
        buffer_size: int,
        train_vocab: Optional[SentencePieceModel] = None,
        speed_factors: Optional[Sequence[float]] = None,
        segment_frame: str = SEGMENT_FIRST,
        peak_normalization: bool = True,
    ):
        """
        :param reader: the dataset that gives the waveform and the transcript of every utterance
        :param ctc_alignment_hdfs: the HDF files with the CTC alignments of all training and evaluation utterances
        :param vocab: the vocabulary of the CTC alignments and of the output labels
        :param alignment_vocab_options: RETURNN options of the fixed alignment's vocabulary (blank is the last label)
        :param layout: the layout of the fixed alignment (label-onset or word-packed)
        :param sample_rate: sample rate of the audio
        :param frame_length_ms: length of an encoder frame in ms
        :param num_workers: worker processes of the training dataset
        :param buffer_size: utterances that every worker of the training dataset prepares ahead
        :param train_vocab: the vocabulary that tokenizes the transcripts in training (None for ``vocab``)
        :param speed_factors: the speed factors of speed perturbation in training (None for no speed perturbation)
        :param segment_frame: the frame of its segment that an output label is on (first or last)
        :param peak_normalization: whether the audio is scaled to a peak of 1
        """
        super().__init__()
        self.reader = reader
        self.ctc_alignment_hdfs = list(ctc_alignment_hdfs)
        self.vocab = vocab
        self.alignment_vocab_options = alignment_vocab_options
        self.layout = layout
        self.sample_rate = sample_rate
        self.frame_length_ms = frame_length_ms
        self.num_workers = num_workers
        self.buffer_size = buffer_size
        self.train_vocab = train_vocab
        self.speed_factors = speed_factors
        self.segment_frame = segment_frame
        self.peak_normalization = peak_normalization

        # the training config sets this when its settings name an audio function for the reader
        self.train_audio_preprocess: Optional[Any] = None

        self._time_dim = Dim(None, name="time", kind=Dim.Types.Spatial)
        self._feature_dim = Dim(1, name="audio", kind=Dim.Types.Feature)
        self._alignment_spatial_dim = Dim(None, name="alignment_spatial", kind=Dim.Types.Spatial)
        self._alignment_dim = Dim(vocab.get_num_classes() + 1, name="alignment_vocab", kind=Dim.Types.Feature)

    def get_default_input(self) -> str:
        """
        :return: the key of the audio
        """
        return AUDIO_KEY

    def get_default_target(self) -> str:
        """
        :return: the key of the fixed alignment
        """
        return ALIGNMENT_KEY

    def get_extern_data(self) -> Dict[str, Dict[str, Any]]:
        """
        :return: RETURNN's description of the audio and of the fixed alignment
        """
        return {
            AUDIO_KEY: {"dim_tags": [batch_dim, self._time_dim, self._feature_dim]},
            ALIGNMENT_KEY: {
                "dim_tags": [batch_dim, self._alignment_spatial_dim],
                "sparse_dim": self._alignment_dim,
                "vocab": self.alignment_vocab_options,
            },
        }

    def get_train_dataset(self) -> Dict[str, Any]:
        """
        :return: RETURNN options of the training dataset
        """
        assert self.train_audio_preprocess is None, "speed perturbation goes through speed_factors"

        # every worker reads its own share of the utterances
        return {
            "class": "MultiProcDataset",
            "dataset": self._with_fixed_alignment(self.reader.get_train_dataset(), training=True),
            "num_workers": self.num_workers,
            "buffer_size": self.buffer_size,
            "sharding_method": "dedicated",
        }

    def get_eval_datasets(self) -> Dict[str, Dict[str, Any]]:
        """
        :return: RETURNN options of every evaluation dataset by its name
        """
        return {
            name: self._with_fixed_alignment(reader, training=False)
            for name, reader in self.reader.get_eval_datasets().items()
        }

    def get_main_name(self) -> str:
        """
        :return: the name of the reader's main dataset
        """
        return self.reader.get_main_name()

    def get_main_dataset(self) -> Dict[str, Any]:
        """
        :return: RETURNN options of the reader's main dataset with the fixed alignment
        """
        return self._with_fixed_alignment(self.reader.get_main_dataset(), training=False)

    def _with_fixed_alignment(self, reader: Dict[str, Any], *, training: bool) -> Dict[str, Any]:
        """
        :param reader: RETURNN options of one dataset of the reader
        :param training: whether the dataset is the training dataset
        :return: RETURNN options of a dataset with the audio and the fixed alignment of every utterance
        """
        # a reader that changes the speed would move the audio away from its alignment
        assert not (reader.get("audio") or {}).get("pre_process"), "the reader must not change the audio"

        vocab = self.train_vocab if training and self.train_vocab is not None else self.vocab
        num_labels = self.vocab.get_num_classes()

        # no delay here (framewise_training shifts the fixed alignment by the decoder's delay_frames)
        postprocessor = CtcAlignmentPostprocessorV1(
            vocab_options=vocab.get_opts(),
            sample_rate=self.sample_rate,
            frame_length_ms=self.frame_length_ms,
            delay_frames=0,
            speed_factors=self.speed_factors if training else None,
            delay_frames_choices=None,
            peak_normalization=self.peak_normalization,
            audio_delay_pad=False,
            ctc_alignment_hdfs=self.ctc_alignment_hdfs,
            layout=self.layout,
            alignment_dim=num_labels + 1,
            blank_id=num_labels,
            word_token_id=None,
            segment_frame=self.segment_frame,
        )

        return {
            "class": "PostprocessingDataset",
            "dataset": reader,
            "map_seq_stream": postprocessor,
            "map_outputs": {
                AUDIO_KEY: {"dims": [self._time_dim, self._feature_dim], "dtype": "float32"},
                ALIGNMENT_KEY: {
                    "dims": [self._alignment_spatial_dim],
                    "sparse_dim": self._alignment_dim,
                    "dtype": "int32",
                },
            },
            "seq_ordering": "default",
        }
