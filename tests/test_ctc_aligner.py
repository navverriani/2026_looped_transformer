from __future__ import annotations

from typing import Any, Dict, List, Set, Tuple

from i6_core.returnn.forward import ReturnnForwardJobV2
from sisyphus import tk

from i6_experiments.users.sheremeta.alignment.shards import MergeHdfShardsJob
from i6_experiments.users.zeyer.datasets.librispeech import _get_librispeech_ogg_zip_dict
from i6_experiments.users.zeyer.datasets.loquacious import get_spm_vocab, get_train_corpus_text, get_vocab_by_str

from looped_transformer_2026.ctc_aligner import ctc_aligner_vocab, librispeech_ctc_alignments

# the LibriSpeech subsets behind the two HDFs of CTC alignments and the number of forward jobs that align them
_SUBSETS = {"train": ["train-clean-100", "train-clean-360", "train-other-500"], "dev": ["dev-clean", "dev-other"]}
_NUM_JOBS = {"train": 3, "dev": 1}

# the jobs of the Loquacious training run of the CTC aligner and of its SentencePiece model
_TRAINING_JOB = "i6_core/returnn/training/ReturnnTrainingJob.WQbKY49ztiXt"
_SPM_JOB = "i6_core/text/label/sentencepiece/train/TrainSentencePieceJob.SZcvHsG1gYNM"


def _registered_outputs() -> Set[str]:
    """
    :return: the names of all outputs that are registered in the sisyphus graph
    """
    return {target.name for target in tk.sis_graph.targets}


def _forward_jobs(alignments: tk.Path) -> List[ReturnnForwardJobV2]:
    """
    :param alignments: the HDF with the CTC alignments of a dataset
    :return: the forward jobs that align the dataset
    """
    creator = alignments.creator
    jobs: List[ReturnnForwardJobV2] = []
    for shard in creator.shards if isinstance(creator, MergeHdfShardsJob) else [alignments]:
        assert isinstance(shard.creator, ReturnnForwardJobV2)
        jobs.append(shard.creator)

    return jobs


def _job_output(file: Any) -> Tuple[str, str]:
    """
    :param file: a file as a job or a RETURNN option holds it
    :return: the id of the job that creates the file and the path of the file in the output folder of that job
    """
    assert isinstance(file, tk.Path) and file.creator is not None, f"{file} is no output of a job"

    return file.creator._sis_id(), file.path


def _settings(job: ReturnnForwardJobV2) -> Dict[str, Any]:
    """
    :param job: a forward job that aligns a dataset or one shard of it
    :return: the checkpoint, the model, the CTC head, the vocabulary and the audio that the job aligns with
    """
    config = job.returnn_config.config
    data, encoder = config["forward_data"], config["enc_build_dict"]

    return {
        "checkpoint": _job_output(job.model_checkpoint),
        "encoder": (encoder["num_layers"], encoder["out_dim"], encoder["encoder_layer"]["num_heads"]),
        "feature_batch_norm": config["feature_batch_norm"],
        "behavior_version": config["behavior_version"],
        "ctc_layer": (config["aux_ctc_layer"], config["aux_loss_layers"]),
        "transcripts": {
            name: _job_output(option) if name == "model_file" else option for name, option in data["targets"].items()
        },
        "num_labels": config["extern_data"]["classes"]["sparse_dim"].dimension,
        "alignment_dim": config["model_outputs"]["output"]["dim"],
        "peak_normalization": data["audio"]["peak_normalization"],
        "ogg_zips": [ogg_zip.get_path() for ogg_zip in data["path"]],
    }


def test_librispeech_is_aligned_by_the_ctc_aligner_in_its_own_vocabulary() -> None:
    # the vocabulary functions run anew, as in a process that asks for the vocabulary before the alignments
    for cached in (get_vocab_by_str, get_spm_vocab, get_train_corpus_text):
        cached.cache_clear()
    outputs_before = _registered_outputs()

    ctc_aligner_vocab()
    hdfs = librispeech_ctc_alignments(num_train_shards=_NUM_JOBS["train"], alias="ctc_aligner")
    ogg_zips = _get_librispeech_ogg_zip_dict()
    assert len(hdfs) == len(_SUBSETS)

    # neither the training function of the aligner nor the vocabulary function registers an output of its own
    assert _registered_outputs() - outputs_before == {f"ctc_aligner/{name}/ctc_alignments.hdf" for name in _SUBSETS}

    for (name, parts), hdf in zip(_SUBSETS.items(), hdfs):
        jobs = _forward_jobs(hdf)
        assert len(jobs) == _NUM_JOBS[name], name

        # checkpoint and SentencePiece model are outputs of the aligner's own jobs, the transcripts carry no EOS label
        want = {
            "checkpoint": (_TRAINING_JOB, "models/epoch.100.pt"),
            "encoder": (16, 1024, 8),
            "feature_batch_norm": True,
            "behavior_version": 24,
            "ctc_layer": (16, [16]),
            "transcripts": {"class": "SentencePieces", "model_file": (_SPM_JOB, "spm_out.model")},
            "num_labels": 10_240,
            "alignment_dim": 10_241,
            "peak_normalization": False,
            "ogg_zips": [ogg_zips[part].get_path() for part in parts],
        }
        for job in jobs:
            assert _settings(job) == want, name
