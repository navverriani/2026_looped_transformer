from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple, cast

import numpy
import pytest
import returnn.frontend as rf
import torch
from returnn.config import Config, global_config_ctx
from returnn.datasets.basic import Dataset, init_dataset
from returnn.frontend.decoder.transformer import FeedForwardGated
from returnn.frontend.run_ctx import Loss
from returnn.tensor import Dim, Tensor, TensorDict
from returnn.torch.data.extern_data import extern_data_template_from_config_opts, raw_dict_to_extern_data
from returnn.torch.data.pipeline import collate_batch
from returnn.util.basic import BehaviorVersion

from i6_experiments.users.sheremeta.datasets.fixed_alignment import ALIGNMENT_KEY, AUDIO_KEY
from i6_experiments.users.sheremeta.nn_rf.decoder.cached_self_attention import CachedRotaryPosCausalSelfAttention
from i6_experiments.users.zeyer.model_interfaces import ModelDef, ModelDefWithCfg
from i6_experiments.users.zeyer.nn_rf.decoder.streaming.base import streaming_model_def
from i6_experiments.users.zeyer.utils.dict_update import dict_update_deep

from looped_transformer_2026.configs import (
    config_aed_packed_muon,
    config_dsm_packed_muon,
    enc_conformer_l16,
    model_aed_dec6,
    model_dsm_dec6,
)
from looped_transformer_2026.datasets import FixedAlignmentDataset
from looped_transformer_2026.decoder import DsmDecoder, dsm_training
from looped_transformer_2026.train import returnn_config
from test_dsm_decoder import _NUM_ALIGNMENT_LABELS
from test_fixed_alignment_dataset import _SAMPLE_RATE, _STRIDE, _dataset, _spm, _texts

rf.select_backend_torch()

# seconds of audio of the longest utterance that a DSM training keeps
_MAX_SECONDS = 40
# the layer sizes of the model that the test trains for one step
_SMALL_SIZES = {
    "enc_build_dict.input_layer.out_dims": [4, 4, 4],
    "enc_build_dict.out_dim": 32,
    "enc_build_dict.encoder_layer.num_heads": 2,
    "dec_build_dict.transformer.model_dim": 32,
    "dec_build_dict.transformer.num_heads": 2,
    "dec_build_dict.transformer.ff_dim": 64,
}


def _training_dataset(tmp_path: Path) -> FixedAlignmentDataset:
    """
    :param tmp_path: directory for the files of the dataset
    :return: the dataset whose training samples the output labels and changes the speed as the AED trainings do
    """
    speed_factors = config_aed_packed_muon["speed_pert_discrete_values"]

    return _dataset(tmp_path, _spm(tmp_path), _texts(), subword_sampling=True, speed_factors=speed_factors)


def _training_config(dataset: FixedAlignmentDataset, model: Dict[str, Any]) -> Dict[str, Any]:
    """
    :param dataset: the dataset of the training
    :param model: the model config of the DSM
    :return: the RETURNN config of a DSM training on the dataset
    """
    # the two fields of a task that the training config takes
    task = SimpleNamespace(train_dataset=dataset, train_epoch_split=1)
    # the attributes of a model definition are set on the function, where a type checker does not find them
    model_def = ModelDefWithCfg(cast(ModelDef, streaming_model_def), model)
    written, _ = returnn_config(task, model_def, dsm_training, config_dsm_packed_muon)

    return written.config


def _raw(tensor: Tensor) -> torch.Tensor:
    """
    :param tensor: a tensor of the torch backend
    :return: its torch tensor
    """
    raw = tensor.raw_tensor
    assert isinstance(raw, torch.Tensor)

    return raw


def _num_targets(loss: Loss) -> int:
    """
    :param loss: a loss that a training step divides by the number of its targets
    :return: the number of targets in the batch
    """
    factor = loss.get_inv_norm_factor()
    assert isinstance(factor, Tensor)

    return int(_raw(factor))


def _batch(dataset: Dataset, extern_data: Dict[str, Any], blank_idx: int) -> Tuple[TensorDict, int]:
    """
    Reads all utterances of a dataset into one batch, as a RETURNN training builds its batches.

    :param dataset: a dataset with the audio and the fixed alignment of every utterance
    :param extern_data: RETURNN's description of the audio and of the fixed alignment
    :param blank_idx: index of the blank in the fixed alignment
    :return: the batch, and the number of output labels in its fixed alignments
    """
    dataset.init_seq_order(epoch=1)
    utterances: List[Dict[str, numpy.ndarray]] = []
    index = 0
    while dataset.is_less_than_num_seqs(index):
        dataset.load_seqs(index, index + 1)
        utterance = {key: dataset.get_data(index, key) for key in (AUDIO_KEY, ALIGNMENT_KEY)}
        utterances.append({**utterance, "seq_tag": numpy.array(dataset.get_tag(index))})
        index += 1

    template = extern_data_template_from_config_opts(extern_data)
    batch = raw_dict_to_extern_data(
        collate_batch(utterances), extern_data_template=template, device="cpu", with_eval_targets=True
    )
    num_labels = sum(int((utterance[ALIGNMENT_KEY] != blank_idx).sum()) for utterance in utterances)

    return batch, num_labels


def test_the_limits_of_a_dsm_training_hold_the_longest_utterance_and_its_fixed_alignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    dataset = _training_dataset(tmp_path)
    config = _training_config(dataset, {**model_dsm_dec6, "enc_build_dict": enc_conformer_l16})
    max_samples = _MAX_SECONDS * _SAMPLE_RATE

    # only the audio limits an utterance, a limit on the default target would count alignment labels
    assert config["max_seq_length"] == {AUDIO_KEY: max_samples}

    # the compiled training step holds the longest utterance with one alignment label per started frame
    capacity = config["torch_cuda_graph"]["dim_capacity"]
    assert capacity == {AUDIO_KEY: max_samples, ALIGNMENT_KEY: math.ceil(max_samples / _STRIDE)}

    # the audio alone fills a batch, its fixed alignments have one more alignment label per utterance at most
    packed = config["packed_batch_size"]
    assert set(packed) == set(dataset.get_extern_data())
    assert packed[AUDIO_KEY] == config_aed_packed_muon["packed_batch_size"]["data"]
    assert packed[ALIGNMENT_KEY] >= packed[AUDIO_KEY] / _STRIDE + config["max_seqs"]


def test_a_dsm_training_keeps_the_behavior_version_and_the_label_smoothing_of_the_aed_trainings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    config = _training_config(_training_dataset(tmp_path), {**model_dsm_dec6, "enc_build_dict": enc_conformer_l16})

    # not the older behavior version that the model definition names
    assert config["behavior_version"] == model_aed_dec6["behavior_version"]

    # the AED training smooths the labels by 0.1 without a setting, the training of the DSM only with one
    assert config["label_smoothing"] == 0.1


def test_the_dsm_decoder_has_rms_normalization_gated_feed_forward_networks_and_the_rotary_position_encoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(BehaviorVersion, "_behavior_version", model_dsm_dec6["behavior_version"])
    decoder = rf.build_from_dict(
        model_dsm_dec6["dec_build_dict"],
        encoder_dim=Dim(enc_conformer_l16["out_dim"], name="encoder"),
        vocab_dim=Dim(_NUM_ALIGNMENT_LABELS, name="alignment_labels"),
        chunk_size=0,
        eoc_idx=_NUM_ALIGNMENT_LABELS - 1,
    )
    assert isinstance(decoder, DsmDecoder)
    backbone = decoder.transformer.backbone
    assert len(backbone.layers) == 6
    assert decoder.transformer.model_dim.dimension == 1024
    assert backbone.pos_enc is None
    assert isinstance(backbone.final_layer_norm, rf.RMSNorm)

    # the square root of the decoder dimension is on the embedded alignment label alone
    assert decoder.label_embedding_scale == decoder.transformer.model_dim.dimension**0.5
    assert backbone.input_embedding_scale == 1.0

    # the hidden dimension that a gated feed-forward network takes by default
    hidden_dim = FeedForwardGated(decoder.transformer.model_dim).linear_out.in_dim.dimension
    for layer in backbone.layers:
        assert isinstance(layer.self_att, CachedRotaryPosCausalSelfAttention) and layer.self_att.qkv.with_bias
        assert layer.self_att.num_heads.dimension == 8
        assert isinstance(layer.self_att_layer_norm, rf.RMSNorm) and isinstance(layer.ff_layer_norm, rf.RMSNorm)
        assert isinstance(layer.ff, FeedForwardGated) and layer.ff.linear_out.in_dim.dimension == hidden_dim


def test_a_training_step_of_the_dsm_on_the_dataset_reaches_every_parameter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    dataset = _training_dataset(tmp_path)
    model_config = dict_update_deep({**model_dsm_dec6, "enc_build_dict": enc_conformer_l16}, _SMALL_SIZES)
    settings = _training_config(dataset, model_config)

    # the layers get the defaults of the behavior version that the training runs with
    monkeypatch.setattr(BehaviorVersion, "_behavior_version", settings["behavior_version"])

    with global_config_ctx(Config(settings)):
        model = settings["get_model"](epoch=1, step=0)
        batch, num_labels = _batch(init_dataset(settings["train"]), settings["extern_data"], model.blank_idx)

        rf.init_train_step_run_ctx(train_flag=True)
        settings["train_step"](model=model, extern_data=batch)
        losses = rf.get_run_ctx().losses

    # a loss and a frame error rate of every decoder head and a loss of every auxiliary CTC head
    ctc_losses = [f"ctc_{layer}" for layer in settings["aux_loss_layers"]]
    assert sorted(losses) == sorted(["ce", "ce_3", "fer", "fer_3", *ctc_losses])

    # every auxiliary CTC head gets every output label of the fixed alignments as its transcript
    assert num_labels > 0
    assert [_num_targets(losses[name]) for name in ctc_losses] == [num_labels] * len(ctc_losses)

    total = torch.stack([_raw(loss.get_summed_loss()) for loss in losses.values() if not loss.as_error]).sum()
    assert torch.isfinite(total)

    total.backward()
    trained = [(name, _raw(param)) for name, param in model.named_parameters()]
    assert [name for name, param in trained if param.requires_grad and param.grad is None] == []

    # the dropout rate on the decoder input, in every layer and on the attention weights
    decoder = model.decoder
    assert isinstance(decoder, DsmDecoder)
    backbone = decoder.transformer.backbone
    dropouts = [backbone.input_dropout]
    for layer in backbone.layers:
        dropouts += [layer.dropout, layer.self_att.att_dropout, layer.ff.dropout]

    assert set(dropouts) == {0.1}

    # the BOS label of the SentencePiece vocabularies
    assert model.bos_idx == 1

    assert decoder.delay_frames == 0
    assert decoder.transformer.dec_aux_layers == (3,)
