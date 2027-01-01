from __future__ import annotations

import math

from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.ctc import (
    speed_pert_librosa_config,
    _batch_size_factor,
    _raw_sample_rate,
)
from i6_experiments.users.sheremeta.datasets.fixed_alignment import (
    ALIGNMENT_KEY,
    AUDIO_KEY,
)
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.configs import (
    config_96gb_bf16_accgrad1,
)
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.optim_ext.muon import (
    Muon,
)
from i6_experiments.users.sheremeta.nn_rf.decoder.cached_self_attention import (
    CachedRotaryPosCausalSelfAttention,
)
from i6_experiments.users.sheremeta.nn_rf.decoder.transformer_decoder import (
    TransformerDecoderV1,
)
from i6_experiments.users.zeyer.utils.dict_update import dict_update_deep

import returnn.frontend as rf
from returnn.frontend.decoder.transformer import TransformerDecoder, FeedForwardGated
from returnn.frontend.encoder.conformer import (
    ConformerEncoder,
    ConformerEncoderLayer,
    ConformerConvSubsample,
    ConformerPositionwiseFeedForward,
)
from returnn.frontend.encoder.transformer import TransformerEncoderLayer

from looped_transformer_2026.decoder import DsmDecoder
from looped_transformer_2026.encoder import FinalNormEncoder, LoopEncoder
from looped_transformer_2026.rope_attention import PartialRotaryPosSelfAttention

model_aed_dec6 = {
    "behavior_version": 29,
    "__serialization_version": 2,
    "dec_build_dict": rf.build_dict(
        TransformerDecoder,
        num_layers=6,
        model_dim=1024,
        norm=rf.build_dict(rf.RMSNorm),
        ff=rf.build_dict(FeedForwardGated),
        layer_opts=dict(
            self_att=rf.build_dict(rf.RotaryPosCausalSelfAttention, with_bias=False)
        ),
        dropout=0.0,
        att_dropout=0.0,
    ),
    "feature_batch_norm": True,
}

model_dsm_dec6 = {
    "behavior_version": 29,
    "__serialization_version": 2,
    "dec_build_dict": rf.build_dict(
        DsmDecoder,
        transformer=rf.build_dict(
            TransformerDecoderV1,
            num_layers=6,
            model_dim=1024,
            num_heads=8,
            ff_dim=2816,
            out_dim=None,
            norm=rf.build_dict(rf.RMSNorm),
            ff=rf.build_dict(FeedForwardGated),
            ff_output_dropout=True,
            self_att=rf.build_dict(CachedRotaryPosCausalSelfAttention, with_bias=True),
            pos_enc=None,
            dropout=0.1,
            att_dropout=0.1,
            input_dropout=0.1,
            input_embedding_scale=1.0,
            with_label_embedding=True,
            share_embedding=False,
            logits_with_bias=False,
            dec_aux_layers=[3],
            encoder_dim=None,
            ada_rms_norm_dim=None,
        ),
        label_embedding_scale=32.0,
        delay_frames=0,
    ),
    "bos_idx": 1,
    "feature_batch_norm": True,
}

frontend_ds6 = rf.build_dict(
    ConformerConvSubsample,
    out_dims=[32, 64, 64],
    filter_sizes=[(3, 3), (3, 3), (3, 3)],
    pool_sizes=[(1, 2)],
    strides=[(1, 1), (3, 1), (2, 1)],
)

enc_conformer_l16 = rf.build_dict(
    ConformerEncoder,
    input_layer=frontend_ds6,
    num_layers=16,
    out_dim=1024,
    dropout=0.0,
    att_dropout=0.0,
    input_dropout=0.0,
    encoder_layer=rf.build_dict(
        ConformerEncoderLayer,
        ff=rf.build_dict(
            ConformerPositionwiseFeedForward,
            activation=rf.build_dict(rf.relu_square),
            with_bias=False,
        ),
        self_att=rf.build_dict(PartialRotaryPosSelfAttention, rope_fraction=0.5),
        num_heads=8,
    ),
)

enc_loop_conformer = {
    **{k: v for k, v in enc_conformer_l16.items() if k != "num_layers"},
    "class": rf.build_dict(LoopEncoder)["class"],
    "groups": [(4, 1), (8, 3), (4, 1)],
}

enc_trafopp_l16 = rf.build_dict(
    FinalNormEncoder,
    input_layer=frontend_ds6,
    num_layers=16,
    out_dim=1024,
    dropout=0.0,
    att_dropout=0.0,
    input_dropout=0.0,
    norm=rf.build_dict(rf.RMSNorm),
    encoder_layer=rf.build_dict(
        TransformerEncoderLayer,
        ff=rf.build_dict(FeedForwardGated),
        self_att=rf.build_dict(rf.RotaryPosSelfAttention, with_bias=False),
        norm=rf.build_dict(rf.RMSNorm),
        num_heads=8,
    ),
)

config_aed_packed_muon = dict_update_deep(
    config_96gb_bf16_accgrad1,
    {
        "optimizer.class": rf.build_dict(Muon)["class"],
        "optimizer.weight_decay": 0.0063,
        "__train_audio_preprocess": speed_pert_librosa_config,
        "speed_pert_discrete_values": [0.7, 0.8, 0.9, 1.0, 1.1],
        "specaugment_num_spatial_mask_factor": 50,
        "specaugment_steps": (4000, 12000, 20000),
        "aux_loss_layers": [4, 10, 16],
        "dec_aux_loss_layers": [3],
        "max_seq_length_default_target": 75,
        "max_seq_length_default_input": 19.5 * _raw_sample_rate,
        "packed_tensors": True,
        "batch_size": None,
        "packed_batch_size": {
            "data": 16_640 * 6 * _batch_size_factor,
            "classes": 4_352,
        },
        "max_seqs": 128,
        "torch_cuda_graph": {
            "batch_size_bound": 128,
            "dim_capacity": {"data": 312_000, "classes": 80},
            "warmup_steps": 0,
            "compile": True,
        },
    },
    ["optimizer.epsilon"],
)

_dsm_stride = 6 * _batch_size_factor
_dsm_max_samples = 40 * _raw_sample_rate
_dsm_max_labels = math.ceil(_dsm_max_samples / _dsm_stride)
_dsm_packed_samples = config_aed_packed_muon["packed_batch_size"]["data"]
_dsm_packed_labels = (
    _dsm_packed_samples // _dsm_stride + config_aed_packed_muon["max_seqs"]
)
config_dsm_packed_muon = {
    # the dataset perturbs the speed, and the decoder builds its auxiliary decoder heads
    **dict_update_deep(
        config_aed_packed_muon,
        None,
        [
            "__train_audio_preprocess",
            "speed_pert_discrete_values",
            "dec_aux_loss_layers",
        ],
    ),
    "label_smoothing": 0.1,
    "max_seq_length_default_target": None,
    "max_seq_length_default_input": _dsm_max_samples,
    "packed_batch_size": {
        AUDIO_KEY: _dsm_packed_samples,
        ALIGNMENT_KEY: _dsm_packed_labels,
    },
    "torch_cuda_graph": {
        **config_aed_packed_muon["torch_cuda_graph"],
        "dim_capacity": {AUDIO_KEY: _dsm_max_samples, ALIGNMENT_KEY: _dsm_max_labels},
    },
}

_loquacious_packed = {"audio": 16_640 * 6 * _batch_size_factor, "text": 3_946}
config_aed_packed_muon_loquacious = {
    **dict_update_deep(
        config_aed_packed_muon,
        None,
        ["__train_audio_preprocess", "speed_pert_discrete_values"],
    ),
    "max_seq_length_default_target": None,
    "packed_batch_size": _loquacious_packed,
    "max_seqs": 197,
    "torch_cuda_graph": {
        "batch_size_bound": 197,
        "dim_capacity": {"audio": 312_960, "text": 384},
        "packed_total_bound": _loquacious_packed,
        "warmup_steps": 0,
        "compile": True,
    },
}
