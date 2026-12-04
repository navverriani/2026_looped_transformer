from __future__ import annotations

from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.ctc import (
    speed_pert_librosa_config,
    _batch_size_factor,
    _raw_sample_rate,
)
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.configs import config_96gb_bf16_accgrad1
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.optim_ext.muon import Muon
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

from looped_transformer_2026.encoder import FinalNormEncoder, LoopEncoder
from looped_transformer_2026.rope_attention import PartialRotaryPosSelfAttention

# the AED model without the encoder: Transformer++ decoder with 6 layers, no dropout
model_aed_dec6 = {
    "behavior_version": 29,
    "__serialization_version": 2,
    "dec_build_dict": rf.build_dict(
        TransformerDecoder,
        num_layers=6,
        model_dim=1024,
        norm=rf.build_dict(rf.RMSNorm),
        ff=rf.build_dict(FeedForwardGated),
        layer_opts=dict(self_att=rf.build_dict(rf.RotaryPosCausalSelfAttention, with_bias=False)),
        dropout=0.0,
        att_dropout=0.0,
    ),
    "feature_batch_norm": True,
}
# conv frontend of both encoders: 3 conv layers on the 80-dim log mel, 6x downsampling to 60 ms frames
frontend_ds6 = rf.build_dict(
    ConformerConvSubsample,
    out_dims=[32, 64, 64],
    filter_sizes=[(3, 3), (3, 3), (3, 3)],
    pool_sizes=[(1, 2)],
    strides=[(1, 1), (3, 1), (2, 1)],
)
# the baseline Conformer, 16 blocks, with RoPE on half of each head instead of rel-pos attention, no dropout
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
        ff=rf.build_dict(ConformerPositionwiseFeedForward, activation=rf.build_dict(rf.relu_square), with_bias=False),
        self_att=rf.build_dict(PartialRotaryPosSelfAttention, rope_fraction=0.5),
        num_heads=8,
    ),
)
# the same Conformer with the usual rel-pos attention of Albert's baselines, which is the default of the block
enc_conformer_relpos_l16 = dict_update_deep(enc_conformer_l16, None, ["encoder_layer.self_att"])
# the same Conformer with RoPE on the full head
enc_conformer_ropefull_l16 = dict_update_deep(enc_conformer_l16, {"encoder_layer.self_att.rope_fraction": 1.0})
# the baseline Conformer's 16 blocks, the middle 8 looped 3 times: 4 + 8 x 3 + 4 = 32 applications, twice the compute
enc_loop_conformer_4_8x3_4 = {
    **{k: v for k, v in enc_conformer_l16.items() if k != "num_layers"},
    "class": rf.build_dict(LoopEncoder)["class"],
    "groups": [(4, 1), (8, 3), (4, 1)],
}
# the loop with self-conditioned CTC (Nozaki & Komatsu 2021): the prediction fed back after the prelude and each pass
enc_loop_conformer_4_8x3_4_selfcond = {**enc_loop_conformer_4_8x3_4, "feedback": "every_pass"}
# and the prelude output added before passes 2 and 3 (learned scale, 0.5 at the start)
enc_loop_conformer_4_8x3_4_selfcond_inj = {**enc_loop_conformer_4_8x3_4_selfcond, "injection": True}
# and a learned vector per pass, zero at the start
enc_loop_conformer_4_8x3_4_selfcond_inj_pass = {**enc_loop_conformer_4_8x3_4_selfcond_inj, "pass_embedding": True}
# the same 16 blocks and 32 applications, the middle as two loops of 4 blocks: 4 + 4 x 3 + 4 x 3 + 4
enc_loop_conformer_4_4x3_4x3_4 = {**enc_loop_conformer_4_8x3_4, "groups": [(4, 1), (4, 3), (4, 3), (4, 1)]}
# the two loops with the additions of the single loop, every loop gets its own input again
enc_loop_conformer_4_4x3_4x3_4_selfcond = {**enc_loop_conformer_4_4x3_4x3_4, "feedback": "every_pass"}
enc_loop_conformer_4_4x3_4x3_4_selfcond_inj = {**enc_loop_conformer_4_4x3_4x3_4_selfcond, "injection": True}
enc_loop_conformer_4_4x3_4x3_4_selfcond_inj_pass = {
    **enc_loop_conformer_4_4x3_4x3_4_selfcond_inj,
    "pass_embedding": True,
}
# the best two loops with two passes each instead of three: 4 + 4 x 2 + 4 x 2 + 4 = 24 applications
enc_loop_conformer_4_4x2_4x2_4_selfcond_inj_pass = {
    **enc_loop_conformer_4_4x3_4x3_4_selfcond_inj_pass,
    "groups": [(4, 1), (4, 2), (4, 2), (4, 1)],
}
# the single loop with two passes instead of three: 4 + 8 x 2 + 4 = 24 applications
enc_loop_conformer_4_8x2_4_selfcond_inj = {
    **enc_loop_conformer_4_8x3_4_selfcond_inj,
    "groups": [(4, 1), (8, 2), (4, 1)],
}
# the baseline Conformer without a loop in 8 groups of 2 blocks: CTC after every 2 blocks, as many losses as two loops
enc_conformer_l16_ctc2 = {**enc_loop_conformer_4_8x3_4, "groups": [(2, 1)] * 8}
# and self-conditioned CTC after every 2 blocks, as many feedbacks as two loops
enc_conformer_l16_ctc2_selfcond = {**enc_conformer_l16_ctc2, "feedback": "every_pass"}
# Transformer++, 16 blocks, as in the DLM encoder and the LMs: RoPE, pre-RMSNorm, SwiGLU, no biases, no dropout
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
# Transformer++ of the Conformer's size (389M) by depth: the same blocks, 30 of them
enc_trafopp_l30 = {**enc_trafopp_l16, "num_layers": 30}
# Transformer++ of the Conformer's size by width: 16 blocks of size 1408, 11 heads to keep the head size 128
enc_trafopp_l16_d1408 = dict_update_deep(enc_trafopp_l16, {"out_dim": 1408, "encoder_layer.num_heads": 11})
# Albert's packed CUDA-graph AED+CTC training (exp2026_05_28_tts_encoder_fzj) on one GPU, with Muon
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
        "packed_batch_size": {"data": 16_640 * 6 * _batch_size_factor, "classes": 4_352},
        # simulated on the train lengths, random order and speed perturbation: 90 seqs per batch, at most 102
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
# the same on Loquacious, batching as in Robin's packed Loquacious AED: keys audio/text, no label cap, no speed pert.
_loquacious_packed = {"audio": 16_640 * 6 * _batch_size_factor, "text": 3_946}
config_aed_packed_muon_loquacious = {
    **dict_update_deep(config_aed_packed_muon, None, ["__train_audio_preprocess", "speed_pert_discrete_values"]),
    "max_seq_length_default_target": None,
    "packed_batch_size": _loquacious_packed,
    # text budget and seq bound scale with the audio budget, from his 4000 and 200 at 16.19M samples
    "max_seqs": 197,
    "torch_cuda_graph": {
        "batch_size_bound": 197,
        "dim_capacity": {"audio": 312_960, "text": 384},
        "packed_total_bound": _loquacious_packed,
        "warmup_steps": 0,
        "compile": True,
    },
}
