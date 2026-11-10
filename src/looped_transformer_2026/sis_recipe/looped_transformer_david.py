from __future__ import annotations

from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.ctc import (
    speed_pert_librosa_config,
    _batch_size_factor,
    _raw_sample_rate,
    train_exp,
)
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.configs import (
    config_96gb_bf16_accgrad1,
    _get_cfg_lrlin_oclr_by_bs_nep_v3,
)
from i6_experiments.users.zeyer.utils.sis_setup import get_setup_prefix_for_module

import returnn.frontend as rf
from returnn.frontend.decoder.transformer import TransformerDecoder
from returnn.frontend.encoder.conformer import (
    ConformerEncoder,
    ConformerConvSubsample,
    ConformerPositionwiseFeedForward,
)
from returnn.frontend.encoder.transformer import TransformerEncoderLayer


def py():
    prefix = get_setup_prefix_for_module(__name__)
    train("trafo-L16-D1024-spm10k-auxAED-b100k", prefix=f"{prefix}/ctc/")


def train(name, *, n=16, dim=1024, bs=100_000, nep=100, prefix):
    # training setup of the CTC baseline L16-D1024-spm10k-auxAED-b100k (ctc.py), only the encoder blocks differ
    return train_exp(
        name,
        config_96gb_bf16_accgrad1,
        prefix=prefix,
        model_config={"enc_build_dict": enc(n, dim), "feature_batch_norm": True},
        config_updates={
            **_get_cfg_lrlin_oclr_by_bs_nep_v3(bs, nep, batch_size_factor=_batch_size_factor),
            "optimizer.weight_decay": 1e-2,
            "__train_audio_preprocess": speed_pert_librosa_config,
            "speed_pert_discrete_values": [0.7, 0.8, 0.9, 1.0, 1.1],
            "aux_attention_decoder": rf.build_dict(TransformerDecoder, num_layers=6),  # training only
            "max_seq_length_default_target": None,
            "max_seq_length_default_input": 19.5 * _raw_sample_rate,
        },
        post_config_updates={"log_grad_norm": True, "__multi_proc_dataset_opts": {"num_workers": 25}},
        vocab="spm10k",
        train_vocab_opts={"other_opts": {"class": "SamplingBytePairEncoding", "breadth_prob": 0.01}},
        dataset_train_opts={"train_epoch_split": 1, "train_epoch_wise_filter": None},
        env_updates={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    )


def enc(n, dim):
    return rf.build_dict(
        ConformerEncoder,
        input_layer=rf.build_dict(
            ConformerConvSubsample,
            out_dims=[32, 64, 64],
            filter_sizes=[(3, 3), (3, 3), (3, 3)],
            pool_sizes=[(1, 2)],
            strides=[(1, 1), (3, 1), (2, 1)],  # downsampling 6
        ),
        num_layers=n,
        out_dim=dim,
        encoder_layer=rf.build_dict(
            TransformerLayer,
            ff=rf.build_dict(
                ConformerPositionwiseFeedForward, activation=rf.build_dict(rf.relu_square), with_bias=False
            ),
            self_att=rf.build_dict(rf.RelPosSelfAttention),
            num_heads=8,
        ),
    )


class TransformerLayer(TransformerEncoderLayer):
    # the baseline's Conformer block without the conv module and the first feed-forward
    def __init__(self, out_dim, **kwargs):
        super().__init__(out_dim, **kwargs)
        self.final_layer_norm = rf.LayerNorm(out_dim)

    def __call__(self, x, *, spatial_dim):
        return self.final_layer_norm(super().__call__(x, spatial_dim=spatial_dim))
