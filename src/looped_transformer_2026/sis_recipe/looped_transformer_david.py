from __future__ import annotations

import functools

from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.ctc import (
    speed_pert_librosa_config,
    _batch_size_factor,
    _raw_sample_rate,
)
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.configs import (
    config_96gb_bf16_accgrad1,
    _get_cfg_lrlin_oclr_by_bs_nep_v4,
)
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.optim_ext.muon import Muon
from i6_experiments.users.zeyer.datasets.librispeech import get_librispeech_task_raw_v2
from i6_experiments.users.zeyer.utils.dict_update import dict_update_deep
from i6_experiments.users.zeyer.utils.sis_setup import get_setup_prefix_for_module

import returnn.frontend as rf
from returnn.tensor import Dim
from returnn.frontend.attention import _apply_rope
from returnn.frontend.decoder.transformer import TransformerDecoder, FeedForwardGated, make_norm
from returnn.frontend.encoder.conformer import (
    ConformerEncoder,
    ConformerEncoderLayer,
    ConformerConvSubsample,
    ConformerPositionwiseFeedForward,
)
from returnn.frontend.encoder.transformer import TransformerEncoderLayer

from looped_transformer_2026.train import train, recog


def py():
    prefix = get_setup_prefix_for_module(__name__)
    # random order instead of laplace (the dataset sets seq_ordering itself, the config batching cannot)
    task = get_librispeech_task_raw_v2(
        vocab="spm10k",
        train_vocab_opts={"other_opts": {"class": "SamplingBytePairEncoding", "breadth_prob": 0.01}},
        train_epoch_split=1,
        train_epoch_wise_filter=None,
        extra_args={"seq_ordering": "random"},
    )
    # Albert's piecewise-linear LR schedule with his Muon peak, the training job calls it with its epochs
    lr = functools.partial(_get_cfg_lrlin_oclr_by_bs_nep_v4, peak_lr=5e-3)
    conv = rf.build_dict(
        ConformerConvSubsample,
        out_dims=[32, 64, 64],
        filter_sizes=[(3, 3), (3, 3), (3, 3)],
        pool_sizes=[(1, 2)],
        strides=[(1, 1), (3, 1), (2, 1)],
    )
    ff = rf.build_dict(ConformerPositionwiseFeedForward, activation=rf.build_dict(rf.relu_square), with_bias=False)
    # the baseline Conformer with RoPE on half of each head instead of rel-pos attention, no dropout
    enc = rf.build_dict(
        ConformerEncoder,
        input_layer=conv,
        num_layers=16,
        out_dim=1024,
        dropout=0.0,
        att_dropout=0.0,
        input_dropout=0.0,
        encoder_layer=rf.build_dict(
            ConformerEncoderLayer, ff=ff, self_att=rf.build_dict(RopeSelfAttention, rope=0.5), num_heads=8
        ),
    )
    name = "conformer-L16-D1024-spm10k-aedctc-25h"
    model = train(name, {**_model, "enc_build_dict": enc}, _config, lr=lr, task=task, prefix=f"{prefix}/aed/")
    recog(name, model, task=task, prefix=f"{prefix}/aed/")

    # Transformer++ blocks as in the DLM encoder and the LMs: RoPE, pre-RMSNorm, SwiGLU, no biases, no dropout
    norm = rf.build_dict(rf.RMSNorm)
    enc = rf.build_dict(
        Encoder,
        input_layer=conv,
        num_layers=16,
        out_dim=1024,
        dropout=0.0,
        att_dropout=0.0,
        input_dropout=0.0,
        norm=norm,
        encoder_layer=rf.build_dict(
            TransformerEncoderLayer,
            ff=rf.build_dict(FeedForwardGated),
            self_att=rf.build_dict(RopeSelfAttention, with_bias=False),
            norm=norm,
            num_heads=8,
        ),
    )
    name = "trafopp-L16-D1024-spm10k-aedctc-25h"
    model = train(name, {**_model, "enc_build_dict": enc}, _config, lr=lr, task=task, prefix=f"{prefix}/aed/")
    recog(name, model, task=task, prefix=f"{prefix}/aed/")


# Albert's packed CUDA-graph AED+CTC (exp2026_05_28_tts_encoder_fzj) on one GPU, Muon, Trafo++ decoder, no dropout
_model = {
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
_config = dict_update_deep(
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


class Encoder(ConformerEncoder):
    # conv frontend, pre-norm blocks, one norm after the last block
    def __init__(self, in_dim, out_dim, *, norm, **kwargs):
        super().__init__(in_dim, out_dim, **kwargs)
        self.final_layer_norm = make_norm(norm, self.out_dim)

    def __call__(self, source, *, in_spatial_dim, collected_outputs=None):
        x, spatial_dim = super().__call__(source, in_spatial_dim=in_spatial_dim, collected_outputs=collected_outputs)
        x = self.final_layer_norm(x)
        if collected_outputs is not None:
            # the aux CTC head on the last block reads the normed output, as the decoder does
            collected_outputs[str(len(self.layers) - 1)] = x
        return x, spatial_dim


class RopeSelfAttention(rf.SelfAttention):
    # rf.RotaryPosSelfAttention with two options: RoPE on the first part of each head only, norm on q and k
    def __init__(self, *args, rope=1.0, qk_norm=None, **kwargs):
        super().__init__(*args, **kwargs)
        d = self.key_dim_per_head
        self.rope_dim = d if rope == 1 else Dim(int(d.dimension * rope), name="rope")
        self.rest_dim = d - self.rope_dim
        self.q_norm = make_norm(qk_norm, d) if qk_norm else None
        self.k_norm = make_norm(qk_norm, d) if qk_norm else None

    def __call__(self, source, *, axis):
        q, k, v = self.forward_qkv(source)
        if self.q_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        r = self.rope_dim
        pos = rf.sinusoidal_positional_encoding(spatial_dim=axis, feat_dim=r, base=10_000 ** (1 - 2 / r.dimension))
        q, k = self.rotate(q, pos), self.rotate(k, pos)
        kv_axis = Dim(None, name=f"{axis.name}-kv", bounded_by=axis)
        k, _ = rf.replace_dim(k, in_dim=axis, out_dim=kv_axis)
        v, _ = rf.replace_dim(v, in_dim=axis, out_dim=kv_axis)
        return self.attention(q, k, v, kv_axis=kv_axis)

    def rotate(self, x, pos):
        d, r = self.key_dim_per_head, self.rope_dim
        if r == d:
            return _apply_rope(x, pos, d)
        a, b = rf.split(x, axis=d, out_dims=[r, self.rest_dim])
        return rf.concat((_apply_rope(a, pos, r), r), (b, self.rest_dim), out_dim=d)[0]
