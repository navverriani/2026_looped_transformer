"""
Looped Conformer encoder for CTC, on top of the baseline CTC+auxAED setup (see ctc.py).

All experiments here use the same updated setup (Muon, partial RoPE, no dropout),
and the same number of layer applications (16), so they have the same compute as the non-looped baseline.
"""

from __future__ import annotations
from typing import Any, Dict, Optional, Sequence

from i6_experiments.users.zeyer.datasets.librispeech import get_librispeech_task_raw_v2
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.ctc import (
    speed_pert_librosa_config,
    _batch_size_factor,
    _raw_sample_rate,
    train_exp,
    model_recog,
)
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.configs import (
    config_96gb_bf16_accgrad1,
    _get_cfg_lrlin_oclr_by_bs_nep_v3,
)
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.optim_ext.muon import Muon
from i6_experiments.users.zeyer.recog import recog_model
from i6_experiments.users.zeyer.utils.sis_setup import get_setup_prefix_for_module

import returnn.frontend as rf
from returnn.frontend.decoder.transformer import TransformerDecoder
from returnn.frontend.encoder.conformer import (
    ConformerEncoder,
    ConformerEncoderLayer,
    ConformerConvSubsample,
    ConformerPositionwiseFeedForward,
)
from sisyphus import tk

from ..looped_encoder import LoopedConformerEncoder
from ..rope_attention import PartialRotaryPosSelfAttention
from ..looped_ctc_model import LoopedCtcModel


def py():
    prefix = get_setup_prefix_for_module(__name__) + "/ctc/"
    setup = "muon-prope-drop0-spm10k-auxAED-b100k"

    # Non-looped baseline: 16 layers.
    train(f"L16-D1024-{setup}", prefix=prefix)

    # Looped: 2 prelude layers + 4 shared layers x 3 loops + 2 coda layers = 16 layer applications, 8 layers.
    loop = dict(num_prelude_layers=2, num_shared_layers=4, num_loops=3, num_coda_layers=2)
    name = f"loop-P2-S4x3-C2-D1024-{setup}"
    recog_num_loops = [1, 2, 3, 4, 5, 6]
    train(name, looped=loop, recog_num_loops=recog_num_loops, prefix=prefix)
    train(f"{name}-inj", looped={**loop, "input_injection": True}, recog_num_loops=recog_num_loops, prefix=prefix)
    # As LARM (https://arxiv.org/abs/2606.04678) between the loops: input injection, CTC posterior feedback,
    # depth FiLM. With the CTC loss after every loop on the same output layer. (So no clock embedding.)
    loop_larm = {**loop, "input_injection": True, "posterior_feedback": True, "depth_film": True}
    train(f"{name}-larm", looped=loop_larm, recog_num_loops=recog_num_loops, prefix=prefix)
    # Random number of loops in training, sampled as in Geiping et al. (https://arxiv.org/abs/2502.05171),
    # to be able to vary it in recog. 3 loops on average, as before. Gradients through the last 3 loops,
    # so not more memory than before.
    train(
        f"{name}-larm-rndLoops",
        looped={**loop_larm, "num_loops_train_mean": 2, "num_loops_backprop": 3},
        recog_num_loops=recog_num_loops,
        prefix=prefix,
    )


def train(
    name: str,
    *,
    looped: Optional[Dict[str, Any]] = None,
    recog_num_loops: Sequence[int] = (),
    dim: int = 1024,
    bs: int = 100_000,
    nep: int = 100,
    peak_lr: float = 5e-3,
    weight_decay: float = 6.3e-3,
    prefix: str,
):
    """
    Training setup of the CTC baseline L16-D1024-spm10k-auxAED-b100k (see ctc.py), with these changes:
    Muon optimizer, partial RoPE instead of rel-pos self-attention, no dropout.

    :param name:
    :param looped: opts for :class:`LoopedConformerEncoder`. If not given, non-looped encoder with 16 layers
    :param recog_num_loops: additional recogs of the final model with these numbers of loops
    :param dim: encoder dim
    :param bs: batch size, in 10ms frames
    :param nep: number of epochs
    :param peak_lr:
    :param weight_decay:
    :param prefix:
    """
    task = get_librispeech_task_raw_v2(
        vocab="spm10k",
        train_vocab_opts={"other_opts": {"class": "SamplingBytePairEncoding", "breadth_prob": 0.01}},
        train_epoch_split=1,
        train_epoch_wise_filter=None,
    )
    model_config = {"enc_build_dict": enc(dim, looped=looped), "feature_batch_norm": True}
    config_updates = {
        **_get_cfg_lrlin_oclr_by_bs_nep_v3(bs, nep, peak_lr=peak_lr, batch_size_factor=_batch_size_factor),
        # Muon as in base-ls-muon (exp2026_05_28_tts_encoder_rz.py).
        "optimizer.class": rf.build_dict(Muon)["class"],
        "optimizer.weight_decay": weight_decay,
        "__train_audio_preprocess": speed_pert_librosa_config,
        "speed_pert_discrete_values": [0.7, 0.8, 0.9, 1.0, 1.1],
        # Training only. The decoder of train_ls_base (exp2026_05_28_tts_encoder.py), without dropout.
        "aux_attention_decoder": rf.build_dict(
            TransformerDecoder,
            num_layers=6,
            model_dim=1024,
            norm=rf.build_dict(rf.RMSNorm),
            ff=rf.build_dict(rf.decoder.transformer.FeedForwardGated),
            layer_opts=dict(self_att=rf.build_dict(rf.RotaryPosCausalSelfAttention, with_bias=False)),
            dropout=0.0,
            att_dropout=0.0,
        ),
        "max_seq_length_default_target": None,
        "max_seq_length_default_input": 19.5 * _raw_sample_rate,
    }
    if looped:
        model_config["ctc_model_cls"] = f"{LoopedCtcModel.__module__}.{LoopedCtcModel.__qualname__}"
        config_updates["aux_loss_layers"] = loop_end_layers(**looped)
        if looped.get("posterior_feedback"):
            # The aux CTC losses train the same posteriors which are fed back.
            model_config["enc_aux_logits_share_weights"] = True

    model = train_exp(
        name,
        config_96gb_bf16_accgrad1,
        prefix=prefix,
        task=task,
        model_config=model_config,
        config_updates=config_updates,
        config_deletes=["optimizer.epsilon"],
        post_config_updates={"log_grad_norm": True, "__multi_proc_dataset_opts": {"num_workers": 25}},
        env_updates={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    )

    for num_loops in recog_num_loops:
        res = recog_model(
            task,
            model.get_last_fixed_epoch(),
            model_recog,
            config={"looped_num_loops": num_loops},
            name=f"{prefix}{name}/recog-loops{num_loops}",
        )
        tk.register_output(f"{prefix}{name}/recog-loops{num_loops}", res.output)
    return model


def enc(dim: int, *, looped: Optional[Dict[str, Any]] = None, num_layers: int = 16) -> Dict[str, Any]:
    """
    :return: build dict for the encoder, as in the baseline, but partial RoPE and no dropout
    """
    opts = dict(
        input_layer=rf.build_dict(
            ConformerConvSubsample,
            out_dims=[32, 64, 64],
            filter_sizes=[(3, 3), (3, 3), (3, 3)],
            pool_sizes=[(1, 2)],
            strides=[(1, 1), (3, 1), (2, 1)],  # downsampling 6
        ),
        out_dim=dim,
        encoder_layer=rf.build_dict(
            ConformerEncoderLayer,
            ff=rf.build_dict(
                ConformerPositionwiseFeedForward, activation=rf.build_dict(rf.relu_square), with_bias=False
            ),
            self_att=rf.build_dict(PartialRotaryPosSelfAttention),
            num_heads=8,
        ),
        dropout=0.0,
        att_dropout=0.0,
        input_dropout=0.0,
    )
    if looped:
        return rf.build_dict(LoopedConformerEncoder, **opts, **looped)
    return rf.build_dict(ConformerEncoder, num_layers=num_layers, **opts)


def loop_end_layers(
    *,
    num_shared_layers: int,
    num_loops: int,
    num_prelude_layers: int = 0,
    num_coda_layers: int = 0,
    num_loops_train_mean: Optional[float] = None,
    **_other,
) -> Sequence[int]:
    """
    :return: for ``aux_loss_layers`` (1-based, in unrolled layers): the last layer of every loop.
        With a random number of loops, for up to twice the usual number of loops; later loops get no aux loss.
    """
    max_num_loops = num_loops * 2 if num_loops_train_mean else num_loops
    layers = [num_prelude_layers + num_shared_layers * (i + 1) for i in range(max_num_loops)]
    if not num_coda_layers:
        layers = layers[:-1]  # that is the final output, which has the main loss
    return layers
