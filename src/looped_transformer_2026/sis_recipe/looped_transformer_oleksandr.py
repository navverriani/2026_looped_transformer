"""
Looped Conformer encoder, on top of the baseline ``base-muon-wd63e_4-prope-drop0`` (see aed_base.py):
Albert's LibriSpeech CTC+AED setup with Muon, partial RoPE, no dropout.

All experiments have the same number of layer applications (16) as the baseline, so the same compute.
"""

from __future__ import annotations
from typing import Any, Dict, List, Sequence

from i6_experiments.users.zeyer.datasets.librispeech import get_librispeech_task_raw_v2
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.ctc import (
    speed_pert_librosa_config,
    _batch_size_factor,
    _raw_sample_rate,
    train_exp as ctc_train_exp,
    model_recog,
)
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.configs import (
    config_96gb_bf16_accgrad1,
    _get_cfg_lrlin_oclr_by_bs_nep_v3,
)
from i6_experiments.users.zeyer.recog import recog_model
from i6_experiments.users.zeyer.utils.sis_setup import get_setup_prefix_for_module

import returnn.frontend as rf
from returnn.frontend.decoder.transformer import TransformerDecoder
from sisyphus import tk

from .aed_base import train_aed, ctc_recog, enc_build_dict, muon_config_updates, muon_config_deletes
from ..looped_encoder import LoopedConformerEncoder
from ..looped_aed_model import looped_aed_model_def
from ..looped_ctc_model import LoopedCtcModel
from ..rope_attention import PartialRotaryPosSelfAttention


def py():
    prefix = get_setup_prefix_for_module(__name__)

    # 2 prelude layers + 4 shared layers x 3 loops + 2 coda layers = 16 layer applications, 8 layers.
    loop = dict(num_prelude_layers=2, num_shared_layers=4, num_loops=3, num_coda_layers=2)
    name = "loop-P2-S4x3-C2-muon-wd63e_4-prope-drop0"
    train(name, looped=loop, prefix=prefix)
    train(f"{name}-inj", looped={**loop, "input_injection": True}, prefix=prefix)
    # Self-conditioned CTC as in ESPnet (https://arxiv.org/abs/2104.02724):
    # CTC posterior feedback into the next loop, with the CTC loss after every loop on the same output layer.
    train(f"{name}-selfcond", looped={**loop, "posterior_feedback": "self_cond"}, prefix=prefix)
    # As LARM (https://arxiv.org/abs/2606.04678) between the loops: input injection, CTC posterior feedback
    # (with learned scale, shifted by one frame), depth FiLM.
    # The CTC loss is after every loop, so the clock embedding of LARM would be constant, and is not used.
    loop_larm = {**loop, "input_injection": True, "posterior_feedback": "larm", "depth_film": True}
    train(f"{name}-larm", looped=loop_larm, prefix=prefix)
    # Random number of loops in training, sampled as in Geiping et al. (https://arxiv.org/abs/2502.05171),
    # to be able to vary it in recog. 3 loops on average, as before. Gradients through the last 3 loops,
    # so not more memory than before.
    train(
        f"{name}-larm-rndLoops",
        looped={**loop_larm, "num_loops_train_mean": 2, "num_loops_backprop": 3},
        prefix=prefix,
    )


def train(name: str, *, looped: Dict[str, Any], recog_num_loops: Sequence[int] = (1, 2, 3, 4, 5, 6), prefix: str):
    """
    The baseline ``base-muon-wd63e_4-prope-drop0`` with a looped encoder.

    Aux CTC losses are after every loop and on the last layer.
    With posterior feedback, they all share the CTC output layer, which is also used for the feedback.

    :param name:
    :param looped: opts for :class:`LoopedConformerEncoder`
    :param recog_num_loops: additional CTC recogs of the final model with these numbers of loops
    :param prefix:
    """
    num_layers = (
        looped.get("num_prelude_layers", 0)
        + looped["num_shared_layers"] * looped["num_loops"]
        + looped.get("num_coda_layers", 0)
    )
    aux_loss_layers = loop_end_layers(**looped) + [num_layers]
    with_feedback = bool(looped.get("posterior_feedback"))
    # With shared CTC output layers, the model needs the same layers in recog to find the parameters.
    recog_config = {"aux_loss_layers": aux_loss_layers}
    exp = train_aed(
        name,
        enc_build_dict=enc_build_dict(
            LoopedConformerEncoder,
            num_layers=None,
            self_att=rf.build_dict(PartialRotaryPosSelfAttention),
            dropout=0.0,
            **looped,
        ),
        aux_loss_layers=aux_loss_layers,
        recog_config=recog_config,
        dec_dropout=0.0,
        weight_decay=6.3e-3,
        model_def=looped_aed_model_def if with_feedback else None,
        model_config_extra={"enc_aux_logits_share_weights": True} if with_feedback else None,
        prefix=prefix,
    )
    for num_loops in recog_num_loops:
        ctc_recog(
            exp,
            name=name,
            recog_name=f"ctc-loops{num_loops}",
            config={**recog_config, "looped_num_loops": num_loops},
            prefix=prefix,
        )
    return exp


def loop_end_layers(
    *,
    num_shared_layers: int,
    num_loops: int,
    num_prelude_layers: int = 0,
    num_coda_layers: int = 0,
    num_loops_train_mean: Any = None,
    **_other,
) -> List[int]:
    """
    :return: for ``aux_loss_layers`` (1-based, in unrolled layers): the last layer of every loop,
        without the final layer.
        With a random number of loops, only of the first loop, because only that one always exists.
    """
    num_layers = num_prelude_layers + num_shared_layers * num_loops + num_coda_layers
    layers = [num_prelude_layers + num_shared_layers * (i + 1) for i in range(num_loops)]
    if num_loops_train_mean:
        layers = layers[:1]
    return [layer for layer in layers if layer < num_layers]


def train_ctc_model(
    name: str,
    *,
    looped: Dict[str, Any],
    recog_num_loops: Sequence[int] = (1, 2, 3, 4, 5, 6),
    bs: int = 100_000,
    nep: int = 100,
    peak_lr: float = 5e-3,
    weight_decay: float = 6.3e-3,
    prefix: str,
):
    """
    Like :func:`train`, but on the CTC model with aux AED decoder,
    i.e. the baseline L16-D1024-spm10k-auxAED-b100k (see ctc.py), with Muon, partial RoPE, no dropout.
    Not used currently: the baseline is Albert's CTC+AED setup (:func:`train`).

    :param name:
    :param looped: opts for :class:`LoopedConformerEncoder`
    :param recog_num_loops: additional recogs of the final model with these numbers of loops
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
    model_config = {
        "enc_build_dict": enc_build_dict(
            LoopedConformerEncoder,
            num_layers=None,
            self_att=rf.build_dict(PartialRotaryPosSelfAttention),
            dropout=0.0,
            **looped,
        ),
        "feature_batch_norm": True,
        "ctc_model_cls": f"{LoopedCtcModel.__module__}.{LoopedCtcModel.__qualname__}",
    }
    if looped.get("posterior_feedback"):
        # The aux CTC losses train the same posteriors which are fed back.
        model_config["enc_aux_logits_share_weights"] = True
    model = ctc_train_exp(
        name,
        config_96gb_bf16_accgrad1,
        prefix=prefix + "/ctc/",
        task=task,
        model_config=model_config,
        config_updates={
            **_get_cfg_lrlin_oclr_by_bs_nep_v3(bs, nep, peak_lr=peak_lr, batch_size_factor=_batch_size_factor),
            **muon_config_updates,
            "optimizer.weight_decay": weight_decay,
            "__train_audio_preprocess": speed_pert_librosa_config,
            "speed_pert_discrete_values": [0.7, 0.8, 0.9, 1.0, 1.1],
            # Training only. The decoder of train_ls_base, without dropout.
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
            "aux_loss_layers": loop_end_layers(**looped),
            "max_seq_length_default_target": None,
            "max_seq_length_default_input": 19.5 * _raw_sample_rate,
        },
        config_deletes=muon_config_deletes,
        post_config_updates={"log_grad_norm": True, "__multi_proc_dataset_opts": {"num_workers": 25}},
        env_updates={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    )
    for num_loops in recog_num_loops:
        res = recog_model(
            task,
            model.get_last_fixed_epoch(),
            model_recog,
            config={"looped_num_loops": num_loops},
            name=f"{prefix}/ctc/{name}/recog-loops{num_loops}",
        )
        tk.register_output(f"{prefix}/ctc/{name}/recog-loops{num_loops}", res.output)
    return model
