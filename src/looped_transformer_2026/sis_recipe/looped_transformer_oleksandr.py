"""
Looped Conformer encoder, on David's 25h budget training (train.py, configs.py):
his baseline ``conformer-L16-D1024-spm10k-aedctc-25h`` (looped_transformer_david.py) with a looped encoder.

All experiments have the same number of block applications (16) as the baseline.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Sequence, Tuple
import functools

from i6_experiments.users.zeyer.datasets.librispeech import get_librispeech_task_raw_v2
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.aed import aed_model_def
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
    _get_cfg_lrlin_oclr_by_bs_nep_v4,
)
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.recog_ext.aed_ctc import (
    aed_ctc_timesync_recog_recomb_auto_scale,
)
from i6_experiments.users.zeyer.model_interfaces.model_with_checkpoints import ModelWithCheckpoint
from i6_experiments.users.zeyer.recog import recog_model
from i6_experiments.users.zeyer.utils.dict_update import dict_update_deep
from i6_experiments.users.zeyer.utils.sis_setup import get_setup_prefix_for_module

import returnn.frontend as rf
from returnn.frontend.decoder.transformer import TransformerDecoder
from sisyphus import tk

from .aed_base import ctc_recog, enc_build_dict, muon_config_updates, muon_config_deletes
from ..configs import config_aed_packed_muon, model_aed_dec6, enc_conformer_l16
from ..encoder import LoopEncoder
from ..loop_aed_model import loop_aed_model_def
from ..looped_encoder import LoopedConformerEncoder
from ..looped_ctc_model import LoopedCtcModel
from ..rope_attention import PartialRotaryPosSelfAttention
from ..train import train


def py():
    prefix = get_setup_prefix_for_module(__name__)
    task, lr = librispeech_task_and_lr()
    experiments(task=task, lr=lr, prefix=prefix)


def librispeech_task_and_lr():
    """:return: task and LR schedule as in looped_transformer_david.py"""
    task = get_librispeech_task_raw_v2(
        vocab="spm10k",
        train_vocab_opts={"other_opts": {"class": "SamplingBytePairEncoding", "breadth_prob": 0.01}},
        train_epoch_split=1,
        train_epoch_wise_filter=None,
        extra_args={"seq_ordering": "random"},
    )
    lr = functools.partial(_get_cfg_lrlin_oclr_by_bs_nep_v4, peak_lr=5e-3)
    return task, lr


def experiments(
    *, config: Dict[str, Any] = config_aed_packed_muon, hours: float = 25, tag: str = "25h", task, lr, prefix: str
):
    """
    The looped experiments.

    :param config: training config
    :param hours: training time budget per model
    :param tag: end of the experiment names, for the hardware and the budget
    :param task:
    :param lr: number of epochs -> LR schedule config
    :param prefix:
    """
    opts = dict(config=config, hours=hours, task=task, lr=lr, prefix=prefix)

    # 2 blocks + 4 blocks x 3 passes + 2 blocks = 16 block applications, 8 blocks.
    groups = [(2, 1), (4, 3), (2, 1)]
    aux = pass_end_layers(groups)  # [6, 10, 14, 16]
    name = f"loop-P2-S4x3-C2-D1024-spm10k-aedctc-{tag}"
    train_loop(name, loop_enc_build_dict(groups), aux_loss_layers=aux, **opts)
    train_loop(f"{name}-inj", loop_enc_build_dict(groups, injection=True), aux_loss_layers=aux, **opts)
    # Self-conditioned CTC as in ESPnet (https://arxiv.org/abs/2104.02724):
    # CTC posterior feedback into the next pass, with the CTC loss after every pass on the same output layer.
    train_loop(
        f"{name}-selfcond",
        loop_enc_build_dict(groups, feedback="self_cond"),
        aux_loss_layers=aux,
        feedback=True,
        **opts,
    )
    # As LARM (https://arxiv.org/abs/2606.04678) between the passes: input injection, CTC posterior feedback
    # (with learned scale, shifted by one frame), depth FiLM.
    # The CTC loss is after every pass, so the clock embedding of LARM would be constant, and is not used.
    train_loop(
        f"{name}-larm",
        loop_enc_build_dict(groups, injection=True, feedback="larm", film=True),
        aux_loss_layers=aux,
        feedback=True,
        **opts,
    )
    # Random number of loops in training, sampled as in Geiping et al. (https://arxiv.org/abs/2502.05171),
    # to be able to vary it in recog. 3 loops on average, as before. Gradients through the last 3 loops.
    # LoopEncoder does not have this, so this one is on LoopedConformerEncoder (the same model otherwise).
    # Only the first loop and the last layer always exist, so only those have a CTC loss.
    # Without the CUDA graph: one captured graph has a fixed number of loops.
    train_loop(
        f"{name}-larm-rndLoops",
        rf.build_dict(
            LoopedConformerEncoder,
            num_prelude_layers=2,
            num_shared_layers=4,
            num_loops=3,
            num_coda_layers=2,
            input_injection=True,
            posterior_feedback="larm",
            depth_film=True,
            num_loops_train_mean=2,
            num_loops_backprop=3,
            **_enc_conformer_opts,
        ),
        aux_loss_layers=[6, 16],
        feedback=True,
        recog_num_loops=(1, 2, 3, 4, 5, 6),
        **{**opts, "config": dict_update_deep(config, None, ["torch_cuda_graph"])},
    )


# The baseline Conformer (configs.py) without what the looped encoders set themselves.
_enc_conformer_opts = {k: v for k, v in enc_conformer_l16.items() if k not in ("class", "num_layers")}


def loop_enc_build_dict(groups: Sequence[Tuple[int, int]], **opts) -> Dict[str, Any]:
    """
    :param groups: (blocks, passes) per group, see :class:`LoopEncoder`
    :param opts: further options for :class:`LoopEncoder`: injection, feedback, clock, film
    :return: the baseline Conformer ``enc_conformer_l16`` with its blocks in looped groups
    """
    return rf.build_dict(LoopEncoder, groups=list(groups), **_enc_conformer_opts, **opts)


def pass_end_layers(groups: Sequence[Tuple[int, int]]) -> List[int]:
    """
    :return: for ``aux_loss_layers`` (1-based, in block applications):
        the last block of every pass of the looped groups, and the last block of the encoder.
    """
    layers, num_layers = [], 0
    for num_blocks, num_passes in groups:
        for _ in range(num_passes):
            num_layers += num_blocks
            if num_passes > 1:
                layers.append(num_layers)
    return layers if layers[-1:] == [num_layers] else layers + [num_layers]


def train_loop(
    name: str,
    enc_build_dict: Dict[str, Any],  # noqa
    *,
    aux_loss_layers: Sequence[int],
    feedback: bool = False,
    config: Optional[Dict[str, Any]] = None,
    recog_num_loops: Sequence[int] = (),
    hours: float = 25,
    task,
    lr,
    prefix: str,
) -> ModelWithCheckpoint:
    """
    David's budget training (``train``) of the baseline AED model with a looped encoder,
    with the joint AED+CTC recog and the CTC-only recog of the last layer.

    :param name:
    :param enc_build_dict: :class:`LoopEncoder` or :class:`LoopedConformerEncoder`
    :param aux_loss_layers: block applications (1-based) with aux CTC loss. The last one is used in recog
    :param feedback: the encoder has CTC posterior feedback.
        Then all aux CTC losses share the CTC output layer, which is also used for the feedback
    :param config: training config. Default is ``config_aed_packed_muon``
    :param recog_num_loops: additional CTC recogs with these numbers of loops (:class:`LoopedConformerEncoder` only)
    :param hours: training time budget
    :param task:
    :param lr: number of epochs -> LR schedule config
    :param prefix:
    """
    aux_loss_layers = list(aux_loss_layers)
    model_config = {**model_aed_dec6, "enc_build_dict": enc_build_dict}
    if feedback:
        model_config["enc_aux_logits_share_weights"] = True
    model = train(
        name,
        model_config,
        config_aed_packed_muon if config is None else config,
        lr=lr,
        config_updates={"aux_loss_layers": aux_loss_layers},
        task=task,
        hours=hours,
        model_def=loop_aed_model_def if feedback else aed_model_def,
        prefix=f"{prefix}/aed/",
    )
    # With shared CTC output layers, the model needs the same layers in recog to find the parameters.
    # David's recog() does not pass a config, so the recog is called directly here.
    recog_config = {"aux_loss_layers": aux_loss_layers}
    aed_ctc_timesync_recog_recomb_auto_scale(
        prefix=f"{prefix}/aed/{name}/aed+ctc",
        task=task,
        aed_ctc_model=model,
        aux_ctc_layer=aux_loss_layers[-1],
        extra_config=recog_config,
    )
    ctc_recog(model, name=name, ctc_layer=aux_loss_layers[-1], config=recog_config, task=task, prefix=prefix)
    for num_loops in recog_num_loops:
        ctc_recog(
            model,
            name=name,
            ctc_layer=aux_loss_layers[-1],
            recog_name=f"ctc-loops{num_loops}",
            config={**recog_config, "looped_num_loops": num_loops},
            task=task,
            prefix=prefix,
        )
    return model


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
    A looped encoder on the CTC model with aux AED decoder,
    i.e. the baseline L16-D1024-spm10k-auxAED-b100k (see ctc.py), with Muon, partial RoPE, no dropout.
    Not used currently: the baseline is the AED model (:func:`train_loop`).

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
