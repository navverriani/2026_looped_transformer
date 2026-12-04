"""
Baselines: Albert's LibriSpeech CTC+AED setup (EncL16-DecL6-D1024-spm10k), single GPU on RZ.

``train_ls_base`` from ``i6_experiments.users.zeyer.experiments.exp2026_05_28_tts_encoder`` is used as it is.
:func:`train_aed` is the same setup, with the encoder and some options exposed, for everything on top.
"""

from __future__ import annotations
from typing import Any, Dict, Optional, Sequence, Union

from i6_experiments.users.zeyer.datasets.librispeech import get_librispeech_task_raw_v2
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines import configs
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.aed import (
    train_exp as aed_train_exp,
    _raw_sample_rate,
)
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.ctc import model_recog as ctc_model_recog
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.optim_ext.muon import Muon
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.recog_ext.aed_ctc import (
    aed_ctc_timesync_recog_recomb_auto_scale,
)
from i6_experiments.users.zeyer.experiments.exp2026_05_28_tts_encoder import train_ls_base
from i6_experiments.users.zeyer.model_interfaces import ModelDef
from i6_experiments.users.zeyer.model_interfaces.model_with_checkpoints import (
    ModelWithCheckpoint,
    ModelWithCheckpoints,
)
from i6_experiments.users.zeyer.recog import recog_model
from i6_experiments.users.zeyer.speed_pert.librosa_config import speed_pert_librosa_config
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

from ..rope_attention import PartialRotaryPosSelfAttention

# Muon as in base-ls-muon (exp2026_05_28_tts_encoder_rz.py).
muon_config_updates = {"optimizer.class": rf.build_dict(Muon)["class"]}
muon_config_deletes = ["optimizer.epsilon"]
muon_lr_opts = dict(base_lr=1.0, peak_lr=5e-3)


def py():
    prefix = get_setup_prefix_for_module(__name__)

    # Albert's baselines, as they are. Same job hashes as in exp2026_05_28_tts_encoder_rz.py.
    # Results there: joint AED+CTC first-pass, {"dev-clean", "dev-other", "test-clean", "test-other"}.
    # {"dev-clean": 1.87, "dev-other": 4.06, "test-clean": 2.06, "test-other": 4.38}
    exp = train_ls_base("base-ls", prefix=prefix)
    ctc_recog(exp, name="base-ls", prefix=prefix)
    # {"dev-clean": 1.91, "dev-other": 4.28, "test-clean": 2.09, "test-other": 4.46}
    exp = train_ls_base(
        "base-ls-muon",
        prefix=prefix,
        **muon_lr_opts,
        config_updates_extra=muon_config_updates,
        config_deletes_extra=muon_config_deletes,
    )
    ctc_recog(exp, name="base-ls-muon", prefix=prefix)

    # base-ls-muon with packed tensors and CUDA graphs. The config is from
    # asr-base-mgpu-logmel-muon-lr5e3-wdbl-nep38-packed-graphc (exp2026_05_28_tts_encoder_fzj.py),
    # without the multi-GPU part.
    exp = train_ls_base(
        "base-ls-muon-packed-graphc",
        prefix=prefix,
        **muon_lr_opts,
        behavior_version=29,  # packed tensors need >= 29
        config_updates_extra={
            **muon_config_updates,
            "packed_tensors": True,
            "batch_size": None,
            "packed_batch_size": {"data": 100_000 * configs._batch_size_factor, "classes": 5_000},
            # laplace sorting exists to reduce padding, which packing already removes
            "batching": "random",
            "torch_cuda_graph": {
                "batch_size_bound": 500,
                "dim_capacity": {"data": 312_000, "classes": 80},
                "warmup_steps": 0,
                "compile": True,
            },
        },
        config_deletes_extra=muon_config_deletes,
    )
    ctc_recog(exp, name="base-ls-muon-packed-graphc", prefix=prefix)

    # base-ls-muon with the other changes from Albert's list:
    # WD 0.0063, partial RoPE instead of rel-pos self-attention, no dropout.
    train_aed(
        "base-muon-wd63e_4-prope-drop0",
        prefix=prefix,
        enc_build_dict=enc_build_dict(self_att=rf.build_dict(PartialRotaryPosSelfAttention), dropout=0.0),
        dec_dropout=0.0,
        weight_decay=6.3e-3,
    )


def train_aed(
    name: str,
    *,
    enc_build_dict: Dict[str, Any],
    aux_loss_layers: Sequence[int] = (4, 10, 16),
    recog_config: Optional[Dict[str, Any]] = None,
    dec_dropout: Optional[float] = None,
    weight_decay: float = 1e-2,
    model_def: Optional[ModelDef] = None,
    model_config_extra: Optional[Dict[str, Any]] = None,
    config_updates_extra: Optional[Dict[str, Any]] = None,
    nep: int = 100,
    prefix: str,
) -> ModelWithCheckpoints:
    """
    ``train_ls_base`` with Muon (base-ls-muon), with the encoder and some options exposed.

    :param name:
    :param enc_build_dict: see :func:`enc_build_dict`
    :param aux_loss_layers: encoder layers (1-based) with aux CTC loss.
        The CTC output of the last one is used in recog
    :param recog_config: further config for the recogs
    :param dec_dropout: dropout and attention dropout of the decoder. None is the default of the decoder
    :param weight_decay:
    :param model_def: default is the baseline AED model def
    :param model_config_extra:
    :param config_updates_extra:
    :param nep: number of epochs
    :param prefix:
    """
    ctc_layer = aux_loss_layers[-1]
    model_config = {
        "behavior_version": 24,
        "__serialization_version": 2,
        "enc_build_dict": enc_build_dict,
        "dec_build_dict": rf.build_dict(
            TransformerDecoder,
            num_layers=6,
            model_dim=1024,
            norm=rf.build_dict(rf.RMSNorm),
            ff=rf.build_dict(rf.decoder.transformer.FeedForwardGated),
            layer_opts=dict(self_att=rf.build_dict(rf.RotaryPosCausalSelfAttention, with_bias=False)),
            **({"dropout": dec_dropout, "att_dropout": dec_dropout} if dec_dropout is not None else {}),
        ),
        "feature_batch_norm": True,
        **(model_config_extra or {}),
    }
    exp = aed_train_exp(
        name,
        configs.config_96gb_bf16_accgrad1,
        prefix=prefix + "/aed/",
        model_def=model_def,
        model_config=model_config,
        config_updates={
            **configs._get_cfg_lrlin_oclr_by_bs_nep_v4(nep, **muon_lr_opts),
            "batch_size": 100_000 * configs._batch_size_factor,
            **muon_config_updates,
            "optimizer.weight_decay": weight_decay,
            "accum_grad_multiple_step": 1,
            "__train_audio_preprocess": speed_pert_librosa_config,
            "speed_pert_discrete_values": [0.7, 0.8, 0.9, 1.0, 1.1],
            "aux_loss_layers": list(aux_loss_layers),
            "dec_aux_loss_layers": [3],
            "max_seq_length_default_target": None,
            "max_seq_length_default_input": 19.5 * _raw_sample_rate,
            **(config_updates_extra or {}),
        },
        config_deletes=muon_config_deletes,
        post_config_updates={"log_grad_norm": True, "__multi_proc_dataset_opts": {"num_workers": 25}},
        vocab="spm10k",
        train_vocab_opts={"other_opts": {"class": "SamplingBytePairEncoding", "breadth_prob": 0.01}},
        dataset_train_opts={"train_epoch_split": 1, "train_epoch_wise_filter": None},
        env_updates={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    )
    aed_ctc_timesync_recog_recomb_auto_scale(
        prefix=prefix + "/aed/" + name + "/aed+ctc",
        task=get_librispeech_task_raw_v2(vocab="spm10k"),
        aed_ctc_model=exp.get_last_fixed_epoch(),
        aux_ctc_layer=ctc_layer,
        **({"extra_config": recog_config} if recog_config else {}),
    )
    ctc_recog(exp, name=name, ctc_layer=ctc_layer, config=recog_config, prefix=prefix)
    return exp


def ctc_recog(
    exp: Union[ModelWithCheckpoints, ModelWithCheckpoint],
    *,
    name: str,
    ctc_layer: int = 16,
    recog_name: str = "ctc",
    config: Optional[Dict[str, Any]] = None,
    task=None,
    prefix: str,
):
    """
    Recog with only the CTC output of the encoder (the baseline CTC recog), on the last epoch.
    This is the main measure in this project.

    :param exp: training (then its last epoch is used), or one model
    :param name:
    :param ctc_layer: encoder layer whose CTC output is used
    :param recog_name:
    :param config: further config for the recog
    :param task: default is LibriSpeech with spm10k
    :param prefix:
    """
    res = recog_model(
        task or get_librispeech_task_raw_v2(vocab="spm10k"),
        exp.get_last_fixed_epoch() if isinstance(exp, ModelWithCheckpoints) else exp,
        ctc_model_recog,
        config={"aux_loss_layers": [ctc_layer], **(config or {})},
        name=f"{prefix}/aed/{name}/{recog_name}",
    )
    tk.register_output(f"{prefix}/aed/{name}/{recog_name}-res.txt", res.output)
    return res


def enc_build_dict(
    cls=ConformerEncoder,
    *,
    self_att: Optional[Dict[str, Any]] = None,
    dropout: Optional[float] = None,
    num_layers: Optional[int] = 16,
    **opts,
) -> Dict[str, Any]:
    """
    The encoder of ``train_ls_base``.

    :param cls: encoder class
    :param self_att: self-attention of the layers. Default is the default of the Conformer layer (rel-pos)
    :param dropout: dropout, attention dropout and input dropout. None is the default of the encoder
    :param num_layers: None if ``cls`` does not have it
    :param opts: further options for ``cls``
    """
    if num_layers is not None:
        opts["num_layers"] = num_layers
    if dropout is not None:
        opts.update(dropout=dropout, att_dropout=dropout, input_dropout=dropout)
    return rf.build_dict(
        cls,
        input_layer=rf.build_dict(
            ConformerConvSubsample,
            out_dims=[32, 64, 64],
            filter_sizes=[(3, 3), (3, 3), (3, 3)],
            pool_sizes=[(1, 2)],
            strides=[(1, 1), (3, 1), (2, 1)],  # downsampling 6
        ),
        out_dim=1024,
        encoder_layer=rf.build_dict(
            ConformerEncoderLayer,
            ff=rf.build_dict(
                ConformerPositionwiseFeedForward, activation=rf.build_dict(rf.relu_square), with_bias=False
            ),
            **({"self_att": self_att} if self_att else {}),
            num_heads=8,
        ),
        **opts,
    )
