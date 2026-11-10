"""CTC model"""

from __future__ import annotations
import functools
from typing import Optional
from i6_experiments.users.zeyer.model_interfaces.model_with_checkpoints import (
    ModelWithCheckpoint,
)

from i6_experiments.users.zeyer.datasets.librispeech import get_librispeech_task_raw_v2
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.ctc import (
    speed_pert_librosa_config,
    _batch_size_factor,
    _raw_sample_rate,
    train_exp as ctc_train_exp,
)
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.ctc_recog_ext import get_ctc_prior_probs
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.configs import (
    config_96gb_bf16_accgrad1,
    _get_cfg_lrlin_oclr_by_bs_nep_v3,
)

import returnn.frontend as rf
from returnn.frontend.decoder.transformer import TransformerDecoder
from returnn.frontend.encoder.conformer import (
    ConformerEncoder,
    ConformerEncoderLayer,
    ConformerConvSubsample,
    ConformerPositionwiseFeedForward,
)
from i6_experiments.users.zeyer.utils.sis_setup import get_setup_prefix_for_module
from sisyphus import tk


def py():
    # the baseline CTC (16 layers, 1024 dim, 100k batch) and its label prior; the TTS twin is Albert's recipe
    prefix = get_setup_prefix_for_module(__name__)
    task = get_librispeech_task_raw_v2(vocab="spm10k")
    prior = get_ctc_prior_probs(sis_get_model(vocab="spm10k"), task.train_dataset.copy_train_as_static())
    tk.register_output(f"{prefix}/ctc/baseline/L16-D1024-spm10k-auxAED-b100k/prior", prior)

    for num_layers, num_dims, batch_size in [(16, 1024, 100_000)]:
        # keeps aux_loss_layers=[4, 8]; the 19.5s audio cap drops the same 71 train seqs as the old target=75 cap
        ctc_train_exp(
            f"L{num_layers}-D{num_dims}-spm10k-auxAED-b{batch_size // 1000}k",
            config_96gb_bf16_accgrad1,
            model_config={
                "enc_build_dict": rf.build_dict(
                    ConformerEncoder,
                    input_layer=rf.build_dict(
                        ConformerConvSubsample,
                        out_dims=[32, 64, 64],
                        filter_sizes=[(3, 3), (3, 3), (3, 3)],
                        pool_sizes=[(1, 2)],
                        strides=[(1, 1), (3, 1), (2, 1)],  # downsampling 6
                    ),
                    num_layers=num_layers,
                    out_dim=num_dims,
                    encoder_layer=rf.build_dict(
                        ConformerEncoderLayer,
                        ff=rf.build_dict(
                            ConformerPositionwiseFeedForward, activation=rf.build_dict(rf.relu_square), with_bias=False
                        ),
                        num_heads=8,
                    ),
                ),
                "feature_batch_norm": True,
            },
            config_updates={
                **_get_cfg_lrlin_oclr_by_bs_nep_v3(batch_size, 100, batch_size_factor=_batch_size_factor),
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


_dep_bound_hash_by_model_name = {
    "L16-D1024-spm10k-auxAED-b100k": "j9jCdYuRRtCi",
}

_model_cache_by_name = {}
_called_base_ctc_py_once = False
_called_tts_ctc_py_once = False


def sis_get_model(
    name: str = "L16-D1024-spm10k-auxAED-b100k",
    *,
    vocab: Optional[str] = None,
    use_dependency_boundary: bool = True,
    epoch: Optional[int] = None,
) -> ModelWithCheckpoint:
    """Get some CTC model; assumed to already exist for deterministic results."""

    cache_name = name
    if name and epoch is not None:
        cache_name = f"{name}__epoch{epoch}"
    if cache_name in _model_cache_by_name:
        return _model_cache_by_name[cache_name]

    if use_dependency_boundary:
        from i6_experiments.common.helpers.dependency_boundary import dependency_boundary

        model = dependency_boundary(
            functools.partial(sis_get_model, name=name, use_dependency_boundary=False, epoch=epoch),
            hash=_dep_bound_hash_by_model_name.get(cache_name),
        )

    else:
        # noinspection PyProtectedMember
        from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.ctc import (
            py as ctc_py,
            _train_experiments as ctc_train_experiments,
        )
        from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.ctc_claix2023 import (
            py as ctc_claix2023_py,
        )
        from i6_experiments.users.zeyer.utils.sis_setup import disable_register_output

        global _called_base_ctc_py_once, _called_tts_ctc_py_once

        if not _called_base_ctc_py_once:
            with disable_register_output():
                ctc_py()
                ctc_claix2023_py()
            _called_base_ctc_py_once = True

        if name not in ctc_train_experiments and not _called_tts_ctc_py_once:
            with disable_register_output():
                py()
            _called_tts_ctc_py_once = True

        exp = ctc_train_experiments[name]
        model = exp

        if epoch is None:
            model = model.get_last_fixed_epoch()
        else:
            model = model.get_epoch(epoch)

    # No checkpoint-exists assert: the CTC model may still be in training, not always imported.
    _model_cache_by_name[cache_name] = model

    prefix = get_setup_prefix_for_module(__name__)
    # Note: Register the model checkpoint, such that any potential cleanup script
    # will not accidentally remove the model.
    if epoch is None:
        tk.register_output(f"{prefix}/ctc/baseline/{name}/checkpoint.pt", model.checkpoint.path)
    else:
        tk.register_output(f"{prefix}/ctc/baseline/{name}/checkpoint_epoch{epoch}.pt", model.checkpoint.path)
    model.checkpoint.path.creator.add_alias(f"{prefix}/ctc/baseline/{name}/training")
    return model
