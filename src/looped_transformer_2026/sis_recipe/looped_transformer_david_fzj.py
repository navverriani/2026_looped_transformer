from __future__ import annotations

import functools
import os

from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.configs import _get_cfg_lrlin_oclr_by_bs_nep_v4
from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.recog_ext.aed_ctc_batched import (
    aed_ctc_timesync_recog_recomb_auto_scale_batched,
    ctc_greedy_recog_batched,
)
from i6_experiments.users.zeyer.datasets.librispeech import get_librispeech_task_raw_v2
from i6_experiments.users.zeyer.datasets.loquacious import get_loquacious_task_raw_v2
from i6_experiments.users.zeyer.utils.dict_update import dict_update_deep
from i6_experiments.users.zeyer.utils.sis_setup import get_setup_prefix_for_module
from i6_experiments.users.schmitt.experiments.exp2026_08_27_aed_llm_vocab.sis_recipe.loquacious_aed_packed import (
    _with_train_dataset_opts,
)
from sisyphus import tk
from sisyphus.graph import OutputPath

from looped_transformer_2026.configs import (
    config_aed_packed_muon,
    config_aed_packed_muon_loquacious,
    model_aed_dec6,
    enc_conformer_l16,
    enc_trafopp_l16,
    enc_loop_conformer,
)
from looped_transformer_2026.train import train
from looped_transformer_2026.encoder import loop_ctc_layers
from looped_transformer_2026.sis_recipe.looped_transformer_david import loop_ablation, train_loop, table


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
    lr = functools.partial(_get_cfg_lrlin_oclr_by_bs_nep_v4, peak_lr=5e-3)
    # JUPITER: the 4 GPUs of a node, one process each, the gradients are averaged over them before every update
    config = dict_update_deep(
        config_aed_packed_muon,
        {"__num_processes": 4, "__cpu_rqmt": 72, "torch_distributed": {"reduce_type": "grad_explicit"}},
    )
    # losses to Weights & Biases: written offline into wandb/ of the setup, uploaded from the login node (wandb sync)
    config["__wandb"] = {"project": "looped-transformer", "mode": "offline", "dir": os.getcwd()}

    name = "conformer-L16-D1024-spm10k-aedctc-mgpu4-9h"
    model_config = {**model_aed_dec6, "enc_build_dict": enc_conformer_l16}
    model = train(name, model_config, config, lr=lr, task=task, hours=9, prefix=f"{prefix}/aed/")
    aed_ctc_timesync_recog_recomb_auto_scale_batched(
        prefix=f"{prefix}/aed/{name}/aed+ctc", task=task, aed_ctc_model=model, aux_ctc_layer=16, num_shards=8
    )

    name = "conformer-relpos-L16-D1024-spm10k-aedctc-mgpu4-9h"
    enc = dict_update_deep(enc_conformer_l16, None, ["encoder_layer.self_att"])
    model_config = {**model_aed_dec6, "enc_build_dict": enc}
    model = train(name, model_config, config, lr=lr, task=task, hours=9, prefix=f"{prefix}/aed/")
    aed_ctc_timesync_recog_recomb_auto_scale_batched(
        prefix=f"{prefix}/aed/{name}/aed+ctc", task=task, aed_ctc_model=model, aux_ctc_layer=16, num_shards=8
    )

    name = "conformer-ropefull-L16-D1024-spm10k-aedctc-mgpu4-9h"
    enc = dict_update_deep(enc_conformer_l16, {"encoder_layer.self_att.rope_fraction": 1.0})
    model_config = {**model_aed_dec6, "enc_build_dict": enc}
    model = train(name, model_config, config, lr=lr, task=task, hours=9, prefix=f"{prefix}/aed/")
    aed_ctc_timesync_recog_recomb_auto_scale_batched(
        prefix=f"{prefix}/aed/{name}/aed+ctc", task=task, aed_ctc_model=model, aux_ctc_layer=16, num_shards=8
    )

    name = "trafopp-L16-D1024-spm10k-aedctc-mgpu4-9h"
    model_config = {**model_aed_dec6, "enc_build_dict": enc_trafopp_l16}
    model = train(name, model_config, config, lr=lr, task=task, hours=9, prefix=f"{prefix}/aed/")
    aed_ctc_timesync_recog_recomb_auto_scale_batched(
        prefix=f"{prefix}/aed/{name}/aed+ctc", task=task, aed_ctc_model=model, aux_ctc_layer=16, num_shards=8
    )

    # the two Transformer++ of the Conformer's size, the deep one with a CTC loss on its last block as well
    name = "trafopp-L30-D1024-spm10k-aedctc-mgpu4-9h"
    model_config = {**model_aed_dec6, "enc_build_dict": {**enc_trafopp_l16, "num_layers": 30}}
    deep = dict_update_deep(config, {"aux_loss_layers": [4, 10, 16, 30]})
    model = train(name, model_config, deep, lr=lr, task=task, hours=9, prefix=f"{prefix}/aed/")
    aed_ctc_timesync_recog_recomb_auto_scale_batched(
        prefix=f"{prefix}/aed/{name}/aed+ctc", task=task, aed_ctc_model=model, aux_ctc_layer=30, num_shards=8
    )

    name = "trafopp-L16-D1408-spm10k-aedctc-mgpu4-9h"
    enc = dict_update_deep(enc_trafopp_l16, {"out_dim": 1408, "encoder_layer.num_heads": 11})
    model_config = {**model_aed_dec6, "enc_build_dict": enc}
    model = train(name, model_config, config, lr=lr, task=task, hours=9, prefix=f"{prefix}/aed/")
    aed_ctc_timesync_recog_recomb_auto_scale_batched(
        prefix=f"{prefix}/aed/{name}/aed+ctc", task=task, aed_ctc_model=model, aux_ctc_layer=16, num_shards=8
    )


def loquacious():
    # all trainings of the RZ recipe on Loquacious large, 9 h on a node; train files split over the 4 ranks (Robin)
    prefix = get_setup_prefix_for_module(__name__)
    lr = functools.partial(_get_cfg_lrlin_oclr_by_bs_nep_v4, peak_lr=5e-3)
    task = get_loquacious_task_raw_v2(vocab="spm10k", train_seq_ordering="random", multi_proc=4)
    task = _with_train_dataset_opts(task, {"distrib_shard_files": True, "sharding_fix": True})
    # Robin's node limits: 4 data workers and 200 GB per process; the file cache evicts used shards (RAM-backed tmp)
    node = {"__num_processes": 4, "__cpu_rqmt": 72, "__mem_rqmt": 200}
    node["torch_distributed"] = {"reduce_type": "grad_explicit"}
    loq = dict_update_deep(config_aed_packed_muon_loquacious, node)
    loq["__post_config"] = {"file_cache_opts": {"cleanup_files_wanted_older_than_days": 1.0 / (24 * 60)}}
    loq["__wandb"] = {"project": "looped-transformer-loquacious", "mode": "offline", "dir": os.getcwd()}
    aed = f"{prefix}/loquacious/aed/"
    hours = 9

    # baseline: Conformer, 16 blocks, RoPE on half of each head (of the baselines only this one, David)
    name = f"conformer-L16-D1024-spm10k-aedctc-mgpu4-{hours}h"
    model_config = {**model_aed_dec6, "enc_build_dict": enc_conformer_l16}
    model = train(name, model_config, loq, lr=lr, task=task, hours=hours, prefix=aed)
    recog_batched(name, model, task=task, prefix=aed)

    opts = dict(task=task, config=loq, lr=lr, hours=hours, prefix=aed, budget=f"mgpu4-{hours}h", recog=recog_batched)

    # single loop: the middle 8 blocks 3 times, 4 + 8 x 3 + 4 = 32 applications
    loop_ablation("4-8x3-4", [(4, 1), (8, 3), (4, 1)], **opts)
    # two passes instead of three, with self-conditioned CTC and injection
    enc = {**enc_loop_conformer, "groups": [(4, 1), (8, 2), (4, 1)], "feedback": "every_pass", "injection": True}
    train_loop("loopconformer-4-8x2-4-selfcond-inj", enc, loop_ctc_layers(enc["groups"]), **opts)

    # two loops: the middle as two loops of 4 blocks, 4 + 4 x 3 + 4 x 3 + 4 = 32 applications
    loop_ablation("4-4x3-4x3-4", [(4, 1), (4, 3), (4, 3), (4, 1)], **opts)
    # two passes each instead of three, with all additions
    enc = {**enc_loop_conformer, "groups": [(4, 1), (4, 2), (4, 2), (4, 1)], "feedback": "every_pass"}
    enc = {**enc, "injection": True, "pass_embedding": True}
    train_loop("loopconformer-4-4x2-4x2-4-selfcond-inj-pass", enc, loop_ctc_layers(enc["groups"]), **opts)
    # the pass in every looped block instead of the pass embedding: a scale and shift per pass in its norms (adaLN)
    enc = {**enc_loop_conformer, "groups": [(4, 1), (4, 3), (4, 3), (4, 1)], "feedback": "every_pass"}
    enc = {**enc, "injection": True, "pass_norm": True}
    train_loop("loopconformer-4-4x3-4x3-4-selfcond-inj-passnorm", enc, loop_ctc_layers(enc["groups"]), **opts)

    # Albert's variants of the best loop: two loops, self-conditioned CTC, injection, pass embedding
    best = {**enc_loop_conformer, "groups": [(4, 1), (4, 3), (4, 3), (4, 1)], "feedback": "every_pass"}
    best = {**best, "injection": True, "pass_embedding": True}
    ctc = loop_ctc_layers(best["groups"])
    # every loop starts from a zero state, its input is injected before every pass, the first as well
    train_loop("loopconformer-4-4x3-4x3-4-selfcond-inj-pass-h0zero", {**best, "init": "zero"}, ctc, **opts)
    # no coda, its 4 blocks are in the prelude: 8 + 4 x 3 + 4 x 3 = 32 applications
    enc = {**best, "groups": [(8, 1), (4, 3), (4, 3)]}
    train_loop("loopconformer-8-4x3-4x3-selfcond-inj-pass", enc, loop_ctc_layers(enc["groups"]), **opts)
    # truncated backprop (Geiping et al. 2025): only the last pass of each loop gets gradients
    train_loop("loopconformer-4-4x3-4x3-4-selfcond-inj-pass-bp1", {**best, "backprop_passes": 1}, ctc, **opts)
    enc = {**best, "init": "zero", "backprop_passes": 1}
    train_loop("loopconformer-4-4x3-4x3-4-selfcond-inj-pass-h0zero-bp1", enc, ctc, **opts)

    # controls without a loop: the Conformer in 8 groups of 2 blocks, a CTC loss after each like the two loops
    enc = {**enc_loop_conformer, "groups": [(2, 1)] * 8}
    train_loop("conformer-L16-ctc2", enc, loop_ctc_layers(enc["groups"]), **opts)
    # + self-conditioned CTC
    enc = {**enc, "feedback": "every_pass"}
    train_loop("conformer-L16-ctc2-selfcond", enc, loop_ctc_layers(enc["groups"]), **opts)

    tables(aed)


def tables(aed):
    # the Loquacious tables of paper/ (loq-*), built as tables() of the RZ recipe from the outputs registered above
    out = {t.name: t._sis_path for t in tk.sis_graph.targets if isinstance(t, OutputPath)}
    c, x = "\\cmark", "\\xmark"
    every, every4 = "4, 12, 20, 28, 32", "4, 8, \\dots, 32"
    sets = ["dev", "test"]
    # dev and test by the corpus an utterance comes from
    sources = [f"{s}_{k}" for s in sets for k in ["voxpopuli", "commonvoice", "librispeech", "yodas"]]

    # ctc: positions of the CTC losses; the rows with + add one change each to the row above
    rows, by_source = [], []
    for name, label, ctc, fb, inj, emb in [
        ("conformer-L16", "Conformer (baseline)", "4, 10, 16", "", "", ""),
        ("conformer-L16-ctc2", "No loop, 8 CTC losses", "2, 4, \\dots, 16", x, "", ""),
        ("conformer-L16-ctc2-selfcond", "+ self-cond., no loop", "2, 4, \\dots, 16", c, "", ""),
        ("loopconformer-4-8x3-4", "Loop", "4, 28, 32", x, x, x),
        ("loopconformer-4-8x3-4-ctcpass", "Loop, CTC after every pass", every, x, x, x),
        ("loopconformer-4-8x3-4-selfcond", "+ self-conditioning", every, c, x, x),
        ("loopconformer-4-8x3-4-selfcond-inj", "+ prelude injection", every, c, c, x),
        ("loopconformer-4-8x3-4-selfcond-inj-pass", "+ pass embedding", every, c, c, c),
        ("loopconformer-4-8x2-4-selfcond-inj", "Loop, two passes", "4, 12, 20, 24", c, c, x),
        ("loopconformer-4-4x3-4x3-4", "Two loops", "4, 16, 28, 32", x, x, x),
        ("loopconformer-4-4x3-4x3-4-ctcpass", "Two loops, CTC every pass", every4, x, x, x),
        ("loopconformer-4-4x3-4x3-4-selfcond", "+ self-cond., two loops", every4, c, x, x),
        ("loopconformer-4-4x3-4x3-4-selfcond-inj", "+ prelude inj., two loops", every4, c, c, x),
        ("loopconformer-4-4x3-4x3-4-selfcond-inj-pass", "+ pass emb., two loops", every4, c, c, c),
        ("loopconformer-4-4x2-4x2-4-selfcond-inj-pass", "Two loops, two passes", "4, 8, \\dots, 24", c, c, c),
    ]:
        rows.append({"model": label, "ctc": ctc, "fb": fb, "inj": inj, "emb": emb, **cells(out, aed, name, sets)})
        by_source.append({"model": label, **{k: v for k, v in cells(out, aed, name, sources).items() if k.startswith("aed_")}})
    table("loq-loops", list(rows[0]), rows)
    table("loq-sources", list(by_source[0]), by_source)

    # variants of the best loop (two loops with all additions): one column per property, bold = differs from the first row
    full, bold = "$4 + 4 \\times 3 + 4 \\times 3 + 4$", "\\textbf{%s}"
    rows = []
    for name, groups, cond, init, bp in [
        ("loopconformer-4-4x3-4x3-4-selfcond-inj-pass", full, "loop input", "loop input", "all passes"),
        ("loopconformer-4-4x3-4x3-4-selfcond-inj-passnorm", full, bold % "every norm", "loop input", "all passes"),
        ("loopconformer-4-4x3-4x3-4-selfcond-inj-pass-h0zero", full, "loop input", bold % "zero", "all passes"),
        ("loopconformer-8-4x3-4x3-selfcond-inj-pass", bold % "\\boldmath$8 + 4 \\times 3 + 4 \\times 3$", "loop input",
         "loop input", "all passes"),
        ("loopconformer-4-4x3-4x3-4-selfcond-inj-pass-bp1", full, "loop input", "loop input", bold % "last pass"),
        ("loopconformer-4-4x3-4x3-4-selfcond-inj-pass-h0zero-bp1", full, "loop input", bold % "zero", bold % "last pass"),
    ]:
        row = {k: v for k, v in cells(out, aed, name, sets).items() if k != "hours"}
        rows.append({"groups": groups, "cond": cond, "init": init, "bp": bp, **row})
    table("loq-variants", list(rows[0]), rows)


def cells(out, aed, name, sets):
    # sub-epochs, training time, WERs of the greedy CTC search and of the joint AED+CTC search of one model
    name = f"{aed}{name}-D1024-spm10k-aedctc-mgpu4-9h"
    row = {"n_ep": out[f"{name}/n_ep"], "hours": out[f"{name}/train_time_hours"]}
    for k, search in [("ctc", "ctc-greedy"), ("aed", "aed+ctc/recog-1stpass")]:
        wer = out[f"{name}/{search}-res.txt"]
        row.update({f"{k}_{s}": (wer, s) for s in sets})
    return row


def recog_batched(name, model, *, task, ctc_layer=None, extra_config=None, prefix):
    # greedy CTC and joint AED+CTC, sharded over the 4 GPUs of a node, same outputs as recog() of train.py
    ctc_layer = ctc_layer or model.definition.config["enc_build_dict"]["num_layers"]
    opts = dict(task=task, aed_ctc_model=model, aux_ctc_layer=ctc_layer, num_shards=8, extra_config=extra_config)
    ctc_greedy_recog_batched(prefix=f"{prefix}{name}", **opts)
    return aed_ctc_timesync_recog_recomb_auto_scale_batched(prefix=f"{prefix}{name}/aed+ctc", **opts)
