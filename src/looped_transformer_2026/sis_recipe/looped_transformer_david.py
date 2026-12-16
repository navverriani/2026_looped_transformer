from __future__ import annotations

import functools
import os

from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.configs import _get_cfg_lrlin_oclr_by_bs_nep_v4
from i6_experiments.users.zeyer.datasets.librispeech import get_librispeech_task_raw_v2
from i6_experiments.users.zeyer.datasets.loquacious import get_loquacious_task_raw_v2
from i6_experiments.users.zeyer.utils.dict_update import dict_update_deep
from i6_experiments.users.zeyer.utils.sis_setup import get_setup_prefix_for_module
from i6_experiments.users.zeyer.utils.table_data import WriteTableDataJob, write_preview_manifest
from sisyphus import tk
from sisyphus.delayed_ops import DelayedFunction
from sisyphus.graph import OutputPath

from looped_transformer_2026.configs import (
    config_aed_packed_muon,
    config_aed_packed_muon_loquacious,
    model_aed_dec6,
    enc_conformer_l16,
    enc_trafopp_l16,
    enc_loop_conformer,
)
from looped_transformer_2026.encoder import loop_ctc_layers
from looped_transformer_2026.loop_aed_model import loop_aed_model_def
from looped_transformer_2026.train import train, recog


def py():
    prefix = get_setup_prefix_for_module(__name__)
    # Albert's piecewise-linear LR schedule with his Muon peak, the training job calls it with its epochs
    lr = functools.partial(_get_cfg_lrlin_oclr_by_bs_nep_v4, peak_lr=5e-3)
    # RZ: one H100 per training, Albert's 25 h plan; losses to Weights & Biases offline, uploaded from the login node
    hours = 25
    wandb = {"mode": "offline", "dir": os.getcwd()}
    # LibriSpeech 960 h, random order instead of laplace (the dataset sets seq_ordering, the config batching cannot)
    librispeech = get_librispeech_task_raw_v2(
        vocab="spm10k",
        train_vocab_opts={"other_opts": {"class": "SamplingBytePairEncoding", "breadth_prob": 0.01}},
        train_epoch_split=1,
        train_epoch_wise_filter=None,
        extra_args={"seq_ordering": "random"},
    )
    # Loquacious large (25000 h) as Albert: 1000 h sub-epochs, 12 data workers, no label sampling, no speed perturbation
    loquacious = get_loquacious_task_raw_v2(vocab="spm10k", train_seq_ordering="random", multi_proc=12)

    ls_config = {**config_aed_packed_muon, "__wandb": {**wandb, "project": "looped-transformer"}}
    loq_config = {**config_aed_packed_muon_loquacious, "__wandb": {**wandb, "project": "looped-transformer-loquacious"}}

    for task, config, aed in [
        (librispeech, ls_config, f"{prefix}/aed/"),
        (loquacious, loq_config, f"{prefix}/loquacious/aed/"),
    ]:
        # baseline: Conformer, 16 blocks, RoPE on half of each head, CTC after 4, 10, 16 with their own heads
        # LibriSpeech 82 epochs: {"dev-clean": 1.87, "dev-other": 4.09, "test-clean": 2.04, "test-other": 4.42}
        # Loquacious 84 sub-epochs: {"dev": 6.94, "test": 7.85}
        name = f"conformer-L16-D1024-spm10k-aedctc-{hours}h"
        model_config = {**model_aed_dec6, "enc_build_dict": enc_conformer_l16}
        model = train(name, model_config, config, lr=lr, task=task, hours=hours, prefix=aed)
        recog(name, model, task=task, prefix=aed)

        # positional encoding: Albert's relative one (the default of the block), or RoPE on the full head
        for pos, enc in [
            # LibriSpeech 69 epochs: {"dev-clean": 1.94, "dev-other": 4.15, "test-clean": 2.04, "test-other": 4.30}
            # Loquacious 71 sub-epochs: {"dev": 7.27, "test": 8.19}
            ("relpos", dict_update_deep(enc_conformer_l16, None, ["encoder_layer.self_att"])),
            # LibriSpeech 89 epochs: {"dev-clean": 1.87, "dev-other": 4.11, "test-clean": 2.04, "test-other": 4.40}
            # Loquacious 86 sub-epochs: {"dev": 6.84, "test": 7.79}
            ("ropefull", dict_update_deep(enc_conformer_l16, {"encoder_layer.self_att.rope_fraction": 1.0})),
        ]:
            name = f"conformer-{pos}-L16-D1024-spm10k-aedctc-{hours}h"
            model_config = {**model_aed_dec6, "enc_build_dict": enc}
            model = train(name, model_config, config, lr=lr, task=task, hours=hours, prefix=aed)
            recog(name, model, task=task, prefix=aed)

        # Transformer++ instead of Conformer: 16 blocks, the Conformer's size by depth and width, batches pinned
        pinned = {"torch_dataloader_opts": {"num_workers": 1, "pin_memory": True, "prefetch_factor": 4}}
        # by width: 16 blocks of size 1408, 11 heads to keep the head size 128
        wide = dict_update_deep(enc_trafopp_l16, {"out_dim": 1408, "encoder_layer.num_heads": 11})
        for size, enc, updates, ctc_layer in [
            # LibriSpeech 134 epochs: {"dev-clean": 2.11, "dev-other": 5.05, "test-clean": 2.26, "test-other": 5.35}
            # Loquacious 136 sub-epochs: {"dev": 7.29, "test": 8.09}
            ("L16-D1024", enc_trafopp_l16, pinned, None),
            # by depth, 30 blocks, with a CTC loss on its last block as well
            # LibriSpeech 95 epochs: {"dev-clean": 2.06, "dev-other": 4.77, "test-clean": 2.22, "test-other": 5.24}
            # Loquacious 89 sub-epochs: {"dev": 7.17, "test": 7.94}
            ("L30-D1024", {**enc_trafopp_l16, "num_layers": 30}, {"aux_loss_layers": [4, 10, 16, 30]}, 30),
            # LibriSpeech 105 ep, 39.5 h: {"dev-clean": 2.20, "dev-other": 5.19, "test-clean": 2.36, "test-other": 5.48}
            # Loquacious 106 sub-epochs: {"dev": 7.26, "test": 7.97}
            ("L16-D1408", wide, pinned, None),
        ]:
            name = f"trafopp-{size}-spm10k-aedctc-{hours}h"
            model_config = {**model_aed_dec6, "enc_build_dict": enc}
            model = train(name, model_config, config, lr=lr, config_updates=updates, task=task, hours=hours, prefix=aed)
            recog(name, model, task=task, ctc_layer=ctc_layer, prefix=aed)

        opts = dict(task=task, config=config, lr=lr, hours=hours, prefix=aed, budget=f"{hours}h")

        # single loop: the middle 8 blocks 3 times, 4 + 8 x 3 + 4 = 32 applications
        groups = [(4, 1), (8, 3), (4, 1)]
        # LibriSpeech dev/test-other: 4.61/4.88, ctcpass 4.43/4.66, selfcond 4.25/4.53, inj 4.12/4.46, pass 4.22/4.46
        # Loquacious dev/test: 7.81/8.77, ctcpass 7.38/8.25, selfcond 7.43/8.30, inj 7.35/8.16, pass 7.33/8.30
        loop_ablation("4-8x3-4", groups, **opts)
        # two passes instead of three, with self-conditioned CTC and injection: 4 + 8 x 2 + 4 = 24 applications
        # LibriSpeech 66 epochs: {"dev-clean": 1.98, "dev-other": 4.20, "test-clean": 2.05, "test-other": 4.49}
        # Loquacious 66 sub-epochs: {"dev": 7.44, "test": 8.30}
        enc = {**enc_loop_conformer, "groups": [(4, 1), (8, 2), (4, 1)], "feedback": "every_pass", "injection": True}
        train_loop("loopconformer-4-8x2-4-selfcond-inj", enc, loop_ctc_layers(enc["groups"]), **opts)

        # two loops: the middle as two loops of 4 blocks, 4 + 4 x 3 + 4 x 3 + 4 = 32 applications
        groups = [(4, 1), (4, 3), (4, 3), (4, 1)]
        # LibriSpeech dev/test-other: 4.47/4.74, ctcpass 4.13/4.57, selfcond 4.16/4.56, inj 3.97/4.39, pass 4.16/4.28
        # Loquacious dev/test: 7.93/8.97, ctcpass 7.25/8.11, selfcond 7.32/8.25, inj 7.45/8.18, pass 7.27/8.17
        loop_ablation("4-4x3-4x3-4", groups, **opts)

        # two loops with two passes each instead of three, with all additions: 4 + 4 x 2 + 4 x 2 + 4 = 24 applications
        # LibriSpeech 76 epochs: {"dev-clean": 1.91, "dev-other": 4.00, "test-clean": 2.05, "test-other": 4.43}
        # Loquacious 65 sub-epochs: {"dev": 6.99, "test": 7.87}
        enc = {**enc_loop_conformer, "groups": [(4, 1), (4, 2), (4, 2), (4, 1)], "feedback": "every_pass"}
        enc = {**enc, "injection": True, "pass_embedding": True}
        train_loop("loopconformer-4-4x2-4x2-4-selfcond-inj-pass", enc, loop_ctc_layers(enc["groups"]), **opts)
        # controls without a loop: the Conformer in 8 groups of 2 blocks, a CTC loss after each like the two loops
        # LibriSpeech 92 epochs: {"dev-clean": 1.95, "dev-other": 4.31, "test-clean": 2.03, "test-other": 4.43}
        # Loquacious 77 sub-epochs: {"dev": 7.06, "test": 7.98}
        enc = {**enc_loop_conformer, "groups": [(2, 1)] * 8}
        train_loop("conformer-L16-ctc2", enc, loop_ctc_layers(enc["groups"]), **opts)
        # + self-conditioned CTC, as many feedbacks as the two loops
        # LibriSpeech 82 epochs: {"dev-clean": 1.94, "dev-other": 4.34, "test-clean": 2.09, "test-other": 4.48}
        # Loquacious 65 sub-epochs: {"dev": 7.27, "test": 8.16}
        enc = {**enc, "feedback": "every_pass"}
        train_loop("conformer-L16-ctc2-selfcond", enc, loop_ctc_layers(enc["groups"]), **opts)

        # variants of the best loop: two loops, self-conditioned CTC, injection, pass embedding
        best = {**enc_loop_conformer, "groups": [(4, 1), (4, 3), (4, 3), (4, 1)], "feedback": "every_pass"}
        best = {**best, "injection": True, "pass_embedding": True}
        ctc = loop_ctc_layers(best["groups"])
        # the pass in every looped block instead of the pass embedding: a scale and shift per pass in its norms (adaLN)
        # LibriSpeech 59 epochs, dev/test-other: 4.01/4.36 (greedy CTC 4.51/4.95)
        # Loquacious 46 sub-epochs, dev/test: 7.33/8.03 (greedy CTC 8.01/8.72)
        enc = {k: v for k, v in best.items() if k != "pass_embedding"}
        train_loop("loopconformer-4-4x3-4x3-4-selfcond-inj-passnorm", {**enc, "pass_norm": True}, ctc, **opts)
        # Albert: every loop starts from a zero state, its input is injected before every pass, the first as well
        # LibriSpeech 62 epochs, dev/test-other: 4.05/4.31 (greedy CTC 4.43/4.80)
        # Loquacious 51 sub-epochs, dev/test: 7.20/8.04 (greedy CTC 7.91/8.65)
        train_loop("loopconformer-4-4x3-4x3-4-selfcond-inj-pass-h0zero", {**best, "init": "zero"}, ctc, **opts)
        # Albert: no coda, its 4 blocks are in the prelude: 8 + 4 x 3 + 4 x 3 = 32 applications
        # LibriSpeech 64 epochs, dev/test-other: 4.22/4.50 (greedy CTC 4.76/4.98)
        # Loquacious 52 sub-epochs, dev/test: 7.29/8.07 (greedy CTC 7.89/8.65)
        enc = {**best, "groups": [(8, 1), (4, 3), (4, 3)]}
        train_loop("loopconformer-8-4x3-4x3-selfcond-inj-pass", enc, loop_ctc_layers(enc["groups"]), **opts)
        # truncated backprop (Geiping et al. 2025): only the last pass of each loop gets gradients
        # LibriSpeech 81 epochs, dev/test-other: 5.92/5.85 (greedy CTC 11.79/11.81, the CTC losses of loop 2 diverge)
        # Loquacious 58 sub-epochs, dev/test: 7.69/8.74 (greedy CTC 8.48/9.45)
        train_loop("loopconformer-4-4x3-4x3-4-selfcond-inj-pass-bp1", {**best, "backprop_passes": 1}, ctc, **opts)
        # with the zero state, LibriSpeech 80 epochs, dev/test-other: 4.66/4.81 (greedy CTC 5.25/5.39)
        # with the zero state, Loquacious 62 sub-epochs, dev/test: 7.24/8.29 (greedy CTC 7.95/8.83)
        enc = {**best, "init": "zero", "backprop_passes": 1}
        train_loop("loopconformer-4-4x3-4x3-4-selfcond-inj-pass-h0zero-bp1", enc, ctc, **opts)

    tables(prefix)
    loquacious_tables(prefix)


def loop_ablation(loop, groups, **opts):
    # the loop, then each step adds one change to the step before
    enc = {**enc_loop_conformer, "groups": groups}
    every = loop_ctc_layers(groups)
    # CTC after the prelude, each loop and the coda
    train_loop(f"loopconformer-{loop}", enc, loop_ctc_layers(groups, every_pass=False), **opts)
    # + CTC after every pass
    train_loop(f"loopconformer-{loop}-ctcpass", enc, every, **opts)
    # + self-conditioned CTC (Nozaki & Komatsu 2021): the prediction fed back after the prelude and each pass
    enc = {**enc, "feedback": "every_pass"}
    train_loop(f"loopconformer-{loop}-selfcond", enc, every, **opts)
    # + each loop's input added before its passes 2 and 3 (learned scale, 0.5 at the start)
    enc = {**enc, "injection": True}
    train_loop(f"loopconformer-{loop}-selfcond-inj", enc, every, **opts)
    # + a learned vector per pass, zero at the start
    enc = {**enc, "pass_embedding": True}
    train_loop(f"loopconformer-{loop}-selfcond-inj-pass", enc, every, **opts)


# new jobs for these: the first job stuck in SLURM on a broken node (6128156), "restart" is not used by RETURNN
_restart = ["looped-transformer/aed/loopconformer-4-4x3-4x3-4-selfcond-inj-D1024-spm10k-aedctc-25h"]


def train_loop(name, enc, ctc, *, task, config, lr, hours, prefix, budget, recog=recog):
    # one CTC head for all CTC losses; fed back models need the loop model def and their CTC head in the AED rescoring
    name = f"{name}-D1024-spm10k-aedctc-{budget}"
    model_config = {**model_aed_dec6, "enc_build_dict": enc, "enc_aux_logits_share_weights": True}
    fed_back = "feedback" in enc
    opts = {"model_def": loop_aed_model_def} if fed_back else {}
    updates = {"aux_loss_layers": ctc, **({"restart": 1} if f"{prefix}{name}" in _restart else {})}
    model = train(name, model_config, config, lr=lr, config_updates=updates, task=task, hours=hours, prefix=prefix,
                  **opts)
    recog(name, model, task=task, ctc_layer=ctc[-1], prefix=prefix,
          extra_config={"aux_loss_layers": [ctc[-1]]} if fed_back else None)
    return model


def tables(prefix):
    # the tables of paper/ as outputs (as Albert's _build_tables), their cells are the outputs registered above
    out = {t.name: t._sis_path for t in tk.sis_graph.targets if isinstance(t, OutputPath)}
    conf, trafo = "Conformer", "Transformer++"
    res = functools.partial(cells, out, prefix)

    # params: of the encoder, in millions
    rows = [
        {"enc": conf, "pos": "RoPE, half", "blocks": 16, "dim": 1024, "params": 389.4, **res("conformer")},
        {"enc": conf, "pos": "relative", "blocks": 16, "dim": 1024, "params": 406.2, **res("conformer-relpos")},
        {"enc": conf, "pos": "RoPE, full", "blocks": 16, "dim": 1024, "params": 389.4, **res("conformer-ropefull")},
        {"enc": trafo, "pos": "RoPE, full", "blocks": 16, "dim": 1024, "params": 208.2, **res("trafopp")},
        {"enc": trafo, "pos": "RoPE, full", "blocks": 30, "dim": 1024, "params": 388.1, **res("trafopp-L30")},
        {"enc": trafo, "pos": "RoPE, full", "blocks": 16, "dim": 1408, "params": 390.1, **res("trafopp-D1408")},
    ]
    table("baselines", list(rows[0]), rows)
    # the same rows with dev-other and test-other only, for the slides
    table("baselines-short", [k for k in rows[0] if k not in _wide], rows)

    # ctc: positions of the CTC losses; the rows with + add one change each to the row above
    rows = [{"model": _labels["conformer"], "ctc": "4, 10, 16", "fb": "", "inj": "", "emb": "", **res("conformer")}]
    for name, ctc, fb, inj, emb in _loops:
        rows.append({"model": _labels[name], "ctc": ctc, "fb": fb, "inj": inj, "emb": emb, **res(name)})
    table("loops", list(rows[0]), rows)
    table("loops-short", [k for k in rows[0] if k not in _wide], rows)

    # variants of the two loops with all additions: one column per property, bold = differs from the first row
    rows, depth = [], []
    for name, groups, cond, init, bp in _variants:
        labels = {"groups": groups, "cond": cond, "init": init, "bp": bp}
        rows.append({**labels, **res(name)})
        # dev CTC loss after the prelude, every pass and the coda (without a coda the prelude has 8 blocks)
        scores = out[f"{prefix}/aed/{_names[name]}/train_scores"]
        ctc = range(8 if "nocoda" in name else 4, 33, 4)
        loss = {f"ctc_{i}": DelayedFunction(scores, dev_score, f"dev_loss_ctc_{i}") for i in ctc}
        depth.append({**labels, **loss})
    table("variants", [k for k in rows[0] if k not in _wide], rows)
    table("variants-depth", [*labels, *[f"ctc_{i}" for i in range(4, 33, 4)]], depth)

    # greedy CTC, AED rescoring of the n-best list of the CTC beam search, joint AED+CTC search
    rows = []
    for name in _labels:
        row = {"model": _labels[name]}
        for k, search in [("ctc", "ctc-greedy"), ("rescore", "aed+ctc/rescore"), ("joint", "aed+ctc/recog-1stpass")]:
            wer = out[f"{prefix}/aed/{_names[name]}/{search}-res.txt"]
            row.update({f"{k}_dev_other": (wer, "dev-other"), f"{k}_test_other": (wer, "test-other")})
        rows.append(row)
    table("decoding", list(rows[0]), rows)

    # dev losses of the last epoch: the CTC loss at every position it is trained at, and the decoder CE
    rows = []
    for name in _labels:
        scores = out[f"{prefix}/aed/{_names[name]}/train_scores"]
        row = {"model": _labels[name]}
        row.update({f"ctc_{i}": DelayedFunction(scores, dev_score, f"dev_loss_ctc_{i}") for i in _ctc[name]})
        row["ce"] = DelayedFunction(scores, dev_score, "dev_loss_ce")
        rows.append(row)
    table("ctc-depth", ["model", *[f"ctc_{i}" for i in [2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 30, 32]], "ce"], rows)


def loquacious_tables(prefix):
    # the Loquacious tables of paper/ (loq-*): the rows of the LibriSpeech tables whose trainings exist on Loquacious
    out = {t.name: t._sis_path for t in tk.sis_graph.targets if isinstance(t, OutputPath)}
    loq, sets = f"{prefix}/loquacious", ["dev", "test"]
    have = [name for name in _names if f"{loq}/aed/{_names[name]}/n_ep" in out]
    # dev and test by the corpus an utterance comes from
    sources = [f"{s}_{k}" for s in sets for k in ["voxpopuli", "commonvoice", "librispeech", "yodas"]]

    rows, by_source = [], []
    for name, ctc, fb, inj, emb in [("conformer", "4, 10, 16", "", "", ""), *_loops]:
        if name in have:
            labels = {"model": _labels[name], "ctc": ctc, "fb": fb, "inj": inj, "emb": emb}
            rows.append({**labels, **cells(out, loq, name, sets)})
            by_source.append({"model": _labels[name], **joint(cells(out, loq, name, sources))})
    table("loq-loops", list(rows[0]), rows)
    table("loq-sources", list(by_source[0]), by_source)

    # the variants of the two loops
    rows = []
    for name, groups, cond, init, bp in _variants:
        if name in have:
            row = {k: v for k, v in cells(out, loq, name, sets).items() if k != "hours"}
            rows.append({"groups": groups, "cond": cond, "init": init, "bp": bp, **row})
    table("loq-variants", list(rows[0]), rows)

    # the encoders without loops
    looped = [name for name, *_ in _loops]
    rows = [{"model": _labels[n], **cells(out, loq, n, sets)} for n in _labels if n in have and n not in looped]
    table("loq-baselines", list(rows[0]), rows)

    # greedy CTC by source, all encoders of the decoding table
    rows = [{"model": _labels[n], **greedy(cells(out, loq, n, sources))} for n in _labels if n in have]
    table("loq-sources-ctc", list(rows[0]), rows)


def joint(row):
    # the cells of the joint AED+CTC search
    return {k: v for k, v in row.items() if k.startswith("aed_")}


def greedy(row):
    # the cells of the greedy CTC search
    return {k: v for k, v in row.items() if k.startswith("ctc_")}


# the two loops with all additions and their variants: blocks, pass given at, initial state, backprop (bold = changed)
_full, _bold = "$4 + 4 \\times 3 + 4 \\times 3 + 4$", "\\textbf{%s}"
_variants = [
    ("two-loops-selfcond-inj-pass", _full, "loop input", "loop input", "all passes"),
    ("two-loops-passnorm", _full, _bold % "every norm", "loop input", "all passes"),
    ("two-loops-h0zero", _full, "loop input", _bold % "zero", "all passes"),
    ("two-loops-nocoda", _bold % "\\boldmath$8 + 4 \\times 3 + 4 \\times 3$", "loop input", "loop input",
     "all passes"),
    ("two-loops-bp1", _full, "loop input", "loop input", _bold % "last pass"),
    ("two-loops-h0zero-bp1", _full, "loop input", _bold % "zero", _bold % "last pass"),
]
# the rows of the loops tables after the baseline: CTC positions, self-conditioning, prelude injection, pass embedding
_c, _x = "\\cmark", "\\xmark"
_every, _every4 = "4, 12, 20, 28, 32", "4, 8, \\dots, 32"
_loops = [
    ("conformer-ctc2", "2, 4, \\dots, 16", _x, "", ""),
    ("conformer-ctc2-selfcond", "2, 4, \\dots, 16", _c, "", ""),
    ("loop", "4, 28, 32", _x, _x, _x),
    ("loop-ctcpass", _every, _x, _x, _x),
    ("loop-selfcond", _every, _c, _x, _x),
    ("loop-selfcond-inj", _every, _c, _c, _x),
    ("loop-selfcond-inj-pass", _every, _c, _c, _c),
    ("loop-2pass", "4, 12, 20, 24", _c, _c, _x),
    ("two-loops", "4, 16, 28, 32", _x, _x, _x),
    ("two-loops-ctcpass", _every4, _x, _x, _x),
    ("two-loops-selfcond", _every4, _c, _x, _x),
    ("two-loops-selfcond-inj", _every4, _c, _c, _x),
    ("two-loops-selfcond-inj-pass", _every4, _c, _c, _c),
    ("two-loops-2pass", "4, 8, \\dots, 24", _c, _c, _c),
]
_names = {
    "conformer": "conformer-L16-D1024-spm10k-aedctc-25h",
    "conformer-relpos": "conformer-relpos-L16-D1024-spm10k-aedctc-25h",
    "conformer-ropefull": "conformer-ropefull-L16-D1024-spm10k-aedctc-25h",
    "conformer-ctc2": "conformer-L16-ctc2-D1024-spm10k-aedctc-25h",
    "conformer-ctc2-selfcond": "conformer-L16-ctc2-selfcond-D1024-spm10k-aedctc-25h",
    "trafopp": "trafopp-L16-D1024-spm10k-aedctc-25h",
    "trafopp-L30": "trafopp-L30-D1024-spm10k-aedctc-25h",
    "trafopp-D1408": "trafopp-L16-D1408-spm10k-aedctc-25h",
    "loop": "loopconformer-4-8x3-4-D1024-spm10k-aedctc-25h",
    "loop-ctcpass": "loopconformer-4-8x3-4-ctcpass-D1024-spm10k-aedctc-25h",
    "loop-selfcond": "loopconformer-4-8x3-4-selfcond-D1024-spm10k-aedctc-25h",
    "loop-selfcond-inj": "loopconformer-4-8x3-4-selfcond-inj-D1024-spm10k-aedctc-25h",
    "loop-selfcond-inj-pass": "loopconformer-4-8x3-4-selfcond-inj-pass-D1024-spm10k-aedctc-25h",
    "loop-2pass": "loopconformer-4-8x2-4-selfcond-inj-D1024-spm10k-aedctc-25h",
    "two-loops": "loopconformer-4-4x3-4x3-4-D1024-spm10k-aedctc-25h",
    "two-loops-ctcpass": "loopconformer-4-4x3-4x3-4-ctcpass-D1024-spm10k-aedctc-25h",
    "two-loops-selfcond": "loopconformer-4-4x3-4x3-4-selfcond-D1024-spm10k-aedctc-25h",
    "two-loops-selfcond-inj": "loopconformer-4-4x3-4x3-4-selfcond-inj-D1024-spm10k-aedctc-25h",
    "two-loops-selfcond-inj-pass": "loopconformer-4-4x3-4x3-4-selfcond-inj-pass-D1024-spm10k-aedctc-25h",
    "two-loops-2pass": "loopconformer-4-4x2-4x2-4-selfcond-inj-pass-D1024-spm10k-aedctc-25h",
    "two-loops-passnorm": "loopconformer-4-4x3-4x3-4-selfcond-inj-passnorm-D1024-spm10k-aedctc-25h",
    "two-loops-h0zero": "loopconformer-4-4x3-4x3-4-selfcond-inj-pass-h0zero-D1024-spm10k-aedctc-25h",
    "two-loops-nocoda": "loopconformer-8-4x3-4x3-selfcond-inj-pass-D1024-spm10k-aedctc-25h",
    "two-loops-bp1": "loopconformer-4-4x3-4x3-4-selfcond-inj-pass-bp1-D1024-spm10k-aedctc-25h",
    "two-loops-h0zero-bp1": "loopconformer-4-4x3-4x3-4-selfcond-inj-pass-h0zero-bp1-D1024-spm10k-aedctc-25h",
}
# the models of the decoding and CTC tables, in their row order
_labels = {
    "conformer": "Conformer (baseline)",
    "conformer-relpos": "Conformer, relative pos.",
    "conformer-ropefull": "Conformer, full RoPE",
    "conformer-ctc2": "No loop, 8 CTC losses",
    "conformer-ctc2-selfcond": "+ self-cond., no loop",
    "trafopp": "Transformer++",
    "trafopp-L30": "Transformer++, 30 blocks",
    "trafopp-D1408": "Transformer++, dim. 1408",
    "loop": "Loop",
    "loop-ctcpass": "Loop, CTC after every pass",
    "loop-selfcond": "+ self-conditioning",
    "loop-selfcond-inj": "+ prelude injection",
    "loop-selfcond-inj-pass": "+ pass embedding",
    "loop-2pass": "Loop, two passes",
    "two-loops": "Two loops",
    "two-loops-ctcpass": "Two loops, CTC every pass",
    "two-loops-selfcond": "+ self-cond., two loops",
    "two-loops-selfcond-inj": "+ prelude inj., two loops",
    "two-loops-selfcond-inj-pass": "+ pass emb., two loops",
    "two-loops-2pass": "Two loops, two passes",
}
_sets = ["dev-clean", "dev-other", "test-clean", "test-other"]
_wide = ["dim", "hours", "ctc_dev_clean", "ctc_test_clean", "aed_dev_clean", "aed_test_clean"]
# positions (block applications) of the CTC losses
_ctc = {
    "conformer": [4, 10, 16],
    "conformer-relpos": [4, 10, 16],
    "conformer-ropefull": [4, 10, 16],
    "conformer-ctc2": [2, 4, 6, 8, 10, 12, 14, 16],
    "conformer-ctc2-selfcond": [2, 4, 6, 8, 10, 12, 14, 16],
    "trafopp": [4, 10, 16],
    "trafopp-L30": [4, 10, 16, 30],
    "trafopp-D1408": [4, 10, 16],
    "loop": [4, 28, 32],
    "loop-ctcpass": [4, 12, 20, 28, 32],
    "loop-selfcond": [4, 12, 20, 28, 32],
    "loop-selfcond-inj": [4, 12, 20, 28, 32],
    "loop-selfcond-inj-pass": [4, 12, 20, 28, 32],
    "two-loops": [4, 16, 28, 32],
    "loop-2pass": [4, 12, 20, 24],
    "two-loops-ctcpass": [4, 8, 12, 16, 20, 24, 28, 32],
    "two-loops-selfcond": [4, 8, 12, 16, 20, 24, 28, 32],
    "two-loops-selfcond-inj": [4, 8, 12, 16, 20, 24, 28, 32],
    "two-loops-selfcond-inj-pass": [4, 8, 12, 16, 20, 24, 28, 32],
    "two-loops-2pass": [4, 8, 12, 16, 20, 24],
}


def cells(out, prefix, name, sets=_sets):
    # epochs, training time, WERs of the greedy CTC search and of the joint AED+CTC search of one model
    name = f"{prefix}/aed/{_names[name]}"
    row = {"n_ep": out[f"{name}/n_ep"], "hours": out[f"{name}/train_time_hours"]}
    for k, search in [("ctc", "ctc-greedy"), ("aed", "aed+ctc/recog-1stpass")]:
        wer = out[f"{name}/{search}-res.txt"]
        row.update({f"{k}_{s.replace('-', '_')}": (wer, s) for s in sets})
    return row


def table(name, columns, rows):
    job = WriteTableDataJob(columns=columns, rows=rows)
    tk.register_output(f"tables-data/{name}.data.json", job.out_json)
    write_preview_manifest(name, columns, rows, "output/tables-data-preview")


def dev_score(path, key):
    # one dev score of the last epoch from RETURNN's learning rate file
    data = eval(open(path).read(), {"EpochData": dict, "nan": float("nan"), "inf": float("inf")})
    return data[max(data)]["error"][key]
