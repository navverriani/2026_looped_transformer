from __future__ import annotations

import functools
import os

from i6_experiments.users.zeyer.experiments.exp2024_04_23_baselines.configs import _get_cfg_lrlin_oclr_by_bs_nep_v4
from i6_experiments.users.zeyer.datasets.librispeech import get_librispeech_task_raw_v2
from i6_experiments.users.zeyer.datasets.loquacious import get_loquacious_task_raw_v2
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
    enc_conformer_relpos_l16,
    enc_conformer_ropefull_l16,
    enc_conformer_l16_ctc2,
    enc_conformer_l16_ctc2_selfcond,
    enc_trafopp_l16,
    enc_trafopp_l30,
    enc_trafopp_l16_d1408,
    enc_loop_conformer_4_8x3_4,
    enc_loop_conformer_4_8x3_4_selfcond,
    enc_loop_conformer_4_8x3_4_selfcond_inj,
    enc_loop_conformer_4_8x3_4_selfcond_inj_pass,
    enc_loop_conformer_4_4x3_4x3_4,
    enc_loop_conformer_4_4x3_4x3_4_selfcond,
    enc_loop_conformer_4_4x3_4x3_4_selfcond_inj,
    enc_loop_conformer_4_4x3_4x3_4_selfcond_inj_pass,
    enc_loop_conformer_4_8x2_4_selfcond_inj,
    enc_loop_conformer_4_4x2_4x2_4_selfcond_inj_pass,
)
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
        name = f"conformer-L16-D1024-spm10k-aedctc-{hours}h"
        model_config = {**model_aed_dec6, "enc_build_dict": enc_conformer_l16}
        model = train(name, model_config, config, lr=lr, task=task, hours=hours, prefix=aed)
        recog(name, model, task=task, prefix=aed)

        # positional encoding: relative, or RoPE on the full head instead of half of it
        for pos, enc in [
            # LibriSpeech 69 epochs: {"dev-clean": 1.94, "dev-other": 4.15, "test-clean": 2.04, "test-other": 4.30}
            ("relpos", enc_conformer_relpos_l16),
            # LibriSpeech 89 epochs: {"dev-clean": 1.87, "dev-other": 4.11, "test-clean": 2.04, "test-other": 4.40}
            ("ropefull", enc_conformer_ropefull_l16),
        ]:
            name = f"conformer-{pos}-L16-D1024-spm10k-aedctc-{hours}h"
            model_config = {**model_aed_dec6, "enc_build_dict": enc}
            model = train(name, model_config, config, lr=lr, task=task, hours=hours, prefix=aed)
            recog(name, model, task=task, prefix=aed)

        # Transformer++ instead of Conformer: 16 blocks, the Conformer's size by depth and width, batches pinned
        pinned = {"torch_dataloader_opts": {"num_workers": 1, "pin_memory": True, "prefetch_factor": 4}}
        for size, enc, updates, ctc_layer in [
            # LibriSpeech 134 epochs: {"dev-clean": 2.11, "dev-other": 5.05, "test-clean": 2.26, "test-other": 5.35}
            ("L16-D1024", enc_trafopp_l16, pinned, None),
            # with a CTC loss on its last block as well
            # LibriSpeech 95 epochs: {"dev-clean": 2.06, "dev-other": 4.77, "test-clean": 2.22, "test-other": 5.24}
            ("L30-D1024", enc_trafopp_l30, {"aux_loss_layers": [4, 10, 16, 30]}, 30),
            ("L16-D1408", enc_trafopp_l16_d1408, pinned, None),
        ]:
            name = f"trafopp-{size}-spm10k-aedctc-{hours}h"
            model_config = {**model_aed_dec6, "enc_build_dict": enc}
            model = train(name, model_config, config, lr=lr, config_updates=updates, task=task, hours=hours, prefix=aed)
            recog(name, model, task=task, ctc_layer=ctc_layer, prefix=aed)

        # single loop: the middle 8 blocks 3 times, 4 + 8 x 3 + 4 = 32 applications, each row adds one change
        every = [4, 12, 20, 28, 32]
        for loop, enc, ctc in [
            # LibriSpeech 61 epochs: {"dev-clean": 1.93, "dev-other": 4.61, "test-clean": 2.15, "test-other": 4.88}
            ("4-8x3-4", enc_loop_conformer_4_8x3_4, [4, 28, 32]),
            # CTC after every pass as well
            # LibriSpeech 59 epochs: {"dev-clean": 1.89, "dev-other": 4.43, "test-clean": 2.12, "test-other": 4.66}
            ("4-8x3-4-ctcpass", enc_loop_conformer_4_8x3_4, every),
            # these predictions fed back (self-conditioned CTC)
            # LibriSpeech 59 epochs: {"dev-clean": 1.93, "dev-other": 4.25, "test-clean": 2.09, "test-other": 4.53}
            ("4-8x3-4-selfcond", enc_loop_conformer_4_8x3_4_selfcond, every),
            # and the prelude output before passes 2 and 3
            # LibriSpeech 58 epochs: {"dev-clean": 1.92, "dev-other": 4.12, "test-clean": 2.08, "test-other": 4.46}
            ("4-8x3-4-selfcond-inj", enc_loop_conformer_4_8x3_4_selfcond_inj, every),
            # and a learned vector per pass
            # LibriSpeech 57 epochs: {"dev-clean": 1.91, "dev-other": 4.22, "test-clean": 2.17, "test-other": 4.46}
            ("4-8x3-4-selfcond-inj-pass", enc_loop_conformer_4_8x3_4_selfcond_inj_pass, every),
            # two passes instead of three: 4 + 8 x 2 + 4 = 24 applications
            # LibriSpeech 66 epochs: {"dev-clean": 1.98, "dev-other": 4.20, "test-clean": 2.05, "test-other": 4.49}
            ("4-8x2-4-selfcond-inj", enc_loop_conformer_4_8x2_4_selfcond_inj, [4, 12, 20, 24]),
        ]:
            name = f"loopconformer-{loop}-D1024-spm10k-aedctc-{hours}h"
            model_config = {**model_aed_dec6, "enc_build_dict": enc, "enc_aux_logits_share_weights": True}
            # the fed back models need the loop model def and their CTC head in the AED rescoring forwards as well
            fed_back = "feedback" in enc
            opts = {"model_def": loop_aed_model_def} if fed_back else {}
            model = train(name, model_config, config, lr=lr, config_updates={"aux_loss_layers": ctc}, task=task,
                          hours=hours, prefix=aed, **opts)
            recog(name, model, task=task, ctc_layer=ctc[-1], prefix=aed,
                  extra_config={"aux_loss_layers": [ctc[-1]]} if fed_back else None)

        # two loops: the middle as two loops of 4 blocks, 4 + 4 x 3 + 4 x 3 + 4 = 32 applications, the same changes
        every = [4, 8, 12, 16, 20, 24, 28, 32]
        for loop, enc, ctc in [
            # LibriSpeech 59 epochs: {"dev-clean": 1.90, "dev-other": 4.47, "test-clean": 2.09, "test-other": 4.74}
            ("4-4x3-4x3-4", enc_loop_conformer_4_4x3_4x3_4, [4, 16, 28, 32]),
            # CTC after every pass as well
            # LibriSpeech 57 epochs: {"dev-clean": 1.89, "dev-other": 4.13, "test-clean": 2.06, "test-other": 4.57}
            ("4-4x3-4x3-4-ctcpass", enc_loop_conformer_4_4x3_4x3_4, every),
            # these predictions fed back
            # LibriSpeech 52 epochs: {"dev-clean": 1.88, "dev-other": 4.16, "test-clean": 2.06, "test-other": 4.56}
            ("4-4x3-4x3-4-selfcond", enc_loop_conformer_4_4x3_4x3_4_selfcond, every),
            # and each loop's own input before its passes 2 and 3
            ("4-4x3-4x3-4-selfcond-inj", enc_loop_conformer_4_4x3_4x3_4_selfcond_inj, every),
            # and a learned vector per pass
            # LibriSpeech 50 epochs: {"dev-clean": 1.90, "dev-other": 4.16, "test-clean": 1.98, "test-other": 4.28}
            ("4-4x3-4x3-4-selfcond-inj-pass", enc_loop_conformer_4_4x3_4x3_4_selfcond_inj_pass, every),
            # two passes each instead of three: 4 + 4 x 2 + 4 x 2 + 4 = 24 applications
            ("4-4x2-4x2-4-selfcond-inj-pass", enc_loop_conformer_4_4x2_4x2_4_selfcond_inj_pass, every[:6]),
        ]:
            name = f"loopconformer-{loop}-D1024-spm10k-aedctc-{hours}h"
            model_config = {**model_aed_dec6, "enc_build_dict": enc, "enc_aux_logits_share_weights": True}
            fed_back = "feedback" in enc
            opts = {"model_def": loop_aed_model_def} if fed_back else {}
            model = train(name, model_config, config, lr=lr, config_updates={"aux_loss_layers": ctc}, task=task,
                          hours=hours, prefix=aed, **opts)
            recog(name, model, task=task, ctc_layer=ctc[-1], prefix=aed,
                  extra_config={"aux_loss_layers": [ctc[-1]]} if fed_back else None)

        # controls without a loop: the Conformer with the CTC losses of the two loops, after every 2 blocks, one head
        ctc = [2, 4, 6, 8, 10, 12, 14, 16]
        # the second one with these predictions fed back, as in the loops
        for selfcond, enc in [("", enc_conformer_l16_ctc2), ("-selfcond", enc_conformer_l16_ctc2_selfcond)]:
            name = f"conformer-L16-ctc2{selfcond}-D1024-spm10k-aedctc-{hours}h"
            model_config = {**model_aed_dec6, "enc_build_dict": enc, "enc_aux_logits_share_weights": True}
            fed_back = "feedback" in enc
            opts = {"model_def": loop_aed_model_def} if fed_back else {}
            model = train(name, model_config, config, lr=lr, config_updates={"aux_loss_layers": ctc}, task=task,
                          hours=hours, prefix=aed, **opts)
            recog(name, model, task=task, ctc_layer=ctc[-1], prefix=aed,
                  extra_config={"aux_loss_layers": [ctc[-1]]} if fed_back else None)

    tables(prefix)


def tables(prefix):
    # the tables of paper/ as outputs (as Albert's _build_tables), their cells are the outputs registered above
    out = {t.name: t._sis_path for t in tk.sis_graph.targets if isinstance(t, OutputPath)}
    c, x = "\\cmark", "\\xmark"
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
    every, every4 = "4, 12, 20, 28, 32", "4, 8, \\dots, 32"
    rows = [{"model": _labels["conformer"], "ctc": "4, 10, 16", "fb": "", "inj": "", "emb": "", **res("conformer")}]
    for name, ctc, fb, inj, emb in [
        ("conformer-ctc2", "2, 4, \\dots, 16", x, "", ""),
        ("conformer-ctc2-selfcond", "2, 4, \\dots, 16", c, "", ""),
        ("loop", "4, 28, 32", x, x, x),
        ("loop-ctcpass", every, x, x, x),
        ("loop-selfcond", every, c, x, x),
        ("loop-selfcond-inj", every, c, c, x),
        ("loop-selfcond-inj-pass", every, c, c, c),
        ("loop-2pass", "4, 12, 20, 24", c, c, x),
        ("two-loops", "4, 16, 28, 32", x, x, x),
        ("two-loops-ctcpass", every4, x, x, x),
        ("two-loops-selfcond", every4, c, x, x),
        ("two-loops-selfcond-inj", every4, c, c, x),
        ("two-loops-selfcond-inj-pass", every4, c, c, c),
        ("two-loops-2pass", "4, 8, \\dots, 24", c, c, c),
    ]:
        rows.append({"model": _labels[name], "ctc": ctc, "fb": fb, "inj": inj, "emb": emb, **res(name)})
    table("loops", list(rows[0]), rows)
    table("loops-short", [k for k in rows[0] if k not in _wide], rows)

    # greedy CTC, AED rescoring of the n-best list of the CTC beam search, joint AED+CTC search
    rows = []
    for name in _names:
        row = {"model": _labels[name]}
        for k, search in [("ctc", "ctc-greedy"), ("rescore", "aed+ctc/rescore"), ("joint", "aed+ctc/recog-1stpass")]:
            wer = out[f"{prefix}/aed/{_names[name]}/{search}-res.txt"]
            row.update({f"{k}_dev_other": (wer, "dev-other"), f"{k}_test_other": (wer, "test-other")})
        rows.append(row)
    table("decoding", list(rows[0]), rows)

    # dev losses of the last epoch: the CTC loss at every position it is trained at, and the decoder CE
    rows = []
    for name in _names:
        scores = out[f"{prefix}/aed/{_names[name]}/train_scores"]
        row = {"model": _labels[name]}
        row.update({f"ctc_{i}": DelayedFunction(scores, dev_score, f"dev_loss_ctc_{i}") for i in _ctc[name]})
        row["ce"] = DelayedFunction(scores, dev_score, "dev_loss_ce")
        rows.append(row)
    table("ctc-depth", ["model", *[f"ctc_{i}" for i in [2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 30, 32]], "ce"], rows)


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
}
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
    "two-loops": "Two loops",
    "loop-2pass": "Loop, two passes",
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


def cells(out, prefix, name):
    # epochs, training time, WERs of the greedy CTC search and of the joint AED+CTC search of one model
    name = f"{prefix}/aed/{_names[name]}"
    row = {"n_ep": out[f"{name}/n_ep"], "hours": out[f"{name}/train_time_hours"]}
    for k, search in [("ctc", "ctc-greedy"), ("aed", "aed+ctc/recog-1stpass")]:
        wer = out[f"{name}/{search}-res.txt"]
        row.update({f"{k}_{s.replace('-', '_')}": (wer, s) for s in _sets})
    return row


def table(name, columns, rows):
    job = WriteTableDataJob(columns=columns, rows=rows)
    tk.register_output(f"tables-data/{name}.data.json", job.out_json)
    write_preview_manifest(name, columns, rows, "output/tables-data-preview")


def dev_score(path, key):
    # one dev score of the last epoch from RETURNN's learning rate file
    data = eval(open(path).read(), {"EpochData": dict, "nan": float("nan"), "inf": float("inf")})
    return data[max(data)]["error"][key]
