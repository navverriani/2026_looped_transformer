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
    lr = functools.partial(_get_cfg_lrlin_oclr_by_bs_nep_v4, peak_lr=5e-3)
    hours = 25
    wandb = {"mode": "offline", "dir": os.getcwd()}
    librispeech = get_librispeech_task_raw_v2(
        vocab="spm10k",
        train_vocab_opts={"other_opts": {"class": "SamplingBytePairEncoding", "breadth_prob": 0.01}},
        train_epoch_split=1,
        train_epoch_wise_filter=None,
        extra_args={"seq_ordering": "random"},
    )
    loquacious = get_loquacious_task_raw_v2(vocab="spm10k", train_seq_ordering="random", multi_proc=12)

    ls_config = {**config_aed_packed_muon, "__wandb": {**wandb, "project": "looped-transformer"}}
    loq_config = {**config_aed_packed_muon_loquacious, "__wandb": {**wandb, "project": "looped-transformer-loquacious"}}

    for task, config, aed in [
        (librispeech, ls_config, f"{prefix}/aed/"),
        (loquacious, loq_config, f"{prefix}/loquacious/aed/"),
    ]:
        name = f"conformer-L16-D1024-spm10k-aedctc-{hours}h"
        model_config = {**model_aed_dec6, "enc_build_dict": enc_conformer_l16}
        model = train(name, model_config, config, lr=lr, task=task, hours=hours, prefix=aed)
        recog(name, model, task=task, prefix=aed)

        for pos, enc in [
            ("relpos", dict_update_deep(enc_conformer_l16, None, ["encoder_layer.self_att"])),
            ("ropefull", dict_update_deep(enc_conformer_l16, {"encoder_layer.self_att.rope_fraction": 1.0})),
        ]:
            name = f"conformer-{pos}-L16-D1024-spm10k-aedctc-{hours}h"
            model_config = {**model_aed_dec6, "enc_build_dict": enc}
            model = train(name, model_config, config, lr=lr, task=task, hours=hours, prefix=aed)
            recog(name, model, task=task, prefix=aed)

        pinned = {"torch_dataloader_opts": {"num_workers": 1, "pin_memory": True, "prefetch_factor": 4}}
        wide = dict_update_deep(enc_trafopp_l16, {"out_dim": 1408, "encoder_layer.num_heads": 11})
        for size, enc, updates, ctc_layer in [
            ("L16-D1024", enc_trafopp_l16, pinned, None),
            ("L30-D1024", {**enc_trafopp_l16, "num_layers": 30}, {"aux_loss_layers": [4, 10, 16, 30]}, 30),
            ("L16-D1408", wide, pinned, None),
        ]:
            name = f"trafopp-{size}-spm10k-aedctc-{hours}h"
            model_config = {**model_aed_dec6, "enc_build_dict": enc}
            model = train(name, model_config, config, lr=lr, config_updates=updates, task=task, hours=hours, prefix=aed)
            recog(name, model, task=task, ctc_layer=ctc_layer, prefix=aed)

        opts = dict(task=task, config=config, lr=lr, hours=hours, prefix=aed, budget=f"{hours}h")

        groups = [(4, 1), (8, 3), (4, 1)]
        loop_ablation("4-8x3-4", groups, **opts)
        enc = {**enc_loop_conformer, "groups": [(4, 1), (8, 2), (4, 1)], "feedback": "every_pass", "injection": True}
        train_loop("loopconformer-4-8x2-4-selfcond-inj", enc, loop_ctc_layers(enc["groups"]), **opts)

        groups = [(4, 1), (4, 3), (4, 3), (4, 1)]
        loop_ablation("4-4x3-4x3-4", groups, **opts)

        enc = {**enc_loop_conformer, "groups": [(4, 1), (4, 2), (4, 2), (4, 1)], "feedback": "every_pass"}
        enc = {**enc, "injection": True, "pass_embedding": True}
        train_loop("loopconformer-4-4x2-4x2-4-selfcond-inj-pass", enc, loop_ctc_layers(enc["groups"]), **opts)
        enc = {**enc_loop_conformer, "groups": [(2, 1)] * 8}
        train_loop("conformer-L16-ctc2", enc, loop_ctc_layers(enc["groups"]), **opts)
        enc = {**enc, "feedback": "every_pass"}
        train_loop("conformer-L16-ctc2-selfcond", enc, loop_ctc_layers(enc["groups"]), **opts)

        best = {**enc_loop_conformer, "groups": [(4, 1), (4, 3), (4, 3), (4, 1)], "feedback": "every_pass"}
        best = {**best, "injection": True, "pass_embedding": True}
        ctc = loop_ctc_layers(best["groups"])
        enc = {k: v for k, v in best.items() if k != "pass_embedding"}
        train_loop("loopconformer-4-4x3-4x3-4-selfcond-inj-passnorm", {**enc, "pass_norm": True}, ctc, **opts)
        train_loop("loopconformer-4-4x3-4x3-4-selfcond-inj-pass-h0zero", {**best, "init": "zero"}, ctc, **opts)
        enc = {**best, "groups": [(8, 1), (4, 3), (4, 3)]}
        train_loop("loopconformer-8-4x3-4x3-selfcond-inj-pass", enc, loop_ctc_layers(enc["groups"]), **opts)
        train_loop("loopconformer-4-4x3-4x3-4-selfcond-inj-pass-bp1", {**best, "backprop_passes": 1}, ctc, **opts)
        enc = {**best, "init": "zero", "backprop_passes": 1}
        train_loop("loopconformer-4-4x3-4x3-4-selfcond-inj-pass-h0zero-bp1", enc, ctc, **opts)

    tables(prefix)
    loquacious_tables(prefix)


def loop_ablation(loop, groups, **opts):
    enc = {**enc_loop_conformer, "groups": groups}
    every = loop_ctc_layers(groups)
    train_loop(f"loopconformer-{loop}", enc, loop_ctc_layers(groups, every_pass=False), **opts)
    train_loop(f"loopconformer-{loop}-ctcpass", enc, every, **opts)
    enc = {**enc, "feedback": "every_pass"}
    train_loop(f"loopconformer-{loop}-selfcond", enc, every, **opts)
    enc = {**enc, "injection": True}
    train_loop(f"loopconformer-{loop}-selfcond-inj", enc, every, **opts)
    enc = {**enc, "pass_embedding": True}
    train_loop(f"loopconformer-{loop}-selfcond-inj-pass", enc, every, **opts)


_restart = ["looped-transformer/aed/loopconformer-4-4x3-4x3-4-selfcond-inj-D1024-spm10k-aedctc-25h"]


def train_loop(name, enc, ctc, *, task, config, lr, hours, prefix, budget, recog=recog):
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
    out = {t.name: t._sis_path for t in tk.sis_graph.targets if isinstance(t, OutputPath)}
    conf, trafo = "Conformer", "Transformer++"
    res = functools.partial(cells, out, prefix)

    rows = [
        {"enc": conf, "pos": "RoPE, half", "blocks": 16, "dim": 1024, "params": 389.4, **res("conformer")},
        {"enc": conf, "pos": "relative", "blocks": 16, "dim": 1024, "params": 406.2, **res("conformer-relpos")},
        {"enc": conf, "pos": "RoPE, full", "blocks": 16, "dim": 1024, "params": 389.4, **res("conformer-ropefull")},
        {"enc": trafo, "pos": "RoPE, full", "blocks": 16, "dim": 1024, "params": 208.2, **res("trafopp")},
        {"enc": trafo, "pos": "RoPE, full", "blocks": 30, "dim": 1024, "params": 388.1, **res("trafopp-L30")},
        {"enc": trafo, "pos": "RoPE, full", "blocks": 16, "dim": 1408, "params": 390.1, **res("trafopp-D1408")},
    ]
    table("baselines", list(rows[0]), rows)
    table("baselines-short", [k for k in rows[0] if k not in _wide], rows)

    rows = [{"model": _labels["conformer"], "ctc": "4, 10, 16", "fb": "", "inj": "", "emb": "", **res("conformer")}]
    for name, ctc, fb, inj, emb in _loops:
        rows.append({"model": _labels[name], "ctc": ctc, "fb": fb, "inj": inj, "emb": emb, **res(name)})
    table("loops", list(rows[0]), rows)
    table("loops-short", [k for k in rows[0] if k not in _wide], rows)

    rows, depth = [], []
    for name, groups, cond, init, bp in _variants:
        labels = {"groups": groups, "cond": cond, "init": init, "bp": bp}
        rows.append({**labels, **res(name)})
        scores = out[f"{prefix}/aed/{_names[name]}/train_scores"]
        ctc = range(8 if "nocoda" in name else 4, 33, 4)
        loss = {f"ctc_{i}": DelayedFunction(scores, dev_score, f"dev_loss_ctc_{i}") for i in ctc}
        depth.append({**labels, **loss})
    table("variants", [k for k in rows[0] if k not in _wide], rows)
    table("variants-depth", [*labels, *[f"ctc_{i}" for i in range(4, 33, 4)]], depth)

    rows = []
    for name in _labels:
        row = {"model": _labels[name]}
        for k, search in [("ctc", "ctc-greedy"), ("rescore", "aed+ctc/rescore"), ("joint", "aed+ctc/recog-1stpass")]:
            wer = out[f"{prefix}/aed/{_names[name]}/{search}-res.txt"]
            row.update({f"{k}_dev_other": (wer, "dev-other"), f"{k}_test_other": (wer, "test-other")})
        rows.append(row)
    table("decoding", list(rows[0]), rows)

    rows = []
    for name in _labels:
        scores = out[f"{prefix}/aed/{_names[name]}/train_scores"]
        row = {"model": _labels[name]}
        row.update({f"ctc_{i}": DelayedFunction(scores, dev_score, f"dev_loss_ctc_{i}") for i in _ctc[name]})
        row["ce"] = DelayedFunction(scores, dev_score, "dev_loss_ce")
        rows.append(row)
    table("ctc-depth", ["model", *[f"ctc_{i}" for i in [2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 30, 32]], "ce"], rows)


def loquacious_tables(prefix):
    out = {t.name: t._sis_path for t in tk.sis_graph.targets if isinstance(t, OutputPath)}
    loq, sets = f"{prefix}/loquacious", ["dev", "test"]
    have = [name for name in _names if f"{loq}/aed/{_names[name]}/n_ep" in out]
    sources = [f"{s}_{k}" for s in sets for k in ["voxpopuli", "commonvoice", "librispeech", "yodas"]]

    rows, by_source = [], []
    for name, ctc, fb, inj, emb in [("conformer", "4, 10, 16", "", "", ""), *_loops]:
        if name in have:
            labels = {"model": _labels[name], "ctc": ctc, "fb": fb, "inj": inj, "emb": emb}
            rows.append({**labels, **cells(out, loq, name, sets)})
            by_source.append({"model": _labels[name], **joint(cells(out, loq, name, sources))})
    table("loq-loops", list(rows[0]), rows)
    table("loq-sources", list(by_source[0]), by_source)

    rows = []
    for name, groups, cond, init, bp in _variants:
        if name in have:
            row = {k: v for k, v in cells(out, loq, name, sets).items() if k != "hours"}
            rows.append({"groups": groups, "cond": cond, "init": init, "bp": bp, **row})
    table("loq-variants", list(rows[0]), rows)

    looped = [name for name, *_ in _loops]
    rows = [{"model": _labels[n], **cells(out, loq, n, sets)} for n in _labels if n in have and n not in looped]
    table("loq-baselines", list(rows[0]), rows)

    rows = [{"model": _labels[n], **greedy(cells(out, loq, n, sources))} for n in _labels if n in have]
    table("loq-sources-ctc", list(rows[0]), rows)


def joint(row):
    return {k: v for k, v in row.items() if k.startswith("aed_")}


def greedy(row):
    return {k: v for k, v in row.items() if k.startswith("ctc_")}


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
    data = eval(open(path).read(), {"EpochData": dict, "nan": float("nan"), "inf": float("inf")})
    return data[max(data)]["error"][key]
