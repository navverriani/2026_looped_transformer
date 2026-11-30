"""Tests for the FlexMDM maze benchmark and the looped sequence model. Only needs PyTorch and numpy."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from looped_transformer_2026.flexmaze.data import (
    MASK, MAX_SUBGOALS, NUM_OUT, PAD, SEP, SIDE, bfs, decode_path, encode, get_maze, is_success, make_examples,
    valid_cells,
)
from looped_transformer_2026.flexmaze.model import LoopedSeqModel, SeqModelConfig


def test_maze_fixed_and_connected():
    g = get_maze()
    assert g.shape == (SIDE, SIDE)
    assert (g[0] == 1).all() and (g[-1] == 1).all() and (g[:, 0] == 1).all() and (g[:, -1] == 1).all()
    assert (get_maze() == g).all()  # same seed, same maze
    cells = valid_cells(g)
    assert len(bfs(g, cells[0])) == len(cells)  # all valid cells reachable


@pytest.mark.parametrize("k", [2, 7, 12])
def test_examples_are_valid_paths_through_subgoals(k):
    g = get_maze()
    for subgoals, path in make_examples(g, k, 50, seed=k):
        assert len(subgoals) == k
        assert is_success(g, subgoals, path)
        positions = [path.index(s) for s in subgoals]
        assert positions == sorted(positions) and len(set(positions)) == k


def test_encode_decode_roundtrip():
    g = get_maze()
    (subgoals, path), = make_examples(g, 7, 1, seed=0)
    inp, tgt = encode(subgoals, path, 79)
    assert len(inp) == MAX_SUBGOALS + 1 + 79 and inp[MAX_SUBGOALS] == SEP and (inp[MAX_SUBGOALS + 1 :] == MASK).all()
    assert (inp[7:MAX_SUBGOALS] == PAD).all()
    assert decode_path(tgt) == path


def test_success_criteria():
    g = get_maze()
    (subgoals, path), = make_examples(g, 7, 1, seed=1)
    assert is_success(g, subgoals, path)
    assert not is_success(g, subgoals, path[:-1])  # does not end at the goal
    assert not is_success(g, subgoals, path[:3] + path[4:])  # a jump: not neighbors
    wall = next((r, c) for r in range(SIDE) for c in range(SIDE) if g[r, c] == 1)
    assert not is_success(g, subgoals, path[:2] + [wall] + path[2:])  # invalid cell
    assert not is_success(g, [subgoals[0], subgoals[2], subgoals[1], subgoals[-1]], path)  # wrong order
    assert not is_success(g, subgoals, [])


@pytest.mark.parametrize("self_cond", [False, True])
def test_structured_and_self_cond_model(self_cond):
    torch.manual_seed(0)
    cfg = SeqModelConfig(dim=32, num_heads=2, structured_emb=True, dropout=0.1, self_cond=self_cond)
    model = LoopedSeqModel(cfg, canvas_len=79)
    g = get_maze()
    inp = torch.from_numpy(np.stack([encode(s, p, 79)[0] for s, p in make_examples(g, 7, 3, seed=0)]))
    logits, intermediate = model(inp, num_loops=4, return_intermediate=True)
    assert logits.shape == (3, 79, NUM_OUT)
    assert len(intermediate) == (3 if self_cond else 0)
    logits.sum().backward()
    assert model.embed_table.row.grad.abs().sum() > 0
    if self_cond:  # the feedback is used
        assert model.feedback_table.tok.grad.abs().sum() > 0
    model.eval()  # dropout off: deterministic, decode_at equals separate runs
    with torch.no_grad():
        outs = model(inp, decode_at=(2, 4))
        torch.testing.assert_close(outs[4], model(inp, num_loops=4))
        torch.testing.assert_close(outs[2], model(inp, num_loops=2))


def test_truncated_backprop():
    torch.manual_seed(0)
    model = LoopedSeqModel(SeqModelConfig(dim=32, num_heads=2, structured_emb=True, self_cond=True), canvas_len=79)
    model.eval()  # no dropout, so the values can be compared
    g = get_maze()
    inp = torch.from_numpy(np.stack([encode(s, p, 79)[0] for s, p in make_examples(g, 7, 3, seed=0)]))
    grad_in_loop = []
    hook = model.shared[0].register_forward_hook(lambda *_: grad_in_loop.append(torch.is_grad_enabled()))
    logits, intermediate = model(inp, num_loops=6, num_backprop=2, return_intermediate=True)
    hook.remove()
    assert grad_in_loop == [False] * 4 + [True] * 2  # autograd only in the last 2 loops
    assert len(intermediate) == 1  # the prediction after loop 5 (loop 6 is decoded by the coda)
    torch.testing.assert_close(logits.detach(), model(inp, num_loops=6).detach())  # same values as without the cut
    logits.sum().backward()
    assert model.shared[0].qkv.weight.grad.abs().sum() > 0
    assert model.prelude[0].qkv.weight.grad.abs().sum() > 0  # via the injection


def test_dedup_val():
    from looped_transformer_2026.flexmaze.train import TrainConfig, build_data, start_goal

    def pairs(inp):  # start/goal of encoded inputs: first slot and last used slot
        out = set()
        for row in inp:
            cells = [int(t) for t in row[:MAX_SUBGOALS] if t != PAD]
            out.add(frozenset(((cells[0] // SIDE, cells[0] % SIDE), (cells[-1] // SIDE, cells[-1] % SIDE))))
        return out

    plain = build_data(TrainConfig(pairs_per_k=3000))
    clean = build_data(TrainConfig(pairs_per_k=3000, dedup_val=True))
    held_out = {start_goal(s) for v in clean[3].values() for s, _ in v}
    assert pairs(plain[2][0]) & held_out  # without dedup some held-out pairs are in training
    assert not pairs(clean[2][0]) & held_out
    assert len(clean[2][0]) < len(plain[2][0])
    assert all(len(v) == 150 for v in clean[3].values())  # the held-out sets are unchanged


def test_mdm_eval_variants():
    from looped_transformer_2026.flexmaze.train import TrainConfig, evaluate

    model = LoopedSeqModel(SeqModelConfig(dim=32, num_heads=2, num_shared=2, num_loops=1, injection=False,
                                          state_norm=False), canvas_len=79)
    g = get_maze()
    res = evaluate(model, g, make_examples(g, 7, 4, seed=0), 79, TrainConfig(mode="mdm", mdm_eval_steps=(1, 4)), "cpu")
    assert list(res) == ["argmax-1", "argmax-4"]


def test_structured_table_shares_row_and_column():
    from looped_transformer_2026.flexmaze.model import StructuredTable

    table = StructuredTable(NUM_OUT, 8, std=1.0)
    t = table().detach()
    a, b, c = 3 * SIDE + 5, 3 * SIDE + 9, 7 * SIDE + 5  # a, b: same row; a, c: same column
    torch.testing.assert_close(t[a] - table.tok[a] - table.col[5], table.row[3].detach())
    torch.testing.assert_close(t[b] - table.tok[b] - table.col[9], table.row[3].detach())
    torch.testing.assert_close(t[c] - table.tok[c] - table.row[7], table.col[5].detach())


def test_ema():
    from looped_transformer_2026.flexmaze.train import EMA

    model = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(1.0)
    ema = EMA(model, decay=0.9)
    with torch.no_grad():
        model.weight.fill_(3.0)
    ema.update()  # 0.9 * 1 + 0.1 * 3 = 1.2
    with ema.applied():
        torch.testing.assert_close(model.weight, torch.full((1, 2), 1.2))
    torch.testing.assert_close(model.weight, torch.full((1, 2), 3.0))


def test_mdm_mask_and_sample():
    from looped_transformer_2026.flexmaze.train import mdm_mask, mdm_sample

    torch.manual_seed(0)
    g = get_maze()
    enc = [encode(s, p, 79) for s, p in make_examples(g, 7, 4, seed=0)]
    inp = torch.from_numpy(np.stack([e[0] for e in enc]))
    tgt = torch.from_numpy(np.stack([e[1] for e in enc]))
    x, mask = mdm_mask(inp, tgt, torch.tensor([0.0, 1.0, 0.5, 0.5]))
    assert (x[:, :-79] == inp[:, :-79]).all()  # subgoals never masked
    assert not mask[0].any() and mask[1].all()
    assert ((x[:, -79:] == MASK) == mask).all()
    assert (x[:, -79:][~mask] == tgt[~mask]).all()  # unmasked: the target path
    model = LoopedSeqModel(SeqModelConfig(dim=32, num_heads=2, num_shared=2, num_loops=1, injection=False,
                                          state_norm=False, structured_emb=True), canvas_len=79).eval()
    for greedy in (False, True):
        out = mdm_sample(model, inp, 79, steps=16, greedy=greedy, generator=torch.Generator().manual_seed(0))
        assert out.shape == (4, 79) and not (out == MASK).any()


def test_model_shapes_and_decode_at():
    torch.manual_seed(0)
    model = LoopedSeqModel(SeqModelConfig(dim=32, num_heads=2), canvas_len=79).eval()
    g = get_maze()
    inp = torch.from_numpy(np.stack([encode(s, p, 79)[0] for s, p in make_examples(g, 2, 3, seed=0)]))
    with torch.no_grad():
        out = model(inp, num_loops=3)
        assert out.shape == (3, 79, NUM_OUT)
        outs = model(inp, decode_at=(1, 3))
        torch.testing.assert_close(outs[3], out)
        torch.testing.assert_close(outs[1], model(inp, num_loops=1))


def test_returnn_model_ema_and_lr():
    from looped_transformer_2026.flexmaze.returnn_train import dynamic_learning_rate, get_model

    model = get_model(model_cfg=dict(dim=32, num_heads=2), canvas_len=79, ema_decay=0.9)
    p = next(model.net.parameters())
    shadow = getattr(model, model._ema_name(next(n for n, _ in model.net.named_parameters())))
    torch.testing.assert_close(shadow, p.detach())
    assert all(not n.startswith("ema__") for n, _ in model.named_parameters())  # buffers, not trained
    assert any(k.startswith("ema__") for k in model.state_dict())  # but in the checkpoint
    start = p.detach().clone()
    with torch.no_grad():
        p.add_(1.0)
    model.ema_update()  # 0.9 * start + 0.1 * (start + 1)
    torch.testing.assert_close(shadow, start + 0.1)
    model.apply_ema()
    torch.testing.assert_close(p.detach(), start + 0.1)

    lr = dict(learning_rate=1.0, warmup_steps=10, warmup_frac=0.1, num_epochs=4)
    assert dynamic_learning_rate(global_train_step=0, epoch_continuous=0.0, **lr) == pytest.approx(0.1)
    assert dynamic_learning_rate(global_train_step=10, epoch_continuous=0.4, **lr) == pytest.approx(1.0)
    assert dynamic_learning_rate(global_train_step=50, epoch_continuous=2.2, **lr) == pytest.approx(0.5)
    assert dynamic_learning_rate(global_train_step=99, epoch_continuous=4.0, **lr) == pytest.approx(0.0)


def test_detour_paths():
    import random

    from looped_transformer_2026.flexmaze.data import adjacency, detour_paths, shortest_path

    g = get_maze()
    adj = adjacency(g)
    rng = random.Random(0)
    cells = valid_cells(g)
    num_detours = 0
    for _ in range(30):
        path = shortest_path(g, *rng.sample(cells, 2))
        detours = detour_paths(adj, path, 9, rng, max_len=128)
        num_detours += len(detours)
        assert len(detours) <= 9
        assert len({tuple(p) for p in [path] + detours}) == len(detours) + 1  # all distinct
        for p in detours:
            assert (p[0], p[-1]) == (path[0], path[-1])
            assert len(path) < len(p) <= 128
            assert len(set(p)) == len(p)  # simple: no cell twice
            assert is_success(g, [p[0], p[-1]], p)  # valid cells, neighbor steps
    assert num_detours > 200  # the maze has many loops: almost always 9 detours


@pytest.mark.parametrize("k", [2, 7, 12])
def test_example_groups(k):
    from looped_transformer_2026.flexmaze.data import make_example_groups, shortest_path

    g = get_maze()
    groups = make_example_groups(g, k, 30, seed=k, paths_per_pair=10, max_len=128)
    assert len(groups) == 30
    for group in groups:
        assert 1 <= len(group) <= 10
        assert len({(s[0], s[-1]) for s, _ in group}) == 1  # one start-goal pair per group
        assert group[0][1] == shortest_path(g, group[0][0][0], group[0][0][-1])  # first: the shortest path
        for subgoals, path in group:
            assert len(subgoals) == k and is_success(g, subgoals, path)
            positions = [path.index(s) for s in subgoals]
            assert positions == sorted(positions) and len(set(positions)) == k


def test_build_data_detours():
    from looped_transformer_2026.flexmaze.train import TrainConfig, build_data, start_goal

    plain = build_data(TrainConfig(pairs_per_k=200, dedup_val=True))
    grid, canvas_len, (inp, tgt), val = build_data(
        TrainConfig(pairs_per_k=200, dedup_val=True, paths_per_pair=10, max_path_len=128))
    assert canvas_len == 128 and inp.shape[1] == MAX_SUBGOALS + 1 + 128 and tgt.shape[1] == 128
    assert all(len(v) == 10 for v in val.values())  # one example per held-out pair
    held_out = {start_goal(s) for v in val.values() for s, _ in v}
    for row in inp:  # no held-out pair in training, in either direction, for any K
        cells = [int(t) for t in row[:MAX_SUBGOALS] if t != PAD]
        assert frozenset((divmod(cells[0], SIDE), divmod(cells[-1], SIDE))) not in held_out
    assert len(inp) > 8 * len(plain[2][0])  # about 10 paths per training pair
    # without detours the data is unchanged
    assert plain[1] == 79 and plain[2][0].shape[1] == MAX_SUBGOALS + 1 + 79


def _tiny_model(**kw):
    cfg = SeqModelConfig(dim=32, num_heads=2, structured_emb=True, self_cond=True, **kw)
    return LoopedSeqModel(cfg, 79).eval()


def _all_mask_input(num=3, seed=0):
    g = get_maze()
    examples = make_examples(g, 7, num, seed=seed)
    return torch.from_numpy(np.stack([encode(s, p, 79)[0] for s, p in examples]))


@pytest.mark.parametrize("warm", [False, True])
def test_generate_one_step_is_forward(warm):
    # one step that sets all positions = the argmax of a plain pass with the same number of loops
    torch.manual_seed(0)
    model = _tiny_model()
    inp = _all_mask_input()
    out = model.generate(inp, steps=1, loops_per_step=3, warm=warm)
    assert torch.equal(out, model(inp, num_loops=3).argmax(-1))


def test_generate_sets_everything_and_commit_schedule():
    from looped_transformer_2026.flexmaze.model import commit_step

    torch.manual_seed(0)
    model = _tiny_model()
    inp = _all_mask_input()
    for kw in [dict(warm=True, loops_per_step=1), dict(warm=False, loops_per_step=2)]:
        out = model.generate(inp, steps=7, **kw)
        assert out.shape == (3, 79) and not (out == MASK).any()
        rnd = model.generate(inp, steps=7, confidence=False, generator=torch.Generator().manual_seed(0), **kw)
        assert not (rnd == MASK).any()
    # commit_step: ceil(masked / steps_left) positions, the most confident ones, set ones unchanged
    canvas = torch.tensor([[MASK, MASK, MASK, 5, MASK]])
    logits = torch.full((1, 5, NUM_OUT), -10.0)
    for pos, (tok, val) in enumerate([(1, 1.0), (2, 9.0), (3, 5.0), (4, 9.0), (6, 0.0)]):
        logits[0, pos, tok] = val
    new = commit_step(canvas, logits, steps_left=2, confidence=True)
    assert new.tolist() == [[MASK, 2, 3, 5, MASK]]  # 4 masked, 2 steps left: the 2 most confident
    assert commit_step(new, logits, steps_left=1, confidence=True).tolist() == [[1, 2, 3, 5, 6]]


def test_mdm_confident_and_variants():
    from looped_transformer_2026.flexmaze.train import TrainConfig, eval_variants, gen_variant, mdm_sample_confident

    torch.manual_seed(0)
    model = LoopedSeqModel(SeqModelConfig(dim=32, num_heads=2, num_shared=2, num_loops=1, injection=False,
                                          state_norm=False), 79).eval()
    inp = _all_mask_input()
    assert torch.equal(mdm_sample_confident(model, inp, 79, 1), model(inp).argmax(-1))
    assert not (mdm_sample_confident(model, inp, 79, 5) == MASK).any()
    assert gen_variant("cold4r-8") == dict(warm=False, loops_per_step=4, confidence=False, steps=8)
    assert gen_variant("warm1-16") == dict(warm=True, loops_per_step=1, confidence=True, steps=16)
    assert eval_variants(TrainConfig(mode="mdm", mdm_eval_steps=(1, 8), mdm_conf_steps=(4,))) == [
        "argmax-1", "argmax-8", "conf-4"]
    assert eval_variants(TrainConfig(eval_loops=(1, 4), gen_eval=("warm1-4",))) == ["1", "4", "warm1-4"]


def test_failure_kinds():
    from looped_transformer_2026.flexmaze.analyze import failure_kind

    g = get_maze()
    subgoals, path = make_examples(g, 7, 1, seed=3)[0]
    assert failure_kind(g, subgoals, path) == "success"
    assert failure_kind(g, subgoals, []) == "empty"
    assert failure_kind(g, subgoals, path[:3] + path[4:]) == "jump"
    assert failure_kind(g, subgoals, path[:-1]) == "ends"
    wall = next((r, c) for r in range(SIDE) for c in range(SIDE) if g[r, c] == 1)
    assert failure_kind(g, subgoals, path + [wall]) == "wall"
    assert failure_kind(g, [subgoals[0], subgoals[2], subgoals[1], subgoals[-1]], path) == "order"


def test_next_runs_and_analysis_variants():
    from looped_transformer_2026.flexmaze import analyze
    from looped_transformer_2026.flexmaze.train import EXPERIMENTS, GROUPS, gen_variant

    assert all(name in EXPERIMENTS for name in GROUPS["albert2"])
    _, cfg = EXPERIMENTS["flex-loopdiff-xy-reg-sc-rndk-dd-40k"]
    assert cfg.steps == 40_000 and cfg.mode == "loopdiff" and cfg.dedup_val and "warm1r-32" in cfg.gen_eval
    _, cfg = EXPERIMENTS["flex-mdm-xy-reg-det-s2"]
    assert cfg.mode == "mdm" and cfg.seed == 2 and cfg.paths_per_pair == 10 and cfg.mdm_eval_steps
    assert gen_variant("warm1r-32") == dict(warm=True, loops_per_step=1, confidence=False, steps=32)
    for v in analyze.LOOPDIFF_VARIANTS + tuple(EXPERIMENTS["flex-loopdiff-xy-reg-sc-rndk-det-s1"][1].gen_eval):
        assert v.isdigit() or gen_variant(v)
