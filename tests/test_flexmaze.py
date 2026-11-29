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
