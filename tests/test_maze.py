"""Tests for the maze task and the looped maze model. Only needs PyTorch and numpy (no RETURNN)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from looped_transformer_2026.maze.data import FREE, GOAL, START, WALL, generate_maze, make_dataset
from looped_transformer_2026.maze.model import LoopedMazeModel, MazeModelConfig, apply_rope, rope_2d

_DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


@pytest.mark.parametrize("n", [2, 5, 9])
def test_maze_is_spanning_tree_and_path_valid(n):
    rng = np.random.default_rng(n)
    for _ in range(20):
        grid, target = generate_maze(n, rng)
        side = 2 * n + 1
        assert grid.shape == target.shape == (side, side)
        assert (grid[0] == WALL).all() and (grid[-1] == WALL).all()
        assert (grid == START).sum() == 1 and (grid == GOAL).sum() == 1
        # spanning tree of the n*n cells: n*n - 1 passages between cells
        open_ = grid != WALL
        passages = sum(open_[r, c] for r in range(side) for c in range(side) if (r % 2) != (c % 2))
        assert passages == n * n - 1
        # path: connected chain from start to goal over open positions, start and goal have one path neighbor
        assert (target[~open_] == 0).all()
        assert target[grid == START].item() == 1 and target[grid == GOAL].item() == 1
        for r, c in zip(*np.nonzero(target)):
            k = sum(target[r + dr, c + dc] for dr, dc in _DIRS)
            assert k == (1 if grid[r, c] in (START, GOAL) else 2)


def test_dataset_deterministic():
    a, b = make_dataset(5, 4, seed=1), make_dataset(5, 4, seed=1)
    assert all((x == y).all() for x, y in zip(a, b))


def test_rope_2d_is_relative():
    """Attention scores of 2D RoPE depend only on the offset between positions."""
    torch.manual_seed(0)
    side, head_dim = 6, 16
    cos, sin = rope_2d(side, head_dim, 100.0, "cpu")
    q, k = torch.randn(head_dim), torch.randn(head_dim)
    qs, ks = apply_rope(q.expand(side * side, -1), cos, sin), apply_rope(k.expand(side * side, -1), cos, sin)

    def score(p, r):
        return (qs[p[0] * side + p[1]] * ks[r[0] * side + r[1]]).sum()

    torch.testing.assert_close(score((0, 0), (2, 3)), score((3, 1), (5, 4)))


@pytest.mark.parametrize("injection", [False, True])
def test_model_shapes_and_sizes(injection):
    cfg = MazeModelConfig(dim=32, num_heads=2, num_shared=2, num_loops=3, injection=injection)
    model = LoopedMazeModel(cfg)
    for n in (3, 6):  # also larger grids than any other
        grids, _ = make_dataset(2, n, seed=0)
        for loops in (1, 5):
            out = model(torch.from_numpy(grids), num_loops=loops)
            assert out.shape == (2, 2 * n + 1, 2 * n + 1, 2)


@pytest.mark.parametrize("noise", [{"weight_noise": 0.05}, {"state_noise": 0.5}])
def test_noise_only_in_training(noise):
    """With noise, training outputs are random, eval outputs equal the model without noise."""
    torch.manual_seed(0)
    plain = LoopedMazeModel(MazeModelConfig(dim=32, num_heads=2))
    noisy = LoopedMazeModel(MazeModelConfig(dim=32, num_heads=2, **noise))
    noisy.load_state_dict(plain.state_dict())
    grids = torch.from_numpy(make_dataset(2, 3, seed=0)[0])
    plain.eval(), noisy.eval()
    torch.testing.assert_close(noisy(grids), plain(grids))
    noisy.train()
    assert not torch.allclose(noisy(grids), noisy(grids))
    noisy(grids).sum().backward()  # gradients reach the original params, also through the noisy weights
    assert noisy.shared[0].qkv.weight.grad.abs().sum() > 0


def test_decode_at_equals_separate_runs():
    torch.manual_seed(0)
    model = LoopedMazeModel(MazeModelConfig(dim=32, num_heads=2, state_norm=True, att_radius=2)).eval()
    grids = torch.from_numpy(make_dataset(3, 4, seed=0)[0])
    with torch.no_grad():
        outs = model(grids, decode_at=(1, 3, 5))
        for k in (1, 3, 5):
            torch.testing.assert_close(outs[k], model(grids, num_loops=k))


def test_state_norm_keeps_scale():
    """With state_norm, the state has the same RMS after every loop (the gain of the norm)."""
    torch.manual_seed(0)
    model = LoopedMazeModel(MazeModelConfig(dim=32, num_heads=2, state_norm=True)).eval()
    states = []
    model.loop_norm.register_forward_hook(lambda mod, inp, out: states.append(out.pow(2).mean(-1).sqrt()))
    with torch.no_grad():
        model(torch.from_numpy(make_dataset(2, 3, seed=0)[0]), num_loops=6)
    for s in states:
        torch.testing.assert_close(s, torch.ones_like(s), atol=1e-3, rtol=0)


def test_local_attention_is_translation_equivariant():
    """A maze inside a large grid of walls: shifted by one position, the outputs on the maze shift with it.
    Exact (up to float error) as long as no attention window reaches the border of the grid."""
    torch.manual_seed(0)
    radius, cfg = 1, MazeModelConfig(dim=32, num_heads=2, num_loops=2, state_norm=True, att_radius=1)
    model = LoopedMazeModel(cfg).eval()
    maze = torch.from_numpy(make_dataset(1, 3, seed=0)[0])  # side 7
    margin = radius * cfg.num_layer_applications() + 1
    side = 7 + 2 * margin + 1
    outs = []
    for o in (margin, margin + 1):
        g = torch.full((1, side, side), WALL, dtype=torch.int64)
        g[:, o : o + 7, o : o + 7] = maze
        with torch.no_grad():
            outs.append(model(g)[:, o : o + 7, o : o + 7])
    torch.testing.assert_close(outs[0], outs[1], atol=1e-4, rtol=1e-4)
    # global attention: not equivariant (sees the different distances to the border)
    model_global = LoopedMazeModel(MazeModelConfig(dim=32, num_heads=2, num_loops=2)).eval()
    with torch.no_grad():
        gs = []
        for o in (0, 3):
            g = torch.full((1, side, side), WALL, dtype=torch.int64)
            g[:, o : o + 7, o : o + 7] = maze
            gs.append(model_global(g)[:, o : o + 7, o : o + 7])
    assert not torch.allclose(gs[0], gs[1], atol=1e-4)


def test_num_backprop_cuts_gradient_to_early_loops():
    """With num_backprop, the first loops get no gradient through the state, only via the injected prelude."""
    torch.manual_seed(0)
    cfg = MazeModelConfig(dim=32, num_heads=2, num_prelude=1, num_shared=1, num_coda=0, injection=False)
    model = LoopedMazeModel(cfg)
    grids = torch.from_numpy(make_dataset(2, 3, seed=0)[0])
    model(grids, num_loops=3, num_backprop=1).sum().backward()
    # without injection and only the last loop with gradient, the prelude and embedding get no gradient
    assert model.prelude[0].qkv.weight.grad is None or model.prelude[0].qkv.weight.grad.abs().sum() == 0
    assert model.shared[0].qkv.weight.grad.abs().sum() > 0
