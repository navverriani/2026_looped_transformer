"""
The maze planning benchmark of FlexMDM (Kim et al. 2025, "Any-Order Flexible Length Masked Diffusion",
arXiv 2509.01025, Section 5.1.2 and Appendix F.2), with a looped Transformer instead of a diffusion model.

One fixed 41x41 maze, not given to the model. Input: subgoals (g_1, ..., g_K), K in {2, 7, 12}. Output: a path
(sequence of grid cells, variable length) from g_1 to g_K through the subgoals in order, only over valid cells.
Metric: success rate (all visited cells valid, consecutive cells adjacent, subgoals visited in order).

Separate from ``looped_transformer_2026.maze`` (own task: a new maze per example, path as a mask on the grid).
"""
