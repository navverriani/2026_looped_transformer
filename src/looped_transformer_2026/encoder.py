from __future__ import annotations

import functools

import returnn.frontend as rf
from returnn.frontend.decoder.transformer import make_norm
from returnn.frontend.encoder.conformer import ConformerEncoder


class FinalNormEncoder(ConformerEncoder):
    # conv frontend, pre-norm blocks, one norm after the last block
    def __init__(self, in_dim, out_dim, *, norm, **kwargs):
        super().__init__(in_dim, out_dim, **kwargs)
        self.final_layer_norm = make_norm(norm, self.out_dim)

    def __call__(self, source, *, in_spatial_dim, collected_outputs=None):
        x, spatial_dim = super().__call__(source, in_spatial_dim=in_spatial_dim, collected_outputs=collected_outputs)
        x = self.final_layer_norm(x)
        if collected_outputs is not None:
            # the aux CTC head on the last block reads the normed output, as the decoder does
            collected_outputs[str(len(self.layers) - 1)] = x
        return x, spatial_dim


class LoopEncoder(ConformerEncoder):
    # conv frontend and blocks of any type, the blocks run in looped groups: groups = (blocks, passes) per group
    def __init__(self, in_dim, out_dim, *, groups, norm=None, **kwargs):
        layers = functools.partial(LoopLayers, groups=groups)
        super().__init__(in_dim, out_dim, num_layers=sum(n for n, _ in groups), sequential=layers, **kwargs)
        # pre-norm blocks need one norm after the last block, Conformer blocks end with their own
        self.final_layer_norm = make_norm(norm, self.out_dim) if norm else None

    def __call__(self, source, *, in_spatial_dim, collected_outputs=None):
        x, spatial_dim = super().__call__(source, in_spatial_dim=in_spatial_dim, collected_outputs=collected_outputs)
        if self.final_layer_norm is not None:
            x = self.final_layer_norm(x)
            if collected_outputs is not None:
                collected_outputs[str(len(self.layers) - 1)] = x
        return x, spatial_dim


class LoopLayers(rf.Module):
    # the blocks in groups, each group runs its number of passes before the next group starts
    def __init__(self, layers, *, groups):
        super().__init__()
        layers = list(layers)
        starts = [sum(n for n, _ in groups[:i]) for i in range(len(groups))]
        self.groups = rf.ModuleList([rf.Sequential(layers[s : s + n]) for s, (n, _) in zip(starts, groups)])
        self.passes = [k for _, k in groups]

    def __len__(self):
        # number of block applications, the outputs for the CTC losses are numbered by these
        return sum(len(group) * k for group, k in zip(self.groups, self.passes))

    def __call__(self, x, *, spatial_dim, collected_outputs=None):
        i = 0
        for group, passes in zip(self.groups, self.passes):
            for _ in range(passes):
                for layer in group:
                    x = layer(x, spatial_dim=spatial_dim)
                    if collected_outputs is not None:
                        collected_outputs[str(i)] = x
                    i += 1
        return x
