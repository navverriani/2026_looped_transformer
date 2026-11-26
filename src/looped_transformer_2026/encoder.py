from __future__ import annotations

import functools

import returnn.frontend as rf
from returnn.tensor import Dim
from returnn.frontend.decoder.transformer import make_norm
from returnn.frontend.encoder.conformer import ConformerEncoder

from looped_transformer_2026.looped_encoder import DepthFiLM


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
    def __init__(
        self, in_dim, out_dim, *, groups, norm=None, injection=False, feedback=None, clock=None, film=False, **kwargs
    ):
        # injection, feedback, clock, film: what every looped group gets between its passes, see LoopInput
        opts = dict(injection=injection, feedback=feedback, clock=clock, film=film)
        layers = functools.partial(LoopLayers, groups=groups, **opts)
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
    def __init__(self, layers, *, groups, injection=False, feedback=None, clock=None, film=False):
        super().__init__()
        layers = list(layers)
        starts = [sum(n for n, _ in groups[:i]) for i in range(len(groups))]
        self.groups = rf.ModuleList([rf.Sequential(layers[s : s + n]) for s, (n, _) in zip(starts, groups)])
        self.passes = [k for _, k in groups]
        opts = dict(injection=injection, feedback=feedback, clock=clock, film=film)
        # one LoopInput per group with more than one pass, named after the index of its group
        looped = {f"group{g}": k for g, k in enumerate(self.passes) if k > 1}
        self.inputs = rf.ModuleList({g: LoopInput(layers[0].out_dim, passes=k, **opts) for g, k in looped.items()})
        # "prelude": the prediction of the first group goes to every pass after it, projected as in "self_cond"
        self.prelude = feedback == "prelude"
        # feedback: the model sets it (attach_posterior_feedback), block output -> the projected CTC prediction
        self.posterior_feedback = "self_cond" if self.prelude else feedback
        self.feedback = None

    def __len__(self):
        # number of block applications, the outputs for the CTC losses are numbered by these
        return sum(len(group) * k for group, k in zip(self.groups, self.passes))

    def __call__(self, x, *, spatial_dim, collected_outputs=None):
        assert not self.posterior_feedback or self.feedback, "feedback: the model has to call attach_posterior_feedback"
        i = 0
        opts = dict(feedback=None if self.prelude else self.feedback, guess=None, spatial_dim=spatial_dim)
        for g, (group, passes) in enumerate(zip(self.groups, self.passes)):
            start = x
            for p in range(passes):
                if passes > 1:
                    x = self.inputs[f"group{g}"](x, start, p, **opts)
                for layer in group:
                    x = layer(x, spatial_dim=spatial_dim)
                    if collected_outputs is not None:
                        collected_outputs[str(i)] = x
                    i += 1
            if g == 0 and self.prelude:
                opts["guess"] = self.feedback(x)
        return x


class LoopInput(rf.Module):
    # the input of one pass of a looped group, between the passes as in LoopedLayers (LARM, self-conditioned CTC)
    def __init__(self, dim, *, passes, injection, feedback, clock, film):
        super().__init__()
        assert feedback in (None, "self_cond", "larm", "prelude")
        self.passes = passes
        # learned scales of the injected group input and of the LARM feedback, with the initial value of LARM
        self.injection = rf.Parameter([], initial=0.5) if injection else None
        self.feedback_scale = rf.Parameter([], initial=0.5) if feedback == "larm" else None
        self.clock_dim = Dim(clock, name="clock") if clock else None
        self.clock = rf.Embedding(self.clock_dim, dim) if clock else None
        self.film = DepthFiLM(dim) if film else None

    def __call__(self, x, start, p, *, feedback, guess, spatial_dim):
        # x: output of pass p - 1 (the input of the group for p = 0), start: the input of the group
        if p > 0:
            prev = x
            if self.injection is not None:
                x = x + self.injection * start
            if feedback:
                f = feedback(prev)
                if self.feedback_scale is not None:
                    # LARM: the prediction of the previous frame, with a learned scale
                    f = self.feedback_scale * rf.shift_right(f, axis=spatial_dim, pad_value=0.0)
                x = x + f
        if guess is not None:
            # the projected prediction of the first group, the same for every pass
            x = x + guess
        # as in LARM, the first two passes both get the first clock entry and depth 0
        p = max(p - 1, 0)
        if self.clock is not None:
            entry = p % self.clock_dim.dimension
            x = x + self.clock(rf.convert_to_tensor(entry, dims=(), sparse_dim=self.clock_dim, device=x.device))
        if self.film is not None:
            x = self.film(x, depth=p / max(self.passes - 1, 1))
        return x
