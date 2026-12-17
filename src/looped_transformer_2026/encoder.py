from __future__ import annotations

import functools

import returnn.frontend as rf
from returnn.tensor import Dim
from returnn.frontend.decoder.transformer import make_norm
from returnn.frontend.encoder.conformer import ConformerEncoder

from looped_transformer_2026.looped_encoder import DepthFiLM


class FinalNormEncoder(ConformerEncoder):
    def __init__(self, in_dim, out_dim, *, norm, **kwargs):
        super().__init__(in_dim, out_dim, **kwargs)
        self.final_layer_norm = make_norm(norm, self.out_dim)

    def __call__(self, source, *, in_spatial_dim, collected_outputs=None):
        x, spatial_dim = super().__call__(source, in_spatial_dim=in_spatial_dim, collected_outputs=collected_outputs)
        x = self.final_layer_norm(x)
        if collected_outputs is not None:
            collected_outputs[str(len(self.layers) - 1)] = x
        return x, spatial_dim


class LoopEncoder(ConformerEncoder):
    def __init__(
        self,
        in_dim,
        out_dim,
        *,
        groups,
        norm=None,
        injection=False,
        feedback=None,
        clock=None,
        film=False,
        pass_embedding=False,
        pass_norm=False,
        init=None,
        backprop_passes=None,
        **kwargs,
    ):
        opts = dict(injection=injection, feedback=feedback, clock=clock, film=film, pass_embedding=pass_embedding)
        opts.update(pass_norm=pass_norm, init=init, backprop_passes=backprop_passes)
        layers = functools.partial(LoopLayers, groups=groups, **opts)
        super().__init__(in_dim, out_dim, num_layers=sum(n for n, _ in groups), sequential=layers, **kwargs)
        self.final_layer_norm = make_norm(norm, self.out_dim) if norm else None

    def __call__(self, source, *, in_spatial_dim, collected_outputs=None):
        x, spatial_dim = super().__call__(source, in_spatial_dim=in_spatial_dim, collected_outputs=collected_outputs)
        if self.final_layer_norm is not None:
            x = self.final_layer_norm(x)
            if collected_outputs is not None:
                collected_outputs[str(len(self.layers) - 1)] = x
        return x, spatial_dim


def loop_ctc_layers(groups, *, every_pass=True):
    layers, i = [], 0
    for n, passes in groups:
        for p in range(passes):
            i += n
            if every_pass or p == passes - 1:
                layers.append(i)
    return layers


class LoopLayers(rf.Module):
    def __init__(
        self,
        layers,
        *,
        groups,
        injection=False,
        feedback=None,
        clock=None,
        film=False,
        pass_embedding=False,
        pass_norm=False,
        init=None,
        backprop_passes=None,
    ):
        super().__init__()
        layers = list(layers)
        starts = [sum(n for n, _ in groups[:i]) for i in range(len(groups))]
        self.groups = rf.ModuleList([rf.Sequential(layers[s : s + n]) for s, (n, _) in zip(starts, groups)])
        self.passes = [k for _, k in groups]
        self.backprop_passes = backprop_passes
        self.pass_norm = pass_norm
        if pass_norm:
            for group, k in zip(self.groups, self.passes):
                for layer in group if k > 1 else []:
                    for name, m in list(vars(layer).items()):
                        if isinstance(m, rf.LayerNorm):
                            setattr(layer, name, PassLayerNorm(m, passes=k))
        self.every_pass = feedback == "every_pass"
        inner = None if self.every_pass else feedback
        opts = dict(injection=injection, feedback=inner, clock=clock, film=film, pass_embedding=pass_embedding)
        self.init = opts["init"] = init
        looped = {f"group{g}": k for g, k in enumerate(self.passes) if k > 1}
        self.inputs = rf.ModuleList({g: LoopInput(layers[0].out_dim, passes=k, **opts) for g, k in looped.items()})
        self.prelude = feedback == "prelude"
        self.posterior_feedback = "self_cond" if self.prelude or self.every_pass else feedback
        self.feedback = None

    def __len__(self):
        return sum(len(group) * k for group, k in zip(self.groups, self.passes))

    def __call__(self, x, *, spatial_dim, collected_outputs=None):
        assert not self.posterior_feedback or self.feedback, "feedback: the model has to call attach_posterior_feedback"
        i = 0
        inner = None if self.prelude or self.every_pass else self.feedback
        opts = dict(feedback=inner, guess=None, spatial_dim=spatial_dim)
        for g, (group, passes) in enumerate(zip(self.groups, self.passes)):
            start = x
            no_grad = passes - min(self.backprop_passes or passes, passes)
            for p in range(passes):
                if p < no_grad:
                    with rf.stop_gradient_scope():
                        x, i = self.one_pass(x, start, g, group, p, i, opts=opts, collected_outputs=collected_outputs)
                else:
                    x, i = self.one_pass(x, start, g, group, p, i, opts=opts, collected_outputs=collected_outputs)
            if g == 0 and self.prelude:
                opts["guess"] = self.feedback(x)
        return x

    def one_pass(self, x, start, g, group, p, i, *, opts, collected_outputs):
        passes = self.passes[g]
        f = self.feedback(x) if self.every_pass and i > 0 else None
        if self.init and passes > 1 and p == 0:
            x = self.inputs[f"group{g}"].initial(x)
        if f is not None:
            x = x + f
        if passes > 1:
            x = self.inputs[f"group{g}"](x, start, p, **opts)
        if passes > 1 and self.pass_norm:
            set_pass(group, p)
        for layer in group:
            x = layer(x, spatial_dim=opts["spatial_dim"])
            if collected_outputs is not None:
                collected_outputs[str(i)] = x
            i += 1
        return x, i


class PassLayerNorm(rf.Module):
    def __init__(self, norm, *, passes):
        super().__init__()
        self.norm = norm
        self.pass_dim = Dim(passes, name="pass")
        self.pass_scale = rf.Parameter([self.pass_dim, norm.in_dim], initial=0.0)
        self.pass_shift = rf.Parameter([self.pass_dim, norm.in_dim], initial=0.0)
        self.p = 0

    def __call__(self, x):
        scale = rf.gather(self.pass_scale, indices=self.p, axis=self.pass_dim)
        shift = rf.gather(self.pass_shift, indices=self.p, axis=self.pass_dim)
        return self.norm(x) * (1.0 + scale) + shift


def set_pass(group, p):
    for layer in group:
        for m in vars(layer).values():
            if isinstance(m, PassLayerNorm):
                m.p = p


class LoopInput(rf.Module):
    def __init__(self, dim, *, passes, injection, feedback, clock, film, pass_embedding=False, init=None):
        super().__init__()
        assert feedback in (None, "self_cond", "larm", "prelude")
        self.passes = passes
        assert init in (None, "zero", "learned", "noise") and (not init or injection), "init needs the injection"
        self.init = init
        self.init_state = rf.Parameter([dim], initial=0.0) if init == "learned" else None
        self.injection = rf.Parameter([], initial=0.5) if injection else None
        self.feedback_scale = rf.Parameter([], initial=0.5) if feedback == "larm" else None
        self.clock_dim = Dim(clock, name="clock") if clock else None
        self.clock = rf.Embedding(self.clock_dim, dim) if clock else None
        self.film = DepthFiLM(dim) if film else None
        self.pass_dim = Dim(passes, name="pass") if pass_embedding else None
        self.pass_embedding = rf.Parameter([self.pass_dim, dim], initial=0.0) if pass_embedding else None

    def initial(self, start):
        if self.init == "noise":
            return rf.random_normal(start.dims, dtype=start.dtype, device=start.device, feature_dim=start.feature_dim)
        state = rf.zeros_like(start)
        return state + self.init_state if self.init == "learned" else state

    def __call__(self, x, start, p, *, feedback, guess, spatial_dim):
        if p == 0 and self.init:
            x = x + self.injection * start
        if p > 0:
            prev = x
            if self.injection is not None:
                x = x + self.injection * start
            if feedback:
                f = feedback(prev)
                if self.feedback_scale is not None:
                    f = self.feedback_scale * rf.shift_right(f, axis=spatial_dim, pad_value=0.0)
                x = x + f
        if guess is not None:
            x = x + guess
        if self.pass_embedding is not None:
            x = x + rf.gather(self.pass_embedding, indices=p, axis=self.pass_dim)
        p = max(p - 1, 0)
        if self.clock is not None:
            entry = p % self.clock_dim.dimension
            x = x + self.clock(rf.convert_to_tensor(entry, dims=(), sparse_dim=self.clock_dim, device=x.device))
        if self.film is not None:
            x = self.film(x, depth=p / max(self.passes - 1, 1))
        return x
