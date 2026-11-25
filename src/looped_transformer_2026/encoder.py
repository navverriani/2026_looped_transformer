from __future__ import annotations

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
