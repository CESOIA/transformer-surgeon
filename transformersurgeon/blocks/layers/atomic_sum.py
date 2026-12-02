"""Residual addition as a module of its own."""

import torch


class AtomicSum(torch.nn.Module):
    """Adds two tensors. Being a module, the residual join appears by name in exported
    graphs, so exporters and quantisers can target it."""

    # Role read by exporters (see MHACausal.EXPORT_ROLE): QNNExportConfig.float_hidden_states keeps the
    # residual joins and the normalisations in float16.
    EXPORT_ROLE = "residual"

    def forward(self, x1, x2):
        return x1 + x2


__all__ = ["AtomicSum"]
