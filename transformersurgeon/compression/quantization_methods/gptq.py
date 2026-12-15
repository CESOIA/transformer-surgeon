import torch
from typing import Callable, Optional, Tuple, Union

from .vanilla import _dequantize_grouped, _dequantize_symmetric, lpbq_group_scales


def quantize_gptq(
    weight: torch.Tensor,
    precision: Union[str, int],
    eps: float = 1e-6,
    granularity: str = "per_channel",
    *,
    covariance: Optional[torch.Tensor] = None,
    block_size: int = 128,
    percdamp: float = 0.01,
    group_size: Optional[int] = None,
    group_scale_bits: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Callable]:
    """GPTQ weight quantization (Frantar et al., 2022).

    Uses the inverse Hessian (H = 2 * X^T X) to spread quantization error
    across unquantized columns, minimizing the layer-wise reconstruction loss
    ||WX - W_q X||_F^2. Falls back to round-to-nearest when covariance is None.

    Args:
        weight: Float weight matrix of shape [out_features, in_features].
        precision: Bit-width (integer). Binary is not supported.
        eps: Scale clamp lower bound.
        granularity: ``"per_channel"`` (per output row), ``"per_group"`` or ``"per_tensor"``.
        covariance: X^T X calibration matrix of shape [in_features, in_features].
                    If None, falls back to vanilla round-to-nearest.
        block_size: Number of columns processed per Cholesky block.
        percdamp: Hessian diagonal damping as a fraction of its mean.
        group_size: per_group only: input columns per scale (default 128).
        group_scale_bits: per_group only: LPBQ-restricted group scales (see
            ``lpbq_group_scales``), as in vanilla RTN.

    per_group uses *static* group scales: every group scale is computed from the
    original weight before any Hessian correction (AutoGPTQ ``static_groups``),
    exactly as vanilla RTN computes them, so LPBQ's per-channel constraint is
    known up front and the scale tensor has the vanilla layout. With
    ``covariance=None`` (or an identity covariance) the result equals vanilla RTN.

    Returns:
        (qdata, scale, dequantize_fn) where qdata is int8, matching the
        signature of other quantization method functions.
    """
    if precision == "binary":
        raise ValueError("GPTQ does not support 'binary' precision.")

    W = weight.clone().float()
    out_features, in_features = W.shape
    qmax = 2 ** (precision - 1) - 1
    per_channel = granularity == "per_channel"
    per_group = granularity == "per_group"
    if group_scale_bits is not None and not per_group:
        raise ValueError("group_scale_bits needs per_group granularity.")

    # Compute a fixed scale from the original weight (before Hessian corrections).
    if per_group:
        group_size = int(group_size or 128)
        if in_features % group_size:
            raise ValueError(f"per_group: in_features {in_features} not divisible by group_size {group_size}.")
        scale = W.reshape(out_features, in_features // group_size, group_size).abs().amax(dim=-1) / qmax  # [out, groups]
        if group_scale_bits is not None:
            scale = lpbq_group_scales(scale, group_scale_bits)
        # column j uses scale[:, j // group_size]; vanilla divides by (scale + eps), keep it identical
        col_scale = (scale + eps).repeat_interleave(group_size, dim=1)  # [out, in]
    elif per_channel:
        scale = W.abs().amax(dim=1, keepdim=True) / qmax  # [out, 1]
    else:
        scale = W.abs().max() / qmax  # scalar
    if not per_group:
        scale = scale.clamp(min=eps)

    if covariance is None:
        if per_group:
            q = torch.clamp(torch.round(W / col_scale), -qmax, qmax).to(torch.int8)
            return q, scale, _dequantize_grouped
        q = torch.clamp(torch.round(W / scale), -qmax, qmax).to(torch.int8)
        return q, scale, _dequantize_symmetric

    device = W.device
    H = 2.0 * covariance.float().to(device)  # Hessian of squared reconstruction loss

    # Diagonal damping for numerical stability on low-rank calibration data.
    damp = percdamp * H.diagonal().mean()
    H.diagonal().add_(damp)

    # H_inv = upper Cholesky factor of H^{-1}, as used in Algorithm 1 of the paper.
    # This factored form allows efficient blocked column updates.
    H_inv = _cholesky_inv_upper(H, damp)

    Q = torch.zeros_like(W)  # accumulates dequantized output
    Qint = torch.zeros_like(W) if per_group else None  # integer codes (per_group: no re-encode through a 0 scale)

    for block_start in range(0, in_features, block_size):
        block_end = min(block_start + block_size, in_features)

        W1 = W[:, block_start:block_end].clone()   # [out, block_len]
        Q1 = torch.zeros_like(W1)
        Qi1 = torch.zeros_like(W1) if per_group else None
        Err1 = torch.zeros_like(W1)
        H1 = H_inv[block_start:block_end, block_start:block_end]  # [block_len, block_len]

        for j in range(block_end - block_start):
            w = W1[:, j]          # [out_features]
            d = H1[j, j]          # diagonal of upper Cholesky factor at column j

            # Round to nearest integer, clamp, and dequantize.
            if per_group:
                c = col_scale[:, block_start + j]
                q = torch.clamp(torch.round(w / c), -qmax, qmax)
                q_float = q * scale[:, (block_start + j) // group_size]
                Qi1[:, j] = q
            elif per_channel:
                q = torch.clamp(torch.round(w / scale[:, 0]), -qmax, qmax)
                q_float = q * scale[:, 0]
            else:
                q = torch.clamp(torch.round(w / scale), -qmax, qmax)
                q_float = q * scale

            Q1[:, j] = q_float

            # Normalize error by diagonal entry and propagate through remaining block columns.
            err = (w - q_float) / d
            Err1[:, j] = err
            W1[:, j + 1:] -= err.unsqueeze(1) * H1[j, j + 1:].unsqueeze(0)

        Q[:, block_start:block_end] = Q1
        if per_group:
            Qint[:, block_start:block_end] = Qi1

        # Propagate accumulated block error to all columns right of this block.
        W[:, block_end:] -= Err1 @ H_inv[block_start:block_end, block_end:]

    # Re-encode Q (dequantized) back to int8. Because Q was built from exact
    # quantized values, this round-trip is lossless.
    if per_group:
        return Qint.to(torch.int8), scale, _dequantize_grouped
    q_int = torch.clamp(torch.round(Q / scale), -qmax, qmax).to(torch.int8)
    return q_int, scale, _dequantize_symmetric


def _cholesky_inv_upper(H: torch.Tensor, damp: float) -> torch.Tensor:
    """Return upper Cholesky factor of H^{-1}, with a retry on LinAlgError."""
    try:
        L = torch.linalg.cholesky(H)
        H_inv = torch.cholesky_inverse(L)
        return torch.linalg.cholesky(H_inv, upper=True)
    except torch.linalg.LinAlgError:
        H.diagonal().add_(damp * 10.0)
        L = torch.linalg.cholesky(H)
        H_inv = torch.cholesky_inverse(L)
        return torch.linalg.cholesky(H_inv, upper=True)


__all__ = ["quantize_gptq"]
