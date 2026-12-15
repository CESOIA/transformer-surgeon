"""GPTQ with per_group / LPBQ group scales (static groups): equals vanilla RTN without
calibration, and beats it on the layer reconstruction error with a correlated input."""
import torch

from transformersurgeon.compression.quantization_methods import METHOD_FUNCTIONS

gptq = METHOD_FUNCTIONS["gptq"]
vanilla = METHOD_FUNCTIONS["vanilla"]


def _w(out=48, inp=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(out, inp, generator=g) * torch.linspace(0.2, 3.0, inp)


def _x(n=2048, inp=256, seed=1):
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(n, inp // 8, generator=g)
    mix = torch.randn(inp // 8, inp, generator=g)
    return base @ mix + 0.05 * torch.randn(n, inp, generator=g)  # strongly correlated features


def _deq(res):
    q, s, f = res
    return f(q, s)


def test_no_covariance_equals_vanilla():
    w = _w()
    for gsb in (None, 4):
        for bits in (4, 8):
            a = gptq(w, bits, 1e-6, "per_group", covariance=None, group_size=64, group_scale_bits=gsb)
            b = vanilla(w, bits, 1e-6, "per_group", group_size=64, group_scale_bits=gsb)
            assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
            assert torch.equal(_deq(a), _deq(b))


def test_identity_covariance_equals_vanilla():
    w = _w()
    eye = torch.eye(w.shape[1])
    for gsb in (None, 4):
        a = gptq(w, 4, 1e-6, "per_group", covariance=eye, group_size=64, group_scale_bits=gsb)
        b = vanilla(w, 4, 1e-6, "per_group", group_size=64, group_scale_bits=gsb)
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_beats_rtn_on_reconstruction():
    w, x = _w(), _x()
    cov = x.T @ x / x.shape[0]
    ref = x @ w.T
    for gsb in (None, 4):
        eg = (x @ _deq(gptq(w, 4, 1e-6, "per_group", covariance=cov, group_size=64, group_scale_bits=gsb)).T - ref).pow(2).mean()
        ev = (x @ _deq(vanilla(w, 4, 1e-6, "per_group", group_size=64, group_scale_bits=gsb)).T - ref).pow(2).mean()
        assert eg < 0.8 * ev, (gsb, float(eg), float(ev))


def test_lpbq_structure_and_grid():
    w, x = _w(), _x()
    cov = x.T @ x / x.shape[0]
    q, s, _ = gptq(w, 4, 1e-6, "per_group", covariance=cov, group_size=64, group_scale_bits=4)
    assert q.dtype == torch.int8 and int(q.abs().max()) <= 7
    ch = s.amax(dim=1, keepdim=True) / 16
    m = s / ch
    assert torch.allclose(m, m.round(), atol=1e-4) and float(m.min()) >= 1 - 1e-4 and float(m.max()) <= 16 + 1e-4
