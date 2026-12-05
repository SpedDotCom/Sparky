"""EXL3 linears launched as programmatic dependents of their rot_in (TF_EXL3_PDL; griddepcontrol, first k steps
asked into L2) give the ordinary launch's bits: several widths and codebooks, split and unsplit shapes, 1..16 rows
(17+ rows keep the tall kernels), eager and replayed in a CUDA graph after new inputs."""

from __future__ import annotations

import pytest
import torch

from tensorfold.cuda.exl3 import linear as L

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")


def _lin(k, n, k2, cb, seed):
    g = torch.Generator().manual_seed(seed)
    t = torch.randint(-32768, 32768, (k // 16, n // 16, 8 * k2), dtype=torch.int32, generator=g).to(torch.int16)
    suh = ((torch.rand(k, generator=g) + 0.5) / k ** 0.5).half()
    svh = (torch.rand(n, generator=g) + 0.5).half()
    return L.Exl3Linear.from_tensors(t, suh, svh, cb, device="cuda")


def _bits(t):
    return t.contiguous().view(torch.int16)


def _run(lin, x, bits):
    old = L.PDL
    L.PDL = bits
    try:
        return lin(x).clone()
    finally:
        L.PDL = old


@cuda
@pytest.mark.parametrize("k,n,k2,cb", [(2560, 10240, 12, "mul1"), (6144, 2560, 12, "mul1"), (2560, 6144, 8, "mul1"),
                                       (1024, 512, 4, "mcg"), (512, 1024, 6, "3inst"), (2048, 384, 5, "mul1")])
def test_pdl_launch_equals_the_ordinary_launch(k, n, k2, cb):
    lin = _lin(k, n, k2, cb, seed=k + n + k2)
    g = torch.Generator().manual_seed(1)
    x = torch.randn((20, k), generator=g).to(torch.bfloat16).cuda()
    for m in (1, 2, 3, 5, 8, 11, 16, 17, 20):
        xs = x[:m].contiguous()
        ref = _run(lin, xs, 0)
        assert torch.isfinite(ref.float()).all()
        for steps in (0, 2, 4, 64):
            assert torch.equal(_bits(_run(lin, xs, 16 | (steps << 8))), _bits(ref)), (k, n, k2, cb, m, steps)


@cuda
def test_pdl_chain_in_a_graph_equals_eager():
    lins = [_lin(2560, 10240, 12, "mul1", 1), _lin(10240, 2560, 12, "mul1", 2), _lin(2560, 6144, 8, "mul1", 3)]
    g = torch.Generator().manual_seed(2)
    R = 3
    x = torch.randn((R, 2560), generator=g).to(torch.bfloat16).cuda()
    h = [torch.empty((R, l.n), dtype=torch.bfloat16, device="cuda") for l in lins]

    def chain():
        lins[0](x, out=h[0])
        lins[1](h[0], out=h[1])            # each call's input is the previous call's output
        lins[2](h[1], out=h[2])

    old = L.PDL
    L.PDL = 16 | (4 << 8)
    try:
        chain()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            chain()
    finally:
        L.PDL = old
    for _ in range(3):
        x.copy_(torch.randn((R, 2560), generator=g).to(torch.bfloat16))
        L.PDL = 0
        chain()
        ref = [t.clone() for t in h]
        L.PDL = old
        for t in h:
            t.zero_()
        graph.replay()
        torch.cuda.synchronize()
        for a, b in zip(h, ref):
            assert torch.equal(_bits(a), _bits(b))


def test_knob_parsing():
    assert L.pdl_bits({}) == 0
    assert L.pdl_bits({"TF_EXL3_PDL": "0"}) == 0
    assert L.pdl_bits({"TF_EXL3_PDL": "1"}) == 16 | (4 << 8)
    assert L.pdl_bits({"TF_EXL3_PDL": "1", "TF_EXL3_PDL_STEPS": "0"}) == 16
    with pytest.raises(ValueError):
        L.pdl_bits({"TF_EXL3_PDL": "maybe"})
    with pytest.raises(ValueError):
        L.pdl_bits({"TF_EXL3_PDL": "1", "TF_EXL3_PDL_STEPS": "-1"})
