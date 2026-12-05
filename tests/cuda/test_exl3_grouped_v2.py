"""grouped_v2_kernel (decode windows' routed experts: warp 0's sums kept in registers for the in-order reduce,
optional L2 requests of each warp's weight range, register caps) gives grouped_kernel's bits.

- Flash Next-shaped layer (2560 -> 640 -> 2560, 4-bit mul1 routed experts + a 6-bit shared expert as the last slot): every
  instantiated tile setting gives torch.equal per-slot outputs and combined rows to grouped_kernel at 1..32 rows.
- Mixed widths (every K2 2..16 and all three codebooks): the general instance equals grouped_kernel.
- CUDA graphs: a v2 launch captured at 1, 2, 3, 4 and 8 rows replays to the eager grouped_kernel output.
- TF_EXL3_GROUPED_V2 parsing (CPU).
"""

from __future__ import annotations

import math

import pytest
import torch

from test_exl3_experts import MIXED, _layer, _picks, _scale, _trellis

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")

# every grouped_v2_launch instance for codebook 2 at widths 8..12 (experts_grouped.cuh)
SETTINGS = [(8, 1, 0, 0), (8, 1, 0, 64), (8, 1, 4, 64), (8, 2, 0, 0), (8, 2, 0, 64), (8, 2, 3, 64), (4, 2, 0, 0),
            (4, 2, 0, 64), (4, 1, 0, 64), (8, 1, 0, 4), (8, 1, 0, 16), (8, 1, 0, 0, 1), (8, 1, 0, 4, 1),
            (8, 1, 0, 16, 1), (8, 1, 0, 64, 1)]


def _flash_next_layer(E, seed):
    from tensorfold.cuda.exl3 import experts

    D, I = 2560, 640
    g = torch.Generator().manual_seed(seed)
    gate, up, down = [], [], []
    for e in range(E + 1):
        k2 = 12 if e == E else 8                  # the shared expert (6-bit) is the last id
        gate.append((_trellis(D, I, k2, g), _scale(D, 1 / math.sqrt(D), g), _scale(I, 1.0, g)))
        up.append((_trellis(D, I, k2, g), _scale(D, 1 / math.sqrt(D), g), _scale(I, 1.0, g)))
        down.append((_trellis(I, D, k2, g), _scale(I, 1 / math.sqrt(I), g), _scale(D, 0.25, g)))
    return experts.prepare(gate, up, down, "mul1")


def _bits(t):
    return t.contiguous().view(torch.int32)


@cuda
def test_flash_next_shape_every_setting_equals_grouped_kernel():
    from tensorfold.cuda.exl3 import experts

    E, TOPK = 48, 10
    ex = _flash_next_layer(E, seed=41)
    assert ex.k2_gu == (8, 12) and ex.k2_d == (8, 12)
    assert experts.default_config(2560, 640, True) == (8, 4, 4, 1)
    g = torch.Generator().manual_seed(7)
    ROWS = 32
    s = experts.Scratch(ex, ROWS, TOPK + 1)
    x = torch.randn((ROWS, 2560), generator=g).to(torch.bfloat16).cuda()
    # routed picks among 48 experts (rows share experts often, as verify rows do), the shared expert (id E) last
    sel, w = _picks(E, ROWS, TOPK, g, shared=True)
    for R in (1, 2, 3, 4, 6, 8, 11, 16, 17, 32):
        P = R * (TOPK + 1)
        pk, wt = sel[:R].contiguous(), w[:R].contiguous()
        y_ref = experts.routed(x[:R], pk, None, ex, s, None, R, v2=False).clone()
        o_ref = experts.routed(x[:R], pk, wt, ex, s, None, R, v2=False).clone()
        assert torch.isfinite(o_ref).all()
        for v2 in SETTINGS:
            s.y.fill_(float("nan"))
            y = experts.routed(x[:R], pk, None, ex, s, None, R, v2=v2)
            assert torch.equal(_bits(y[:P]), _bits(y_ref[:P])), (R, v2)
            o = experts.routed(x[:R], pk, wt, ex, s, None, R, v2=v2)
            assert torch.equal(_bits(o), _bits(o_ref)), (R, v2)


@cuda
@pytest.mark.parametrize("name,cb,kfun", MIXED, ids=[m[0] + str(i) for i, m in enumerate(MIXED)])
def test_mixed_widths_general_instance_equals_grouped_kernel(name, cb, kfun):
    from tensorfold.cuda.exl3 import experts

    E, D, I, TOPK = 24, 512, 256, 6
    ex, _ = _layer(E, D, I, [kfun(e) for e in range(E)], cb, seed=11 + cb)
    g = torch.Generator().manual_seed(3)
    ROWS = 20
    x = torch.randn((ROWS, D), generator=g).to(torch.bfloat16).cuda()
    sel, w = _picks(E, ROWS, TOPK, g, shared=True)
    s = experts.Scratch(ex, ROWS, TOPK + 1)
    for R in (1, 2, 3, 5, 17, 20):
        pk, wt = sel[:R].contiguous(), w[:R].contiguous()
        ref = experts.routed(x[:R], pk, wt, ex, s, None, R, v2=False).clone()
        for v2 in ((8, 1, 0, 0), (8, 1, 0, 64)):
            out = experts.routed(x[:R], pk, wt, ex, s, None, R, v2=v2)
            assert torch.equal(_bits(out), _bits(ref)), (name, R, v2)


@cuda
@pytest.mark.parametrize("v2", [(8, 1, 0, 64), (8, 1, 0, 4, 1), (8, 1, 0, 16, 1)])
def test_graph_replay_of_v2_equals_eager_grouped_kernel(v2):
    from tensorfold.cuda.exl3 import experts

    E, TOPK = 40, 10
    ex = _flash_next_layer(E, seed=43)
    ROWS = (1, 2, 3, 4, 8)
    s = experts.Scratch(ex, max(ROWS), TOPK + 1)
    g = torch.Generator().manual_seed(9)
    bufs, graphs = {}, {}
    for R in ROWS:
        x = torch.randn((R, 2560), generator=g).to(torch.bfloat16).cuda()
        sel, w = _picks(E, R, TOPK, g, shared=True)
        out = torch.empty((R, 2560), dtype=torch.float32, device="cuda")
        experts.routed(x, sel, w, ex, s, out, R, v2=v2)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            experts.routed(x, sel, w, ex, s, out, R, v2=v2)
        bufs[R], graphs[R] = (x, sel, w, out), graph
    for trial in range(2):
        for R in ROWS:
            x, sel, w, out = bufs[R]
            if trial:
                x.copy_(torch.randn((R, 2560), generator=g).to(torch.bfloat16))
                nsel, nw = _picks(E, R, TOPK, g, shared=True)
                sel.copy_(nsel)
                w.copy_(nw)
            eager = experts.routed(x, sel, w, ex, s, None, R, v2=False).clone()
            out.fill_(float("nan"))
            graphs[R].replay()
            torch.cuda.synchronize()
            assert torch.equal(_bits(out), _bits(eager)), (R, trial)


def test_env_setting_parsing():
    from tensorfold.cuda.exl3 import experts

    assert experts.grouped_v2_setting({}) is None
    assert experts.grouped_v2_setting({"TF_EXL3_GROUPED_V2": "0"}) is None
    assert experts.grouped_v2_setting({"TF_EXL3_GROUPED_V2": "off"}) is None
    assert experts.grouped_v2_setting({"TF_EXL3_GROUPED_V2": "1"}) == experts.GROUPED_V2_DEFAULT
    assert experts.grouped_v2_setting({"TF_EXL3_GROUPED_V2": "4,2,0,64"}) == (4, 2, 0, 64)
    assert experts.grouped_v2_setting({"TF_EXL3_GROUPED_V2": "8,1,0,4,1"}) == (8, 1, 0, 4, 1)
    with pytest.raises(ValueError):
        experts.grouped_v2_setting({"TF_EXL3_GROUPED_V2": "8,1,0"})
    with pytest.raises(ValueError):
        experts.grouped_v2_setting({"TF_EXL3_GROUPED_V2": "fast"})
    with pytest.raises(ValueError):
        experts.grouped_v2_setting({"TF_EXL3_GROUPED_V2": "4,2,x,64"})
