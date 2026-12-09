"""Chunked log-space WY GatedDeltaNet (GDN) forward & autograd-verified backward.

Implements exact scalar-per-head GatedDeltaNet recurrence:
    S_t = exp(log_g_t) * S_{t-1} + k_t * delta_t^T
    delta_t = beta_t * (v_t - exp(log_g_t) * S_{t-1}^T k_t)
    o_t = S_t^T q_t

with state layout ``[B, Hv, Dk, Dv]`` (matching HF ``transformers`` and FLA conventions).

Why log-space WY?
  * Computing ``log_g = -exp(A_log) * softplus(a + dt_bias)`` directly in FP32 and keeping all
    intra-chunk factors as ``exp(csum[i] - csum[j])`` with ``i >= j`` ensures every exponential
    argument is ``<= 0``.
  * Avoids ``exp -> log`` float32 underflow and ``1 / g`` NaN explosions during backward on extreme
    decays (e.g. ``log_g = -50``).
  * Uses exact ``O(log C)`` 2x2 block-recursive inversion of ``(I + L)`` (pure matmuls, works on
    CPU/CUDA in FP32/FP64 without fragile triangular-solve edge cases) or optional
    ``torch.linalg.solve_triangular``.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_checkpoint


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    """FLA-convention L2 normalization: ``x * rsqrt(sum(x^2) + eps)``."""
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def compute_log_g(
    a: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
) -> torch.Tensor:
    """Compute exact GDN scalar log-decay ``log_g <= 0`` directly in FP32/FP64.

    ``log_g = -exp(A_log) * softplus(a + dt_bias)`` avoids ``exp -> log`` underflow.
    """
    compute_dtype = torch.float64 if a.dtype == torch.float64 else torch.float32
    return -torch.exp(a_log.to(compute_dtype)) * F.softplus(
        a.to(compute_dtype) + dt_bias.to(compute_dtype)
    )


def _next_pow2_ge2(n: int) -> int:
    p = 2
    while p < n:
        p *= 2
    return p


def solve_unit_tril_batched(L: torch.Tensor) -> torch.Tensor:
    """Invert ``(I + L)`` where ``L [..., C, C]`` is strictly lower triangular
    and ``C >= 2`` is a power of 2, using exact ``O(log C)`` 2x2 block recursion.

    Every intermediate block is a true sub-chunk inverse, keeping computation 100%
    in batched matmuls with clean gradients in both FP32 and FP64.
    """
    C = int(L.shape[-1])
    if C < 2 or (C & (C - 1)) != 0:
        raise ValueError(f"C must be a power of 2 >= 2, got {C}")
    prefix = L.shape[:-2]
    dev = L.device
    dt = L.dtype

    n_blk = C // 2
    pair_idx = torch.arange(n_blk, device=dev)[:, None] * 2 + torch.arange(2, device=dev)[None, :]
    L_blk = L[..., pair_idx[:, :, None], pair_idx[:, None, :]]
    l10 = L_blk[..., 1:2, 0:1]
    z = torch.zeros_like(l10)
    o = torch.ones_like(l10)
    inv = torch.cat(
        [
            torch.cat([o, z], dim=-1),
            torch.cat([-l10, o], dim=-1),
        ],
        dim=-2,
    )

    b = 2
    while b < C:
        n_next = C // (2 * b)
        inv = inv.reshape(*prefix, n_next, 2, b, b)
        T00_inv = inv[..., 0, :, :]
        T11_inv = inv[..., 1, :, :]
        r_idx = torch.arange(n_next, device=dev)[:, None] * (2 * b) + b + torch.arange(b, device=dev)[None, :]
        c_idx = torch.arange(n_next, device=dev)[:, None] * (2 * b) + torch.arange(b, device=dev)[None, :]
        L10 = L[..., r_idx[:, :, None], c_idx[:, None, :]]
        BL = -(T11_inv @ (L10 @ T00_inv))
        TR = torch.zeros(BL.shape, device=dev, dtype=dt)
        inv = torch.cat(
            [
                torch.cat([T00_inv, TR], dim=-1),
                torch.cat([BL, T11_inv], dim=-1),
            ],
            dim=-2,
        )
        b *= 2

    return inv.squeeze(-3)


def recurrent_gdn_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_g: torch.Tensor,
    beta: torch.Tensor,
    state: Optional[torch.Tensor] = None,
    *,
    mask: Optional[torch.Tensor] = None,
    l2_norm: bool = True,
    scale_q: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference step-by-step GatedDeltaNet recurrence (exact mathematical definition).

    Args:
        q, k: ``[B, T, Hk, Dk]``
        v: ``[B, T, Hv, Dv]`` (``Hv`` must be a multiple of ``Hk``)
        log_g, beta: ``[B, T, Hv]`` (``log_g <= 0``)
        state: optional initial state ``[B, Hv, Dk, Dv]``
        mask: optional boolean mask ``[B, T]`` (``False`` positions skip state updates and zero output)
        l2_norm: apply FLA L2 normalization to ``q`` and ``k``
        scale_q: scale ``q`` by ``Dk ** -0.5``

    Returns:
        ``(out [B, T, Hv, Dv] in q.dtype, final_state [B, Hv, Dk, Dv] in compute_dtype)``
    """
    orig_dtype = q.dtype
    compute_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32

    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2], v.shape[-1]
    if Hv % Hk != 0:
        raise ValueError(f"Hv ({Hv}) must be divisible by Hk ({Hk})")

    qf = q.to(compute_dtype)
    kf = k.to(compute_dtype)
    vf = v.to(compute_dtype)
    lgf = torch.clamp(log_g.to(compute_dtype), max=0.0)
    bf = beta.to(compute_dtype)

    if l2_norm:
        qf = l2norm(qf)
        kf = l2norm(kf)
    if scale_q:
        qf = qf * (Dk ** -0.5)

    if Hv != Hk:
        rep = Hv // Hk
        qf = qf.repeat_interleave(rep, dim=2)
        kf = kf.repeat_interleave(rep, dim=2)

    if mask is not None:
        m = mask.to(device=q.device, dtype=torch.bool)
        lgf = torch.where(m.unsqueeze(-1), lgf, torch.zeros_like(lgf))
        bf = torch.where(m.unsqueeze(-1), bf, torch.zeros_like(bf))
        qf = torch.where(m.unsqueeze(-1).unsqueeze(-1), qf, torch.zeros_like(qf))

    S = (
        torch.zeros((B, Hv, Dk, Dv), device=q.device, dtype=compute_dtype)
        if state is None
        else state.to(device=q.device, dtype=compute_dtype)
    )
    outs = []
    for t in range(T):
        decay = torch.exp(lgf[:, t]).unsqueeze(-1).unsqueeze(-1)  # [B, Hv, 1, 1]
        S = S * decay
        kt = kf[:, t]  # [B, Hv, Dk]
        vt = vf[:, t]  # [B, Hv, Dv]
        qt = qf[:, t]  # [B, Hv, Dk]
        bt = bf[:, t].unsqueeze(-1)  # [B, Hv, 1]
        mem = torch.einsum("bhkd,bhk->bhd", S, kt)
        delta = (vt - mem) * bt
        S = S + kt.unsqueeze(-1) * delta.unsqueeze(-2)
        ot = torch.einsum("bhkd,bhk->bhd", S, qt)
        outs.append(ot)

    out = torch.stack(outs, dim=1) if T > 0 else torch.empty((B, 0, Hv, Dv), device=q.device, dtype=compute_dtype)
    return out.to(orig_dtype), S


def _wy_scan_chunk(
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    log_g_c: torch.Tensor,
    beta_c: torch.Tensor,
    state: torch.Tensor,
    use_solve_triangular: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single power-of-2 chunk log-space WY scan.

    Inputs have shape:
        q_c, k_c: ``[B, Hv, C, Dk]`` (already normalized/scaled, in compute_dtype)
        v_c: ``[B, Hv, C, Dv]``
        log_g_c, beta_c: ``[B, Hv, C]``
        state: ``[B, Hv, Dk, Dv]``
    """
    C = int(q_c.shape[2])
    dev = q_c.device
    dt = q_c.dtype

    csum = torch.cumsum(log_g_c, dim=-1)  # [B, Hv, C], <= 0
    idx = torch.arange(C, device=dev)
    strict_tril = idx[:, None] > idx[None, :]
    incl_tril = idx[:, None] >= idx[None, :]

    diff = csum.unsqueeze(-1) - csum.unsqueeze(-2)  # [B, Hv, C, C]
    zeros_mat = torch.zeros_like(diff)
    # Mask BEFORE exp so upper-triangle diffs never overflow or leak NaN gradients
    gamma_strict = torch.where(
        strict_tril,
        torch.exp(torch.where(strict_tril, diff, zeros_mat)),
        zeros_mat,
    )
    gamma_incl = torch.where(
        incl_tril,
        torch.exp(torch.where(incl_tril, diff, zeros_mat)),
        zeros_mat,
    )
    gamma_init = torch.exp(csum).unsqueeze(-1)  # [B, Hv, C, 1]

    kk = torch.matmul(k_c, k_c.transpose(-1, -2))  # [B, Hv, C, C]
    L = beta_c.unsqueeze(-1) * gamma_strict * kk

    sk = torch.matmul(k_c, state)  # [B, Hv, C, Dv]
    rhs = beta_c.unsqueeze(-1) * (v_c - gamma_init * sk)  # [B, Hv, C, Dv]

    if use_solve_triangular:
        eye = torch.eye(C, device=dev, dtype=dt)
        delta = torch.linalg.solve_triangular(eye + L, rhs, upper=False, unitriangular=True)
    else:
        inv_I_plus_L = solve_unit_tril_batched(L)
        delta = torch.matmul(inv_I_plus_L, rhs)

    sq = torch.matmul(q_c, state)  # [B, Hv, C, Dv]
    qk = torch.matmul(q_c, k_c.transpose(-1, -2))  # [B, Hv, C, C]
    y = gamma_init * sq + torch.matmul(gamma_incl * qk, delta)

    decay_end = torch.exp(csum[..., -1:]).unsqueeze(-1)  # [B, Hv, 1, 1]
    w_end = torch.exp(torch.clamp(csum[..., -1:] - csum, max=0.0)).unsqueeze(-1)  # [B, Hv, C, 1]
    new_state = decay_end * state + torch.matmul(k_c.transpose(-1, -2), w_end * delta)
    return y, new_state


def wy_chunk_gdn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_g: torch.Tensor,
    beta: torch.Tensor,
    state: Optional[torch.Tensor] = None,
    *,
    mask: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
    l2_norm: bool = True,
    scale_q: bool = True,
    checkpoint_chunks: bool = False,
    use_solve_triangular: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Chunked log-space WY GatedDeltaNet forward with exact PyTorch autograd backward.

    Args:
        q, k: ``[B, T, Hk, Dk]``
        v: ``[B, T, Hv, Dv]`` (``Hv`` divisible by ``Hk``)
        log_g, beta: ``[B, T, Hv]`` (``log_g <= 0``)
        state: optional initial state ``[B, Hv, Dk, Dv]``
        mask: optional boolean mask ``[B, T]``
        chunk_size: power-of-2 chunk width (automatically rounded up to power of 2 >= 2)
        l2_norm: apply FLA L2 normalization to ``q`` and ``k``
        scale_q: scale ``q`` by ``Dk ** -0.5``
        checkpoint_chunks: wrap each chunk in ``torch.utils.checkpoint`` for low activation RAM
        use_solve_triangular: use ``torch.linalg.solve_triangular`` instead of block recursion

    Returns:
        ``(out [B, T, Hv, Dv] in q.dtype, final_state [B, Hv, Dk, Dv] in compute_dtype)``
    """
    orig_dtype = q.dtype
    compute_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32

    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2], v.shape[-1]
    if Hv % Hk != 0:
        raise ValueError(f"Hv ({Hv}) must be divisible by Hk ({Hk})")

    S = (
        torch.zeros((B, Hv, Dk, Dv), device=q.device, dtype=compute_dtype)
        if state is None
        else state.to(device=q.device, dtype=compute_dtype)
    )
    if T == 0:
        return torch.empty((B, 0, Hv, Dv), device=q.device, dtype=orig_dtype), S

    qf = q.to(compute_dtype)
    kf = k.to(compute_dtype)
    vf = v.to(compute_dtype)
    lgf = torch.clamp(log_g.to(compute_dtype), max=0.0)
    bf = beta.to(compute_dtype)

    if l2_norm:
        qf = l2norm(qf)
        kf = l2norm(kf)
    if scale_q:
        qf = qf * (Dk ** -0.5)

    if Hv != Hk:
        rep = Hv // Hk
        qf = qf.repeat_interleave(rep, dim=2)
        kf = kf.repeat_interleave(rep, dim=2)

    if mask is not None:
        m = mask.to(device=q.device, dtype=torch.bool)
        lgf = torch.where(m.unsqueeze(-1), lgf, torch.zeros_like(lgf))
        bf = torch.where(m.unsqueeze(-1), bf, torch.zeros_like(bf))
        qf = torch.where(m.unsqueeze(-1).unsqueeze(-1), qf, torch.zeros_like(qf))

    # Transpose to [B, Hv, T, D] / [B, Hv, T] once
    qf = qf.transpose(1, 2).contiguous()
    kf = kf.transpose(1, 2).contiguous()
    vf = vf.transpose(1, 2).contiguous()
    lgf = lgf.transpose(1, 2).contiguous()
    bf = bf.transpose(1, 2).contiguous()

    cs = _next_pow2_ge2(max(2, int(chunk_size)))

    def _run_chunk(qc, kc, vc, lgc, bc, st):
        if checkpoint_chunks and torch.is_grad_enabled():
            return _torch_checkpoint(
                _wy_scan_chunk,
                qc,
                kc,
                vc,
                lgc,
                bc,
                st,
                use_solve_triangular,
                use_reentrant=False,
            )
        return _wy_scan_chunk(qc, kc, vc, lgc, bc, st, use_solve_triangular=use_solve_triangular)

    ys = []
    pos = 0
    while pos + cs <= T:
        y_c, S = _run_chunk(
            qf[:, :, pos : pos + cs],
            kf[:, :, pos : pos + cs],
            vf[:, :, pos : pos + cs],
            lgf[:, :, pos : pos + cs],
            bf[:, :, pos : pos + cs],
            S,
        )
        ys.append(y_c)
        pos += cs

    if pos < T:
        rem = T - pos
        p2 = _next_pow2_ge2(rem)
        qc = qf[:, :, pos:]
        kc = kf[:, :, pos:]
        vc = vf[:, :, pos:]
        lgc = lgf[:, :, pos:]
        bc = bf[:, :, pos:]
        if p2 == rem:
            y_r, S = _run_chunk(qc, kc, vc, lgc, bc, S)
            ys.append(y_r)
        else:
            pad = p2 - rem
            qc = F.pad(qc, (0, 0, 0, pad))
            kc = F.pad(kc, (0, 0, 0, pad))
            vc = F.pad(vc, (0, 0, 0, pad))
            # Identity in log space: log_g = 0.0 (exp(0)=1), beta = 0.0 -> state preserved identically
            lgc = F.pad(lgc, (0, pad), value=0.0)
            bc = F.pad(bc, (0, pad), value=0.0)
            y_p, S = _run_chunk(qc, kc, vc, lgc, bc, S)
            ys.append(y_p[:, :, :rem])

    out = torch.cat(ys, dim=2).transpose(1, 2).contiguous()
    return out.to(orig_dtype), S


def wy_gated_delta_update(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: Optional[torch.Tensor] = None,
    *,
    mask: Optional[torch.Tensor] = None,
    chunk_size: int = 64,
    l2_norm: bool = True,
    scale_q: bool = True,
    checkpoint_chunks: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convenience entry point accepting raw GDN gate projections ``(a, b, a_log, dt_bias)``."""
    beta = torch.sigmoid(b.to(torch.float64 if b.dtype == torch.float64 else torch.float32))
    log_g = compute_log_g(a, a_log, dt_bias)
    return wy_chunk_gdn(
        q,
        k,
        v,
        log_g,
        beta,
        state=state,
        mask=mask,
        chunk_size=chunk_size,
        l2_norm=l2_norm,
        scale_q=scale_q,
        checkpoint_chunks=checkpoint_chunks,
    )
