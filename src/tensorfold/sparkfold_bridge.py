"""Zero-overhead bridge connecting ``backends.sparkfold_hook`` to TensorFold's CUDA engine.

When recurrent-depth looping is disabled (or on Pass 0 with no active LoRA and full ``top_k``),
``tensorfold_layer_forward`` delegates directly to ``tensorfold.families.qwen4_exp.cuda.forward.layer_forward``
with zero adapter calls and exact ``max_abs == 0.0`` stock bypass.

All CUDA/Triton imports happen lazily inside the registered callbacks so importing this module
and registering hooks stays safe and fast on CPU-only environments.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Union

import torch

from backends.sparkfold_hook import (
    RegisteredEngineHooks,
    SimpleKVCache,
    apply_lora_to_attn_proj,
    apply_lora_to_gdn_proj,
    apply_lora_to_moe_router,
    apply_lora_to_out,
    clear_engine_hooks,
    compute_shared_expert_lora_delta,
    get_engine_hooks,
    register_engine_hooks,
    select_reduced_topk_rows,
)

_REGISTERED_BRIDGE: Optional[RegisteredEngineHooks] = None


def tensorfold_kv_factory(
    capacity: int,
    kv_heads: int,
    head_dim: int,
    device: Union[str, torch.device],
    kv_dtype: str = "bf16",
) -> Any:
    """Allocate a TensorFold ``KVCache`` (bf16/int8/int4), falling back to ``SimpleKVCache`` for fp8."""
    from tensorfold.families.qwen4_exp.cuda import kvcache

    if kv_dtype in kvcache.DTYPES:
        return kvcache.KVCache(int(capacity), int(kv_heads), int(head_dim), device, dtype=kv_dtype)
    return SimpleKVCache(int(capacity), int(kv_heads), int(head_dim), device, dtype=kv_dtype)


def tensorfold_gdn_replay(
    state_in: torch.Tensor,
    scratch: Any,
    rows: int,
    state_out: torch.Tensor,
) -> None:
    """Delegate speculative GDN rollback replay to TensorFold's row-exact CUDA kernel."""
    from tensorfold.families.qwen4_exp.cuda import gdn as gdn_mod

    gdn_mod.replay(state_in, scratch, int(rows), state_out)


def tensorfold_embed(w: Any, ids: torch.Tensor, copies: int, out: torch.Tensor) -> torch.Tensor:
    """Delegate token embedding lookup to TensorFold's Flash Next forward."""
    from tensorfold.families.qwen4_exp.cuda import forward as q4_fwd

    return q4_fwd._embed(w, ids, copies, out)


def tensorfold_writeback(h: torch.Tensor, b: Any, R: int, c: Any, pending: Any) -> None:
    """Materialize a delayed hyper-connection branch write-back into ``h[:R]``."""
    from tensorfold.families.qwen4_exp.cuda import forward as q4_fwd

    q4_fwd._writeback(h, b, R, c, pending)


def tensorfold_finish(
    w: Any,
    mixer: Any,
    b: Any,
    R: int,
    pending: Any,
    logits: bool = True,
    ends: Sequence[int] = (),
) -> Optional[torch.Tensor]:
    """Run final write-back, readout mixer, and LM head projection."""
    from tensorfold.families.qwen4_exp.cuda import forward as q4_fwd

    return q4_fwd.finish(w, mixer, b, R, pending, logits=logits, ends=ends)


def _gdn_block_hooked(
    layer: Any,
    w: Any,
    segs: Sequence[Any],
    b: Any,
    R: int,
    *,
    pass_idx: int,
    lora_bank: Any,
    cuts: Sequence[Any],
) -> tuple[int, Any]:
    from tensorfold.families.qwen4_exp.cuda import forward as q4_fwd
    from tensorfold.families.qwen4_exp.cuda import gdn as gdn_mod
    from tensorfold.families.qwen4_exp.cuda import gdn_multi

    c = w.cfg
    g = layer.gdn
    li = segs[0][0].lin_index[layer.index]
    p_idx = int(pass_idx)

    if p_idx == 0 and lora_bank is None:
        return q4_fwd.gdn_block(layer, w, segs, b, R, cuts)

    proj_dst = b.proj[0, :R] if b.prefill else b.proj[li, :R]
    q4_fwd._mm(b.mixed[:R], g.proj, b.xs_mixed[:R], proj_dst, b)
    if lora_bank is not None:
        apply_lora_to_gdn_proj(b.mixed[:R], proj_dst, lora_bank, cfg=c)

    if b.prefill:
        at = {cut.at: cut for cut in cuts}
        for st, a0, a1 in segs:
            q4_fwd._prefill_chain(g, st, li, b, a0, a1, c, at.get(a0))
    else:
        tables = getattr(b, "gdn_tables", None) if p_idx == 0 else None
        if tables is not None:
            gdn_multi.block(g, li, tables, proj_dst, c.eps, b.gout[:R], b.gxs[:R], c.nk)
        else:
            for st, a0, a1 in segs:
                ls = getattr(st, "loop_state", None) if p_idx > 0 else None
                if ls is not None:
                    slot = ls.gdn_slot(p_idx, layer.index)
                    slot.proj[: a1 - a0].copy_(proj_dst[a0:a1])
                    gdn_mod.chain(
                        slot.proj[: a1 - a0],
                        slot.conv,
                        g.conv,
                        slot.rec_in,
                        g.a_log,
                        g.dt_bias,
                        g.norm,
                        c.eps,
                        a1 - a0,
                        slot.scratch,
                        slot.rec_out,
                        b.gout[a0:a1],
                        b.gxs[a0:a1],
                    )
                else:
                    cur = st.cur[li]
                    gdn_mod.chain(
                        proj_dst[a0:a1],
                        st.conv[li],
                        g.conv,
                        st.rec[cur, li],
                        g.a_log,
                        g.dt_bias,
                        g.norm,
                        c.eps,
                        a1 - a0,
                        st.scratch[li],
                        st.rec[1 - cur, li],
                        b.gout[a0:a1],
                        b.gxs[a0:a1],
                    )

    mode, branch = q4_fwd._out_proj(w, b, b.gout[:R], g.out, b.gxs[:R], R)
    if lora_bank is not None:
        apply_lora_to_out(b.gout[:R], branch, lora_bank, is_linear=True)
    return mode, branch


def _attn_block_hooked(
    layer: Any,
    w: Any,
    segs: Sequence[Any],
    b: Any,
    R: int,
    *,
    pass_idx: int,
    lora_bank: Any,
    mtp: bool,
    context: Optional[int],
) -> tuple[int, Any]:
    from tensorfold.families.qwen4_exp.cuda import attention as attn_mod
    from tensorfold.families.qwen4_exp.cuda import attn_multi, glue
    from tensorfold.families.qwen4_exp.cuda import forward as q4_fwd

    c = w.cfg
    a = layer.attn
    p_idx = int(pass_idx)

    if p_idx == 0 and lora_bank is None:
        return q4_fwd.attn_block(layer, w, segs, b, R, mtp, context)

    q4_fwd._mm(b.mixed[:R], a.proj, b.xs_mixed[:R], b.pa[:R], b)
    if lora_bank is not None:
        apply_lora_to_attn_proj(b.mixed[:R], b.pa[:R], lora_bank, cfg=c)

    scale = c.head_dim**-0.5
    sections = getattr(c, "mrope_section", (11, 11, 10))
    step = None if (b.prefill or p_idx > 0) else getattr(b, "attn_step", None)
    if step is not None:
        o = attn_multi.layer(layer, w, b, step, mtp, scale)
        glue.attn_gate(o[:R], b.pa[:R], b.gated[:R], b.xs_gated[:R], q_heads=c.heads, head_dim=c.head_dim)
        mode, branch = q4_fwd._out_proj(w, b, b.gated[:R], a.o, b.xs_gated[:R], R)
        if lora_bank is not None:
            apply_lora_to_out(b.gated[:R], branch, lora_bank, is_linear=False)
        return mode, branch

    o_last = None
    for st, a0, a1 in segs:
        ls = getattr(st, "loop_state", None) if (p_idx > 0 and not mtp) else None
        if ls is not None:
            cache, ikc, pooled, _read_only = ls.qsa_slot(p_idx, layer.index, base_state=st)
            pos, host_pos = st.pos_dev, st.pos
        else:
            cache, ikc, pooled, pos, host_pos = q4_fwd._caches(layer, st, mtp)
        bits = 0 if not cache.quantized else cache.bits
        keys = context if context is not None else host_pos + a1 - a0
        rope = st.image_positions
        length = 0 if rope is None else rope.shape[0]
        delta = st.rope_delta_dev if rope is not None or st.rope_delta else None
        glue.attn_prep(
            b.pa[a0:a1],
            pos,
            a.q_scale,
            a.k_scale,
            a.iq_scale,
            w.inv_freq,
            b.q[a0:],
            cache.k,
            cache.v,
            b.iq[a0:],
            ikc,
            c.eps,
            q_heads=c.heads,
            kv_heads=c.kv_heads,
            head_dim=c.head_dim,
            index_heads=c.index_heads,
            index_dim=c.index_dim,
            ks=cache.ks,
            vs=cache.vs,
            bits=bits,
            rope=rope,
            delta=delta,
            length=length,
            sections=sections,
        )
        if b.prefill:
            if b.attn.qsa:
                attn_mod.qsa_pool(
                    ikc,
                    pooled,
                    pos,
                    a.ik_scale,
                    w.inv_freq,
                    c.eps,
                    b.attn,
                    a1 - a0,
                    rope=rope,
                    delta=delta,
                    length=length,
                    sections=sections,
                )
            for r0 in range(a0, a1, q4_fwd.ATT_ROWS):
                n = min(q4_fwd.ATT_ROWS, a1 - r0)
                b.pos_blk.fill_(host_pos + r0 - a0)
                ends = host_pos + r0 - a0 + n
                if b.attn.qsa:
                    attn_mod.qsa_rows(b.iq[r0 : r0 + n], pooled, b.pos_blk, b.attn, n, context=ends)
                attn_mod.attention(
                    b.q[r0 : r0 + n],
                    cache.k,
                    cache.v,
                    b.pos_blk,
                    b.attn,
                    n,
                    scale,
                    out=b.attn_o[r0 : r0 + n],
                    context=ends,
                    ks=cache.ks,
                    vs=cache.vs,
                    bits=bits,
                )
            continue
        if b.attn.qsa:
            attn_mod.qsa_select(
                b.iq[a0:a1],
                ikc,
                pooled,
                pos,
                a.ik_scale,
                w.inv_freq,
                c.eps,
                b.attn,
                a1 - a0,
                context=keys,
                rope=rope,
                delta=delta,
                length=length,
                sections=sections,
            )
        o_last = attn_mod.attention(
            b.q[a0:a1],
            cache.k,
            cache.v,
            pos,
            b.attn,
            a1 - a0,
            scale,
            context=keys,
            ks=cache.ks,
            vs=cache.vs,
            bits=bits,
        )
        if len(segs) > 1:
            b.attn_o[a0:a1].copy_(o_last[: a1 - a0])

    o = b.attn_o if (b.prefill or len(segs) > 1) else o_last
    glue.attn_gate(o[:R], b.pa[:R], b.gated[:R], b.xs_gated[:R], q_heads=c.heads, head_dim=c.head_dim)
    mode, branch = q4_fwd._out_proj(w, b, b.gated[:R], a.o, b.xs_gated[:R], R)
    if lora_bank is not None:
        apply_lora_to_out(b.gated[:R], branch, lora_bank, is_linear=False)
    return mode, branch


def _moe_block_hooked(
    layer: Any,
    w: Any,
    b: Any,
    R: int,
    *,
    top_k: int,
    lora_bank: Any,
) -> tuple[Any, ...]:
    from tensorfold.cuda import moe as moe_mod
    from tensorfold.families.qwen4_exp.cuda import forward as q4_fwd

    c = w.cfg
    m = layer.moe
    eff_k = int(top_k)

    if lora_bank is None and eff_k == int(c.top_k):
        return q4_fwd.moe_block(layer, w, b, R)

    if w.x3 is not None:
        from tensorfold.cuda.exl3.experts import routed
        from tensorfold.families.qwen4_exp.cuda.exl3_pack import MOE_WINDOW

        buf = b.moe
        moe_mod.router(b.mixed[:R], m.router, buf.logits[:R])
        if lora_bank is not None:
            apply_lora_to_moe_router(b.mixed[:R], buf.logits[:R], lora_bank, num_experts=c.experts)
        if eff_k < int(c.top_k):
            select_reduced_topk_rows(
                buf.logits[:R], buf.pick[:R], buf.wts[:R], top_k=eff_k, num_experts=c.experts
            )
        else:
            moe_mod.select_rows(buf.logits[:R], buf, c.top_k, c.experts)

        if not b.prefill and R <= MOE_WINDOW:
            y = routed(b.mixed[:R], buf.pick[:R], None, m.experts, w.x3.moe, None, R).view(R, buf.slots, -1)
        else:
            for r0 in range(0, R, MOE_WINDOW):
                n = min(MOE_WINDOW, R - r0)
                dst = buf.y[r0 : r0 + n]
                y_win = routed(
                    b.mixed[r0 : r0 + n],
                    buf.pick[r0 : r0 + n],
                    None,
                    m.experts,
                    w.x3.moe,
                    None,
                    n,
                    y_out=dst.view(n * buf.slots, -1),
                )
                if y_win.data_ptr() != dst.data_ptr():
                    dst.copy_(y_win.view(n, buf.slots, -1))
            y = buf.y[:R]

        if lora_bank is not None:
            delta = compute_shared_expert_lora_delta(b.mixed[:R], lora_bank, out_dtype=y.dtype)
            if delta is not None:
                shared_slot = eff_k
                y[:, shared_slot].add_(delta)
        return 2, y, buf.wts[:R]

    # Non-EXL3 fallback path: delegate to stock MoE and attach optional shared-expert delta
    mode, y, wts = q4_fwd.moe_block(layer, w, b, R)
    if mode == 2 and lora_bank is not None:
        delta = compute_shared_expert_lora_delta(b.mixed[:R], lora_bank, out_dtype=y.dtype)
        if delta is not None:
            y[:, int(c.top_k)].add_(delta)
    return mode, y, wts


def tensorfold_layer_forward(
    layer: Any,
    w: Any,
    segs: Sequence[Any],
    b: Any,
    R: int,
    pending: Any,
    *,
    pass_idx: int = 0,
    top_k: Optional[int] = None,
    lora_bank: Any = None,
    context: Optional[int] = None,
    cuts: Sequence[Any] = (),
    mtp: bool = False,
) -> Any:
    """Layer forward callback for ``EngineLayerHooks`` with zero-overhead T=1 stock bypass."""
    from tensorfold.families.qwen4_exp.cuda import forward as q4_fwd

    c = w.cfg
    eff_k = int(c.top_k) if top_k is None else int(top_k)
    p_idx = int(pass_idx)

    # Zero-overhead stock bypass (exact max_abs == 0.0)
    if p_idx == 0 and lora_bank is None and eff_k == int(c.top_k):
        return q4_fwd.layer_forward(layer, w, segs, b, R, pending, mtp=mtp, context=context, cuts=cuts)

    h = b.h
    if p_idx == 0 and layer.ple is not None:
        if pending is not None:
            q4_fwd._writeback(h, b, R, c, pending)
            pending = None
        q4_fwd.ple_block(layer, w, segs, b, R)

    if pending is None:
        q4_fwd.hc_block(layer.attn_hc, b, R, c.eps, c.streams, c.low, 0, None, b.inj_a, h)
    else:
        mode, a, wts, inj = pending
        if mode == 2:
            q4_fwd.hc_block(layer.attn_hc, b, R, c.eps, c.streams, c.low, 2, inj[:R], b.inj_a, h, y=a, wts=wts)
        else:
            q4_fwd.hc_block(layer.attn_hc, b, R, c.eps, c.streams, c.low, mode, inj[:R], b.inj_a, h, branch=a)

    if layer.linear:
        mode, branch = _gdn_block_hooked(layer, w, segs, b, R, pass_idx=p_idx, lora_bank=lora_bank, cuts=cuts)
    else:
        mode, branch = _attn_block_hooked(
            layer, w, segs, b, R, pass_idx=p_idx, lora_bank=lora_bank, mtp=mtp, context=context
        )

    q4_fwd.hc_block(layer.mlp_hc, b, R, c.eps, c.streams, c.low, mode, b.inj_a[:R], b.inj_m, h, branch=branch)
    moe_mode, a, wts = _moe_block_hooked(layer, w, b, R, top_k=eff_k, lora_bank=lora_bank)
    return (moe_mode, a, wts, b.inj_m)


def build_tensorfold_hooks() -> RegisteredEngineHooks:
    """Construct ``RegisteredEngineHooks`` bound to TensorFold's CUDA engine callbacks."""
    return RegisteredEngineHooks(
        kv_factory=tensorfold_kv_factory,
        gdn_replay=tensorfold_gdn_replay,
        embed=tensorfold_embed,
        layer_forward=tensorfold_layer_forward,
        writeback=tensorfold_writeback,
        finish=tensorfold_finish,
    )


def register_tensorfold_hooks(*, force: bool = False) -> RegisteredEngineHooks:
    """Register TensorFold callbacks with ``backends.sparkfold_hook`` (idempotent unless ``force=True``)."""
    global _REGISTERED_BRIDGE
    current = get_engine_hooks()
    if not force and _REGISTERED_BRIDGE is not None and current is _REGISTERED_BRIDGE:
        return _REGISTERED_BRIDGE
    hooks = build_tensorfold_hooks()
    register_engine_hooks(hooks)
    _REGISTERED_BRIDGE = hooks
    return hooks


def is_tensorfold_hooks_registered() -> bool:
    """Return True if the TensorFold bridge hooks are currently active in ``backends.sparkfold_hook``."""
    return _REGISTERED_BRIDGE is not None and get_engine_hooks() is _REGISTERED_BRIDGE


def unregister_tensorfold_hooks() -> None:
    """Clear TensorFold bridge hooks if they are the currently registered engine hooks."""
    global _REGISTERED_BRIDGE
    if _REGISTERED_BRIDGE is not None and get_engine_hooks() is _REGISTERED_BRIDGE:
        clear_engine_hooks()
    _REGISTERED_BRIDGE = None


__all__ = [
    "build_tensorfold_hooks",
    "is_tensorfold_hooks_registered",
    "register_tensorfold_hooks",
    "tensorfold_embed",
    "tensorfold_finish",
    "tensorfold_gdn_replay",
    "tensorfold_kv_factory",
    "tensorfold_layer_forward",
    "tensorfold_writeback",
    "unregister_tensorfold_hooks",
]
