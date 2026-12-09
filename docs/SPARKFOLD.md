# SparkFold Architecture

SparkFold (`sparkfold` / `flash_loop`) is a model-agnostic, Apache-2.0 library for retrofitting test-time recurrent depth onto frozen decoder-only transformers and hybrid linear/full-attention MoE models, paired with zero-dispatch prefolded sidecars, runtime safety/verification guards, C++20 header-only inference primitives, and Blackwell (`SM120` / `SM121`) CUDA kernels.

## 1. Core Recurrent-Depth Retrofit (`flash_loop/adapter.py`, `flash_loop/config.py`)

Given an $L$-layer transformer partitioned into:
- **Prelude** layers $[0, c_s)$ (executed once per token, establishing anchor state $a = h_{c_s - 1}$),
- **Core** layers $[c_s, c_e)$ (looped $T \ge 1$ passes during reasoning spans),
- **Coda** layers $[c_e, L)$ (executed once after final core pass),

SparkFold supports both single-stream transformers (`hc_count = 1`) and multi-stream Hyper-Connection residual networks (`hc_count = 4`) via `ArchProfile.from_hf_config(...)` / `ArchProfile.from_config_json(...)`.

### Exact $T=1$ & Step-0 Invariance

At the start of extra pass $p \ge 1$, `HCWorkspaceEntry` combines prelude anchor $a$ and previous core output $s = h^{(p-1)}$ via per-stream `GroupedRMSNorm` (reducing to standard `RMSNorm` at `hc_count = 1`), RMS-matched carry $\hat{s} = s \cdot (\mathrm{rms}(a) / \mathrm{rms}(s))$, and a low-rank projection:

$$h_{\text{in}}^{(p)} = a + \tanh(g_{s,p}) \odot (\hat{s} - a) + g_{m,p} \odot \left(([\mathrm{GRMS}_s(s),\ \mathrm{GRMS}_a(a)] W_A^\top) W_B^\top\right).$$

Between core layers, `HCCrossPassMixer` injects residual updates gated by pass-conditioned scalars, while `PassConditionedLoRA` / `LayerLoRABank` provide pass-indexed low-rank deltas (including linear-bypass shared-expert LoRA). Initializing gates $g_{s,p} = g_{m,p} = 0$ and LoRA $B = 0$ guarantees exact bit-identity (`max_abs == 0`) at $T = 1$, outside reasoning spans, and at step 0 for any $T \ge 2$.

### `R1` Execution Contract (`shared_prefix + think_only`)

- **Prefill stays at $T=1$:** Zero TTFT multiplication on long prompts.
- **Read-only prefix KV on extra passes:** Passes $p \ge 1$ read Pass-0's committed full-attention KV cache read-only (`read_only_kv_guard`) instead of duplicating KV memory across $T$ passes.
- **Isolated linear-attention state:** Hybrid linear-attention (GDN) layers keep per-pass recurrent scratch slots (`LoopGDNScratch`) seeded on reasoning-span entry.
- **Optional EchoLock early exit & outlier-guarded LoopCD:** `flash_loop/guards.py` provides cosine/delta early-exit checks (`check_early_exit`), Riccati damping (`riccati_damp_step`), and FP32 outlier-guarded hidden-state contrastive blending (`outlier_guarded_loopcd_hidden`).

## 2. Zero-Dispatch Prefolded Sidecars (`flash_loop/prefold_export.py`)

`prefold_adapter` and `export_prefolded_sidecar` fold pass-index embeddings, scalar gates, and `alpha / rank` scaling into static BF16/FP32 tensors (`flash_loop_prefold_v2`) in contiguous kernel layout (`layout="kernel"`, `[r, in]` / `[out, r]`). At decode time, runtimes index directly into prefolded pass banks (`PrefoldedSidecar`) with zero dynamic Python dispatch, zero runtime transposes, and full CUDA-graph compatibility.

## 3. Engine-Agnostic Backend Layer (`backends/`)

- **`backends/sparkfold_hook.py`:** Defines the inverted `EngineLayerHooks` / `RegisteredEngineHooks` protocol (`register_engine_hooks`, `get_engine_hooks`, `clear_engine_hooks`), `SparkFoldLoopRuntime`, `LoopPassState`, `LoopKernelScratch`, `ThinkSpanTracker`, `SparkFoldThinkGuardHook`, and `capture_looped_conditional_graph` — decoupling loop execution from concrete inference engine internals.
- **`backends/hf_loop_hook.py`:** Clean-room PyTorch/HuggingFace decoder hook (`HFLoopRuntime`, `discover_decoder_layers`) supporting `hc_count = 1` models (including nested multimodal `language_model.model.layers`), composing directly with `kv_fp8`, `lpc_cache`, and `spec_draft`.
- **`backends/qsa_draft_attn.py`:** Penultimate full-attention guide-layer selection (`resolve_guide_layer`) and CUDA-graph-safe sparse-key stashing (`QSAGuideState`) for long-context speculative draft attention.

## 4. Runtime Guards, Verification & Prefix/KV Primitives

| Component | Python Module | C++20 Header-Only Twin | Purpose |
|---|---|---|---|
| **ThinkGuard** | `flash_loop/guards.py` | `include/flash_loop/think_guard.hpp` | Delimiter-agnostic reasoning budget, grace-window boundary closing, and repetition guard (zero per-token heap allocations in C++20) |
| **CERT-LOOP** | `flash_loop/cert_loop.py` | `include/flash_loop/cert_loop.hpp` | Fail-closed structural/tool-schema/AST span verification + Anti-DoS escalation circuit breaker |
| **LPC Store** | `flash_loop/lpc_cache.py` | `include/flash_loop/lpc_store.hpp` | Two-tier RAM + 4 KiB-aligned NVMe persistent prefix cache (`FLPC0001`/`FLPC0002` wire-identical between Python & C++20) with `POSIX_FADV_DONTNEED` cold-eviction helpers |
| **FP8 KV Cache** | `flash_loop/kv_fp8.py` | — | Unrotated OCP `FP8-E4M3FN` per-32 group KV quantization and attention KL measurement |
| **Speculative Drafting** | `flash_loop/spec_draft.py` | — | Adaptive `k=2..4` confidence-gated suffix copy-drafter (`AdaptiveSuffixDrafter`) and multi-layer residual bridges (`DFlashRuntime`) |
| **WY Parallel Scan** | `flash_loop/wy_scan.py` | — | Chunkwise WY representation for gated delta-rule linear attention |

## 5. Blackwell SM120 / SM121 CUDA Kernels (`kernels/`)

All CUDA extensions compile lazily into an isolated extensions directory (`build/torch-ext-loop`) with exact PyTorch fallbacks on CPU or when disabled (`TF_LOOP_DISABLE_SM121_KERNELS=1`):
- `sm121_hc_loop_mix.{cu,cpp}`: Fused `GroupedRMSNorm`, `HCWorkspaceEntry`, `HCCrossPassMixer`, LoopCD hidden blend, and EchoLock CUDA conditional-graph triggers.
- `sm121_batched_lora.{cu,cpp}`: Fused pass-conditioned batched low-rank residual additions.
- `sm121_exl3_prefill_ws.{cu,cpp}` (`kernels/prefill_ws.py`, `kernels/exl3_ref.py`): Warp-specialized EXL3 trellis prefill GEMM (BF16 MMA and SM120a/SM121a hardware MXFP8 MMA, plus `BM=16` grouped MoE tiles).

## 6. Local Quantized-Space Training (`training/`)

`training/` provides self-contained utilities for local recurrent-depth adapter training:
- `losses.py`: Reasoning-span masking, anchor KL, think-stop KL, and router-margin losses.
- `fnq_heal_runner.py` & `capture_prelude_shard.py`: Frozen prelude activation caching (`PreludeCacheShard`) and resident EXL3 quantized-space backpropagation.
- `train_sft_gb10.py`, `continual_merge_gb10.py`, `train_rlvr_gspo_gb10.py`: SFT, continual merge (`r1-unloop`), and GSPO RLVR trainers with CPU synthetic smoke modes.
- `capture_loop_streams.py` & `train_mtp_overlap_5090.py`: Looped stream capture and 4-step overlap-loss speculative draft-head calibration.
