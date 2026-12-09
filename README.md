# Sparky + SparkFold

**One-command turnkey Blackwell CUDA LLM server + model-agnostic recurrent-depth looping toolkit (`0.7.0+sparky.1`, Apache-2.0).**

- **Sparky Engine:** CUDA-only fork of [TensorFold](https://github.com/ashhart/TensorFold) tuned for **1× NVIDIA DGX Spark (GB10, `sm_121`, 128 GB unified memory)** and **RTX 5090 (`sm_120`)**. Serves **Qwen3.8-Flash-Next** from full-quality **EXL3 4.05 bpw** checkpoints at `262K × 8` with `--vision`, bit-exact speculative decoding, and multi-stream CUDA graphs — with 100% backwards compatibility for `tensorfold serve ...`.
- **SparkFold Toolkit (Built-In):** Model-agnostic recurrent-depth looping adapters (`FlashLoopAdapter`), zero-dispatch BF16 prefolded sidecars (`sparkfold prefold` / `inspect`), inverted `EngineLayerHooks` + HuggingFace hook (`hf_loop_hook`), `ThinkGuard` reasoning budget/repetition guard, `CERT-LOOP` fail-closed verifier, two-tier RAM+NVMe `LPC` prefix store, standalone Blackwell SM120/SM121 CUDA kernels (`kernels/`), and standalone C++20 header-only primitives (`include/flash_loop/*.hpp`).

## 30-Second Turnkey Quickstart

Run inside NVIDIA's PyTorch container (CUDA 13, PyTorch, Triton, and the extension compiler come from it — nothing in this package replaces them):

```bash
pip install "git+https://github.com/SpedDotCom/Sparky.git"
sparky doctor
sparky serve /path/to/Qwen3.8-Flash-Next-exl3-4.05bpw
```

Optional extras and zero-download verification:

```bash
# Optional: vision support (Qwen3.5/3.8 dense & Flash Next --vision)
pip install "tensorfold[vision] @ git+https://github.com/SpedDotCom/Sparky.git"

# Preview resolved GPU preset env vars and exact tensorfold serve command (no GPU needed)
sparky serve /path/to/Qwen3.8-Flash-Next-exl3-4.05bpw --preset gb10 --dry-run

# Zero-download CPU PyTorch end-to-end SparkFold demo (adapter, prefold, hooks, ThinkGuard, CERT-LOOP)
sparky quickstart
```

Both `sparky` and `sparkfold` expose the unified turnkey CLI, and `tensorfold` remains available identically for every existing script and runbook.

---

## Turnkey CLI & GPU Presets (`sparky` / `sparkfold`)

`sparky serve` auto-detects your GPU (`--preset auto`) and applies verified environment and serving defaults **without ever overwriting any environment variable or CLI flag you explicitly set**. Every `tensorfold serve` flag (`--host`, `--port`, `--vision`, `--parallel`, `--context`, `--decode-share`, `--kv-dtype`, `--temperature`, etc.) passes straight through, as do `pull`, `models`, `info`, and `update`.

| Preset | Auto-selected on | Resolved defaults (never overwrites user env or flags) |
| --- | --- | --- |
| `--preset auto` | Default | Selects `gb10` on `sm_121` (DGX Spark GB10), `rtx5090` on `sm_120` (RTX 5090), else `stock` |
| `--preset gb10` / `gb10-262k` | DGX Spark GB10 (`sm_121`, 128 GB unified) | Verified `v0.6.5-sparky.1` env (`TF_NGRAM_LOCK=27`, `TF_NGRAM_FIRST=1`, `TF_PIN_BASE=1`, `TF_PIN_REWARM=1`, `TF_WARM_STALE_DAYS=3`, `TF_SOLO_ROWS=65536`, `TF_KEEP=16`, `TF_FIRST_PASS=1024`, `TF_PASS_MIN=1024`, `TF_WARM_REPLAY=4`, `TF_JOINT_PRICE=1`, `TENSORFOLD_PREFILL_ROWS=4096`, `TF_EXL3_MOE_WINDOW=4096`, `TF_EXL3_HC_FP8=1`) + `--parallel 8 --decode-share 0.25 --context 262144` |
| `--preset rtx5090` | RTX 5090 (`sm_120`, 32 GB discrete) | `TF_KEEP=16` + `--parallel 1 --context 65536` |
| `--preset stock` | Any GPU | Unmodified TensorFold defaults (sets nothing) |

### Key Commands

```bash
# Environment, GPU, package, toolchain, and C++20 header diagnostics
sparky doctor

# Serve on DGX Spark GB10 with --vision (equivalent to the full 14-env-var launch)
sparky serve /path/to/Qwen3.8-Flash-Next-exl3-4.05bpw --preset gb10 --vision

# Opt-in SparkFold runtime overlays (zero-overhead stock T=1 bypass when omitted)
sparky serve /path/to/model \
  --loop-adapter /path/to/sidecar_t2.safetensors --loop-passes 2 \
  --think-guard --think-budget 8192 --cert-loop --lpc-dir /var/cache/lpc

# Fold an unfused adapter checkpoint into a zero-dispatch BF16 kernel-layout sidecar
sparkfold prefold adapter.safetensors -o sidecar_t2.safetensors --passes 2 --dtype bf16
sparkfold inspect sidecar_t2.safetensors

# Forwarded TensorFold model management commands
sparky models
sparky info /path/to/model
sparky pull TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP
sparky update --check
```

---

## SparkFold Toolkit (Built-In)

SparkFold ships inside the same wheel (`sparkfold`, `flash_loop`, `backends`, `kernels`, plus C++20 headers in `include/flash_loop/` and offline training scripts in `training/`). See [docs/SPARKFOLD.md](docs/SPARKFOLD.md) for mathematical formulations and subsystem contracts.

- **Recurrent-Depth Loop Adapters (`flash_loop.adapter`, `flash_loop.config`):** Config-driven `ArchProfile` supporting standard single-stream transformers (`hc_count=1`) and multi-stream Hyper-Connection hybrid MoE models (`hc_count=4`), with exact `T=1` and step-0 bit-identity (`max_abs == 0.0`) and `R1` (`shared_prefix + think_only`) execution.
- **Zero-Dispatch BF16 Prefolded Sidecars (`flash_loop.prefold_export`):** Folds pass embeddings, gates, and LoRA scaling into contiguous kernel-layout `flash_loop_prefold_v2` `.safetensors` sidecars (`sparkfold prefold` / `sparkfold inspect`) for zero-transpose, CUDA-graph-safe decode.
- **Engine-Agnostic Runtime Hooks (`backends.sparkfold_hook`, `backends.hf_loop_hook`, `backends.qsa_draft_attn`, `tensorfold.sparkfold_bridge`):** Inverted `EngineLayerHooks` protocol decoupling loop execution from concrete inference engines, paired with a zero-overhead `tensorfold.sparkfold_bridge.register_tensorfold_hooks()` integration and a clean-room PyTorch/HuggingFace hook (`HFLoopRuntime`).
- **Runtime Guards, Verification & Memory Primitives (`flash_loop` + `include/flash_loop/*.hpp`):**
  - **ThinkGuard** (`flash_loop.guards` + `think_guard.hpp`): Delimiter-agnostic reasoning budget, grace-window boundary closing, progressive soft-landing bias, and repetition protection.
  - **CERT-LOOP** (`flash_loop.cert_loop` + `cert_loop.hpp`): Fail-closed structural, tool-schema, and Python AST span verification with Anti-DoS escalation circuit breakers.
  - **LPC Store** (`flash_loop.lpc_cache` + `lpc_store.hpp`): Wire-identical Python/C++20 two-tier RAM + 4 KiB-aligned NVMe persistent prefix cache (`FLPC0001`/`FLPC0002`).
  - **Unrotated FP8-E4M3FN KV (`flash_loop.kv_fp8`)**, **Adaptive Suffix / DFlash Speculative Drafting (`flash_loop.spec_draft`)**, and **Chunkwise WY Gated Delta Scan (`flash_loop.wy_scan`)**.
- **Blackwell SM120 / SM121 CUDA Kernels (`kernels/`):** Standalone `.cu` / `.cpp` extensions (`sm121_hc_loop_mix`, `sm121_batched_lora`, `sm121_exl3_prefill_ws`) with lazy JIT compilation (PDL strictly OFF, IEEE div/sqrt preserved) and exact PyTorch CPU fallbacks.
- **Standalone C++20 Headers (`include/flash_loop/`):** Zero external JSON or CUDA dependencies — installed alongside the wheel into `<prefix>/include/flash_loop/` (discoverable via `sparkfold.find_cpp_headers_dir()`):

```bash
g++ -std=c++20 -fsyntax-only -Wall -Wextra -Iinclude \
    -x c++-header include/flash_loop/think_guard.hpp \
                  include/flash_loop/cert_loop.hpp \
                  include/flash_loop/lpc_store.hpp
```

Minimal Python API example:

```python
import torch
import sparkfold as sf

arch = sf.ArchProfile.from_preset("generic")
cfg = sf.LoopConfig.from_arch_profile(arch, core_start=2, core_end=6, num_passes=3)
adapter = sf.FlashLoopAdapter(cfg).eval()

# Fold into a zero-dispatch BF16 kernel-layout sidecar
sidecar = sf.prefold_adapter(adapter, num_passes=3, dtype=torch.bfloat16)

# Or wire directly into TensorFold's Flash Next CUDA engine (exact T=1 bypass when disabled)
from tensorfold.sparkfold_bridge import register_tensorfold_hooks
register_tensorfold_hooks()
```

---

## Why Sparky Exists

Upstream TensorFold froze its Python engine at `0.6.5` and moved new work to a Zig engine
([#286](https://github.com/ashhart/TensorFold/issues/286)). Sparky keeps the CUDA Python engine maintained and
tuned for single-box DGX Spark EXL3 serving: it layers the GB10 optimizations below plus the SparkFold toolkit on top
of `0.6.5` and drops the Apple Silicon / MLX / Metal parts.

Credit to **ashhart** and the **TensorFold contributors** for the upstream engine, kernels, exactness contract, and test
suite that Sparky builds on.

Manual `tensorfold serve` launch (100% backwards-compatible; identical to `sparky serve --preset gb10 --vision`):

```bash
TF_NGRAM_LOCK=27 \
TF_NGRAM_FIRST=1 \
TF_PIN_BASE=1 \
TF_PIN_REWARM=1 \
TF_WARM_STALE_DAYS=3 \
TF_SOLO_ROWS=65536 \
TF_KEEP=16 \
TF_FIRST_PASS=1024 \
TF_PASS_MIN=1024 \
TF_WARM_REPLAY=4 \
TF_JOINT_PRICE=1 \
TENSORFOLD_PREFILL_ROWS=4096 \
TF_EXL3_MOE_WINDOW=4096 \
tensorfold serve /path/to/Qwen3.8-Flash-Next-exl3-4.05bpw \
  --parallel 8 --decode-share 0.25 --context 262144 --vision
```

The API, flags and recipes are upstream's, less the Apple Silicon parts: see the [runbook](RUNBOOK.md), the
[API reference](docs/api.md), the [SparkFold architecture guide](docs/SPARKFOLD.md), and the
[recipe book](docs/recipes/README.md).

## Receipts (1× DGX Spark GB10, 128 GB Unified)

All Sparky numbers below come from **1× NVIDIA DGX Spark (GB10)** serving **turboderp's Qwen3.8-Flash-Next EXL3
4.05 bpw** (`4.05bpw_h6_ng6`, all 10/10 experts, KL `0.0060` vs BF16) with `--parallel 8 --decode-share 0.25 --context
262144 --vision`, `TF_EXL3_HC_FP8=1`, and a trained MTP draft head for 4.05 (see disclosure below).

### Gate & Serving Receipts (`v0.6.5-sparky.1`)

| Check | Result |
| --- | --- |
| **Exactness** | Drafted == serial on every gate run. Each stream under `--parallel` equals its solo reply at c2/c4/c8, and the lone stream equals the single-stream reference (`16/16` / `12/12`). |
| **Single-stream decode (`x1`)** | **74.4–80.0 tok/s** (6K code) · **57.4–63.4 tok/s** (prose / mixed) · **85.2–91.3 tok/s** (6K reasoning) · **110.3 tok/s** (JSON) |
| **Concurrent decode (barrier gate, diverse prompts)** | `c2`: **82.8–84.9** · `c4`: **107.4–111.6** · `c8`: **144.3–157.4** aggregate tok/s |
| **Concurrent decode (saturated continuous load)** | `c2`: **130.0** · `c4`: **176.4** (mixed) · `c8`: **217.8** (mixed) / **280.5** (JSON) / **142.8** (prose) aggregate tok/s |
| **Cold prefill / TTFT** | 6K: **2.90–3.19 s** (~1,800 tok/s) · 24K: **12.0–14.2 s** · 64K: **31.3 s** (~2,090 tok/s) · 128K: **67.2–70.2 s** (~1,900 tok/s) |
| **Warm & pinned-base TTFT** | Warm follow-up after 24K turn: **0.25–0.35 s** · Fresh session after restart (`TF_PIN_BASE`): **8.66 s → 1.69 s** (exact) |
| **Long-context & stall isolation** | 128K needle recall **3/3** (`>= 12 GiB` `MemAvailable` floor); 24K arrival beside 2 decoding streams holds max decode gap **0.81–1.01 s** |
| **Vision** | `--vision` validated live on `262K × 8` within the end-to-end noise floor |
| **Not run** | `c=16` (this build serves 8 seats), `TP=2` |

**Against a public DGX Spark board** (aggregate tok/s, thinking off, one full answer at c=1 and kept-busy streams at
c>=2; the other columns are [My LLM Box](https://myllmbox.com)'s own published runs on one DGX Spark):

| Prompt, streams | Sparky (EXL3 4.05, all 10 experts, exact) | mbx v5.2 (INT4 A5B: 5 of 10 experts) | mbx v5.1 (NVFP4 hybrid, all experts) | TensorFold 0.6.1 stock (their run) |
| --- | --- | --- | --- | --- |
| mixed c=1 | **69.4** | 64.7 | 55.6 | 58.6 |
| JSON c=1 | **110.3** | 85.0 | 72.2 | 81.4 |
| prose c=1 | **56.1** | 49.8 | 43.8 | 49.3 |
| mixed c=2 | **130.0** | 111.0 | 84.6 | 85.7 |
| mixed c=4 | **176.4** | 145.5 | 119.7 | 116.0 |
| mixed c=8 | 217.8 | **225.1** | 192.1 | 165.9 |
| JSON c=8 | 280.5 | **282.3** | 228.6 | 195.9 |
| prose c=8 | 142.8 | **187.4** | 152.1 | 133.0 |
| c=16 | not run (8 seats) | 338.8 (mixed) | 282.7 | 230.2 |

How to read it: their prompts ship inside their image and are not public, so ours are equivalents of the same three
kinds (code with explanation, a JSON array, a 7,000-word story), at temperature 0.7, top-p 0.8, top-k 20. Our c>=2 cells
ran 120 s rather than their 300 s, one run per cell. Their v5.2 runs half the experts per token, a different and
cheaper model. We lead at 1, 2 and 4 streams, are even at 8 on mixed and JSON, and trail on long prose at 8 streams
(-24%). They scale to 16 seats; this build serves 8.

**Against other single-Spark engines for Qwen3.8-Flash-Next (updated Dec 2026).** Sparky numbers are from the
`v0.6.5-sparky.1` gates (all 10 experts, exact decoding, `--parallel 8 --context 262144 --vision`).
Every other row is that project's own published GB10 figure, linked, except veloGB10, which was measured side by side on
the same EXL3 4.05 pack. Prompt fixtures, reply lengths and sampling differ across projects, so read rows as bands.

| Engine, checkpoint | Experts | Decode, 1 stream (tok/s) | Concurrent `c4` / `c8` (agg tok/s) | Cold Prefill (tok/s) | Vision |
| --- | :---: | --- | --- | --- | :---: |
| **Sparky `v0.6.5-sparky.1`**, EXL3 4.05 bpw | **10 of 10** | **74.4–80.0** code · **57.4–63.4** chat/prose *(85–91 reasoning)* | `c4`: **107–112** (gate) / **176.4** (sat.) · `c8`: **144–157** / **217.8** | ~1,800–2,090 (6K: 2.9–3.2 s; 64K: 31.3 s; 128K: 67–70 s) | **yes** |
| [jayleaton/qwen-flash-abliterated-tensorfold](https://github.com/jayleaton/qwen-flash-abliterated-tensorfold) (`moe-fp4`, Zig, abliterated NVFP4) | 10 of 10 | 55.8 code · 41.1 chat | `c4`: 164.3 code / 130.8 chat *(identical greedy copies)* | **3,105–3,280** (8K–32K) *(~2,000 on `agent`)* | no |
| [veloGB10](https://github.com/sf-stav/veloGB10) v0.7.2, same EXL3 4.05 pack (side-by-side) | 10 of 10 | 47.2 | `c8`: 89.8 | ~1,600 (6K: 3.4–3.6 s) | - |
| TensorFold Zig EXL3 ([kinetick-labs](https://github.com/kinetick-labs/TensorFold), `perf/zig-exl3-draft-telemetry`) | 10 of 10 | 50.4 code · 42.7 chat | not published (2 streams) | 770–780 (14.4K) | no |
| NVFP4 on TensorFold ([tournierjc](https://github.com/tournierjc/TensorFold-Single-DGX-Spark)) | 10 of 10 | 54.6 code · 27.2 prose | not published | 1,181 (2.3K), ~1,680 (20K) | yes |
| TensorFold Zig INT4-AutoRound ([MiaAI-Lab](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold)) | **5 of 10** | 64.4 | `c8`: **200.9** | ~2,400–2,640 (4K–128K) | yes |
| vLLM ([My LLM Box](https://myllmbox.com) v5.2, board above) | **5 of 10** | 64.7 (mixed) | `c4`: 145.5 · `c8`: **225.1** (mixed) | not published | - |

How to read it:
- **Decode & fidelity:** At full quality (all 10/10 experts, un-abliterated EXL3 4.05 bpw with `KL = 0.0060` vs BF16,
  exact decoding), Sparky leads every published single-Spark Flash Next setup on single-stream decode — **+33% to
  +50%** ahead of Zig NVFP4 (`74–80` vs `55.8` code; `57–63` vs `41.1` chat) and >25% ahead of `veloGB10` on the exact
  same pack.
- **Cold prefill:** Native SM121 FP4×FP4 tensor-core stacks (like `jayleaton`'s `moe-fp4` profile) are **~1.55×–1.75×
  faster on cold uncached prefill** (`3,105–3,280` vs `~1,800–2,090` tok/s) because EXL3 4.05 dequantizes to BF16
  during prompt passes. On interactive multi-turn agent/coding workloads where 70%+ of wall time is decode and prefix
  caching hits frequently, Sparky's decode lead dominates end-to-end wall time; on cold first-turn prompt-heavy
  workloads where NVFP4 + abliteration trade-offs are acceptable, FP4 prefill wins.
- **Half-expert setups:** MiaAI-Lab and My LLM Box v5.2 run 5 of 10 experts per token (roughly half the expert compute
  with an accuracy drop; MiaAI-Lab also defaults to FP8 KV cache).
- Not compared here: two-Spark setups, `c=16` (this build serves 8 seats), and engines without published single-Spark
  Flash Next numbers.

**Settings disclosure** (on top of the launch flags above): `TF_EXL3_HC_FP8=1`, a measured `TF_VERIFY_MS`/`TF_DRAFT_MS`
table, and a trained MTP draft head (`TF_MTP_HEAD`). Two of these matter for reproducing the exact tables:
- `TF_EXL3_HC_FP8=1` reads the hyper-connection faces from MXFP8 copies. It changes output bits (passed fast-KL against
  the default); `drafted == serial` still holds with it on. Leave it unset (or `--preset stock`) for upstream's arithmetic.
- The trained draft head is not shipped. Without `TF_MTP_HEAD`, the engine drafts with the checkpoint's own MTP head,
  which is exact too but accepts fewer drafts, so expect lower decode numbers than the tables above.

## What this fork adds

Every item is exact (replies equal serial decoding) unless marked. Knobs are environment variables; most default on.

- **Kept prompt states per slot** (`TF_KEEP`, default 16): a resumed conversation continues from its own kept end,
  and each slot keeps its own lone-stream CUDA graphs, so a returning chat never pays a recapture.
- **System-block checkpoint & pinned family** (`TF_SYS_CHECKPOINT`, `TF_PIN_BASE`, `TF_PIN_REWARM`,
  `TF_WARM_STALE_DAYS`): checkpoints shared system prompts in 2048-row pieces (13K block TTFT `18.7 s → 1.58 s`),
  clusters recorded warm-start system blocks sharing a long common head (`>= 4096` tokens) so the checkpoint lands
  inside the shared prefix, frees the base slot last under memory pressure, automatically re-warms an evicted base
  while idle (yielding to incoming requests between passes; fresh session after restart `8.66 s → 1.69 s`), and ages
  out stale tool lists after `TF_WARM_STALE_DAYS` (default 3).
- **Warm starts** (`TF_WARM_STARTS`, `TF_WARM_REPLAY`): kept system blocks are recorded (file mode `0600`) and
  prefilled again after a restart before serving (startup replays do not count as real uses).
- **N-gram table pin, read-ahead & parallel direct reads** (`TF_NGRAM_LOCK=<GiB>`, `TF_NGRAM_FIRST`, `TF_NGRAM_AHEAD`,
  `TF_DECODE_AHEAD`, `TF_READ_DEPTH`): pins a fixed budget of Flash Next's host n-gram table in whole runs, re-pins
  when stream caches shrink, issues bulk first-pass `MADV_WILLNEED` at admission (`TF_NGRAM_FIRST`, default on),
  reads ahead for prompt and decode passes (cold 24K TTFT -55%; cold-table decode lone +10%, c8 +7%), and keeps
  `TF_READ_DEPTH` (default 4) 64 MiB `O_DIRECT` pieces in flight during weight loading (`#458`).
- **Cancel-in-prefill** (`#291`): stops prefilling a prompt at the next chunk/pass boundary as soon as its client
  disconnects (50 ms poll) and skips already-gone queued requests without perturbing surviving streams.
- **Batched stage gather** (`TF_STAGE_BATCH`, default on): one n-gram gather per layer for every window in a round.
- **Joint draft pricing** (`TF_JOINT_PRICE`): `--parallel` rounds choose every stream's draft depth together from a
  measured verify-cost table, instead of each stream alone.
- **Expected-time draft stop** (`TF_DRAFT_COST`, `TF_VERIFY_MS`, `TF_DRAFT_MS`): a chain stops drafting when another
  draft no longer pays for its verify time.
- **Trained MTP draft heads** (`TF_MTP_HEAD`, `TF_MTP_HEAD_LONG`, `TF_HEAD_SWITCH_ROWS`, `TF_DRAFT_VOCAB`): load a
  retrained draft head and a draft vocabulary; `tools/draft_head` holds the offline training pipeline. No head weights
  are shipped.
- **Shared-round CUDA graphs** (`TF_MULTI_GRAPHS`): `--parallel` rounds and their draft steps replay graphs, with
  counters for replays, eager rounds and captures in the done line.
- **Host prep off the critical path** (`TF_MULTI_HOST_AHEAD`, default on): shared-round tables built from numpy into
  double-buffered pinned staging.
- **4096-row prompt pieces** (`TENSORFOLD_PREFILL_ROWS=4096`, `TF_EXL3_MOE_WINDOW=4096`): EXL3 prompt passes in wider
  routed windows.
- **EXL3 prompt & decode kernels**: routed-window prompt experts, jschmied's two-chunk trellis ring for
  gate|up below 4 bits (`#283`), fused fp16 prompt matmuls, shared expert on a side stream (`TF_EXL3_PROMPT_SIDE`),
  tall-tile linear windows of 17-128 rows (`TF_EXL3_TALL`), HC read-out fusion, QSA prompt indexer, plus opt-in
  `TF_EXL3_GROUPED_V2` and `TF_EXL3_PDL` (default off; keep PDL off on GB10 CUDA graphs).
- **Fused MoE routing** (`TF_MOE_ROUTE_FUSED`, default on): top-k, weights and grouping in one block.
- **Prompt passes converge with `--parallel`**, the first pass at 256 rows; `TF_FIRST_PASS`, `TF_PASS_MIN`,
  `TF_SOLO_ROWS` tune live pass sizes and pre-size the lone-stream graph slot; `TF_PASS_LOG=1` prints per-pass timing.
- **Prefix keep policy & LRU slot eviction for tool-call sessions**: `--parallel` keeps a shared system block's state
  through long tool-call sessions, a fork claims the idle slot that loses the fewest kept tokens (`#315`), and a fresh
  request on a full pool takes a cheap idle slot (`<= 2048` kept rows) or the least recently used idle slot by newest
  entry (`TF_FRESH_SLACK=<tokens>` opts into the slack rule).
- **Metrics** from community pull requests: a TPOT histogram (juliankang4, `#367`) and how each request ended
  (cshintov, `#343`).
- **HC faces from MXFP8 copies** (`TF_EXL3_HC_FP8=1`, off by default in `tensorfold`, enabled by `--preset gb10`):
  changes output bits; see disclosure above.

Removed from upstream 0.6.5: the MLX backend and its lane engine, the Metal kernels, DFlash drafting on MLX, SSD
expert streaming, the macOS launchd control plane, and the MLX-only families (DeepSeek-V4-Flash, Gemma 4, Ternary
Bonsai 2). The other CUDA families (Qwen3.8-27B, Qwen3.6-35B-A3B, Nemotron 3.5, GLM-5.3-Flash on two ranks, and Flash
Next from MLX 4-bit and NVFP4 checkpoints) are kept as upstream left them; only Flash Next from EXL3 is tested on every
change here. [CHANGELOG.md](CHANGELOG.md) lists each release.

Issues and receipts from other Sparks are welcome. There is no promise of response times.

## Credits

TensorFold is by **ashhart** and the **TensorFold contributors** ([upstream](https://github.com/ashhart/TensorFold),
Apache-2.0). This fork keeps upstream's [LICENSE](LICENSE), [NOTICE](NOTICE) and
[third-party notices](THIRD_PARTY_NOTICES.md); NOTICE records that it is a modified version. Carried contributions and
designs: philip-pentatonic (`#315`, `#445`), BHCC2025 (`#260`, `#332`), jschmied (`#283`, `#327`), juliankang4 (`#367`),
cshintov (`#343`), pmeenan (`#458`), edurdias & plotarmordev (`#291`, `#294`, `#231`), and scottleimroth. EXL3 is
turboderp's format ([ExLlamaV3](https://github.com/turboderp-org/exllamav3)); the Flash Next EXL3 packs are turboderp's.

---

The rest of this page is upstream's README, trimmed to the CUDA engine.

## Models

Flash Next from EXL3 is what this fork tests on every change. The other rows are upstream's CUDA families as 0.6.5
left them.

| Model | Checkpoint | Backend | Drafting |
| --- | --- | --- | --- |
| Nemotron 3.5 Lightning | `TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit` | CUDA | Included MTP head |
| Qwen3.8-27B | `TensorFold/Qwen3.8-27B-MLX-4bit` | CUDA | `z-lab/Qwen3.8-27B-DFlash2` and context copies |
| Qwen3.8 Flash Next | `TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP` | CUDA | Included MTP head and context copies |
| GLM-5.3-Flash | `TensorFold/GLM-5.3-Flash-MLX-4bit-MTP` | CUDA, two ranks | MTP; optional DFlash2 |
| Qwen3.8-27B (NVFP4) | `nvidia/Qwen3.8-27B-NVFP4` (ModelOpt: NVFP4 MLP, FP8 attention) | CUDA, one GPU | `z-lab/Qwen3.8-27B-DFlash2` and context copies |
| Qwen3.8-27B (EXL3, experimental) | `turboderp/Qwen3.8-27B-exl3` (branches `3.00bpw`, `4.00bpw`; any codebook, 1 to 8 bits per weight) | CUDA | `z-lab/Qwen3.8-27B-DFlash2` and context copies |
| Qwen3.8 Flash Next (EXL3, experimental) | `turboderp/Qwen3.8-Flash-Next-exl3` (branch `3.05bpw_h5_ng5`; any codebook, a width per tensor) | CUDA | Included MTP head and context copies |
| Qwen3.8 Flash Next (NVFP4) | `local-inference-lab/Qwen3.8-Flash-Next-NVFP4` (ModelOpt: NVFP4 experts, MXFP8 attention and DeltaNet); `RadixArk/Qwen3.8-Flash-Next-NVFP4` (bf16 besides the experts) | CUDA, one GPU | Included MTP head and context copies |

`sparky models` (or `tensorfold models`) lists families and checkpoints. `sparky info MODEL` checks configuration
without fetching weights. `serve` downloads a missing checkpoint; `pull` downloads it ahead of time.

Flash Next reads MLX affine 4-bit/group-32 checkpoints, NVFP4 exports and EXL3 packs (any codebook, a width per
tensor); without an MTP head pass `--no-drafts`. Qwen3.8-27B reads MLX affine 2- to 8-bit checkpoints in groups of
32, 64 and 128, EXL3 and NVFP4; pull DFlash2 before serving or pass `--no-drafts`. Nemotron requires 4-bit/group-64
weights and an MTP head unless `--no-drafts` is set. GLM-5.3-Flash needs two ranks and reads MLX 4-bit/group-64
weights or the experimental EXL3/TR3 checkpoint; its optional `incoai/GLM-5.3-Flash-DFlash2` has non-commercial
license terms ([third-party notices](THIRD_PARTY_NOTICES.md)). See the [recipes](docs/recipes/README.md).

## Exact decoding

A draft is accepted only when it equals the token the same engine would produce serially.
Sampling depends on the prompt or explicit seed, absolute position and token ID. Verify kernels keep each
row's arithmetic independent of the other rows in the call. Compare a request with the same request using
`"draft": false` to check drafted versus serial output.

Each stream keeps its own state and sampling key, with concurrent output required to match its solo output.
`--parallel N` with N greater than one enables shared rounds for Qwen3.8-27B and Flash Next on one or two ranks and for Qwen3.6-35B-A3B on
one rank. GLM and Nemotron CUDA serve one request at a time; CUDA `--parallel auto` also means one request at a
time.

Exactness is against the same engine, weights, runtime and settings. It does not imply identical output
between different quantizations or different tensor-parallel rank counts.

## Serve options

| Option | Meaning |
| --- | --- |
| `--preset auto\|gb10\|gb10-262k\|rtx5090\|stock` | `sparky serve` hardware preset (default `auto`; never overwrites explicit env vars or CLI flags) |
| `--dry-run` | `sparky serve`: print resolved env vars and `tensorfold serve` command without starting the server |
| `--loop-adapter`, `--loop-passes`, `--think-guard`, `--think-budget`, `--cert-loop`, `--lpc-dir` | `sparky serve`: opt-in SparkFold runtime overlays (zero-overhead stock `T=1` bypass when omitted) |
| `--host`, `--port` | Listen address, default `127.0.0.1:8080` |
| `--name` | Model ID advertised to clients |
| `--vision` | Opt-in image input: dense Qwen, and Flash Next with `--parallel` 2 or more |
| `--vision-max-images N` | With `--vision`, images across the full request history (default 4); other image limits still apply |
| `--vision-image-tokens N` | With `--vision`, the visual tokens a request's images share (default 4,096, up to 65,536); each image keeps at most 4,096 |
| `--alias` | Additional model IDs |
| `--context N` | Prompt plus reply capacity |
| `--max-tokens N` | Default reply limit, 4096 |
| `--temperature`, `--top-p`, `--top-k`, `--min-p` | Sampling defaults; temperature zero is greedy |
| `--thinking`, `--no-thinking` | Template thinking toggle |
| `--reasoning-effort` | Template effort when a request sets none; default: the template's own |
| `--thinking-budget N` | Token-count limit inside reasoning |
| `--backend auto`, `cuda` | Kept for scripts: this build serves on CUDA only |
| `--parallel N` | `auto` is 1; an explicit N enables shared rounds where the family supports them |
| `--no-drafts` | Decode serially |
| `--drafter auto`, `none`, or model ID | Select an optional draft model where the family supports it |
| `--mtp-drafts N` | Family-specific cap on MTP drafts |
| `--kv-dtype bf16`, `int8`, `int4` | Flash Next: `int8` or `int4` stores keys and values with one fp16 scale per 32 values. Other families refuse it |
| `--mtp-confidence P` | Flash Next: stop a draft chain before a later draft under this probability, 0 to 1 (default 0.70) |
| `--prefill-fp8` | Prompt matmuls take FP8 (e4m3) activations, one scale a row, where the checkpoint has an FP8 prompt kernel (Qwen3.8 27B and Qwen3.6 MLX 4-bit, FP8 and MXFP8 layers of NVFP4 checkpoints): faster prompts at lower precision ([measured](docs/recipes/cuda.md#prompt-precision)). Default: bf16 activations, as decode |
| `--precision checkpoint`, `full` | NVFP4 checkpoints: `checkpoint` (default) runs their own math, FP4 x FP4 on SM 12.x and FP8 x FP8 from 8.9, W4A16 elsewhere; `full` runs bf16 activations against the stored weights ([measured](docs/recipes/cuda.md#nvfp4-precision)) |
| `--tp 2 --rank R --master HOST` | Two-rank CUDA execution; `--master-port P` sets rank 0's rendezvous port (default 29551) |
| `--decode-share F` | Flash Next with `--parallel N`: replies decode inside each prompt pass, and the share sizes the passes so a round's decoding takes it (default 0: whole passes) |
| `--checkpoint-slots N` | The prompt states Qwen3.8-27B keeps under `--parallel` 2 or more (default 3) |
| `--no-update-check` | Disable the startup release check |

The default sampling settings come from `generation_config.json`. Requests can override sampling and reply
length. See [API fields](docs/api.md) for request scope.

In a terminal, `tensorfold serve` keeps one live throughput line under its log; it is off when output is
redirected, and `TENSORFOLD_NO_LIVE=1` turns it off.

<a id="memory"></a>

## Context and memory

Qwen defaults to the affordable native capacity. GLM targets a dense 2,051-token window, and Nemotron targets 16,384
tokens; the capacity estimate can lower these defaults. Flash Next's `--kv-dtype int8` or `int4` counts its smaller
cache, so the same memory admits a longer window. `--context 0` targets the affordable native capacity for every
family. A positive value must fit both the native window and the capacity estimate on every rank; otherwise startup
refuses it with fitting guidance. The CUDA budget grants a GPU its free memory less a floor of a tenth of that memory,
at least 4 GiB: a discrete card's own memory, or the host's available memory on a unified GPU such as GB10.
`TENSORFOLD_MEMORY_RESERVE_GIB` moves the floor (at least 2 GiB), and `TENSORFOLD_CUDA_MEMORY_LIMIT_GB` caps the grant
from above in GiB. A smaller floor can end requests with CUDA errors mid-reply. CUDA checks context before opening a
stream.

## Prompt caching

CUDA engines keep their own prompt and reply states. On Flash Next this fork keeps per-slot prompt ends (`TF_KEEP`),
a system-block checkpoint and, with `TF_WARM_STARTS`, re-prefills recorded system blocks after a restart; see
"What this fork adds" above.

## Image input

Install the vision extra, `python -m pip install 'tensorfold[vision] @ git+https://github.com/SpedDotCom/Sparky.git'`,
and start a supported Qwen3.5/3.8 dense checkpoint with `--vision`; Flash Next also accepts images with
`--vision --parallel 2` or more (validated live on 1× GB10 at `262K × 8`). See [image input](docs/vision.md).

## NVIDIA GPUs

Use NVIDIA's PyTorch container for CUDA, PyTorch, Triton and the extension compiler; the package has no
`cuda` installation extra. Install Sparky inside the container without replacing that toolchain.

```bash
docker run -it --gpus all --ipc=host --network host nvcr.io/nvidia/pytorch:26.07-py3
python -m pip install "git+https://github.com/SpedDotCom/Sparky.git"
sparky doctor
sparky pull TensorFold/Qwen3.8-27B-MLX-4bit z-lab/Qwen3.8-27B-DFlash2
sparky serve TensorFold/Qwen3.8-27B-MLX-4bit --host 0.0.0.0
```

Qwen3.8-27B, Flash Next and Nemotron support one or two CUDA ranks; GLM requires two.
For two ranks, see the [CUDA runbook](RUNBOOK.md#nvidia-gpus). Each rank needs its checkpoint and any
optional drafter. Rank 0 serves HTTP. Unified GPU/host memory also holds runtime buffers and file-backed
model data; the startup estimate is not a measured maximum capacity.

## Running Tests

```bash
# Full CPU test suite (Sparky + SparkFold + turnkey CLI + C++20 header parity)
CUDA_VISIBLE_DEVICES="" pytest -m "not gpu"

# GPU kernel & CUDA graph tests on a Blackwell host
pytest -m gpu
```

## Updating

This fork's `sparky update` / `tensorfold update` checks the fork's releases on GitHub (`SpedDotCom/Sparky`), never
upstream's, so it cannot replace this build with an upstream release. Sparky versions name the base release and a Sparky
revision: e.g. package `0.7.0+sparky.1`, release tag `v0.7.0-sparky.1`. `--no-update-check` or
`TENSORFOLD_NO_UPDATE_CHECK=1` disables startup checks. [CHANGELOG.md](CHANGELOG.md) lists every release of the fork,
then upstream's history.

## Development and license

Read [CONTRIBUTING.md](CONTRIBUTING.md) before sending a pull request. Family interfaces and verification requirements
are in the [recipe book](docs/recipes/README.md) and the [family map](src/tensorfold/families/README.md).
Apache-2.0 from upstream 0.6.0; see [LICENSE](LICENSE), [NOTICE](NOTICE) (which records that this is a modified
version) and [third-party notices](THIRD_PARTY_NOTICES.md). Upstream releases up to 0.5.0 were MIT, and code written
before 0.6.0 keeps its [MIT notice](LICENSES/MIT.txt). Model weights keep their own licenses.
