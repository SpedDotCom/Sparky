// PyBind11 C++ binding for SM121 Warp-Specialized SMEM-Ring EXL3 Prefill GEMM.
//
// Exposes:
//   - exl3_prefill_ws_rot_in(x, suh, xh)
//   - exl3_prefill_ws_rot_in_grouped(x, suh_e, expert_ids, xh, slots)
//   - exl3_prefill_ws_rot_in_mxfp8(x, suh, xh_fp8, xh_scales)
//   - exl3_prefill_ws_gemm(xh, trellis, stride_k, stride_nb, svh, bias, y, k2)
//   - exl3_prefill_ws_gemm_mxfp8(xh_fp8, xh_scales, trellis, stride_k, stride_nb, svh, bias, y, k2)
//   - exl3_prefill_ws_grouped_gemm(xh, trellis_ptrs, k2, svh_e, bias_e, items, counts, members, y, E, tile_m=64)
//   - exl3_prefill_ws_unpack(trellis, stride_k, stride_nb, W, k2)
//   - exl3_prefill_ws_has_mxfp8()

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Optional.h>
#include <cstdint>

bool exl3_prefill_ws_has_mxfp8_cuda();
void exl3_prefill_ws_rot_in_cuda(const at::Tensor& x, const at::Tensor& suh, at::Tensor& xh);
void exl3_prefill_ws_rot_in_mxfp8_cuda(
    const at::Tensor& x,
    const at::Tensor& suh,
    at::Tensor& xh_fp8,
    at::Tensor& xh_scales);
void exl3_prefill_ws_rot_in_grouped_cuda(
    const at::Tensor& x,
    const at::Tensor& suh_e,
    const at::Tensor& expert_ids,
    at::Tensor& xh,
    int64_t slots);
void exl3_prefill_ws_gemm_cuda(
    const at::Tensor& xh,
    const at::Tensor& trellis,
    int64_t stride_k,
    int64_t stride_nb,
    const at::Tensor& svh,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& y,
    int64_t k2);
void exl3_prefill_ws_gemm_mxfp8_cuda(
    const at::Tensor& xh_fp8,
    const at::Tensor& xh_scales,
    const at::Tensor& trellis,
    int64_t stride_k,
    int64_t stride_nb,
    const at::Tensor& svh,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& y,
    int64_t k2);
void exl3_prefill_ws_grouped_gemm_cuda(
    const at::Tensor& xh,
    const at::Tensor& trellis_ptrs,
    const at::Tensor& k2_arr,
    const at::Tensor& svh_e,
    const c10::optional<at::Tensor>& bias_e,
    const at::Tensor& items,
    const c10::optional<at::Tensor>& counts,
    const c10::optional<at::Tensor>& members,
    at::Tensor& y,
    int64_t E,
    int64_t tile_m);
void exl3_prefill_ws_unpack_cuda(
    const at::Tensor& trellis,
    int64_t stride_k,
    int64_t stride_nb,
    at::Tensor& W,
    int64_t k2);

namespace {

void check_cuda_dtype(const at::Tensor& t, at::ScalarType expected, const char* name) {
    TORCH_CHECK(
        t.is_cuda() && t.is_contiguous() && t.scalar_type() == expected,
        name,
        ": expected contiguous CUDA tensor with dtype ",
        expected);
}

void check_io_2d(const at::Tensor& t, const char* name) {
    const auto st = t.scalar_type();
    TORCH_CHECK(
        t.is_cuda() && t.is_contiguous() && t.dim() == 2 &&
            (st == at::kHalf || st == at::kBFloat16 || st == at::kFloat),
        name,
        ": expected contiguous 2D fp16/bf16/fp32 CUDA tensor");
    if (t.numel() > 0) {
        TORCH_CHECK(
            reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0,
            name,
            ": data pointer must be 16-byte aligned");
    }
}

void check_trellis(const at::Tensor& T, int64_t K, int64_t N, int64_t k2) {
    TORCH_CHECK(
        T.is_cuda() && T.is_contiguous() && (T.scalar_type() == at::kShort || T.scalar_type() == at::kInt),
        "trellis: expected contiguous CUDA int16 or int32 tensor");
    const int64_t expected_bytes = (K * N * k2) / 16;
    const int64_t actual_bytes = T.numel() * static_cast<int64_t>(T.element_size());
    TORCH_CHECK(
        actual_bytes == expected_bytes,
        "trellis: byte size mismatch, got ",
        actual_bytes,
        " bytes vs expected ",
        expected_bytes,
        " for K=",
        K,
        " N=",
        N,
        " K2=",
        k2);
    if (actual_bytes > 0) {
        TORCH_CHECK(
            reinterpret_cast<uintptr_t>(T.data_ptr()) % 16 == 0,
            "trellis: data pointer must be 16-byte aligned");
    }
}

}  // namespace

bool exl3_prefill_ws_has_mxfp8() {
    return exl3_prefill_ws_has_mxfp8_cuda();
}

void exl3_prefill_ws_rot_in(const at::Tensor& x, const at::Tensor& suh, at::Tensor xh) {
    check_io_2d(x, "x");
    check_cuda_dtype(suh, at::kHalf, "suh");
    check_cuda_dtype(xh, at::kBFloat16, "xh");
    TORCH_CHECK(xh.dim() == 2 && xh.sizes() == x.sizes(), "xh must match x shape [M, K]");
    TORCH_CHECK(x.size(1) % 128 == 0 && suh.numel() == x.size(1), "K must be a multiple of 128 and match suh");
    if (xh.numel() > 0) {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(xh.data_ptr()) % 16 == 0, "xh must be 16-byte aligned");
    }
    c10::cuda::CUDAGuard guard(x.device());
    exl3_prefill_ws_rot_in_cuda(x, suh, xh);
}

void exl3_prefill_ws_rot_in_mxfp8(
    const at::Tensor& x,
    const at::Tensor& suh,
    at::Tensor xh_fp8,
    at::Tensor xh_scales) {
    check_io_2d(x, "x");
    check_cuda_dtype(suh, at::kHalf, "suh");
    check_cuda_dtype(xh_fp8, at::kByte, "xh_fp8");
    check_cuda_dtype(xh_scales, at::kByte, "xh_scales");
    TORCH_CHECK(xh_fp8.dim() == 2 && xh_fp8.sizes() == x.sizes(), "xh_fp8 must match x shape [M, K]");
    TORCH_CHECK(x.size(1) % 128 == 0 && suh.numel() == x.size(1), "K must be a multiple of 128 and match suh");
    TORCH_CHECK(
        xh_scales.dim() == 2 && xh_scales.size(0) == x.size(0) && xh_scales.size(1) == x.size(1) / 32,
        "xh_scales must have shape [M, K/32]");
    if (xh_fp8.numel() > 0) {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(xh_fp8.data_ptr()) % 16 == 0, "xh_fp8 must be 16-byte aligned");
    }
    c10::cuda::CUDAGuard guard(x.device());
    exl3_prefill_ws_rot_in_mxfp8_cuda(x, suh, xh_fp8, xh_scales);
}

void exl3_prefill_ws_rot_in_grouped(
    const at::Tensor& x,
    const at::Tensor& suh_e,
    const at::Tensor& expert_ids,
    at::Tensor xh,
    int64_t slots) {
    check_io_2d(x, "x");
    check_cuda_dtype(suh_e, at::kHalf, "suh_e");
    check_cuda_dtype(expert_ids, at::kInt, "expert_ids");
    check_cuda_dtype(xh, at::kBFloat16, "xh");
    TORCH_CHECK(slots >= 1, "slots must be >= 1");
    TORCH_CHECK(suh_e.dim() == 2 && suh_e.size(1) == x.size(1), "suh_e must be [E, K]");
    TORCH_CHECK(xh.dim() == 2 && xh.size(1) == x.size(1), "xh must be [P, K]");
    TORCH_CHECK(x.size(1) % 128 == 0, "K must be a multiple of 128");
    TORCH_CHECK(expert_ids.numel() == xh.size(0), "expert_ids length must match xh.size(0)");
    TORCH_CHECK(x.size(0) * slots >= xh.size(0), "x rows * slots must cover xh rows");
    if (xh.numel() > 0) {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(xh.data_ptr()) % 16 == 0, "xh must be 16-byte aligned");
    }
    c10::cuda::CUDAGuard guard(x.device());
    exl3_prefill_ws_rot_in_grouped_cuda(x, suh_e, expert_ids, xh, slots);
}

void exl3_prefill_ws_gemm(
    const at::Tensor& xh,
    const at::Tensor& trellis,
    int64_t stride_k,
    int64_t stride_nb,
    const at::Tensor& svh,
    const c10::optional<at::Tensor>& bias,
    at::Tensor y,
    int64_t k2) {
    check_cuda_dtype(xh, at::kBFloat16, "xh");
    check_io_2d(y, "y");
    check_cuda_dtype(svh, at::kHalf, "svh");
    TORCH_CHECK(xh.dim() == 2 && xh.size(0) == y.size(0), "xh [M, K] and y [M, N] must have the same M");
    const int64_t K = xh.size(1), N = y.size(1);
    TORCH_CHECK(K > 0 && K % 128 == 0 && N > 0 && N % 128 == 0, "K and N must be positive multiples of 128");
    TORCH_CHECK(k2 == 8 || k2 == 12, "k2 must be 8 (4-bit) or 12 (6-bit), got ", k2);
    TORCH_CHECK(svh.numel() == N, "svh must have N elements");
    check_trellis(trellis, K, N, k2);
    if (xh.numel() > 0) {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(xh.data_ptr()) % 16 == 0, "xh must be 16-byte aligned");
    }
    if (bias.has_value() && bias->defined() && bias->numel() > 0) {
        check_cuda_dtype(*bias, at::kHalf, "bias");
        TORCH_CHECK(bias->numel() == N, "bias must have N elements");
    }
    c10::cuda::CUDAGuard guard(xh.device());
    exl3_prefill_ws_gemm_cuda(xh, trellis, stride_k, stride_nb, svh, bias, y, k2);
}

void exl3_prefill_ws_gemm_mxfp8(
    const at::Tensor& xh_fp8,
    const at::Tensor& xh_scales,
    const at::Tensor& trellis,
    int64_t stride_k,
    int64_t stride_nb,
    const at::Tensor& svh,
    const c10::optional<at::Tensor>& bias,
    at::Tensor y,
    int64_t k2) {
    check_cuda_dtype(xh_fp8, at::kByte, "xh_fp8");
    check_cuda_dtype(xh_scales, at::kByte, "xh_scales");
    check_io_2d(y, "y");
    check_cuda_dtype(svh, at::kHalf, "svh");
    TORCH_CHECK(xh_fp8.dim() == 2 && xh_fp8.size(0) == y.size(0), "xh_fp8 [M, K] and y [M, N] must have the same M");
    const int64_t K = xh_fp8.size(1), N = y.size(1);
    TORCH_CHECK(K > 0 && K % 128 == 0 && N > 0 && N % 128 == 0, "K and N must be positive multiples of 128");
    TORCH_CHECK(
        xh_scales.dim() == 2 && xh_scales.size(0) == xh_fp8.size(0) && xh_scales.size(1) == K / 32,
        "xh_scales must be [M, K/32]");
    TORCH_CHECK(k2 == 8 || k2 == 12, "k2 must be 8 (4-bit) or 12 (6-bit), got ", k2);
    TORCH_CHECK(svh.numel() == N, "svh must have N elements");
    check_trellis(trellis, K, N, k2);
    if (xh_fp8.numel() > 0) {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(xh_fp8.data_ptr()) % 16 == 0, "xh_fp8 must be 16-byte aligned");
    }
    if (bias.has_value() && bias->defined() && bias->numel() > 0) {
        check_cuda_dtype(*bias, at::kHalf, "bias");
        TORCH_CHECK(bias->numel() == N, "bias must have N elements");
    }
    c10::cuda::CUDAGuard guard(xh_fp8.device());
    exl3_prefill_ws_gemm_mxfp8_cuda(xh_fp8, xh_scales, trellis, stride_k, stride_nb, svh, bias, y, k2);
}

void exl3_prefill_ws_grouped_gemm(
    const at::Tensor& xh,
    const at::Tensor& trellis_ptrs,
    const at::Tensor& k2_arr,
    const at::Tensor& svh_e,
    const c10::optional<at::Tensor>& bias_e,
    const at::Tensor& items,
    const c10::optional<at::Tensor>& counts,
    const c10::optional<at::Tensor>& members,
    at::Tensor y,
    int64_t E,
    int64_t tile_m) {
    check_cuda_dtype(xh, at::kBFloat16, "xh");
    check_io_2d(y, "y");
    check_cuda_dtype(trellis_ptrs, at::kLong, "trellis_ptrs");
    check_cuda_dtype(k2_arr, at::kInt, "k2_arr");
    check_cuda_dtype(svh_e, at::kHalf, "svh_e");
    check_cuda_dtype(items, at::kInt, "items");

    TORCH_CHECK(xh.dim() == 2 && xh.size(0) == y.size(0), "xh [P, K] and y [P, N] must have the same P");
    const int64_t K = xh.size(1), N = y.size(1);
    TORCH_CHECK(K > 0 && K % 128 == 0 && N > 0 && N % 128 == 0, "K and N must be positive multiples of 128");
    TORCH_CHECK(E > 0 && trellis_ptrs.numel() >= E && k2_arr.numel() >= E, "trellis_ptrs and k2_arr must cover E experts");
    TORCH_CHECK(svh_e.dim() == 2 && svh_e.size(0) >= E && svh_e.size(1) == N, "svh_e must be [>=E, N]");
    TORCH_CHECK(items.dim() == 2 && items.size(1) == 3, "items must be [num_items, 3]");
    TORCH_CHECK(tile_m == 16 || tile_m == 64, "tile_m must be 16 or 64, got ", tile_m);
    if (xh.numel() > 0) {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(xh.data_ptr()) % 16 == 0, "xh must be 16-byte aligned");
    }
    if (bias_e.has_value() && bias_e->defined() && bias_e->numel() > 0) {
        check_cuda_dtype(*bias_e, at::kHalf, "bias_e");
        TORCH_CHECK(bias_e->dim() == 2 && bias_e->size(0) >= E && bias_e->size(1) == N, "bias_e must be [>=E, N]");
    }
    if (counts.has_value() && counts->defined() && counts->numel() > 0) {
        check_cuda_dtype(*counts, at::kInt, "counts");
        TORCH_CHECK(counts->numel() >= 1, "counts must have >= 1 element");
    }
    if (members.has_value() && members->defined() && members->numel() > 0) {
        check_cuda_dtype(*members, at::kInt, "members");
    }
    c10::cuda::CUDAGuard guard(xh.device());
    exl3_prefill_ws_grouped_gemm_cuda(
        xh, trellis_ptrs, k2_arr, svh_e, bias_e, items, counts, members, y, E, tile_m);
}

void exl3_prefill_ws_unpack(
    const at::Tensor& trellis,
    int64_t stride_k,
    int64_t stride_nb,
    at::Tensor W,
    int64_t k2) {
    check_cuda_dtype(W, at::kHalf, "W");
    TORCH_CHECK(W.dim() == 2 && W.size(0) % 128 == 0 && W.size(1) % 128 == 0, "W must be [K, N], multiples of 128");
    TORCH_CHECK(k2 == 8 || k2 == 12, "k2 must be 8 (4-bit) or 12 (6-bit), got ", k2);
    check_trellis(trellis, W.size(0), W.size(1), k2);
    c10::cuda::CUDAGuard guard(trellis.device());
    exl3_prefill_ws_unpack_cuda(trellis, stride_k, stride_nb, W, k2);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "SM121 warp-specialized SMEM-ring EXL3 prefill GEMM (BF16 + dense MXFP8-E4M3 + BM=16 MoE, PDL OFF)";
    m.def("exl3_prefill_ws_has_mxfp8", &exl3_prefill_ws_has_mxfp8,
          "Return True iff compiled with SM120a/SM121a hardware MXFP8-E4M3 block-scaled MMA");
    m.def("exl3_prefill_ws_rot_in", &exl3_prefill_ws_rot_in,
          "128-wide Sylvester Hadamard input rotation for EXL3 prefill (BF16)");
    m.def("exl3_prefill_ws_rot_in_mxfp8", &exl3_prefill_ws_rot_in_mxfp8,
          "128-wide Sylvester Hadamard input rotation + per-32-block MXFP8-E4M3 quantization (dense only)");
    m.def("exl3_prefill_ws_rot_in_grouped", &exl3_prefill_ws_rot_in_grouped,
          "Grouped/MoE 128-wide Sylvester Hadamard input rotation for EXL3 prefill");
    m.def("exl3_prefill_ws_gemm", &exl3_prefill_ws_gemm,
          "Dense SM121 warp-specialized SMEM-ring EXL3 prefill GEMM (BF16 MMA, K2=8, 12)");
    m.def("exl3_prefill_ws_gemm_mxfp8", &exl3_prefill_ws_gemm_mxfp8,
          "Dense-only SM121 direct-codebook EXL3->MXFP8-E4M3 block-scaled MMA prefill GEMM (200 TOPS, K2=8, 12)");
    m.def("exl3_prefill_ws_grouped_gemm", &exl3_prefill_ws_grouped_gemm,
          "Grouped/MoE SM121 warp-specialized SMEM-ring EXL3 prefill GEMM (mixed K2=8, 12; tile_m=16 or 64)",
          py::arg("xh"), py::arg("trellis_ptrs"), py::arg("k2_arr"),
          py::arg("svh_e"), py::arg("bias_e"), py::arg("items"),
          py::arg("counts"), py::arg("members"), py::arg("y"),
          py::arg("E"), py::arg("tile_m") = 64);
    m.def("exl3_prefill_ws_unpack", &exl3_prefill_ws_unpack,
          "Decode EXL3 mul1 trellis tiles to FP16 W_q via exact decode_lane");
}
