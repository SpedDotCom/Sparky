#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Optional.h>

at::Tensor fused_grouped_rmsnorm_bf16_cuda(
    const at::Tensor& x,
    const at::Tensor& w,
    double eps,
    int64_t hc_count,
    const c10::optional<at::Tensor>& out_opt);

at::Tensor fused_hc_norm_gate_mix_epilogue_cuda(
    const at::Tensor& x_or_anchor,
    const c10::optional<at::Tensor>& s_hat_opt,
    const at::Tensor& delta,
    const at::Tensor& gate_a_base,
    const c10::optional<at::Tensor>& gate_a_pass_opt,
    const c10::optional<at::Tensor>& gate_a_rem_opt,
    const at::Tensor& gate_b_base,
    const c10::optional<at::Tensor>& gate_b_pass_opt,
    const c10::optional<at::Tensor>& gate_b_rem_opt,
    bool is_workspace_entry,
    bool gs_pre_tanh,
    const c10::optional<at::Tensor>& out_opt);

at::Tensor fused_hc_workspace_entry_and_mix_cuda(
    const at::Tensor& anchor,
    const at::Tensor& s_prev,
    const at::Tensor& norm_s_w,
    const at::Tensor& norm_a_w,
    const at::Tensor& entry_a,
    const at::Tensor& entry_b,
    const at::Tensor& g_state_base,
    const c10::optional<at::Tensor>& g_state_pass_opt,
    const c10::optional<at::Tensor>& g_state_rem_opt,
    const at::Tensor& g_mix_base,
    const c10::optional<at::Tensor>& g_mix_pass_opt,
    const c10::optional<at::Tensor>& g_mix_rem_opt,
    int64_t hc_count,
    double eps,
    bool gs_pre_tanh,
    const c10::optional<at::Tensor>& out_opt,
    const c10::optional<at::Tensor>& scratch_cat_opt,
    const c10::optional<at::Tensor>& scratch_rms_a_opt,
    const c10::optional<at::Tensor>& scratch_inv_rms_s_opt,
    const c10::optional<at::Tensor>& scratch_z_opt);

at::Tensor fused_hc_cross_pass_mixer_cuda(
    const at::Tensor& x,
    const at::Tensor& m_prev,
    const at::Tensor& norm_w,
    const at::Tensor& mix_a,
    const at::Tensor& mix_b,
    const at::Tensor& gamma_base,
    const c10::optional<at::Tensor>& gamma_pass_opt,
    const c10::optional<at::Tensor>& gamma_rem_opt,
    const at::Tensor& dkappa_base,
    const c10::optional<at::Tensor>& dkappa_pass_opt,
    const c10::optional<at::Tensor>& dkappa_rem_opt,
    int64_t hc_count,
    double eps,
    const c10::optional<at::Tensor>& out_opt,
    const c10::optional<at::Tensor>& scratch_u_opt,
    const c10::optional<at::Tensor>& scratch_z_opt);

namespace {

void check_cuda_bf16_or_fp32(const at::Tensor& t, int64_t ndim, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous(), name, ": expected a contiguous CUDA tensor");
    TORCH_CHECK(t.dim() == ndim, name, ": expected ", ndim, "D tensor, got ", t.dim(), "D");
    TORCH_CHECK(t.scalar_type() == at::kBFloat16 || t.scalar_type() == at::kFloat,
                name, ": expected bfloat16 or float32");
}

void check_cuda_fp32_1d(const at::Tensor& t, int64_t expected_len, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == at::kFloat,
                name, ": expected a contiguous float32 CUDA tensor");
    TORCH_CHECK(t.dim() == 1 && t.size(0) == expected_len,
                name, ": expected shape [", expected_len, "]");
}

void check_opt_cuda_fp32_1d(const c10::optional<at::Tensor>& opt, int64_t expected_len, const char* name) {
    if (opt.has_value() && opt->defined() && opt->numel() > 0) {
        check_cuda_fp32_1d(*opt, expected_len, name);
    }
}

}  // namespace

at::Tensor fused_grouped_rmsnorm_bf16(
    const at::Tensor& x,
    const at::Tensor& w,
    double eps,
    int64_t hc_count,
    const c10::optional<at::Tensor>& out_opt) {
    check_cuda_bf16_or_fp32(x, 2, "x");
    check_cuda_bf16_or_fp32(w, 1, "w");
    TORCH_CHECK(hc_count > 0 && x.size(1) % hc_count == 0,
                "x last dim (", x.size(1), ") must be divisible by hc_count (", hc_count, ")");
    TORCH_CHECK(w.size(0) == x.size(1), "w length (", w.size(0), ") != x last dim (", x.size(1), ")");
    c10::cuda::CUDAGuard guard(x.device());
    return fused_grouped_rmsnorm_bf16_cuda(x, w, eps, hc_count, out_opt);
}

at::Tensor fused_hc_norm_gate_mix_epilogue(
    const at::Tensor& x_or_anchor,
    const at::Tensor& delta,
    const at::Tensor& gate_a_base,
    const at::Tensor& gate_b_base,
    const c10::optional<at::Tensor>& s_hat_opt,
    const c10::optional<at::Tensor>& gate_a_pass_opt,
    const c10::optional<at::Tensor>& gate_a_rem_opt,
    const c10::optional<at::Tensor>& gate_b_pass_opt,
    const c10::optional<at::Tensor>& gate_b_rem_opt,
    bool is_workspace_entry,
    bool gs_pre_tanh,
    const c10::optional<at::Tensor>& out_opt) {
    check_cuda_bf16_or_fp32(x_or_anchor, 2, "x_or_anchor");
    check_cuda_bf16_or_fp32(delta, 2, "delta");
    TORCH_CHECK(delta.sizes() == x_or_anchor.sizes(), "delta shape must match x_or_anchor");
    const int64_t H = x_or_anchor.size(1);
    if (is_workspace_entry) {
        TORCH_CHECK(s_hat_opt.has_value() && s_hat_opt->defined(),
                    "s_hat is required when is_workspace_entry=true");
        check_cuda_bf16_or_fp32(*s_hat_opt, 2, "s_hat");
        TORCH_CHECK(s_hat_opt->sizes() == x_or_anchor.sizes(), "s_hat shape must match x_or_anchor");
    }
    check_cuda_fp32_1d(gate_a_base, H, "gate_a_base");
    check_opt_cuda_fp32_1d(gate_a_pass_opt, H, "gate_a_pass");
    check_opt_cuda_fp32_1d(gate_a_rem_opt, H, "gate_a_rem");
    check_cuda_fp32_1d(gate_b_base, H, "gate_b_base");
    check_opt_cuda_fp32_1d(gate_b_pass_opt, H, "gate_b_pass");
    check_opt_cuda_fp32_1d(gate_b_rem_opt, H, "gate_b_rem");

    c10::cuda::CUDAGuard guard(x_or_anchor.device());
    return fused_hc_norm_gate_mix_epilogue_cuda(
        x_or_anchor, s_hat_opt, delta,
        gate_a_base, gate_a_pass_opt, gate_a_rem_opt,
        gate_b_base, gate_b_pass_opt, gate_b_rem_opt,
        is_workspace_entry, gs_pre_tanh, out_opt);
}

at::Tensor fused_hc_workspace_entry_and_mix(
    const at::Tensor& anchor,
    const at::Tensor& s_prev,
    const at::Tensor& norm_s_w,
    const at::Tensor& norm_a_w,
    const at::Tensor& entry_a,
    const at::Tensor& entry_b,
    const at::Tensor& g_state_base,
    const at::Tensor& g_mix_base,
    const c10::optional<at::Tensor>& g_state_pass_opt,
    const c10::optional<at::Tensor>& g_state_rem_opt,
    const c10::optional<at::Tensor>& g_mix_pass_opt,
    const c10::optional<at::Tensor>& g_mix_rem_opt,
    int64_t hc_count,
    double eps,
    bool gs_pre_tanh,
    const c10::optional<at::Tensor>& out_opt,
    const c10::optional<at::Tensor>& scratch_cat_opt,
    const c10::optional<at::Tensor>& scratch_rms_a_opt,
    const c10::optional<at::Tensor>& scratch_inv_rms_s_opt,
    const c10::optional<at::Tensor>& scratch_z_opt) {
    check_cuda_bf16_or_fp32(anchor, 2, "anchor");
    check_cuda_bf16_or_fp32(s_prev, 2, "s_prev");
    TORCH_CHECK(anchor.sizes() == s_prev.sizes() && anchor.scalar_type() == s_prev.scalar_type(),
                "anchor and s_prev must share shape and dtype");
    const int64_t H = anchor.size(1);
    TORCH_CHECK(hc_count > 0 && H % hc_count == 0, "H must be divisible by hc_count");

    check_cuda_bf16_or_fp32(norm_s_w, 1, "norm_s_w");
    check_cuda_bf16_or_fp32(norm_a_w, 1, "norm_a_w");
    TORCH_CHECK(norm_s_w.size(0) == H && norm_a_w.size(0) == H &&
                norm_s_w.scalar_type() == norm_a_w.scalar_type(),
                "norm_s_w and norm_a_w must be [H] with matching dtype");

    check_cuda_bf16_or_fp32(entry_a, 2, "entry_a");
    check_cuda_bf16_or_fp32(entry_b, 2, "entry_b");
    const int64_t r = entry_a.size(0);
    TORCH_CHECK(r > 0 && entry_a.size(1) == 2 * H, "entry_a must be [r, 2*H]");
    TORCH_CHECK(entry_b.size(0) == H && entry_b.size(1) == r &&
                entry_a.scalar_type() == entry_b.scalar_type(),
                "entry_b must be [H, r] matching entry_a dtype");

    check_cuda_fp32_1d(g_state_base, H, "g_state_base");
    check_opt_cuda_fp32_1d(g_state_pass_opt, H, "g_state_pass");
    check_opt_cuda_fp32_1d(g_state_rem_opt, H, "g_state_rem");
    check_cuda_fp32_1d(g_mix_base, H, "g_mix_base");
    check_opt_cuda_fp32_1d(g_mix_pass_opt, H, "g_mix_pass");
    check_opt_cuda_fp32_1d(g_mix_rem_opt, H, "g_mix_rem");

    c10::cuda::CUDAGuard guard(anchor.device());
    return fused_hc_workspace_entry_and_mix_cuda(
        anchor, s_prev, norm_s_w, norm_a_w, entry_a, entry_b,
        g_state_base, g_state_pass_opt, g_state_rem_opt,
        g_mix_base, g_mix_pass_opt, g_mix_rem_opt,
        hc_count, eps, gs_pre_tanh,
        out_opt, scratch_cat_opt, scratch_rms_a_opt, scratch_inv_rms_s_opt, scratch_z_opt);
}

at::Tensor fused_hc_cross_pass_mixer(
    const at::Tensor& x,
    const at::Tensor& m_prev,
    const at::Tensor& norm_w,
    const at::Tensor& mix_a,
    const at::Tensor& mix_b,
    const at::Tensor& gamma_base,
    const at::Tensor& dkappa_base,
    const c10::optional<at::Tensor>& gamma_pass_opt,
    const c10::optional<at::Tensor>& gamma_rem_opt,
    const c10::optional<at::Tensor>& dkappa_pass_opt,
    const c10::optional<at::Tensor>& dkappa_rem_opt,
    int64_t hc_count,
    double eps,
    const c10::optional<at::Tensor>& out_opt,
    const c10::optional<at::Tensor>& scratch_u_opt,
    const c10::optional<at::Tensor>& scratch_z_opt) {
    check_cuda_bf16_or_fp32(x, 2, "x");
    check_cuda_bf16_or_fp32(m_prev, 2, "m_prev");
    TORCH_CHECK(x.sizes() == m_prev.sizes(), "x and m_prev must share shape");
    const int64_t H = x.size(1);
    TORCH_CHECK(hc_count > 0 && H % hc_count == 0, "H must be divisible by hc_count");

    check_cuda_bf16_or_fp32(norm_w, 1, "norm_w");
    TORCH_CHECK(norm_w.size(0) == H, "norm_w must be [H]");

    check_cuda_bf16_or_fp32(mix_a, 2, "mix_a");
    check_cuda_bf16_or_fp32(mix_b, 2, "mix_b");
    const int64_t r = mix_a.size(0);
    TORCH_CHECK(r > 0 && mix_a.size(1) == H, "mix_a must be [r, H]");
    TORCH_CHECK(mix_b.size(0) == H && mix_b.size(1) == r &&
                mix_a.scalar_type() == mix_b.scalar_type(),
                "mix_b must be [H, r] matching mix_a dtype");

    check_cuda_fp32_1d(gamma_base, H, "gamma_base");
    check_opt_cuda_fp32_1d(gamma_pass_opt, H, "gamma_pass");
    check_opt_cuda_fp32_1d(gamma_rem_opt, H, "gamma_rem");
    check_cuda_fp32_1d(dkappa_base, H, "dkappa_base");
    check_opt_cuda_fp32_1d(dkappa_pass_opt, H, "dkappa_pass");
    check_opt_cuda_fp32_1d(dkappa_rem_opt, H, "dkappa_rem");

    c10::cuda::CUDAGuard guard(x.device());
    return fused_hc_cross_pass_mixer_cuda(
        x, m_prev, norm_w, mix_a, mix_b,
        gamma_base, gamma_pass_opt, gamma_rem_opt,
        dkappa_base, dkappa_pass_opt, dkappa_rem_opt,
        hc_count, eps, out_opt, scratch_u_opt, scratch_z_opt);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_grouped_rmsnorm_bf16", &fused_grouped_rmsnorm_bf16,
          "SM121 fused GroupedRMSNorm (hc_count >= 1, FP32 accumulation, 128-bit uint4 BF16 IO)",
          py::arg("x"), py::arg("w"), py::arg("eps") = 1e-6, py::arg("hc_count") = 4,
          py::arg("out") = py::none());
    m.def("fused_hc_norm_gate_mix_epilogue", &fused_hc_norm_gate_mix_epilogue,
          "SM121 single-pass streaming HCWorkspaceEntry / HCCrossPassMixer epilogue",
          py::arg("x_or_anchor"), py::arg("delta"), py::arg("gate_a_base"), py::arg("gate_b_base"),
          py::arg("s_hat") = py::none(),
          py::arg("gate_a_pass") = py::none(), py::arg("gate_a_rem") = py::none(),
          py::arg("gate_b_pass") = py::none(), py::arg("gate_b_rem") = py::none(),
          py::arg("is_workspace_entry") = false,
          py::arg("gs_pre_tanh") = false,
          py::arg("out") = py::none());
    m.def("fused_hc_workspace_entry_and_mix", &fused_hc_workspace_entry_and_mix,
          "SM121 fused small-M HCWorkspaceEntry (128B-coalesced up-proj, optional static scratch & pre-tanh)",
          py::arg("anchor"), py::arg("s_prev"), py::arg("norm_s_w"), py::arg("norm_a_w"),
          py::arg("entry_a"), py::arg("entry_b"),
          py::arg("g_state_base"), py::arg("g_mix_base"),
          py::arg("g_state_pass") = py::none(), py::arg("g_state_rem") = py::none(),
          py::arg("g_mix_pass") = py::none(), py::arg("g_mix_rem") = py::none(),
          py::arg("hc_count") = 4, py::arg("eps") = 1e-6,
          py::arg("gs_pre_tanh") = false,
          py::arg("out") = py::none(),
          py::arg("scratch_cat") = py::none(),
          py::arg("scratch_rms_a") = py::none(),
          py::arg("scratch_inv_rms_s") = py::none(),
          py::arg("scratch_z") = py::none());
    m.def("fused_hc_cross_pass_mixer", &fused_hc_cross_pass_mixer,
          "SM121 fused small-M HCCrossPassMixer (128B-coalesced up-proj, optional static scratch)",
          py::arg("x"), py::arg("m_prev"), py::arg("norm_w"),
          py::arg("mix_a"), py::arg("mix_b"),
          py::arg("gamma_base"), py::arg("dkappa_base"),
          py::arg("gamma_pass") = py::none(), py::arg("gamma_rem") = py::none(),
          py::arg("dkappa_pass") = py::none(), py::arg("dkappa_rem") = py::none(),
          py::arg("hc_count") = 4, py::arg("eps") = 1e-6,
          py::arg("out") = py::none(),
          py::arg("scratch_u") = py::none(),
          py::arg("scratch_z") = py::none());
}
