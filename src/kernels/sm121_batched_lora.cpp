#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Optional.h>

#include <cstdint>

struct EchoLockCondGraphImpl;

void fused_pass_lora_add_cuda(
    at::Tensor& y,
    const at::Tensor& x,
    const at::Tensor& lora_a,
    const at::Tensor& lora_b,
    const c10::optional<at::Tensor>& scale_vec_opt,
    double scale,
    int64_t out_offset,
    const c10::optional<at::Tensor>& scratch_tmp_opt,
    int64_t split_m_threshold);

void fused_echolock_early_exit_check_cuda(
    const at::Tensor& h_cur,
    const at::Tensor& h_prev,
    double tau,
    at::Tensor& out_converged,
    at::Tensor& out_ratio,
    double eps,
    double cos_min,
    uint64_t cond_handle_raw,
    bool set_cond_handle,
    bool invert_to_continue);

at::Tensor fused_loopcd_hidden_blend_cuda(
    const at::Tensor& h_curr,
    const at::Tensor& h_prev,
    double beta,
    bool rms_match,
    double outlier_thresh,
    int64_t hc_count,
    double eps,
    bool per_stream_outlier,
    bool per_stream_rms_match,
    const c10::optional<at::Tensor>& thinking_mask_opt,
    const c10::optional<at::Tensor>& out_opt);

EchoLockCondGraphImpl* echolock_cond_graph_create();
void echolock_cond_graph_destroy(EchoLockCondGraphImpl* p);
uint64_t echolock_cond_graph_create_handle(EchoLockCondGraphImpl* p, uint32_t default_val, bool assign_default);
void echolock_cond_graph_begin_stage(EchoLockCondGraphImpl* p);
void echolock_cond_graph_end_stage(EchoLockCondGraphImpl* p);
void echolock_cond_graph_begin_if(EchoLockCondGraphImpl* p, uint64_t handle_raw);
void echolock_cond_graph_end_if(EchoLockCondGraphImpl* p);
void echolock_cond_graph_instantiate(EchoLockCondGraphImpl* p);
void echolock_cond_graph_replay(EchoLockCondGraphImpl* p);
int echolock_cond_graph_num_nodes(const EchoLockCondGraphImpl* p);
int echolock_cond_graph_num_handles(const EchoLockCondGraphImpl* p);

namespace {

void check_cuda_bf16_or_fp32_contig(const at::Tensor& t, int64_t ndim, const char* name) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous(), name, ": expected a contiguous CUDA tensor");
    TORCH_CHECK(t.dim() == ndim, name, ": expected ", ndim, "D tensor, got ", t.dim(), "D");
    TORCH_CHECK(t.scalar_type() == at::kBFloat16 || t.scalar_type() == at::kFloat,
                name, ": expected bfloat16 or float32");
}

void check_echolock_tensors(
    const at::Tensor& h_cur,
    const at::Tensor& h_prev,
    double tau,
    const at::Tensor& out_converged,
    const at::Tensor& out_ratio,
    double eps) {
    TORCH_CHECK(h_cur.is_cuda() && h_cur.is_contiguous() && h_prev.is_cuda() && h_prev.is_contiguous(),
                "h_cur and h_prev must be contiguous CUDA tensors");
    TORCH_CHECK(h_cur.sizes() == h_prev.sizes() && h_cur.numel() > 0,
                "h_cur and h_prev must share non-empty shape");
    TORCH_CHECK(h_cur.scalar_type() == h_prev.scalar_type() &&
                (h_cur.scalar_type() == at::kBFloat16 || h_cur.scalar_type() == at::kFloat),
                "h_cur and h_prev must share bfloat16 or float32 dtype");
    TORCH_CHECK(out_converged.is_cuda() && out_converged.is_contiguous() &&
                out_converged.scalar_type() == at::kInt && out_converged.numel() >= 1,
                "out_converged must be a contiguous int32 CUDA tensor with >= 1 element");
    TORCH_CHECK(out_ratio.is_cuda() && out_ratio.is_contiguous() &&
                out_ratio.scalar_type() == at::kFloat && out_ratio.numel() >= 1,
                "out_ratio must be a contiguous float32 CUDA tensor with >= 1 element");
    TORCH_CHECK(tau > 0.0 && eps > 0.0, "tau and eps must be positive");
}

class EchoLockConditionalGraph {
public:
    EchoLockConditionalGraph() : impl_(echolock_cond_graph_create()) {}
    ~EchoLockConditionalGraph() {
        if (impl_ != nullptr) {
            echolock_cond_graph_destroy(impl_);
            impl_ = nullptr;
        }
    }
    EchoLockConditionalGraph(const EchoLockConditionalGraph&) = delete;
    EchoLockConditionalGraph& operator=(const EchoLockConditionalGraph&) = delete;

    uint64_t create_conditional_handle(uint32_t default_value = 0, bool assign_default = true) {
        return echolock_cond_graph_create_handle(impl_, default_value, assign_default);
    }
    void begin_stage_capture() { echolock_cond_graph_begin_stage(impl_); }
    void end_stage_capture() { echolock_cond_graph_end_stage(impl_); }
    void begin_if_capture(uint64_t handle_raw) { echolock_cond_graph_begin_if(impl_, handle_raw); }
    void end_if_capture() { echolock_cond_graph_end_if(impl_); }
    void instantiate() { echolock_cond_graph_instantiate(impl_); }
    void replay() { echolock_cond_graph_replay(impl_); }
    int num_nodes() const { return echolock_cond_graph_num_nodes(impl_); }
    int num_handles() const { return echolock_cond_graph_num_handles(impl_); }

private:
    EchoLockCondGraphImpl* impl_;
};

}  // namespace

void fused_pass_lora_add(
    at::Tensor y,
    const at::Tensor& x,
    const at::Tensor& lora_a,
    const at::Tensor& lora_b,
    const c10::optional<at::Tensor>& scale_vec_opt,
    double scale,
    int64_t out_offset,
    const c10::optional<at::Tensor>& scratch_tmp_opt,
    int64_t split_m_threshold) {
    TORCH_CHECK(y.is_cuda() && y.dim() == 2 && y.stride(1) == 1,
                "y: expected a 2D CUDA tensor with unit last-dim stride");
    TORCH_CHECK(y.scalar_type() == at::kBFloat16 || y.scalar_type() == at::kFloat,
                "y: expected bfloat16 or float32");
    check_cuda_bf16_or_fp32_contig(x, 2, "x");
    check_cuda_bf16_or_fp32_contig(lora_a, 2, "lora_a");
    check_cuda_bf16_or_fp32_contig(lora_b, 2, "lora_b");
    TORCH_CHECK(lora_a.scalar_type() == lora_b.scalar_type(),
                "lora_a and lora_b must share dtype");

    const int64_t M = x.size(0);
    const int64_t in_dim = x.size(1);
    const int64_t r = lora_a.size(0);
    const int64_t out_dim = lora_b.size(0);

    TORCH_CHECK(lora_a.size(1) == in_dim, "lora_a shape mismatch: expected [r, ", in_dim, "]");
    TORCH_CHECK(lora_b.size(1) == r, "lora_b shape mismatch: expected [out_dim, ", r, "]");
    TORCH_CHECK(out_offset >= 0 && y.size(0) >= M && y.size(1) >= out_offset + out_dim,
                "y shape [", y.size(0), ", ", y.size(1), "] cannot fit [", M, ", ", out_offset, ":",
                out_offset + out_dim, "]");

    if (scale_vec_opt.has_value() && scale_vec_opt->defined() && scale_vec_opt->numel() > 0) {
        check_cuda_bf16_or_fp32_contig(*scale_vec_opt, 1, "scale_vec");
        TORCH_CHECK(scale_vec_opt->size(0) == r, "scale_vec length (", scale_vec_opt->size(0),
                    ") != rank (", r, ")");
    }

    c10::cuda::CUDAGuard guard(x.device());
    fused_pass_lora_add_cuda(
        y, x, lora_a, lora_b, scale_vec_opt, scale, out_offset, scratch_tmp_opt, split_m_threshold);
}

void fused_echolock_early_exit_check(
    const at::Tensor& h_cur,
    const at::Tensor& h_prev,
    double tau,
    at::Tensor out_converged,
    at::Tensor out_ratio,
    double eps,
    double cos_min) {
    check_echolock_tensors(h_cur, h_prev, tau, out_converged, out_ratio, eps);
    c10::cuda::CUDAGuard guard(h_cur.device());
    fused_echolock_early_exit_check_cuda(
        h_cur, h_prev, tau, out_converged, out_ratio, eps, cos_min, 0ull, false, true);
}

void fused_echolock_set_conditional(
    const at::Tensor& h_cur,
    const at::Tensor& h_prev,
    double tau,
    at::Tensor out_converged,
    at::Tensor out_ratio,
    uint64_t cond_handle,
    double eps,
    double cos_min,
    bool invert_to_continue) {
    check_echolock_tensors(h_cur, h_prev, tau, out_converged, out_ratio, eps);
    c10::cuda::CUDAGuard guard(h_cur.device());
    fused_echolock_early_exit_check_cuda(
        h_cur, h_prev, tau, out_converged, out_ratio, eps, cos_min,
        cond_handle, true, invert_to_continue);
}

at::Tensor fused_loopcd_hidden_blend(
    const at::Tensor& h_curr,
    const at::Tensor& h_prev,
    double beta,
    bool rms_match,
    double outlier_thresh,
    int64_t hc_count,
    double eps,
    bool per_stream_outlier,
    bool per_stream_rms_match,
    const c10::optional<at::Tensor>& thinking_mask_opt,
    const c10::optional<at::Tensor>& out_opt) {
    check_cuda_bf16_or_fp32_contig(h_curr, 2, "h_curr");
    check_cuda_bf16_or_fp32_contig(h_prev, 2, "h_prev");
    TORCH_CHECK(h_curr.sizes() == h_prev.sizes() && h_curr.scalar_type() == h_prev.scalar_type(),
                "h_curr and h_prev must share shape and dtype");
    TORCH_CHECK(outlier_thresh >= 0.0 && eps > 0.0 && hc_count >= 1,
                "outlier_thresh >= 0, eps > 0, hc_count >= 1 required");

    if (thinking_mask_opt.has_value() && thinking_mask_opt->defined() && thinking_mask_opt->numel() > 0) {
        const auto& tm = *thinking_mask_opt;
        TORCH_CHECK(tm.is_cuda() && tm.is_contiguous() && tm.dim() == 1 && tm.size(0) == h_curr.size(0),
                    "thinking_mask must be contiguous 1D [M] CUDA tensor");
        TORCH_CHECK(tm.scalar_type() == at::kBool || tm.scalar_type() == at::kByte,
                    "thinking_mask must be bool or uint8");
    }

    c10::cuda::CUDAGuard guard(h_curr.device());
    return fused_loopcd_hidden_blend_cuda(
        h_curr, h_prev, beta, rms_match, outlier_thresh,
        hc_count, eps, per_stream_outlier, per_stream_rms_match, thinking_mask_opt, out_opt);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_pass_lora_add", &fused_pass_lora_add,
          "SM121 adaptive fused/split pass-conditioned LoRA slice add (single-launch M<=4, split A/B M>=8)",
          py::arg("y"), py::arg("x"), py::arg("lora_a"), py::arg("lora_b"),
          py::arg("scale_vec") = py::none(), py::arg("scale") = 1.0, py::arg("out_offset") = 0,
          py::arg("scratch_tmp") = py::none(), py::arg("split_m_threshold") = 8);
    m.def("fused_echolock_early_exit_check", &fused_echolock_early_exit_check,
          "SM121 single-launch CUDA-graph-safe EchoLock convergence check (no host sync)",
          py::arg("h_cur"), py::arg("h_prev"), py::arg("tau"),
          py::arg("out_converged"), py::arg("out_ratio"),
          py::arg("eps") = 1e-6, py::arg("cos_min") = -2.0);
    m.def("fused_echolock_set_conditional", &fused_echolock_set_conditional,
          "SM121 CUDA-graph EchoLock check writing device-side cudaGraphSetConditional handle",
          py::arg("h_cur"), py::arg("h_prev"), py::arg("tau"),
          py::arg("out_converged"), py::arg("out_ratio"), py::arg("cond_handle"),
          py::arg("eps") = 1e-6, py::arg("cos_min") = -2.0, py::arg("invert_to_continue") = true);
    m.def("fused_loopcd_hidden_blend", &fused_loopcd_hidden_blend,
          "SM121 single-launch LoopCD-Hidden extrapolation + outlier guard + RMS match",
          py::arg("h_curr"), py::arg("h_prev"), py::arg("beta"),
          py::arg("rms_match") = true, py::arg("outlier_thresh") = 8.0,
          py::arg("hc_count") = 4, py::arg("eps") = 1e-6,
          py::arg("per_stream_outlier") = true, py::arg("per_stream_rms_match") = false,
          py::arg("thinking_mask") = py::none(), py::arg("out") = py::none());

    py::class_<EchoLockConditionalGraph>(m, "EchoLockConditionalGraph")
        .def(py::init<>())
        .def("create_conditional_handle", &EchoLockConditionalGraph::create_conditional_handle,
             py::arg("default_value") = 0, py::arg("assign_default") = true)
        .def("begin_stage_capture", &EchoLockConditionalGraph::begin_stage_capture)
        .def("end_stage_capture", &EchoLockConditionalGraph::end_stage_capture)
        .def("begin_if_capture", &EchoLockConditionalGraph::begin_if_capture, py::arg("cond_handle"))
        .def("end_if_capture", &EchoLockConditionalGraph::end_if_capture)
        .def("instantiate", &EchoLockConditionalGraph::instantiate)
        .def("replay", &EchoLockConditionalGraph::replay)
        .def("num_nodes", &EchoLockConditionalGraph::num_nodes)
        .def("num_handles", &EchoLockConditionalGraph::num_handles);
}
