// src/kernels/cpu/unsupported_host.cpp - the CPU row kernels on a host that is not x86-64 (aarch64).
//
// Every CPU row kernel of the engine is written in AVX2 or AVX-512 intrinsics (expert.cpp, the q2_, iq_, kq_ and
// nvfp4_ files, the extracted ggml dot products), and on another host none of those files is compiled. This file
// holds their entry points instead, so the pool, the native-expert dispatch and the tiers link unchanged: each
// "does this CPU have the kernel" question answers no, and a row call stops the process with the reason, because
// no path reaches one after those answers. What still runs on such a host is a model that computes on the GPU alone: a
// dense one. A mixture-of-experts pack does not load there, because its expert layout asks for each format's CPU dot.
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/iq_avx2.hpp"
#include "basalt/kernels/cpu/iq_avx512.hpp"
#include "basalt/kernels/cpu/kq_avx1.hpp"
#include "basalt/kernels/cpu/kq_avx2.hpp"
#include "basalt/kernels/cpu/nvfp4_avx2.hpp"
#include "basalt/kernels/cpu/nvfp4_avx512.hpp"

#include <cstdlib>

#include "basalt/log.hpp"

#if defined(__GNUC__)
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif

namespace basalt::kernels::cpu {
namespace {

[[noreturn]] void refuse(const char* kernel) {
    basalt::log::error("basalt", "%s: the CPU row kernels are x86-64 (AVX2 / AVX-512) and this host is not; "
                       "experts in system RAM need them, so keep every expert on a GPU here", kernel);
    std::abort();
}

}  // namespace

const char* CpuFeatures::reason() const {
    return "the CPU row kernels need x86-64 (AVX-512), and this host is not x86-64";
}

CpuFeatures cpu_features() { return {}; }

// expert.hpp
void act_quant_q8_1(const float* x, int n, ActQ& a) { refuse("act_quant_q8_1"); }
void q2_0_gguf_rows_multi(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
        float* const* out, int r0, int r1) { refuse("q2_0_gguf_rows_multi"); }
void q2_0_gguf_rows_multi_avx2(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
        float* const* out, int r0, int r1) { refuse("q2_0_gguf_rows_multi_avx2"); }
void q2_0_gguf_rows_multi_avx2_base(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
        float* const* out, int r0, int r1) { refuse("q2_0_gguf_rows_multi_avx2_base"); }
void q2_0_gguf_rows_multi_avx2_vnni(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt,
        float* const* out, int r0, int r1) { refuse("q2_0_gguf_rows_multi_avx2_vnni"); }
void act_quant_q8_1_avx2(const float* x, int n, ActQ& a) { refuse("act_quant_q8_1_avx2"); }

// iq_avx2.hpp
void quantize_q8_K_avx2(const float* x, void* dst, int64_t k) { refuse("quantize_q8_K_avx2"); }
bool iq256_supported(int ggml_type) noexcept { return false; }
void iq256_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
        int nt, float* const* ff, int r0, int r1) { refuse("iq256_gu_rows"); }
void iq256_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
        float* const* out, int r0, int r1) { refuse("iq256_rows"); }
void iq256_gu_rows_base(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
        const void* const* act, int nt, float* const* ff, int r0, int r1) { refuse("iq256_gu_rows_base"); }
void iq256_gu_rows_vnni(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
        const void* const* act, int nt, float* const* ff, int r0, int r1) { refuse("iq256_gu_rows_vnni"); }
void iq256_rows_base(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
        float* const* out, int r0, int r1) { refuse("iq256_rows_base"); }
void iq256_rows_vnni(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
        float* const* out, int r0, int r1) { refuse("iq256_rows_vnni"); }
void iq256_gu_rows_mode_base(int mode, int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
        const void* const* act, int nt, float* const* ff, int r0, int r1) { refuse("iq256_gu_rows_mode_base"); }
void iq256_gu_rows_mode_vnni(int mode, int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
        const void* const* act, int nt, float* const* ff, int r0, int r1) { refuse("iq256_gu_rows_mode_vnni"); }
void iq256_rows_mode_base(int mode, int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act,
        int nt, float* const* out, int r0, int r1) { refuse("iq256_rows_mode_base"); }
void iq256_rows_mode_vnni(int mode, int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act,
        int nt, float* const* out, int r0, int r1) { refuse("iq256_rows_mode_vnni"); }
bool iq4nl256_fits(int n) noexcept { return false; }
void iq4nl256_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt, float* const* out,
        int r0, int r1) { refuse("iq4nl256_down_rows"); }
void iq4nl256_down_rows_base(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt,
        float* const* out, int r0, int r1) { refuse("iq4nl256_down_rows_base"); }
void iq4nl256_down_rows_vnni(const uint8_t* w, size_t row_bytes, int n, const void* const* hq, int nt,
        float* const* out, int r0, int r1) { refuse("iq4nl256_down_rows_vnni"); }

// iq_avx512.hpp
void quantize_q8_K_avx512(const float* x, void* dst, int64_t k) { refuse("quantize_q8_K_avx512"); }
bool iq512_supported(int ggml_type) noexcept { return false; }
void iq512_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
        int nt, float* const* ff, int r0, int r1) { refuse("iq512_gu_rows"); }
void iq512_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
        float* const* out, int r0, int r1) { refuse("iq512_rows"); }
bool iq1s_512_fits(int n) noexcept { return false; }
void iq1s_512_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, bool scaled,
        float limit, const void* const* act, int nt, float* const* ff, int r0, int r1) { refuse("iq1s_512_gu_rows"); }
void iq1s_512_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
        int r0, int r1) { refuse("iq1s_512_rows"); }
bool iq_exact_512_supported(int ggml_type) noexcept { return false; }
void iq_exact_512_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg,
        float su, bool scaled, float limit, const void* const* act, int nt, float* const* ff, int r0,
        int r1) { refuse("iq_exact_512_gu_rows"); }
void iq_exact_512_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
        float* const* out, int r0, int r1) { refuse("iq_exact_512_rows"); }

// kq_avx1.hpp
void bf16_rows_dot_multi_avx1(const uint16_t* w, int rows, int cols, const float* x, int nt,
        float* out) { refuse("bf16_rows_dot_multi_avx1"); }

// kq_avx2.hpp
bool kq256_supported(int ggml_type) noexcept { return false; }
void kq256_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
        int nt, float* const* ff, int r0, int r1) { refuse("kq256_gu_rows"); }
void kq256_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
        float* const* out, int r0, int r1) { refuse("kq256_rows"); }
void bf16_rows_dot_multi(const uint16_t* w, int rows, int cols, const float* x, int nt,
        float* out) { refuse("bf16_rows_dot_multi"); }

// nvfp4_avx2.hpp
bool nvfp4_256_fits(int n_embd, int n_ff) noexcept { return false; }
void nvfp4_256_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
        const SwiGlu& glu, const void* const* act, int nt, float* const* ff, int r0,
        int r1) { refuse("nvfp4_256_gu_rows"); }
void nvfp4_256_down_rows(const uint8_t* w, size_t row_bytes, int n, float sd, const void* const* act, int nt,
        float* const* out, int r0, int r1) { refuse("nvfp4_256_down_rows"); }
void nvfp4_256_gu_rows_base(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
        const SwiGlu& glu, const void* const* act, int nt, float* const* ff, int r0,
        int r1) { refuse("nvfp4_256_gu_rows_base"); }
void nvfp4_256_gu_rows_vnni(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
        const SwiGlu& glu, const void* const* act, int nt, float* const* ff, int r0,
        int r1) { refuse("nvfp4_256_gu_rows_vnni"); }
void nvfp4_256_down_rows_base(const uint8_t* w, size_t row_bytes, int n, float sd, const void* const* act, int nt,
        float* const* out, int r0, int r1) { refuse("nvfp4_256_down_rows_base"); }
void nvfp4_256_down_rows_vnni(const uint8_t* w, size_t row_bytes, int n, float sd, const void* const* act, int nt,
        float* const* out, int r0, int r1) { refuse("nvfp4_256_down_rows_vnni"); }

// nvfp4_avx512.hpp
bool nvfp4_512_fits(int n_embd, int n_ff) noexcept { return false; }
void nvfp4_512_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su,
        const SwiGlu& glu, const void* const* act, int nt, float* const* ff, int r0,
        int r1) { refuse("nvfp4_512_gu_rows"); }
void nvfp4_512_down_rows(const uint8_t* w, size_t row_bytes, int n, float sd, const void* const* act, int nt,
        float* const* out, int r0, int r1) { refuse("nvfp4_512_down_rows"); }

}  // namespace basalt::kernels::cpu
