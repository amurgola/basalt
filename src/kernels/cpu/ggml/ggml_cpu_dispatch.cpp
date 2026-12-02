// Picks the AVX-512 or the AVX2 build of the extracted ggml dot products for this CPU (see ggml_cpu_dots.c).
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/platform/compiler.hpp"

#if !BASALT_HOST_X86
// Not x86-64: ggml_cpu_dots.c (AVX2 at least) is not in the build, so no type has a CPU dot product here and the
// MXFP8 rows, which are reached only for experts in system RAM, stop with the reason (unsupported_host.cpp).
#include <cstdlib>

#include "basalt/log.hpp"

extern "C" {
const ggml_type_traits_cpu* ggml_get_type_traits_cpu(ggml_type) { return nullptr; }

void ggml_mxfp8_q8_0_prep(int, const void*, float*) {
    basalt::log::error("basalt", "ggml_mxfp8_q8_0_prep: the CPU row kernels are x86-64 and this host is not");
    std::abort();
}

void ggml_mxfp8_q8_0_rows(int, const void*, size_t, const float* const*, int, float* const*, int, int) {
    basalt::log::error("basalt", "ggml_mxfp8_q8_0_rows: the CPU row kernels are x86-64 and this host is not");
    std::abort();
}
}
#else

extern "C" {
const ggml_type_traits_cpu* ggml_get_type_traits_cpu_avx2(ggml_type type);
const ggml_type_traits_cpu* ggml_get_type_traits_cpu_avx512(ggml_type type);

const ggml_type_traits_cpu* ggml_get_type_traits_cpu(ggml_type type) {
    namespace cpu = basalt::kernels::cpu;
    static const bool avx512 = cpu::cpu_avx512_ok();
    static const bool avx2 = cpu::cpu_avx2_ok();
    if (avx512) return ggml_get_type_traits_cpu_avx512(type);
    if (avx2) return ggml_get_type_traits_cpu_avx2(type);
    return nullptr;
}

void ggml_mxfp8_q8_0_prep(int n, const void* y, float* out) {
    static const bool avx512 = basalt::kernels::cpu::cpu_avx512_ok();
    if (avx512) ggml_mxfp8_q8_0_prep_avx512(n, y, out);
    else ggml_mxfp8_q8_0_prep_avx2(n, y, out);
}

void ggml_mxfp8_q8_0_rows(int n, const void* w, size_t stride, const float* const* prep, int nt, float* const* out,
                          int r0, int r1) {
    static const bool avx512 = basalt::kernels::cpu::cpu_avx512_ok();
    if (avx512) ggml_mxfp8_q8_0_rows_avx512(n, w, stride, prep, nt, out, r0, r1);
    else ggml_mxfp8_q8_0_rows_avx2(n, w, stride, prep, nt, out, r0, r1);
}
}
#endif
