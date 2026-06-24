// Copyright (c) 2026.
// First-cut FP8 block-sparse forward instantiation for SM90, hdim=128.

#include "flash_fwd_launch_template.h"

#ifndef FLASHATTENTION_DISABLE_FP8
#ifndef FLASHATTENTION_DISABLE_HDIM128
void run_mha_fwd_sparse_fp8_hdim128(Flash_fwd_params &params, cudaStream_t stream) {
    run_flash_fwd<90, 128, 128, 1, cutlass::float_e4m3_t, cutlass::bfloat16_t,
                  false, false, false, false, false, false, false, false, false, false,
                  true>(params, stream);
}
#endif
#endif
