// TurboQuant in-place MMA flash attention instance.

#include "../fattn-mma-f16.cuh"

#if GGML_CUDA_FA_Q4_0_TURBO2_0
DECL_FATTN_MMA_F16_CASE_KV2(128, 128, 32, 2, GGML_TYPE_Q4_0, GGML_TYPE_TURBO2_0);
DECL_FATTN_MMA_F16_CASE_KV2(256, 256, 32, 2, GGML_TYPE_Q4_0, GGML_TYPE_TURBO2_0);
#endif
