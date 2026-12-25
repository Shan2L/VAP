// Peak arithmetic of every visible GPU for one data type; operands stay in registers.
// Built once per type with -DTYPE_<name>.
#include "matrix.h"

#if defined(TYPE_fp32)
#define CHAINS 24
#else
#define CHAINS 8
#endif
#define LOOPS 2048
#define BLOCK 256
#define BYTES 65536

#if defined(TYPE_fp32)
#define OPS_PER_BLOCK (2.0 * BLOCK)
#else
// Every wave of 32 threads multiplies two 16 x 16 matrices.
#define OPS_PER_BLOCK (2.0 * 16 * 16 * 16 * BLOCK / 32)
#endif

__global__ void burn(const void* data, float* out) {
#ifdef __HIP_DEVICE_COMPILE__
  const int id = threadIdx.x;
#if defined(TYPE_fp32)
  // Compilers rarely pair these multiply-adds, so both halves are written out.
  const float* in = (const float*)data + id;
  float x = 0;
  asm volatile(
      "v_mov_b32 v32, %1\n v_mov_b32 v33, %2\n v_mov_b32 v34, %3\n v_mov_b32 v35, %4\n"
      ".set i, 0\n .rept 24\n v_mov_b32 v[i], 0\n .set i, i + 1\n .endr\n"
      "s_mov_b32 s20, %5\n"
      "1:\n .set i, 0\n .rept 12\n"
      "v_dual_fmac_f32 v[i], v32, v34 :: v_dual_fmac_f32 v[i + 1], v33, v35\n"
      ".set i, i + 2\n .endr\n"
      "s_sub_u32 s20, s20, 1\n s_cmp_lg_u32 s20, 0\n s_cbranch_scc1 1b\n"
      "v_mov_b32 %0, v0\n"
      : "=v"(x)
      : "v"(in[0]), "v"(in[BLOCK]), "v"(in[2 * BLOCK]), "v"(in[3 * BLOCK]), "i"(LOOPS)
      : "s20", "scc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9",
        "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20",
        "v21", "v22", "v23", "v32", "v33", "v34", "v35");
  if (x == 1234567.0f) out[0] = x;
#else
  const vec* in = (const vec*)data + id;
  vec a[2] = {in[0], in[BLOCK]}, b[2] = {in[2 * BLOCK], in[3 * BLOCK]};
  acc x[CHAINS];
  for (int i = 0; i < CHAINS; i++) x[i] = 0;
  for (int n = 0; n < LOOPS; n++)
#pragma unroll
    for (int i = 0; i < CHAINS; i++) x[i] = STEP(a[i & 1], b[(i >> 1) & 1], x[i]);
  acc sum = 0;
  for (int i = 0; i < CHAINS; i++) sum += x[i];
  if (sum[0] == 1234567) out[0] = 1;
#endif
#endif
}

int main() {
  int count = 0;
  CHECK(hipGetDeviceCount(&count));
  auto bytes = operands(BYTES);
  std::vector<hipEvent_t> first(count), last(count);
  std::vector<void*> data(count), out(count);
  std::vector<int> blocks(count), rounds(count, 8);
  for (int i = 0; i < count; i++) {
    CHECK(hipSetDevice(i));
    hipDeviceProp_t props;
    CHECK(hipGetDeviceProperties(&props, i));
    CHECK(hipMalloc(&data[i], BYTES));
    CHECK(hipMalloc(&out[i], 64));
    CHECK(hipMemcpy(data[i], bytes.data(), BYTES, hipMemcpyHostToDevice));
    CHECK(hipEventCreate(&first[i]));
    CHECK(hipEventCreate(&last[i]));
    blocks[i] = props.multiProcessorCount * 32;
  }
  // The first pass finds out how many launches fill a second.
  for (int pass = 0; pass < 2; pass++) {
    for (int i = 0; i < count; i++) {
      CHECK(hipSetDevice(i));
      CHECK(hipEventRecord(first[i], 0));
      for (int n = 0; n < rounds[i]; n++)
        burn<<<blocks[i], BLOCK>>>(data[i], (float*)out[i]);
      CHECK(hipEventRecord(last[i], 0));
    }
    for (int i = 0; i < count; i++) {
      CHECK(hipSetDevice(i));
      CHECK(hipEventSynchronize(last[i]));
      float ms = 0;
      CHECK(hipEventElapsedTime(&ms, first[i], last[i]));
      double work = OPS_PER_BLOCK * CHAINS * LOOPS * blocks[i] * rounds[i];
      if (pass) printf("%.2f ", work / ms / 1e9);
      rounds[i] = (int)(1000 * rounds[i] / ms) + 1;
    }
  }
  printf("\n");
  return 0;
}
