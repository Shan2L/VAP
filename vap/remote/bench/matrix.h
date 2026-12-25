// Matrix instructions of gfx11 and gfx12 for the data type chosen with -DTYPE_<name>.
#pragma once
#include <hip/hip_runtime.h>

#include <cstdio>
#include <random>
#include <vector>

#ifdef __HIP_DEVICE_COMPILE__
#define VEC(type, count) type __attribute__((ext_vector_type(count)))
typedef VEC(float, 8) floats;
typedef VEC(int, 8) ints;
#ifdef __GFX12__
#define WMMA(name) __builtin_amdgcn_wmma_##name##_w32_gfx12
#define WIDE 8
typedef VEC(int, 2) bytes8;
typedef int bits4;
#else
#define WMMA(name) __builtin_amdgcn_wmma_##name##_w32
#define WIDE 16
typedef VEC(int, 4) bytes8;
typedef VEC(int, 2) bits4;
#endif
#if defined(TYPE_fp16)
typedef VEC(_Float16, WIDE) vec;
typedef floats acc;
#define STEP(a, b, c) WMMA(f32_16x16x16_f16)(a, b, c)
#elif defined(TYPE_bf16)
typedef VEC(__bf16, WIDE) vec;
typedef floats acc;
#define STEP(a, b, c) WMMA(f32_16x16x16_bf16)(a, b, c)
#elif defined(TYPE_fp8)
typedef bytes8 vec;
typedef floats acc;
#define STEP(a, b, c) WMMA(f32_16x16x16_fp8_fp8)(a, b, c)
#elif defined(TYPE_int8)
typedef bytes8 vec;
typedef ints acc;
#define STEP(a, b, c) WMMA(i32_16x16x16_iu8)(1, a, 1, b, c, 0)
#elif defined(TYPE_int4)
typedef bits4 vec;
typedef ints acc;
#define STEP(a, b, c) WMMA(i32_16x16x16_iu4)(1, a, 1, b, c, 0)
#endif
#endif

// Random operands: constant ones draw less power and would look faster.
static std::vector<char> operands(size_t count) {
  std::vector<char> bytes(count);
  std::mt19937 gen(7);
  std::uniform_real_distribution<float> real(-0.9f, 0.9f);
#if defined(TYPE_fp32)
  for (size_t i = 0; i < count / 4; i++) ((float*)bytes.data())[i] = real(gen);
#elif defined(TYPE_fp16)
  for (size_t i = 0; i < count / 2; i++) ((_Float16*)bytes.data())[i] = real(gen);
#elif defined(TYPE_bf16)
  for (size_t i = 0; i < count / 2; i++) {
    union { float f; unsigned u; } value = {real(gen)};
    ((unsigned short*)bytes.data())[i] = value.u >> 16;
  }
#elif defined(TYPE_fp8)
  for (char& byte : bytes) byte = (gen() & 0x80) | (gen() % 0x40);
#else
  for (char& byte : bytes) byte = gen();
#endif
  return bytes;
}

#define CHECK(call)                                                      \
  if (hipError_t e = (call)) {                                           \
    fprintf(stderr, "error: %s: %s\n", #call, hipGetErrorString(e));     \
    return 1;                                                            \
  }
