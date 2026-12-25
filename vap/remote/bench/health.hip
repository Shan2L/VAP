// Health of every visible GPU: VRAM speed, repeated products that must not change,
// and VRAM that must keep what was written. One line per GPU.
#define TYPE_bf16
#include "matrix.h"

#include <algorithm>
#include <cinttypes>
#include <thread>

#define GIB (1ull << 30)
#define BLOCK 256
#define RUNS 3000
#define DATA (64u << 20)
#define STEPS 32

__global__ void triad(float4* c, const float4* a, const float4* b) {
  const size_t i = (size_t)blockIdx.x * BLOCK + threadIdx.x;
  const float4 x = a[i], y = b[i];
  c[i] = make_float4(x.x + 3 * y.x, x.y + 3 * y.y, x.z + 3 * y.z, x.w + 3 * y.w);
}

// 1 GiB in one launch: 65536 blocks of 256 threads with 16 words each.
__global__ void fill(unsigned* block, unsigned salt) {
  const unsigned id = blockIdx.x * BLOCK + threadIdx.x;
  for (unsigned n = 0; n < 16; n++) {
    const unsigned i = n * (65536u * BLOCK) + id;
    block[i] = i ^ salt;
  }
}

__global__ void verify(const unsigned* block, unsigned salt, unsigned* errors) {
  const unsigned id = blockIdx.x * BLOCK + threadIdx.x;
  unsigned wrong = 0;
  for (unsigned n = 0; n < 16; n++) {
    const unsigned i = n * (65536u * BLOCK) + id;
    wrong += block[i] != (i ^ salt);
  }
  if (wrong) atomicAdd(errors, wrong);
}

__global__ void product(const void* data, unsigned* out, const unsigned* first, unsigned* errors) {
#ifdef __HIP_DEVICE_COMPILE__
  const unsigned id = blockIdx.x * BLOCK + threadIdx.x, mask = DATA / sizeof(vec) - 1;
  const vec* in = (const vec*)data;
  acc x[4];
  for (int i = 0; i < 4; i++) x[i] = 0;
  for (unsigned n = 0; n < STEPS; n++) {
    const vec a = in[(id + n * 8192) & mask], b = in[(id + n * 8192 + 1048576) & mask];
    for (int r = 0; r < 24; r++) {
      x[0] = STEP(a, b, x[0]);
      x[1] = STEP(b, a, x[1]);
      x[2] = STEP(a, a, x[2]);
      x[3] = STEP(b, b, x[3]);
    }
  }
  unsigned wrong = 0;
  for (int i = 0; i < 4; i++)
    for (int k = 0; k < 8; k++) {
      const unsigned at = id * 32 + i * 8 + k, bits = __float_as_uint(x[i][k]);
      if (first) wrong |= bits != first[at];
      else out[at] = bits;
    }
  if (wrong) atomicAdd(errors, 1);
#endif
}

struct Result {
  hipDeviceProp_t props;
  double gb_s = 0;
  unsigned wrong = 0, errors = 0;
  uint64_t digest = 1469598103934665603ull;
  size_t gib = 0;
};

// Set by the argument "inject": one flipped bit in each test has to be found.
static bool inject = false;

static int speed(Result& result) {
  const size_t bytes = GIB / 2;
  void* x[3];
  hipEvent_t first, last;
  CHECK(hipEventCreate(&first));
  CHECK(hipEventCreate(&last));
  for (void*& p : x) {
    CHECK(hipMalloc(&p, bytes));
    CHECK(hipMemset(p, 0, bytes));
  }
  for (int round = 0; round < 4; round++) {
    CHECK(hipEventRecord(first, 0));
    for (int n = 0; n < 40; n++)
      triad<<<bytes / 16 / BLOCK, BLOCK>>>((float4*)x[0], (float4*)x[1], (float4*)x[2]);
    CHECK(hipEventRecord(last, 0));
    CHECK(hipEventSynchronize(last));
    float ms = 0;
    CHECK(hipEventElapsedTime(&ms, first, last));
    result.gb_s = std::max(result.gb_s, 40.0 * 3 * bytes / ms / 1e6);
  }
  for (void* p : x) CHECK(hipFree(p));
  return 0;
}

static int products(Result& result, const std::vector<char>& bytes, unsigned* errors) {
  const int blocks = result.props.multiProcessorCount * 16;
  const size_t size = (size_t)blocks * BLOCK * 32 * 4;
  void *data, *first;
  CHECK(hipMalloc(&data, DATA));
  CHECK(hipMalloc(&first, size));
  CHECK(hipMemcpy(data, bytes.data(), DATA, hipMemcpyHostToDevice));
  product<<<blocks, BLOCK>>>(data, (unsigned*)first, nullptr, errors);
  // A launch adds one per thread, so the counter is read before it can overflow.
  for (int run = 0; run < RUNS; run++) {
    if (inject && run == RUNS - 10) {
      unsigned word;
      CHECK(hipMemcpy(&word, first, 4, hipMemcpyDeviceToHost));
      word ^= 1;
      CHECK(hipMemcpy(first, &word, 4, hipMemcpyHostToDevice));
    }
    CHECK(hipMemset(errors, 0, 4));
    product<<<blocks, BLOCK>>>(data, nullptr, (unsigned*)first, errors);
    unsigned found = 0;
    CHECK(hipMemcpy(&found, errors, 4, hipMemcpyDeviceToHost));
    result.wrong += found > 0;
  }
  std::vector<unsigned> host(size / 4);
  CHECK(hipMemcpy(host.data(), first, size, hipMemcpyDeviceToHost));
  for (unsigned word : host) result.digest = (result.digest ^ word) * 1099511628211ull;
  CHECK(hipFree(data));
  CHECK(hipFree(first));
  return 0;
}

static int memory(Result& result, unsigned* errors) {
  size_t free = 0, total = 0;
  CHECK(hipMemGetInfo(&free, &total));
  std::vector<unsigned*> blocks;
  for (size_t want = free * 8 / 10 / GIB; blocks.size() < want;) {
    void* p = nullptr;
    if (hipMalloc(&p, GIB) != hipSuccess) break;
    blocks.push_back((unsigned*)p);
  }
  CHECK(hipMemset(errors, 0, 4));
  for (unsigned flip : {0u, ~0u}) {
    for (size_t i = 0; i < blocks.size(); i++)
      fill<<<65536, BLOCK>>>(blocks[i], (unsigned)i * 0x9e3779b9u ^ flip);
    if (inject && flip) CHECK(hipMemset((char*)blocks.back() + GIB / 3, 1, 1));
    for (size_t i = 0; i < blocks.size(); i++)
      verify<<<65536, BLOCK>>>(blocks[i], (unsigned)i * 0x9e3779b9u ^ flip, errors);
  }
  CHECK(hipMemcpy(&result.errors, errors, 4, hipMemcpyDeviceToHost));
  result.gib = blocks.size();
  for (unsigned* p : blocks) CHECK(hipFree(p));
  return 0;
}

static int card(int index, Result& result, const std::vector<char>& bytes) {
  void* errors;
  CHECK(hipSetDevice(index));
  CHECK(hipGetDeviceProperties(&result.props, index));
  CHECK(hipMalloc(&errors, 4));
  CHECK(hipMemset(errors, 0, 4));
  return speed(result) || products(result, bytes, (unsigned*)errors) ||
         memory(result, (unsigned*)errors);
}

int main(int argc, char**) {
  inject = argc > 1;
  int count = 0;
  CHECK(hipGetDeviceCount(&count));
  const auto bytes = operands(DATA);
  std::vector<Result> results(count);
  std::vector<int> failed(count, 1);
  std::vector<std::thread> threads;
  for (int i = 0; i < count; i++)
    threads.emplace_back([&, i] { failed[i] = card(i, results[i], bytes); });
  for (auto& thread : threads) thread.join();
  for (int i = 0; i < count; i++) {
    if (failed[i]) return 1;
    const Result& r = results[i];
    printf("%04x:%02x:%02x.0|%.1f|%d|%u|%016" PRIx64 "|%u|%zu|%s\n", r.props.pciDomainID,
           r.props.pciBusID, r.props.pciDeviceID, r.gb_s, RUNS, r.wrong, r.digest, r.errors,
           r.gib, r.props.name);
  }
  return 0;
}
