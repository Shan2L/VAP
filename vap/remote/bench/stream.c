// Memory bandwidth between every CPU socket and every memory node (STREAM triad).
// Streaming stores, so 24 bytes per element is all the traffic there is.
#define _GNU_SOURCE
#include <immintrin.h>
#include <numa.h>
#include <omp.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>

#define COUNT (1ul << 27)

int main(void) {
  if (numa_available() < 0) return 1;
  cpu_set_t allowed;
  sched_getaffinity(0, sizeof allowed, &allowed);
  int nodes = numa_max_node() + 1;
  for (int cpu_node = 0; cpu_node < nodes; cpu_node++) {
    struct bitmask* mask = numa_allocate_cpumask();
    numa_node_to_cpus(cpu_node, mask);
    int cpus[4096], found = 0;
    for (int i = 0; i < 4096 && i < (int)mask->size; i++)
      if (numa_bitmask_isbitset(mask, i) && CPU_ISSET(i, &allowed)) cpus[found++] = i;
    if (!found) continue;
    for (int node = 0; node < nodes; node++) {
      long long unused;
      if (numa_node_size64(node, &unused) <= 0) continue;
      size_t bytes = COUNT * sizeof(double);
      double* a = numa_alloc_onnode(bytes, node);
      double* b = numa_alloc_onnode(bytes, node);
      double* c = numa_alloc_onnode(bytes, node);
      if (!a || !b || !c) return 2;
      double best = 0;
#pragma omp parallel num_threads(found)
      {
        cpu_set_t one;
        CPU_ZERO(&one);
        CPU_SET(cpus[omp_get_thread_num()], &one);
        sched_setaffinity(0, sizeof one, &one);
#pragma omp for schedule(static)
        for (size_t i = 0; i < COUNT; i++) a[i] = 0, b[i] = 1, c[i] = 2;
        for (int run = 0; run < 6; run++) {
          double start = omp_get_wtime();
#pragma omp barrier
#pragma omp for schedule(static)
          for (size_t i = 0; i < COUNT; i += 4) {
            __m256d sum = _mm256_add_pd(
                _mm256_load_pd(b + i),
                _mm256_mul_pd(_mm256_set1_pd(3), _mm256_load_pd(c + i)));
            _mm256_stream_pd(a + i, sum);
          }
#pragma omp master
          {
            double speed = 24.0 * COUNT / (omp_get_wtime() - start) / 1e9;
            if (run && speed > best) best = speed;
          }
#pragma omp barrier
        }
      }
      printf("%d %d %.1f\n", cpu_node, node, best);
      numa_free(a, bytes);
      numa_free(b, bytes);
      numa_free(c, bytes);
    }
  }
  return 0;
}
