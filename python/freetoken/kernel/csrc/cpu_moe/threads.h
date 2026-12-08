// Thread placement and spin helpers shared by the CPU MoE pool and the locked-layer fetch threads.
#pragma once

#include "common.h"

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#define CPU_MOE_HAS_AFFINITY 1
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define CPU_MOE_HAS_AFFINITY 2
#else
#define CPU_MOE_HAS_AFFINITY 0
#endif

namespace freetoken::cpu_moe {

inline void pin_this_thread(int cpu) {
#if CPU_MOE_HAS_AFFINITY == 1
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#elif CPU_MOE_HAS_AFFINITY == 2
  if (cpu >= 0 && cpu < 64) {
    SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(1ULL << cpu));
  }
#else
  (void)cpu;
#endif
}

inline void cpu_relax() {
#if CPU_MOE_X86
  _mm_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#endif
}

}  // namespace freetoken::cpu_moe
