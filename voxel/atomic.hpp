#pragma once

#include "config/config.hpp"

namespace voxel
{
MFEM_HOST_DEVICE inline int FetchOr(int &value, int bits)
{
#ifdef MFEM_DEVICE_COMPILE
    return atomicOr(&value, bits);
#else
    int old;
#ifdef MFEM_USE_OPENMP
    #pragma omp atomic capture
#endif
    { old = value; value |= bits; }
    return old;
#endif
}

MFEM_HOST_DEVICE inline void AtomicMin(int &value, int candidate)
{
#ifdef MFEM_DEVICE_COMPILE
    atomicMin(&value, candidate);
#elif defined(MFEM_USE_OPENMP)
    int old = __atomic_load_n(&value, __ATOMIC_RELAXED);
    while (candidate < old &&
           !__atomic_compare_exchange_n(&value, &old, candidate, false,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED)) { }
#else
    if (candidate < value) { value = candidate; }
#endif
}
}
