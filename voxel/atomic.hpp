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

MFEM_HOST_DEVICE inline int Load(int &value)
{
#ifdef MFEM_DEVICE_COMPILE
    return atomicAdd(&value, 0);
#elif defined(MFEM_USE_OPENMP)
    return __atomic_load_n(&value, __ATOMIC_RELAXED);
#else
    return value;
#endif
}

MFEM_HOST_DEVICE inline int CompareExchange(int &value, int expected, int desired)
{
#ifdef MFEM_DEVICE_COMPILE
    return atomicCAS(&value, expected, desired);
#elif defined(MFEM_USE_OPENMP)
    __atomic_compare_exchange_n(&value, &expected, desired, false,
                                __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    return expected;
#else
    const int old = value;
    if (old == expected) { value = desired; }
    return old;
#endif
}

MFEM_HOST_DEVICE inline void AtomicMin(int &value, int candidate)
{
#ifdef MFEM_DEVICE_COMPILE
    atomicMin(&value, candidate);
#else
    int old = Load(value);
    while (candidate < old)
    {
        const int observed = CompareExchange(value, old, candidate);
        if (observed == old) { break; }
        old = observed;
    }
#endif
}
}
