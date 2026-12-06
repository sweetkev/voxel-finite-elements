#include "lattice.hpp"
#include "general/forall.hpp"
#include "general/scan.hpp"
#include <climits>
#include <limits>
#include <unistd.h>

using namespace mfem;

static size_t WorkspaceBudget()
{
    if (Device::Allows(Backend::CUDA_MASK | Backend::HIP_MASK))
    {
        size_t free = 0, total = 0;
        Device::DeviceMem(&free, &total);
        return free/2;
    }
#ifdef _SC_AVPHYS_PAGES
    const long pages = sysconf(_SC_AVPHYS_PAGES), page_size = sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_size > 0) { return size_t(pages)*size_t(page_size)/2; }
#endif
    return std::numeric_limits<size_t>::max();
}

VoxelLattice::VoxelLattice(const int bounds[6], size_t cells)
{
    // Two int arrays per lattice position plus headroom for output and scans.
    const size_t limit = std::min({size_t(INT_MAX), WorkspaceBudget()/(2*sizeof(int)),
                                   std::max(size_t(4096), 16*cells)});
    size_t volume = 1;
    for (int d = 0; d < 3; ++d)
    {
        const int64_t n = int64_t(bounds[d+3])-bounds[d]+1;
        if (n <= 0 || size_t(n) > limit/volume) { return; }
        lo[d] = bounds[d];
        extent[d] = n;
        volume *= n;
    }
    size = volume;
}

int NumberOccupied(const Array<int> &masks, Array<int> &numbers)
{
    const int n = masks.Size();
    numbers.SetSize(n);
    if (!n) { return 0; }
    const int *m = masks.Read();
    int *ids = numbers.Write();
    mfem::forall(n, [=] MFEM_HOST_DEVICE(int i) { ids[i] = m[i] != 0; });
    InclusiveScan(true, ids, ids, n);
    Array<int> total(1);
    int *sum = total.Write();
    mfem::forall(1, [=] MFEM_HOST_DEVICE(int) { *sum = ids[n-1]; });
    return total.HostRead()[0];
}
