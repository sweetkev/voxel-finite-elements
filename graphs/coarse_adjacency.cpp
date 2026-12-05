#include "coarse_adjacency.hpp"
#include "general/forall.hpp"
#include "general/scan.hpp"
#include <algorithm>
#include <limits>

using namespace mfem;

namespace
{
constexpr int slots = 64;

// Off-rank keys refer only to the small boundary of this rank's fine graph.
struct ParentLookup
{
    const int *local, *keys, *values;
    int first, local_count, ghost_count;
    MFEM_HOST_DEVICE int Get(int global) const
    {
        const int e = global-first;
        if (e >= 0 && e < local_count) { return local[e]; }
        int lo = 0, hi = ghost_count;
        while (lo < hi)
        {
            const int mid = lo + (hi-lo)/2;
            if (keys[mid] < global) { lo = mid+1; }
            else { hi = mid; }
        }
        return values[lo]; // all ghost parents were resolved by the owner exchange
    }
};

MFEM_HOST_DEVICE bool InsertNeighbor(int parent, int other, int *hash, int &size)
{
    if (other == parent) { return true; }
    int k = unsigned(other) % slots;
    while (hash[k] >= 0 && hash[k] != other) { k = (k+1)%slots; }
    if (hash[k] < 0) { hash[k] = other; ++size; }
    return size < slots;
}
}

bool BuildDeviceAdjacency(int first_fine, int first_coarse,
    const Table &fine, const Table &off_rank, const Table &children,
    const Array<int> &child_codes, const std::vector<int> &parents,
    const std::vector<int> &received, std::vector<std::pair<int,int>> &ghost_parents,
    Table &local, Table &remote)
{
    const int ne = children.Size();
    if (ne > std::numeric_limits<int>::max()/slots) { return false; }
    std::sort(ghost_parents.begin(), ghost_parents.end());
    Array<int> keys(ghost_parents.size()), values(ghost_parents.size());
    for (int i = 0; i < keys.Size(); ++i)
    {
        keys[i] = ghost_parents[i].first;
        values[i] = ghost_parents[i].second;
    }
    Array<int> fine_parents(const_cast<int*>(parents.data()), parents.size());
    Array<int> records(const_cast<int*>(received.data()), received.size());
    const ParentLookup lookup{fine_parents.Read(), keys.Read(), values.Read(),
                              first_fine, fine.Size(), keys.Size()};
    const auto ci = children.ReadI(), cj = children.ReadJ(), code = child_codes.Read();
    const auto fi = fine.ReadI(), fj = fine.ReadJ(), oi = off_rank.ReadI(), oj = off_rank.ReadJ();
    const int *incoming = records.Read();
    Array<int> neighbors(ne*slots), local_counts(ne+1), remote_counts(ne+1);
    int *distinct = neighbors.Write(), *lc = local_counts.Write(), *rc = remote_counts.Write();
    Array<int> overflow(1);
    overflow = 0;
    int *failed = overflow.ReadWrite();
    mfem::forall(ne+1, [=] MFEM_HOST_DEVICE(int p)
    {
        if (p == ne) { lc[0] = rc[0] = 0; return; }
        int hash[slots], size = 0;
        for (int i = 0; i < slots; ++i) { hash[i] = -1; }
        const int parent = first_coarse+p;
        for (int k = ci[p]; k < ci[p+1]; ++k)
        {
            const int e = code[cj[k]];
            if (e >= 0)
            {
                for (int j = fi[e]; j < fi[e+1]; ++j)
                {
                    if (!InsertNeighbor(parent, lookup.local[fj[j]], hash, size))
                    { AtomicAdd(*failed, 1); return; }
                }
                for (int j = oi[e]; j < oi[e+1]; ++j)
                {
                    if (!InsertNeighbor(parent, lookup.Get(oj[j]), hash, size))
                    { AtomicAdd(*failed, 1); return; }
                }
            }
            else
            {
                const int pos = -1-e;
                for (int j = 0; j < incoming[pos+4]; ++j)
                {
                    if (!InsertNeighbor(parent, lookup.Get(incoming[pos+5+j]), hash, size))
                    { AtomicAdd(*failed, 1); return; }
                }
            }
        }
        int count = 0, nlocal = 0;
        for (int i = 0; i < slots; ++i)
        {
            const int other = hash[i];
            if (other < 0) { continue; }
            int j = count++;
            while (j > 0 && hash[j-1] > other) { hash[j] = hash[j-1]; --j; }
            hash[j] = other;
            nlocal += other >= first_coarse && other < first_coarse+ne;
        }
        for (int i = 0; i < count; ++i) { distinct[p*slots+i] = hash[i]; }
        lc[p+1] = nlocal;
        rc[p+1] = size-nlocal;
    });
    if (overflow.HostRead()[0]) { return false; }
    InclusiveScan(true, lc, lc, ne+1);
    InclusiveScan(true, rc, rc, ne+1);
    const int *li = local_counts.HostRead(), *ri = remote_counts.HostRead();
    local.SetDims(ne, li[ne]);
    remote.SetDims(ne, ri[ne]);
    std::copy_n(li, ne+1, local.HostWriteI());
    std::copy_n(ri, ne+1, remote.HostWriteI());
    int *lj = local.WriteJ(), *rj = remote.WriteJ();
    mfem::forall(ne, [=] MFEM_HOST_DEVICE(int p)
    {
        int l = lc[p], r = rc[p];
        const int count = lc[p+1]-l + rc[p+1]-r;
        for (int j = 0; j < count; ++j)
        {
            const int other = distinct[p*slots+j];
            if (other >= first_coarse && other < first_coarse+ne) { lj[l++] = other-first_coarse; }
            else { rj[r++] = other; }
        }
    });
    // The existing connected-component and shared-DOF numbering uses host tables.
    local.HostReadJ();
    remote.HostReadJ();
    return true;
}
