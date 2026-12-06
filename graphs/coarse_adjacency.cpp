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

struct ChildNeighborhood
{
    ParentLookup lookup;
    const int *ci, *cj, *code, *fi, *fj, *oi, *oj, *incoming;

    template <typename Visit>
    MFEM_HOST_DEVICE void VisitRow(int p, Visit visit) const
    {
        for (int k = ci[p]; k < ci[p+1]; ++k)
        {
            const int e = code ? code[cj[k]] : cj[k];
            if (e >= 0)
            {
                for (int j = fi[e]; j < fi[e+1]; ++j)
                { if (!visit(lookup.local[fj[j]])) { return; } }
                for (int j = oi[e]; j < oi[e+1]; ++j)
                { if (!visit(lookup.Get(oj[j]))) { return; } }
            }
            else
            {
                const int pos = -1-e, end = pos+5+incoming[pos+4];
                for (int j = pos+5; j < end; ++j)
                { if (!visit(lookup.Get(incoming[j]))) { return; } }
            }
        }
    }
};

MFEM_HOST_DEVICE bool Insert(int other, int *hash, int capacity)
{
    int k = unsigned(other)%capacity;
    while (hash[k] >= 0 && hash[k] != other) { if (++k == capacity) { k = 0; } }
    if (hash[k] >= 0) { return false; }
    hash[k] = other;
    return true;
}
}

bool BuildDeviceAdjacency(int first_fine, int first_coarse,
    const Table &fine, const Table &off_rank, const Table &children,
    const Array<int> &child_codes, const Array<int> &parents,
    const std::vector<int> &received, std::vector<std::pair<int,int>> &ghost_parents,
    Table &local, Table &remote)
{
    const int ne = children.Size();
    size_t free = 0, total = 0;
    Device::DeviceMem(&free,&total);
    const bool small_rows = ne <= std::numeric_limits<int>::max()/slots &&
                            size_t(ne)*slots*sizeof(int) <= free/2;
    std::sort(ghost_parents.begin(), ghost_parents.end());
    Array<int> keys(ghost_parents.size()), values(ghost_parents.size());
    for (int i = 0; i < keys.Size(); ++i)
    {
        keys[i] = ghost_parents[i].first;
        values[i] = ghost_parents[i].second;
    }
    Array<int> records(const_cast<int*>(received.data()), received.size());
    const ParentLookup lookup{parents.Read(), keys.Read(), values.Read(),
                              first_fine, fine.Size(), keys.Size()};
    const auto ci = children.ReadI(), cj = children.ReadJ(), code = child_codes.Read();
    const auto fi = fine.ReadI(), fj = fine.ReadJ(), oi = off_rank.ReadI(), oj = off_rank.ReadJ();
    const int *incoming = records.Read();
    const ChildNeighborhood rows{lookup,ci,cj,code,fi,fj,oi,oj,incoming};
    Array<int> neighbors(small_rows ? ne*slots : 0), local_counts(ne+1), remote_counts(ne+1);
    int *distinct = neighbors.Write(), *lc = local_counts.Write(), *rc = remote_counts.Write();
    Array<int> overflow(1);
    overflow[0] = 0;
    int *failed = overflow.ReadWrite();
    mfem::forall(ne+1, [=] MFEM_HOST_DEVICE(int p)
    {
        if (p == ne) { lc[0] = rc[0] = 0; return; }
        if (!small_rows) { lc[p+1] = -1; return; }
        int hash[slots], size = 0;
        for (int i = 0; i < slots; ++i) { hash[i] = -1; }
        rows.VisitRow(p,[&](int other)
        {
            if (other != first_coarse+p && Insert(other,hash,slots)) { ++size; }
            return size < slots;
        });
        if (size == slots) { AtomicAdd(*failed,1); lc[p+1] = -1; return; }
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

    // Several disconnected components can occupy each neighboring voxel.
    // Allocate larger hash rows only where the fixed-size fast path overflowed.
    Array<int64_t> wide_offsets;
    Array<int> wide_entries;
    if (!small_rows || overflow.HostRead()[0])
    {
        wide_offsets.SetSize(ne+1);
        auto offsets = wide_offsets.Write();
        mfem::forall(ne+1,[=] MFEM_HOST_DEVICE(int p)
        {
            if (p == ne) { offsets[0] = 0; return; }
            int64_t count = 0;
            if (lc[p+1] < 0)
            {
                rows.VisitRow(p,[&](int other) { count += other != first_coarse+p; return true; });
            }
            offsets[p+1] = count;
        });
        InclusiveScan(true,offsets,offsets,ne+1);
        Array<int64_t> required(1);
        auto capacity = required.Write();
        mfem::forall(1,[=] MFEM_HOST_DEVICE(int) { *capacity = offsets[ne]; });
        const auto n = required.HostRead()[0];
        Device::DeviceMem(&free,&total);
        if (n > std::numeric_limits<int>::max() || size_t(n)*sizeof(int) > free/2) { return false; }
        wide_entries.SetSize(n);
        auto entries = wide_entries.Write();
        mfem::forall(ne,[=] MFEM_HOST_DEVICE(int p)
        {
            if (lc[p+1] >= 0) { return; }
            const int cap = offsets[p+1]-offsets[p];
            int nl = 0, nr = 0;
            if (cap)
            {
                int *hash = entries+offsets[p];
                for (int i = 0; i < cap; ++i) { hash[i] = -1; }
                rows.VisitRow(p,[&](int other)
                {
                    if (other != first_coarse+p && Insert(other,hash,cap))
                    {
                        if (other >= first_coarse && other < first_coarse+ne) { ++nl; }
                        else { ++nr; }
                    }
                    return true;
                });
            }
            lc[p+1] = nl;
            rc[p+1] = nr;
        });
    }
    InclusiveScan(true, lc, lc, ne+1);
    InclusiveScan(true, rc, rc, ne+1);
    const int *li = local_counts.HostRead(), *ri = remote_counts.HostRead();
    local.SetDims(ne, li[ne]);
    remote.SetDims(ne, ri[ne]);
    std::copy_n(li, ne+1, local.HostWriteI());
    std::copy_n(ri, ne+1, remote.HostWriteI());
    int *lj = local.WriteJ(), *rj = remote.WriteJ();
    const auto wide = wide_offsets.Read();
    const auto entries = wide_entries.Read();
    mfem::forall(ne, [=] MFEM_HOST_DEVICE(int p)
    {
        int l = lc[p], r = rc[p];
        const bool use_wide = wide && wide[p+1] != wide[p];
        const int count = use_wide ? int(wide[p+1]-wide[p]) : lc[p+1]-l + rc[p+1]-r;
        for (int j = 0; j < count; ++j)
        {
            const int other = use_wide ? entries[wide[p]+j] : distinct[p*slots+j];
            if (other < 0) { continue; }
            if (other >= first_coarse && other < first_coarse+ne) { lj[l++] = other-first_coarse; }
            else { rj[r++] = other; }
        }
    });
    return true;
}
