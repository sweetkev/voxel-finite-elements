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

// Typical rows fit in one thread's small hash table. Wide rows can occur
// when neighboring cells contain many disconnected components. Enumerate
// their occupied 64-ID ranges without allocating scratch proportional to
// the number of fine edges. Both passes use exactly the same deduplication.
template <typename Emit>
MFEM_HOST_DEVICE void DistinctNeighbors(const ChildNeighborhood &rows, int p, int self,
                                        Emit emit)
{
    int hash[slots], count = 0;
    for (int i = 0; i < slots; ++i) { hash[i] = -1; }
    rows.VisitRow(p, [&](int other)
    {
        if (other == self) { return true; }
        int k = other % slots;
        while (hash[k] >= 0 && hash[k] != other) { k = (k+1) % slots; }
        if (hash[k] < 0) { hash[k] = other; ++count; }
        return count < slots;
    });
    if (count < slots)
    {
        for (int id : hash) { if (id >= 0) { emit(id); } }
        return;
    }

    constexpr int end = std::numeric_limits<int>::max();
    int bucket = 0;
    while (bucket != end)
    {
        uint64_t mask = 0;
        int next = end;
        rows.VisitRow(p, [&](int other)
        {
            if (other == self) { return true; }
            const int k = other / 64;
            if (k == bucket) { mask |= uint64_t(1) << (other % 64); }
            else if (k > bucket && k < next) { next = k; }
            return true;
        });
        for (int bit = 0; mask; ++bit, mask >>= 1)
        {
            if (mask & 1) { emit(bucket*64 + bit); }
        }
        bucket = next;
    }
}
}

void BuildCoarseAdjacency(int first_fine, int first_coarse,
    const Table &fine, const Table &off_rank, const Table &children,
    const Array<int> &child_codes, const Array<int> &parents,
    const std::vector<int> &received, std::vector<std::pair<int,int>> &ghost_parents,
    Table &local, Table &remote)
{
    const int ne = children.Size();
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
    Array<int> local_counts(ne+1), remote_counts(ne+1);
    auto lc = local_counts.Write(), rc = remote_counts.Write();
    mfem::forall(ne+1, [=] MFEM_HOST_DEVICE(int p)
    {
        if (p == ne) { lc[0] = rc[0] = 0; return; }
        int nl = 0, nr = 0;
        DistinctNeighbors(rows,p,first_coarse+p,[&](int id)
        {
            if (id >= first_coarse && id < first_coarse+ne) { ++nl; }
            else { ++nr; }
        });
        lc[p+1] = nl;
        rc[p+1] = nr;
    });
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
        DistinctNeighbors(rows,p,first_coarse+p,[&](int id)
        {
            if (id >= first_coarse && id < first_coarse+ne) { lj[l++] = id-first_coarse; }
            else { rj[r++] = id; }
        });
    });
}
