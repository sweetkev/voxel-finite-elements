#include "voxel_coarsening.hpp"
#include "lattice.hpp"
#include "atomic.hpp"
#include "exchange.hpp"
#include "general/forall.hpp"
#include "general/reducers.hpp"
#include "general/scan.hpp"
#include <climits>
#ifdef MFEM_USE_CUDA_OR_HIP
#include <thrust/execution_policy.h>
#include <thrust/sort.h>
#endif

using namespace mfem;
using namespace std;

namespace
{
struct Record { CellCoordinates cell; int value; };
struct Update { Record record; int sender; };

struct Box
{
    int lo[3], hi[3];

    MFEM_HOST_DEVICE bool Contains(const Record &r) const
    {
        for (int d = 0; d < 3; ++d)
        { if (r.cell[d] < lo[d] || r.cell[d] > hi[d]) { return false; } }
        return true;
    }

    bool Intersects(const Box &b) const
    {
        for (int d = 0; d < 3; ++d)
        { if (hi[d] < b.lo[d] || b.hi[d] < lo[d]) { return false; } }
        return true;
    }
};

// Select interface records on the active backend. MPI sees just the compact
// packets and the small per-rank boxes.
Array<Update> ExchangeRecords(MPI_Comm comm, int rank, const vector<Box> &boxes,
                              const Array<Record> &records)
{
    const int ranks = boxes.size();
    vector<vector<int>> send(ranks);
    Array<Record> selected;
    Array<int> count(1);
    for (int r = 0; r < ranks; ++r)
    {
        const Box target = boxes[r];
        if (r == rank || !records.Size() || !boxes[rank].Intersects(target)) { continue; }
        selected.SetSize(records.Size());
        CopyIf(true, records.Read(), selected.Write(), count.Write(), records.Size(),
               [=] MFEM_HOST_DEVICE(const Record &rec) { return target.Contains(rec); });
        selected.SetSize(count.HostRead()[0]);
        if (!selected.Size()) { continue; }
        const auto packet = selected.HostRead();
        send[r].reserve(size_t(4)*selected.Size());
        for (int i = 0; i < selected.Size(); ++i)
        {
            const auto &rec = packet[i];
            send[r].insert(send[r].end(), {rec.cell[0],rec.cell[1],rec.cell[2],rec.value});
        }
    }
    vector<int> counts;
    auto recv = Exchange(comm,send,counts);
    Array<Update> result(recv.size()/4);
    for (int r = 0, pos = 0; r < ranks; ++r)
    {
        const int end = pos+counts[r];
        for (; pos < end; pos += 4)
        { result[pos/4] = {{{recv[pos],recv[pos+1],recv[pos+2]},recv[pos+3]},r}; }
    }
    return result;
}

struct Key
{
    CellCoordinates cell;
    MFEM_HOST_DEVICE bool operator<(const Key &other) const
    {
        for (int d = 2; d >= 0; --d)
        {
            if (cell[d] != other.cell[d]) { return cell[d] < other.cell[d]; }
        }
        return false;
    }
    MFEM_HOST_DEVICE bool operator==(const Key &other) const
    { return CellIndex(cell) == CellIndex(other.cell); }
};

Array<Key> SortUnique(Array<Key> &keys)
{
    if (!keys.Size()) { return {}; }
#ifdef MFEM_USE_CUDA_OR_HIP
    if (Device::Allows(Backend::CUDA_MASK | Backend::HIP_MASK))
    {
        auto ptr = keys.ReadWrite();
        thrust::sort(thrust::device, ptr, ptr+keys.Size());
    }
    else
#endif
    {
        auto ptr = keys.HostReadWrite();
        std::sort(ptr, ptr+keys.Size());
    }
    Array<Key> unique(keys.Size());
    Array<int> count(1);
    CopyUnique(true, keys.Read(), unique.Write(), count.Write(), keys.Size());
    unique.SetSize(count.HostRead()[0]);
    return unique;
}

// The same numbering and adjacency kernels index a compact lattice directly
// or binary-search sorted occupied coordinates on a sparse partition.
struct CellSlots
{
    VoxelLattice box;
    const Key *keys;
    int size;

    MFEM_HOST_DEVICE int Index(const CellIndex &cell) const
    {
        if (box.size) { return box.Index(cell); }
        const Key key{cell.ijk};
        int lo = 0, hi = size;
        while (lo < hi)
        {
            const int mid = lo + (hi-lo)/2;
            if (keys[mid] < key) { lo = mid+1; }
            else { hi = mid; }
        }
        return lo < size && keys[lo] == key ? lo : -1;
    }
    MFEM_HOST_DEVICE CellIndex Position(int slot) const
    { return box.size ? box.Position(slot) : CellIndex(keys[slot].cell); }
};

struct Contacts
{
    int mask[27]{};
    explicit Contacts(int dim)
    {
        for (int k = 0; k < 27; ++k)
        {
            const int delta[] = {k%3-1,k/3%3-1,k/9-1};
            if (k == 13 || (dim == 2 && delta[2])) { continue; }
            for (int j = 0; j < (1 << dim); ++j)
            {
                bool touches = true;
                for (int d = 0; d < dim; ++d)
                {
                    const int upper = (CornerBits(j) >> d)&1;
                    touches &= !delta[d] || upper == (delta[d] > 0);
                }
                if (touches) { mask[k] |= 1 << j; }
            }
        }
    }
};

struct MaskAdjacency
{
    CellSlots slots;
    Contacts contacts;
    const int *mask, *ids;
    const Record *owned;
    int first, end;
    MFEM_HOST_DEVICE void Row(int e, int &nl, int &nr, int *local, int *remote) const
    {
        CellIndex cell(owned[e].cell);
        const int bits = mask[slots.Index(cell)];
        for (int k = 0; k < 27; ++k)
        {
            if (!(bits & contacts.mask[k])) { continue; }
            const CellIndex other(cell[0]+k%3-1, cell[1]+k/3%3-1, cell[2]+k/9-1);
            // The box includes a one-cell halo around every locally owned parent.
            const int s = slots.Index(other);
            if (s < 0 || !(mask[s] & contacts.mask[26-k])) { continue; }
            const int id = ids[s];
            if (id >= first && id < end)
            {
                if (local) { local[nl] = id-first; }
                ++nl;
            }
            else
            {
                if (remote) { remote[nr] = id; }
                ++nr;
            }
        }
    }
};

void AllocateTable(Array<int> &counts, Table &table)
{
    auto data = counts.ReadWrite();
    InclusiveScan(true,data,data,counts.Size());
    const int *host = counts.HostRead();
    const int n = counts.Size()-1;
    table.SetDims(n,host[n]);
    copy_n(host,n+1,table.HostWriteI());
}
}

bool BuildVoxelCoarsening(MPI_Comm comm, int dim, const vector<CellIndex> &fine_cells,
                          Coarsening method, vector<int> &offsets, vector<CellIndex> &cells,
                          vector<int> &parents, Table &local, Table &remote)
{
    const int ne = fine_cells.size();
    const bool full = method == Coarsening::Naive;
    int rank, ranks;
    MPI_Comm_rank(comm,&rank);
    MPI_Comm_size(comm,&ranks);
    int b[6] = {INT_MAX,INT_MAX,INT_MAX,INT_MIN,INT_MIN,INT_MIN};
    auto fine = PackCells(fine_cells);
    const auto positions = fine.Read();
    using Bounds = MinMaxReducer<int>;
    Array<Bounds::value_type> workspace;
    for (int d = 0; d < 3 && ne; ++d)
    {
        Bounds::value_type range{INT_MAX,INT_MIN};
        mfem::reduce(ne, range, [=] MFEM_HOST_DEVICE(int e, Bounds::value_type &r)
        {
            const int x = positions[e][d];
            Bounds::Join(r, {x,x});
        }, Bounds{}, true, workspace);
        // Floor division matches ParentCell, including negative coordinates.
        b[d] = range.first/2 - (range.first%2 < 0) - (d < dim);
        b[d+3] = range.second/2 - (range.second%2 < 0) + (d < dim);
    }
    VoxelLattice box(b,ne);
    int usable = !ne || box.size;
    if (!full)
    {
        MPI_Allreduce(MPI_IN_PLACE,&usable,1,MPI_INT,MPI_MIN,comm);
        if (!usable) { return false; }
    }

    Array<Key> keys;
    if (!usable)
    {
        Array<Key> candidates(ne);
        auto dest = candidates.Write();
        mfem::forall(ne,[=] MFEM_HOST_DEVICE(int e)
        { dest[e] = {ParentCell(positions[e]).ijk}; });
        keys = SortUnique(candidates);
    }
    CellSlots slots{box, keys.Read(), box.size ? box.size : keys.Size()};
    Array<int> masks(slots.size), numbers;
    auto mask = masks.Write();
    mfem::forall(slots.size,[=] MFEM_HOST_DEVICE(int i) { mask[i] = 0; });
    mfem::forall(ne,[=] MFEM_HOST_DEVICE(int e)
    {
        const auto x = positions[e];
        const int bits = (x[0]&1) + 2*(x[1]&1) + 4*(x[2]&1);
        // A full parent touches in every direction as soon as any child exists.
        voxel::FetchOr(mask[slots.Index(ParentCell(x))],full ? 255 : 1 << CornerBits(bits));
    });

    vector<Box> boxes(ranks);
    int nowned = NumberOccupied(masks,numbers);
    Array<int> owners;
    if (ranks > 1)
    {
        static_assert(sizeof(Box) == 6*sizeof(int));
        MPI_Allgather(b,6,MPI_INT,boxes.data(),6,MPI_INT,comm);
        Array<Record> partial(nowned);
        auto output = partial.Write();
        const auto ids = numbers.Read();
        mfem::forall(slots.size,[=] MFEM_HOST_DEVICE(int s)
        {
            if (mask[s]) { output[ids[s]-1] = {slots.Position(s).ijk,mask[s]}; }
        });
        auto updates = ExchangeRecords(comm,rank,boxes,partial);
        const auto records = updates.Read();
        if (!usable && updates.Size())
        {
            // Include occupied halo cells in the sparse index. Reindex local
            // masks because newly received keys can precede a local key.
            const int nlocal = partial.Size();
            Array<Key> candidates(nlocal+updates.Size());
            auto dest = candidates.Write();
            mfem::forall(candidates.Size(),[=] MFEM_HOST_DEVICE(int i)
            { dest[i] = {i < nlocal ? output[i].cell : records[i-nlocal].record.cell}; });
            keys = SortUnique(candidates);
            slots = {box,keys.Read(),keys.Size()};
            masks.SetSize(slots.size);
            mask = masks.Write();
            mfem::forall(slots.size,[=] MFEM_HOST_DEVICE(int s) { mask[s] = 0; });
            mfem::forall(nlocal,[=] MFEM_HOST_DEVICE(int i)
            { mask[slots.Index(CellIndex(output[i].cell))] = output[i].value; });
        }
        owners.SetSize(slots.size);
        int *owner = owners.Write();
        mfem::forall(slots.size,[=] MFEM_HOST_DEVICE(int s)
        { owner[s] = mask[s] ? rank : ranks; });
        mfem::forall(updates.Size(),[=] MFEM_HOST_DEVICE(int i)
        {
            const auto u = records[i];
            const int slot = slots.Index(CellIndex(u.record.cell));
            voxel::FetchOr(mask[slot],u.record.value);
            voxel::AtomicMin(owner[slot],u.sender);
        });
        Array<int> owned_flags(slots.size);
        auto flags = owned_flags.Write();
        mfem::forall(slots.size,[=] MFEM_HOST_DEVICE(int s) { flags[s] = owner[s] == rank; });
        nowned = NumberOccupied(owned_flags,numbers);
    }
    offsets = RankOffsets(comm,nowned);
    const int first = offsets[rank];
    Array<Record> owned(nowned);
    auto output = owned.Write();
    const int *owner = ranks > 1 ? owners.Read() : nullptr;
    auto ids = numbers.ReadWrite();
    mfem::forall(slots.size,[=] MFEM_HOST_DEVICE(int s)
    {
        if (mask[s] && (!owner || owner[s] == rank))
        {
            const int e = ids[s]-1;
            ids[s] = first+e;
            output[e] = {slots.Position(s).ijk,first+e};
        }
        else { ids[s] = -1; }
    });
    if (ranks > 1)
    {
        auto updates = ExchangeRecords(comm,rank,boxes,owned);
        const auto records = updates.Read();
        mfem::forall(updates.Size(),[=] MFEM_HOST_DEVICE(int i)
        { ids[slots.Index(CellIndex(records[i].record.cell))] = records[i].record.value; });
    }

    // The device-computed parent map is also used by host transfer/MPI setup.
    parents.resize(ne);
    Array<int> parent_view(parents.data(),ne);
    auto p = parent_view.Write();
    mfem::forall(ne,[=] MFEM_HOST_DEVICE(int e) { p[e] = ids[slots.Index(ParentCell(positions[e]))]; });
    parent_view.HostRead();

    const MaskAdjacency adjacency{slots,Contacts(dim),mask,ids,owned.Read(),first,first+nowned};
    Array<int> local_counts(nowned+1), remote_counts(nowned+1);
    auto lc = local_counts.Write(), rc = remote_counts.Write();
    mfem::forall(nowned+1,[=] MFEM_HOST_DEVICE(int e)
    {
        if (e == nowned) { lc[0] = rc[0] = 0; return; }
        int nl = 0, nr = 0;
        adjacency.Row(e,nl,nr,nullptr,nullptr);
        lc[e+1] = nl;
        rc[e+1] = nr;
    });
    AllocateTable(local_counts,local);
    AllocateTable(remote_counts,remote);
    auto li = local.ReadI(), ri = remote.ReadI();
    auto lj = local.WriteJ(), rj = remote.WriteJ();
    mfem::forall(nowned,[=] MFEM_HOST_DEVICE(int e)
    {
        int nl = li[e], nr = ri[e];
        adjacency.Row(e,nl,nr,lj,rj);
    });
    cells.resize(nowned);
    const auto host = owned.HostRead();
    for (int e = 0; e < nowned; ++e) { cells[e] = CellIndex(host[e].cell); }
    return true;
}
