#include "first_coarsening.hpp"
#include "device_lattice.hpp"
#include "exchange.hpp"
#include "general/forall.hpp"
#include "general/scan.hpp"
#include <climits>

using namespace mfem;
using namespace std;

namespace
{
MFEM_HOST_DEVICE CellIndex Parent(const CellCoordinates &x)
{
    CellIndex p;
    for (int d = 0; d < 3; ++d) { p[d] = x[d]/2 - (x[d]%2 < 0); }
    return p;
}

struct Record { CellCoordinates cell; int value; };
struct Update { int slot, value, sender; };

// A rank needs masks and global IDs within one coarse cell of its local
// parents. Send each record only to intersecting rank boxes containing it.
Array<Update> ExchangeRecords(MPI_Comm comm, int rank, const vector<int> &boxes,
                              const VoxelLattice &box, const Array<Record> &records)
{
    const int ranks = boxes.size()/6;
    vector<vector<int>> send(ranks);
    auto data = records.HostRead();
    for (int r = 0; r < ranks; ++r)
    {
        const int *b = boxes.data()+6*r;
        bool overlap = r != rank;
        for (int d = 0; d < 3; ++d)
        { overlap &= b[d] < box.lo[d]+box.extent[d] && b[d+3] >= box.lo[d]; }
        if (!overlap) { continue; }
        for (int i = 0; i < records.Size(); ++i)
        {
            const auto &x = data[i].cell;
            if (x[0]<b[0] || x[1]<b[1] || x[2]<b[2] ||
                x[0]>b[3] || x[1]>b[4] || x[2]>b[5]) { continue; }
            send[r].insert(send[r].end(),{x[0],x[1],x[2],data[i].value});
        }
    }
    vector<int> counts;
    auto recv = Exchange(comm,send,counts);
    Array<Update> result(recv.size()/4);
    for (int r = 0, pos = 0; r < ranks; ++r)
    {
        const int end = pos+counts[r];
        for (; pos < end; pos += 4)
        { result[pos/4] = {box.Index({recv[pos],recv[pos+1],recv[pos+2]}),recv[pos+3],r}; }
    }
    return result;
}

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
    VoxelLattice box;
    Contacts contacts;
    const int *mask, *ids;
    const Record *owned;
    int first, end;
    MFEM_HOST_DEVICE void Row(int e, int &nl, int &nr, int *local, int *remote) const
    {
        CellIndex cell(owned[e].cell);
        const int bits = mask[box.Index(cell)];
        for (int k = 0; k < 27; ++k)
        {
            if (!(bits & contacts.mask[k])) { continue; }
            const CellIndex other(cell[0]+k%3-1, cell[1]+k/3%3-1, cell[2]+k/9-1);
            // The box includes a one-cell halo around every locally owned parent.
            const int s = box.Index(other);
            if (!(mask[s] & contacts.mask[26-k])) { continue; }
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

bool BuildFirstVoxelGraph(const VoxelSpace &space, vector<int> &offsets, vector<CellIndex> &cells,
                          vector<int> &parents, Table &local, Table &remote)
{
    const auto &part = space.Partition();
    const int ne = part.cells.size(), dim = part.dim;
    MPI_Comm comm = space.Comm();
    int rank, ranks;
    MPI_Comm_rank(comm,&rank);
    MPI_Comm_size(comm,&ranks);
    int b[6] = {INT_MAX,INT_MAX,INT_MAX,INT_MIN,INT_MIN,INT_MIN};
    for (auto &x : part.cells)
    {
        const auto p = Parent(x.ijk);
        for (int d = 0; d < 3; ++d)
        {
            b[d] = min(b[d],p[d]-(d < dim));
            b[d+3] = max(b[d+3],p[d]+(d < dim));
        }
    }
    VoxelLattice box(b,ne);
    int usable = !ne || box.size;
    MPI_Allreduce(MPI_IN_PLACE,&usable,1,MPI_INT,MPI_MIN,comm);
    if (!usable) { return false; }

    auto fine = PackCells(part.cells);
    auto positions = fine.Read();
    Array<int> masks(box.size), numbers;
    auto mask = masks.Write();
    mfem::forall(box.size,[=] MFEM_HOST_DEVICE(int i) { mask[i] = 0; });
    mfem::forall(ne,[=] MFEM_HOST_DEVICE(int e)
    {
        const auto x = positions[e];
        const int bits = (x[0]&1) + 2*(x[1]&1) + 4*(x[2]&1);
        SetMaskBits(mask[box.Index(Parent(x))],1 << CornerBits(bits));
    });

    vector<int> boxes(6*ranks);
    int nowned = NumberOccupied(masks,numbers);
    Array<int> owners;
    if (ranks > 1)
    {
        MPI_Allgather(b,6,MPI_INT,boxes.data(),6,MPI_INT,comm);
        Array<Record> partial(nowned);
        const int *ids = numbers.Read();
        auto output = partial.Write();
        owners.SetSize(box.size);
        int *owner = owners.Write();
        mfem::forall(box.size,[=] MFEM_HOST_DEVICE(int s)
        {
            owner[s] = mask[s] ? rank : ranks;
            if (mask[s]) { output[ids[s]-1] = {box.Position(s).ijk,mask[s]}; }
        });
        auto updates = ExchangeRecords(comm,rank,boxes,box,partial);
        const auto records = updates.Read();
        mfem::forall(updates.Size(),[=] MFEM_HOST_DEVICE(int i)
        {
            const auto u = records[i];
            SetMaskBits(mask[u.slot],u.value);
#ifdef MFEM_DEVICE_COMPILE
            atomicMin(owner+u.slot,u.sender);
#else
            owner[u.slot] = std::min(owner[u.slot],u.sender);
#endif
        });
        Array<int> owned_flags(box.size);
        auto flags = owned_flags.Write();
        mfem::forall(box.size,[=] MFEM_HOST_DEVICE(int s) { flags[s] = owner[s] == rank; });
        nowned = NumberOccupied(owned_flags,numbers);
    }
    offsets = RankOffsets(comm,nowned);
    const int first = offsets[rank];
    Array<Record> owned(nowned);
    auto output = owned.Write();
    const int *owner = ranks > 1 ? owners.Read() : nullptr;
    auto ids = numbers.ReadWrite();
    mfem::forall(box.size,[=] MFEM_HOST_DEVICE(int s)
    {
        if (mask[s] && (!owner || owner[s] == rank))
        {
            const int e = ids[s]-1;
            ids[s] = first+e;
            output[e] = {box.Position(s).ijk,first+e};
        }
        else { ids[s] = -1; }
    });
    if (ranks > 1)
    {
        auto updates = ExchangeRecords(comm,rank,boxes,box,owned);
        const auto records = updates.Read();
        mfem::forall(updates.Size(),[=] MFEM_HOST_DEVICE(int i)
        { ids[records[i].slot] = records[i].value; });
    }

    // The device-computed parent map is also used by host transfer/MPI setup.
    parents.resize(ne);
    Array<int> parent_view(parents.data(),ne);
    auto p = parent_view.Write();
    mfem::forall(ne,[=] MFEM_HOST_DEVICE(int e) { p[e] = ids[box.Index(Parent(positions[e]))]; });
    parent_view.HostRead();

    const MaskAdjacency adjacency{box,Contacts(dim),mask,ids,owned.Read(),first,first+nowned};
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
    local.HostReadJ();
    remote.HostReadJ();
    cells.resize(nowned);
    const auto host = owned.HostRead();
    for (int e = 0; e < nowned; ++e) { cells[e] = CellIndex(host[e].cell); }
    return true;
}
