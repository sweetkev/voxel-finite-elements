#include "space.hpp"
#include "exchange.hpp"
#include "halo.hpp"
#include "general/forall.hpp"
#include <climits>
#include <unordered_map>

using namespace mfem;
using namespace std;

namespace
{
// Fixed-size tiles keep the lattice index sparse without a hash entry per vertex.
class NodeIndex
{
    unordered_map<CellIndex, int> tiles;
    vector<unique_ptr<int[]>> entries;
    int tile_size;
public:
    explicit NodeIndex(int dim) : tile_size(dim == 2 ? 64 : 512) {}
    int &At(CellIndex x)
    {
        int offset = 0;
        for (int d = 0; d < 3; ++d)
        {
            const int low = unsigned(x[d]) & 7;
            offset |= low << (3*d);
            x[d] = (x[d]-low)/8;
        }
        auto [it, inserted] = tiles.try_emplace(x, entries.size());
        if (inserted)
        {
            auto tile = make_unique<int[]>(tile_size);
            fill_n(tile.get(), tile_size, -1);
            entries.push_back(std::move(tile));
        }
        return entries[it->second][offset];
    }
};

class OwnedRestriction : public Operator
{
    const int vd;
    Array<int> indices;
public:
    OwnedRestriction(int local, int components, const vector<int> &nodes)
        : Operator(nodes.size()*components, local), vd(components), indices(nodes.size())
    { copy(nodes.begin(), nodes.end(), indices.HostWrite()); }

    MemoryClass GetMemoryClass() const override { return Device::GetMemoryClass(); }
    void Mult(const Vector &x, Vector &y) const override
    {
        const int components = vd;
        auto nodes = indices.Read();
        auto in = x.Read();
        auto out = y.Write();
        mfem::forall(height, [=] MFEM_HOST_DEVICE(int i)
        { out[i] = in[nodes[i/components]*components+i%components]; });
    }
};

// One sparse halo row per ghost component. Interior entries use local copies.
class SharedProlongation : public Operator
{
    int vd;
    Array<int> indices; // owned scalar index or complemented ghost scalar index
    unique_ptr<HypreParMatrix> halo;
    mutable Vector ghosts;
public:
    SharedProlongation(const VoxelSpace &space, const vector<HYPRE_BigInt> &global,
                       HYPRE_BigInt first)
        : Operator(space.LocalSize(), space.TrueSize()), vd(space.Components()), indices(global.size())
    {
        vector<HYPRE_BigInt> columns;
        for (int i = 0; i < indices.Size(); ++i)
        {
            const auto g = global[i];
            if (g >= first && g < first+width) { indices[i] = (g-first)/vd; }
            else
            {
                indices[i] = -1-int(columns.size()/vd);
                for (int c = 0; c < vd; ++c) { columns.push_back(g+c); }
            }
        }
        halo = BuildGhostGather(space.Comm(),space.GlobalSize(),space.TruePartition(),
                                columns.data(),columns.size());
        ghosts.SetSize(columns.size());
        ghosts.UseDevice(true);
    }
    MemoryClass GetMemoryClass() const override { return Device::GetMemoryClass(); }
    void Mult(const Vector &x, Vector &y) const override
    {
        if (halo) { halo->Mult(x, ghosts); }
        const int v = vd;
        auto idx = indices.Read();
        auto in = x.Read(), remote = ghosts.Read();
        auto out = y.Write();
        mfem::forall(height, [=] MFEM_HOST_DEVICE(int i)
        {
            const int j = idx[i/v], c = i%v;
            out[i] = j < 0 ? remote[(-1-j)*v+c] : in[j*v+c];
        });
    }
    void MultTranspose(const Vector &x, Vector &y) const override
    {
        const int v = vd;
        auto idx = indices.Read();
        auto in = x.Read();
        auto remote = ghosts.Write(), out = y.Write();
        mfem::forall(height, [=] MFEM_HOST_DEVICE(int i)
        {
            const int j = idx[i/v], c = i%v;
            if (j < 0) { remote[(-1-j)*v+c] = in[i]; }
            else { out[j*v+c] = in[i]; }
        });
        if (halo) { halo->AddMultTranspose(ghosts, y); }
    }
};
}

VoxelSpace::VoxelSpace(MPI_Comm comm_, VoxelPartition partition, int components)
    : comm(comm_), part(std::move(partition)), vdim(components)
{ Build(nullptr); }

VoxelSpace::VoxelSpace(const ParFiniteElementSpace &fes)
    : comm(fes.GetComm()), vdim(fes.GetVDim())
{
    MFEM_VERIFY(fes.GetNDofs() == fes.GetParMesh()->GetNV() &&
                dynamic_cast<const H1_FECollection*>(fes.FEColl()) &&
                fes.FEColl()->GetOrder() == 1 &&
                (vdim == 1 || fes.GetOrdering() == Ordering::byVDIM),
                "VoxelSpace expects interleaved Q1 H1 elements");
    part = VoxelPartition::FromMesh(*fes.GetParMesh(), comm, &corners);
    Build(&fes);
}

const HYPRE_BigInt *VoxelSpace::TruePartition() const
{ return true_offsets.data() + (HYPRE_AssumedPartitionCheck() ? rank : 0); }

void VoxelSpace::Build(const ParFiniteElementSpace *fes)
{
    int ranks;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &ranks);
    MFEM_VERIFY((part.dim == 2 || part.dim == 3) && isfinite(part.h) && part.h > 0,
                "Expected a finite, positive square or cube lattice");
    const int dim = part.dim, nc = 1 << dim, ne = part.cells.size(), full = (1 << nc)-1;
    MFEM_VERIFY(vdim > 0 && part.cells.size() <= size_t(INT_MAX/nc), "Voxel space too large locally");
    corners.SetSize(ne*nc);
    vector<CellIndex> keys;
    if (fes) { star.resize(fes->GetNDofs()); }
    int bounds[6] = {INT_MAX, INT_MAX, INT_MAX, INT_MIN, INT_MIN, INT_MIN};
    {
        NodeIndex lookup(dim);
        for (int e = 0; e < ne; ++e)
        {
            for (int d = 0; d < 3; ++d)
            {
                bounds[d] = min(bounds[d], part.cells[e][d]);
                bounds[3+d] = max(bounds[3+d], part.cells[e][d]+(d < dim));
            }
            for (int j = 0; j < nc; ++j)
            {
                int bits = CornerBits(j);
                CellIndex key = part.cells[e];
                for (int d = 0; d < dim; ++d) { key[d] += (bits >> d)&1; }
                int node;
                if (fes)
                {
                    node = corners[e*nc+j]; // canonical corner to MFEM Q1 local node
                }
                else
                {
                    int &id = lookup.At(key);
                    if (id == -1) { id = star.size(); star.push_back(0); }
                    node = id;
                }
                MFEM_VERIFY(!(star[node] & (1 << bits)), "Duplicate occupied cell");
                star[node] |= 1 << bits;
                corners[e*nc+j] = node;
                if (ranks > 1)
                {
                    if (keys.size() <= size_t(node)) { keys.resize(node+1); }
                    keys[node] = key;
                }
            }
        }
    }
    MFEM_VERIFY(star.size() <= size_t(INT_MAX/vdim), "Too many local vector DOFs");
    multiplicity.SetSize(star.size());
    for (int i = 0; i < Nodes(); ++i)
    {
        multiplicity[i] = __builtin_popcount(star[i]);
        MFEM_VERIFY(multiplicity[i], "Unused Q1 vertex");
    }

    // Only incomplete vertex stars can touch another partition. Exchange their
    // integer coordinates with ranks whose closed vertex bounding box overlaps.
    if (ranks == 1)
    {
        MFEM_VERIFY(ne > 0, "Empty voxel domain");
        owned = Nodes();
        true_offsets = {0, TrueSize()};
        return;
    }

    vector<vector<int>> requests(ranks);
    unordered_map<CellIndex,int> candidates;
    {
        vector<int> boxes(6*ranks), neighbors;
        MPI_Allgather(bounds, 6, MPI_INT, boxes.data(), 6, MPI_INT, comm);
        for (int r = 0; r < ranks; ++r)
        {
            bool overlap = r != rank;
            for (int d = 0; d < dim; ++d)
            { overlap &= bounds[d] <= boxes[6*r+3+d] && bounds[3+d] >= boxes[6*r+d]; }
            if (overlap) { neighbors.push_back(r); }
        }
        for (int i = 0; i < Nodes(); ++i)
        {
            if (star[i] == full) { continue; }
            const auto &k = keys[i];
            for (int r : neighbors)
            {
                bool inside = true;
                for (int d = 0; d < dim; ++d)
                { inside &= k[d] >= boxes[6*r+d] && k[d] <= boxes[6*r+3+d]; }
                if (!inside) { continue; }
                candidates.emplace(k,i);
                requests[r].insert(requests[r].end(), {k[0],k[1],k[2],i,star[i]});
            }
        }
    }
    vector<CellIndex>().swap(keys);
    vector<int> counts, owner(Nodes(),rank);
    vector<vector<pair<int,int>>> shared(ranks); // local node, peer's node
    const auto received = Exchange(comm, requests, counts);
    for (int r = 0, p = 0; r < ranks; ++r)
    {
        const int end = p+counts[r];
        for (; p < end; p += 5)
        {
            auto it = candidates.find({received[p],received[p+1],received[p+2]});
            if (it == candidates.end()) { continue; }
            const int i = it->second;
            MFEM_VERIFY(!(star[i] & received[p+4]), "Duplicate cell across voxel partitions");
            star[i] |= received[p+4];
            owner[i] = min(owner[i],r);
            shared[r].emplace_back(i, received[p+3]);
        }
    }
    vector<int> owned_nodes;
    global.resize(Nodes());
    for (int i = 0; i < Nodes(); ++i)
    {
        if (owner[i] != rank) { continue; }
        global[i] = HYPRE_BigInt(owned_nodes.size())*vdim;
        owned_nodes.push_back(i);
    }
    owned = owned_nodes.size();
    int sizes[2] = {TrueSize(),ne};
    vector<int> all_sizes(2*ranks);
    MPI_Allgather(sizes, 2, MPI_INT, all_sizes.data(), 2, MPI_INT, comm);
    true_offsets.resize(ranks+1);
    int64_t first_e = 0, total_e = 0;
    for (int r = 0; r < ranks; ++r)
    {
        const int64_t end = int64_t(true_offsets[r]) + all_sizes[2*r];
        MFEM_VERIFY(end <= std::numeric_limits<HYPRE_BigInt>::max(), "True DOF count exceeds hypre index range");
        true_offsets[r+1] = end;
        if (r < rank) { first_e += all_sizes[2*r+1]; }
        total_e += all_sizes[2*r+1];
    }
    MFEM_VERIFY(total_e > 0 && total_e <= INT_MAX, "Fine graph element count out of range");
    for (int i : owned_nodes) { global[i] += true_offsets[rank]; }

    unordered_map<int, vector<int>> elements;
    for (const auto &peers : shared)
    { for (auto [i,j] : peers) { elements.try_emplace(i); } }
    for (int k = 0; k < corners.Size(); ++k)
    {
        auto it = elements.find(corners[k]);
        if (it != elements.end()) { it->second.push_back(first_e + k/nc); }
    }
    vector<vector<HYPRE_BigInt>> answers(ranks);
    for (int r = 0; r < ranks; ++r)
    {
        for (auto [i,j] : shared[r])
        {
            const auto &el = elements.at(i);
            auto &buf = answers[r];
            buf.insert(buf.end(), {HYPRE_BigInt(j), owner[i] == rank ? global[i] : -1,
                                   HYPRE_BigInt(el.size())});
            buf.insert(buf.end(), el.begin(), el.end());
        }
    }
    auto result = Exchange(comm, answers, counts);
    for (size_t p = 0; p < result.size();)
    {
        const int i = result[p++];
        const auto g = result[p++];
        if (g >= 0) { global[i] = g; }
        const int n = result[p++];
        for (int k = 0; k < n; ++k) { remote_incident.emplace_back(i, result[p++]); }
    }
    prolongation = make_unique<SharedProlongation>(*this, global, true_offsets[rank]);
    restriction = make_unique<OwnedRestriction>(LocalSize(), vdim, owned_nodes);
}

void VoxelSpace::BuildAdjacency(Table &local, Table &remote) const
{
    const int nc = 1 << part.dim, ne = part.cells.size();
    Table incident;
    incident.MakeI(Nodes());
    for (int i = 0; i < Nodes(); ++i) { incident.AddColumnsInRow(i,multiplicity[i]); }
    incident.MakeJ();
    for (int k = 0; k < corners.Size(); ++k) { incident.AddConnection(corners[k], k); }
    incident.ShiftUpI();

    // Two touching cells may have several common corners. Emit their edge at
    // the lowest common corner (no axis where both corners are upper).
    auto visit = [&](int e, auto emit)
    {
        for (int j = 0; j < nc; ++j)
        {
            const int node = corners[e*nc+j];
            const auto row = incident.GetRow(node);
            for (int k = 0; k < incident.RowSize(node); ++k)
            {
                const int other = row[k];
                if (other/nc != e && !(CornerBits(j) & CornerBits(other%nc)))
                { emit(other/nc); }
            }
        }
    };
    local.MakeI(ne);
    for (int e = 0; e < ne; ++e)
    { visit(e, [&](int){ local.AddAColumnInRow(e); }); }
    local.MakeJ();
    for (int e = 0; e < ne; ++e)
    { visit(e, [&](int neighbor){ local.AddConnection(e,neighbor); }); }
    local.ShiftUpI();

    Array<Connection> edges;
    for (auto [node, neighbor] : remote_incident)
    {
        for (int j = 0; j < incident.RowSize(node); ++j)
        { edges.Append(Connection(incident.GetRow(node)[j]/nc,neighbor)); }
    }
    edges.Sort();
    edges.Unique();
    remote.MakeFromList(ne, edges);
}

void VoxelSpace::EssentialDofs(Array<int> &dofs, int attribute) const
{
    const int nc = 1 << part.dim, full = (1 << nc)-1;
    vector<char> marked(Nodes());
    if (attribute == 0)
    {
        for (int i = 0; i < Nodes(); ++i) { marked[i] = star[i] != full; }
    }
    // Attribute one is implicit on every unlabelled exterior face.
    if (attribute == 1)
    {
        unordered_map<size_t,int> labels;
        for (auto f : part.faces) { labels[size_t(f.element)*6+f.side] = f.attribute; }
        for (int e = 0; e < int(part.cells.size()); ++e)
        {
            for (int j = 0; j < nc; ++j)
            {
                const int i = corners[e*nc+j], bits = CornerBits(j);
                for (int d = 0; d < part.dim; ++d)
                {
                    const int side = 2*d+((bits >> d)&1);
                    if (!(star[i] & (1 << (bits ^ (1 << d)))) && !labels.count(size_t(e)*6+side))
                    { marked[i] = 1; }
                }
            }
        }
    }
    for (auto f : part.faces)
    {
        if (attribute && f.attribute != attribute) { continue; }
        for (int j = 0; j < nc; ++j)
        {
            if (((CornerBits(j) >> (f.side/2)) & 1) == f.side%2)
            { marked[corners[f.element*nc+j]] = 1; }
        }
    }
    Vector local(LocalSize()), assembled(TrueSize());
    auto out = local.HostWrite();
    for (int i = 0; i < Nodes(); ++i) { fill_n(out+i*vdim, vdim, marked[i]); }
    if (prolongation) { prolongation->MultTranspose(local, assembled); }
    else { assembled = local; }
    dofs.SetSize(0);
    const auto values = assembled.HostRead();
    for (int i = 0; i < TrueSize(); ++i) { if (values[i]) { dofs.Append(i); } }
}

int VoxelSpace::Levels() const
{
    int lo[3] = {INT_MAX,INT_MAX,INT_MAX}, hi[3] = {INT_MIN,INT_MIN,INT_MIN};
    for (const auto &c : part.cells)
    {
        for (int d = 0; d < part.dim; ++d) { lo[d] = min(lo[d],c[d]); hi[d] = max(hi[d],c[d]); }
    }
    MPI_Allreduce(MPI_IN_PLACE, lo, part.dim, MPI_INT, MPI_MIN, comm);
    MPI_Allreduce(MPI_IN_PLACE, hi, part.dim, MPI_INT, MPI_MAX, comm);
    int64_t extent = INT64_MAX;
    for (int d = 0; d < part.dim; ++d) { extent = min(extent, int64_t(hi[d])-lo[d]+1); }
    int levels = 1;
    while ((int64_t(1) << (levels-1)) < extent) { ++levels; }
    return levels;
}

void AssembleVoxelLoad(const VoxelSpace &space, const Vector &force, Vector &load)
{
    const int vd = space.Components(), dim = space.Partition().dim;
    MFEM_VERIFY(force.Size() == vd, "Expected one constant load per component");
    const real_t weight = pow(space.Partition().h, dim)/(1 << dim);
    load.SetSize(space.LocalSize());
    load.UseDevice(true);
    auto count = space.Multiplicity().Read();
    auto f = force.Read();
    auto out = load.Write();
    mfem::forall(load.Size(), [=] MFEM_HOST_DEVICE(int i)
    { out[i] = weight * count[i/vd] * f[i%vd]; });
}
