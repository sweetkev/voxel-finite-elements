#include "device_components.hpp"
#include "coarse_adjacency.hpp"
#include "general/scan.hpp"
#include "general/forall.hpp"
#include <algorithm>
#include <climits>

using namespace mfem;
using namespace std;

namespace
{
// Parents always decrease. Compare-and-swap only links a root, so concurrent
// edges cannot detach a subtree. Path splitting shortens contended chains.
struct DeviceSets
{
    int *parent;
    MFEM_HOST_DEVICE int Load(int i) const
    {
#ifdef MFEM_DEVICE_COMPILE
        return atomicAdd(parent+i,0);
#else
        return parent[i];
#endif
    }
    MFEM_HOST_DEVICE int Replace(int i, int expected, int value) const
    {
#ifdef MFEM_DEVICE_COMPILE
        return atomicCAS(parent+i,expected,value);
#else
        const int old = parent[i];
        if (old == expected) { parent[i] = value; }
        return old;
#endif
    }
    MFEM_HOST_DEVICE int Root(int i) const
    {
        int p = Load(i);
        while (i != p)
        {
            const int next = Load(p);
            if (next != p) { Replace(i,p,next); }
            i = p;
            p = next;
        }
        return i;
    }
    MFEM_HOST_DEVICE void Join(int i, int j) const
    {
        for (;;)
        {
            i = Root(i);
            j = Root(j);
            if (i == j) { return; }
            const int hi = i > j ? i : j, lo = i > j ? j : i;
            if (Replace(hi,hi,lo) == hi) { return; }
        }
    }
};

DeviceSets Initialize(Array<int> &roots)
{
    auto p = roots.Write();
    mfem::forall(roots.Size(),[=] MFEM_HOST_DEVICE(int i) { p[i] = i; });
    return {p};
}

int Label(const Array<int> &roots, Array<int> &output)
{
    const int n = roots.Size();
    const int *r = roots.Read();
    Array<int> flags(n), ids;
    int *f = flags.Write();
    mfem::forall(n,[=] MFEM_HOST_DEVICE(int i) { f[i] = r[i] == i; });
    const int count = NumberOccupied(flags,ids);
    const int *number = ids.Read();
    auto dest = output.Write();
    mfem::forall(n,[=] MFEM_HOST_DEVICE(int i)
    {
        int root = i;
        while (r[root] != root) { root = r[root]; }
        dest[i] = number[root]-1;
    });
    return count;
}

int HostLabels(const Array<int> &roots, vector<int> &labels)
{
    labels.resize(roots.Size());
    Array<int> output(labels.data(),roots.Size());
    const int count = Label(roots,output);
    output.HostRead();
    return count;
}

struct ChildLookup
{
    int first, local_size, imported;
    const int *local_index, *keys, *values;
    MFEM_HOST_DEVICE int Index(int global) const
    {
        int e = global-first;
        if (e >= 0 && e < local_size) { return local_index[e]; }
        int lo = 0, hi = imported;
        while (lo < hi)
        {
            int mid = lo+(hi-lo)/2;
            if (keys[mid] < global) { lo = mid+1; }
            else { hi = mid; }
        }
        return lo < imported && keys[lo] == global ? values[lo] : -1;
    }
};

struct ChildEdges
{
    DeviceSets sets;
    const CellCoordinates *cells;
    MFEM_HOST_DEVICE void Edge(int i, int j) const
    {
        if (j >= 0 && j < i && CellIndex(cells[i]) == CellIndex(cells[j])) { sets.Join(i,j); }
    }
};
}

int DeviceParentComponents(int first, const Table &local, const Table &remote,
                           const Array<int> &codes, const Array<CellCoordinates> &cells,
                           const vector<int> &local_index, const vector<int> &received,
                           const unordered_map<int,int> &incoming, vector<int> &labels)
{
    vector<pair<int,int>> sorted(incoming.begin(),incoming.end());
    sort(sorted.begin(),sorted.end());
    Array<int> keys(sorted.size()), values(sorted.size());
    for (int i = 0; i < keys.Size(); ++i) { keys[i] = sorted[i].first; values[i] = sorted[i].second; }
    Array<int> index(const_cast<int*>(local_index.data()),local_index.size());
    Array<int> records(const_cast<int*>(received.data()),received.size());
    const int *rows = records.Read(), *code = codes.Read();
    const auto li = local.ReadI(), lj = local.ReadJ(), ri = remote.ReadI(), rj = remote.ReadJ();
    const ChildLookup lookup{first,index.Size(),keys.Size(),index.Read(),keys.Read(),values.Read()};
    Array<int> roots(codes.Size());
    const ChildEdges edges{Initialize(roots),cells.Read()};
    mfem::forall(codes.Size(),[=] MFEM_HOST_DEVICE(int i)
    {
        const int e = code[i];
        if (e >= 0)
        {
            for (int j = li[e]; j < li[e+1]; ++j) { edges.Edge(i,lookup.local_index[lj[j]]); }
            for (int j = ri[e]; j < ri[e+1]; ++j) { edges.Edge(i,lookup.Index(rj[j])); }
        }
        else
        {
            const int pos = -1-e, end = pos+5+rows[pos+4];
            for (int j = pos+5; j < end; ++j) { edges.Edge(i,lookup.Index(rows[j])); }
        }
    });
    return HostLabels(roots,labels);
}

int DeviceLocalDofs(const Table &graph, const vector<CellIndex> &cells, int dim,
                    const DenseMatrix &neighbor_dofs, vector<int> &broken_to_local)
{
    const int nd = neighbor_dofs.Height(), ne = graph.Size();
    MFEM_VERIFY(ne <= INT_MAX/nd,"Too many local broken DOFs");
    auto coordinates = PackCells(cells);
    auto pos = coordinates.Read();
    auto I = graph.ReadI(), J = graph.ReadJ();
    auto match = neighbor_dofs.Read();
    Array<int> roots(ne*nd);
    const auto sets = Initialize(roots);
    mfem::forall(roots.Size(),[=] MFEM_HOST_DEVICE(int k)
    {
        int e = k/nd, i = k%nd;
        for (int j = I[e]; j < I[e+1]; ++j)
        {
            int f = J[j];
            if (f >= e) { continue; }
            const auto &a = pos[e], &b = pos[f];
            int offset = b[0]-a[0]+1 + 3*(b[1]-a[1]+1);
            if (dim == 3) { offset += 9*(b[2]-a[2]+1); }
            int other = int(match[i+offset*nd]);
            if (other >= 0) { sets.Join(k,f*nd+other); }
        }
    });
    return HostLabels(roots,broken_to_local);
}

bool DeviceLocalQuotient(const Table &graph, const Table &remote, const vector<CellIndex> &cells,
                         vector<CellIndex> &coarse_cells, vector<int> &parents,
                         Table &local_out, Table &remote_out)
{
    const int ne = graph.Size();
    auto coords = PackCells(cells);
    auto keys = coords.ReadWrite();
    mfem::forall(ne,[=] MFEM_HOST_DEVICE(int i) { keys[i] = ParentCell(keys[i]).ijk; });
    Array<int> roots(ne);
    const ChildEdges edges{Initialize(roots),keys};
    const int *I = graph.ReadI(), *J = graph.ReadJ();
    mfem::forall(ne,[=] MFEM_HOST_DEVICE(int i)
    {
        for (int j = I[i]; j < I[i+1]; ++j) { edges.Edge(i,J[j]); }
    });
    parents.resize(ne);
    Array<int> labels(parents.data(),ne);
    const int np = Label(roots,labels);
    const int *parent = labels.Read(), *root = roots.Read();
    Array<CellCoordinates> positions(np);
    auto pos = positions.Write();
    Table children;
    children.SetDims(np,ne);
    auto offsets = children.WriteI();
    mfem::forall(np+1,[=] MFEM_HOST_DEVICE(int i) { offsets[i] = 0; });
    mfem::forall(ne,[=] MFEM_HOST_DEVICE(int i)
    {
        const int p = parent[i];
        AtomicAdd(offsets[p+1],1);
        if (root[i] == i) { pos[p] = keys[i]; }
    });
    InclusiveScan(true,offsets,offsets,np+1);
    Array<int> cursor(np);
    auto next = cursor.Write();
    mfem::forall(np,[=] MFEM_HOST_DEVICE(int i) { next[i] = offsets[i]; });
    auto children_j = children.WriteJ();
    mfem::forall(ne,[=] MFEM_HOST_DEVICE(int i)
    { children_j[AtomicAdd(next[parent[i]],1)] = i; });
    Array<int> codes;
    vector<pair<int,int>> ghosts;
    if (!BuildDeviceAdjacency(0,0,graph,remote,children,codes,labels,{},ghosts,local_out,remote_out))
    { return false; }
    labels.HostRead();
    const auto host = positions.HostRead();
    coarse_cells.resize(np);
    for (int i = 0; i < np; ++i) { coarse_cells[i] = CellIndex(host[i]); }
    return true;
}
