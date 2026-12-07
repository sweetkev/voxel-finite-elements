#include "voxel_graph.hpp"
#include "coarse_adjacency.hpp"
#include <set>
#include <map>

namespace
{
vector<int> Gather(MPI_Comm comm, const vector<int> &local)
{
    auto offsets = RankOffsets(comm,local.size());
    vector<int> counts(offsets.size()-1), out(offsets.back());
    for (int r = 0; r < int(counts.size()); ++r) { counts[r] = offsets[r+1]-offsets[r]; }
    MPI_Allgatherv(local.data(),local.size(),MPI_INT,out.data(),counts.data(),offsets.data(),MPI_INT,comm);
    return out;
}

struct Topology
{
    vector<CellIndex> cells;
    vector<set<int>> edges;
    vector<int> nodes;
};

Topology Collect(const VoxelGraph &graph, int nc)
{
    vector<int> local;
    for (int e = 0; e < graph.Size(); ++e)
    {
        auto x = graph.GetElementCell(e);
        local.insert(local.end(),x.ijk.begin(),x.ijk.end());
        const auto &adj = graph.GetGraph(), &remote = graph.GetOffRankNeighbors();
        local.push_back(adj.RowSize(e)+remote.RowSize(e));
        for (int j = 0; j < adj.RowSize(e); ++j)
        { local.push_back(graph.GlobalElementNumber(adj.GetRow(e)[j])); }
        for (int j = 0; j < remote.RowSize(e); ++j) { local.push_back(remote.GetRow(e)[j]); }
        for (int j = 0; j < nc; ++j) { local.push_back(graph.GlobalTrueDof(e*nc+j)); }
    }
    auto records = Gather(graph.GetComm(),local);
    Topology result;
    for (size_t pos = 0; pos < records.size();)
    {
        result.cells.emplace_back(records[pos],records[pos+1],records[pos+2]);
        pos += 3;
        const int n = records[pos++];
        result.edges.emplace_back(records.begin()+pos,records.begin()+pos+n);
        MFEM_VERIFY(result.edges.back().size() == size_t(n),"Duplicate graph edge");
        pos += n;
        result.nodes.insert(result.nodes.end(),records.begin()+pos,records.begin()+pos+nc);
        pos += nc;
    }
    return result;
}

CellIndex Vertex(CellIndex x, int corner)
{
    for (int d = 0; d < 3; ++d) { x[d] += (CornerBits(corner) >> d)&1; }
    return x;
}

// A small replicated BFS oracle for both kinds of equivalence classes:
// children connected within a parent, and corners connected at a vertex.
void CheckQuotient(const Topology &fine, const Topology &coarse, const vector<int> &parent, int nc)
{
    vector<bool> visited(fine.cells.size());
    vector<set<int>> edges(coarse.cells.size());
    set<int> ids;
    for (int e = 0; e < int(fine.cells.size()); ++e)
    {
        const int p = parent[e];
        MFEM_VERIFY(p >= 0 && p < int(coarse.cells.size()),"Invalid parent");
        auto cell = AncestorCell(fine.cells[e],1,0);
        MFEM_VERIFY(coarse.cells[p] == cell,"Wrong parent cell");
        for (int f : fine.edges[e]) { if (parent[f] != p) { edges[p].insert(parent[f]); } }
        if (visited[e]) { continue; }
        MFEM_VERIFY(ids.insert(p).second,"Disconnected components were merged");
        vector<int> queue{e};
        visited[e] = true;
        for (size_t i = 0; i < queue.size(); ++i)
        {
            int f = queue[i];
            MFEM_VERIFY(parent[f] == p,"Connected component was split");
            for (int g : fine.edges[f])
            {
                if (visited[g] || AncestorCell(fine.cells[g],1,0) != cell) { continue; }
                visited[g] = true;
                queue.push_back(g);
            }
        }
    }
    MFEM_VERIFY(ids.size() == coarse.cells.size() && edges == coarse.edges,"Wrong quotient graph");
    ids.clear();
    visited.assign(coarse.nodes.size(),false);
    for (int k = 0; k < int(visited.size()); ++k)
    {
        if (visited[k]) { continue; }
        const auto x = Vertex(coarse.cells[k/nc],k%nc);
        MFEM_VERIFY(ids.insert(coarse.nodes[k]).second,"Unconnected corners share a DOF");
        visited[k] = true;
        vector<int> queue{k};
        for (size_t i = 0; i < queue.size(); ++i)
        {
            for (int f : edges[queue[i]/nc])
            {
                for (int j = 0; j < nc; ++j)
                {
                    const int m = f*nc+j;
                    if (visited[m] || Vertex(coarse.cells[f],j) != x) { continue; }
                    MFEM_VERIFY(coarse.nodes[m] == coarse.nodes[k],"Missing coarse DOF identification");
                    visited[m] = true;
                    queue.push_back(m);
                }
            }
        }
    }
}

void CheckNaiveHierarchy(const VoxelSpace &space, const VoxelReference &ref, int nc)
{
    auto graph = make_unique<VoxelGraph>(space,ref);
    for (int level = 3; level >= 0; --level)
    {
        auto next = make_unique<VoxelGraph>(graph->CoarsenNaive());
        const auto parent = Gather(space.Comm(),graph->GetFineToCoarseElementMap());
        const auto fine = Collect(*graph,nc), coarse = Collect(*next,nc);
        map<array<int,3>,int> owner;
        for (int e = 0; e < graph->GlobalNE(); ++e)
        {
            const auto cell = AncestorCell(fine.cells[e],1,0);
            const int p = parent[e];
            MFEM_VERIFY(p >= 0 && p < next->GlobalNE() && coarse.cells[p] == cell,
                        "Incorrect naive parent map");
            owner.emplace(cell.ijk,graph->ElementRank(e)); // in increasing rank order
        }
        MFEM_VERIFY(owner.size() == coarse.cells.size(),"Duplicate naive parent");
        for (int e = 0; e < next->GlobalNE(); ++e)
        {
            const auto &cell = coarse.cells[e];
            MFEM_VERIFY(next->ElementRank(e) == owner.at(cell.ijk),"Incorrect parent owner");
            set<int> neighbors;
            for (int j = 0; j < next->GlobalNE(); ++j)
            {
                bool touches = e != j;
                for (int d = 0; d < 3; ++d)
                { touches &= abs(cell[d]-coarse.cells[j][d]) <= 1; }
                if (touches) { neighbors.insert(j); }
            }
            MFEM_VERIFY(neighbors == coarse.edges[e],"Incorrect naive adjacency");
        }
        graph = std::move(next);
    }
}
}

// Exercise a quotient row with more than 64 neighbors, including ghosts.
static void CheckWideAdjacency()
{
    const int n = 100;
    Array<Connection> edges, imports;
    for (int i = 1; i < n; ++i)
    {
        edges.Append(Connection(0,i));
        edges.Append(Connection(i,0));
    }
    edges.Append(Connection(0,0));
    edges.Sort();
    imports.Append(Connection(0,n));
    imports.Append(Connection(0,n+1));
    Table fine(n,edges), remote(n,imports), children;
    children.SetDims(n,n);
    for (int i = 0; i < n; ++i) { children.GetI()[i] = i; children.GetJ()[i] = i; }
    children.GetI()[n] = n;
    Array<int> labels(n), codes;
    for (int i = 0; i < n; ++i) { labels[i] = i; }
    const int remote_parent = 1000000;
    vector<pair<int,int>> ghost{{n,remote_parent},{n+1,remote_parent}};
    Table a,b;
    BuildCoarseAdjacency(0,0,fine,remote,children,codes,labels,{},ghost,a,b);
    a.HostReadJ();
    b.HostReadJ();
    set<int> neighbors(a.GetRow(0),a.GetRow(0)+a.RowSize(0));
    MFEM_VERIFY(a.RowSize(0) == n-1 && neighbors.size() == n-1 && *neighbors.begin() == 1 &&
                *neighbors.rbegin() == n-1 && b.RowSize(0) == 1 && b.GetRow(0)[0] == remote_parent,
                "Wide quotient row lost an edge");
}

void CheckGraphHierarchy(int dim, bool sparse)
{
    if (dim == 2 && !sparse) { CheckWideAdjacency(); }
    const auto comm = MPI_COMM_WORLD;
    const int ranks = Mpi::WorldSize(), rank = Mpi::WorldRank(), nc = 1 << dim;
    VoxelPartition p;
    p.h = 1;
    p.dim = dim;
    // Disconnected siblings, corner contacts, negative indices, and (for the
    // sparse case) an outlier and an empty fine rank on multi-rank runs.
    vector<CellIndex> points{{0,0},{3,0},{-1,1},{4,1},{4,2},{3,3},{0,3},{-2,-2},{-1,-1}};
    if (dim == 3) { points.insert(points.end(),{{1,1,1},{3,0,3},{-2,2,-1},{4,2,4}}); }
    if (sparse) { points.emplace_back(1000000,2000000); }
    const int active = sparse && ranks > 2 ? ranks-1 : ranks;
    for (int e = 0; e < int(points.size()); ++e)
    { if (e%active == rank) { p.cells.push_back(points[e]); } }
    VoxelSpace space(comm,std::move(p),1);
    VoxelReference ref(dim,1,1);
    CheckNaiveHierarchy(space,ref,nc);
    CellOwnership ownership(comm,space.Partition().cells,5);
    auto graph = make_unique<VoxelGraph>(space,ref);
    auto fine = Collect(*graph,nc);
    for (int level = 3; level >= 0; --level)
    {
        auto next = make_unique<VoxelGraph>(graph->CoarsenGraph(ownership,level));
        auto coarse = Collect(*next,nc);
        CheckQuotient(fine,coarse,Gather(comm,graph->GetFineToCoarseElementMap()),nc);
        graph = std::move(next);
        fine = std::move(coarse);
    }
}
