#include "voxel_graph.hpp"
#include "first_coarsening.hpp"
#include "coarse_adjacency.hpp"
#include "device_components.hpp"
#include "mfem.hpp"
#include <unordered_map>
#include <algorithm>

using namespace mfem;
using namespace std;

namespace
{
// Negative root entries store the component size.
class DisjointSets
{
   vector<int> parent;
public:
   explicit DisjointSets(int size) : parent(size, -1) { }

   int Root(int i)
   {
      int root = i;
      while (parent[root] >= 0) { root = parent[root]; }
      while (i != root)
      {
         const int next = parent[i];
         parent[i] = root;
         i = next;
      }
      return root;
   }

   void Join(int i, int j)
   {
      i = Root(i);
      j = Root(j);
      if (i == j) { return; }
      if (parent[i] > parent[j]) { swap(i, j); }
      parent[i] += parent[j];
      parent[j] = i;
   }
};

/** Removes diagonal entries (representing self-connections) from graph */
Table RemoveSelfConnections(Table &graph)
{
   Table graph_fixed;
   graph_fixed.MakeI(graph.Size());
   Array<int> row;
   for (int i = 0; i < graph.Size(); ++i)
   {
      graph.GetRow(i, row);
      for (int j = 0; j < row.Size(); ++j)
      {
         if (row[j] != i) { graph_fixed.AddAColumnInRow(i); }
      }
   }
   graph_fixed.MakeJ();
   for (int i = 0; i < graph.Size(); ++i)
   {
      graph.GetRow(i, row);
      int k = 0;
      for (int j = 0; j < row.Size(); ++j)
      {
         if (row[j] != i)
         {
            graph_fixed.GetRow(i)[k] = row[j];
            ++k;
         }
      }
   }
   return graph_fixed;
}

// Returns the rank holding the graph element with global number i.
int OffsetRank(const vector<int> &offsets, int i)
{
   return upper_bound(offsets.begin(), offsets.end(), i) - offsets.begin() - 1;
}

// Converts offsets from GlobalOffsets into a hypre partitioning array:
// [offsets[rank], offsets[rank + 1]] if HYPRE_AssumedPartitionCheck(), and all
// of offsets otherwise.
Array<HYPRE_BigInt> HyprePartitioning(const vector<int> &offsets, int rank)
{
   Array<HYPRE_BigInt> partitioning;
   if (HYPRE_AssumedPartitionCheck())
   {
      partitioning.Append(offsets[rank]);
      partitioning.Append(offsets[rank + 1]);
   }
   else
   {
      for (int offset : offsets) { partitioning.Append(offset); }
   }
   return partitioning;
}


}

VoxelGraph::VoxelGraph(const ParFiniteElementSpace &pfes,
                       vector<CellIndex> element_to_cell_,
                       const VoxelReference &reference_fes_)
    : comm(pfes.GetComm()), rank(pfes.GetMyRank()),
      element_to_cell(std::move(element_to_cell_)),
      reference_fes(reference_fes_)
{
   MFEM_VERIFY(pfes.GetVDim() == reference_fes.GetVDim() &&
               (pfes.GetVDim() == 1 || pfes.GetOrdering() == Ordering::byVDIM),
               "Expected matching vector dimensions and interleaved true DOFs.");
   // Element-to-element table is (element-to-dof) * (dof-to-element)
   const Table &element_to_dof = pfes.GetElementToDofTable();
   unique_ptr<Table> dof_to_element(Transpose(element_to_dof));
   Table new_graph;
   Mult(element_to_dof, *dof_to_element, new_graph);
   graph = RemoveSelfConnections(new_graph);

   element_offsets = RankOffsets(comm, graph.Size());
   FindOffRankNeighbors(pfes);

   // The H1 element-to-dof table already uses MFEM's local numbering.
   num_local_dofs = pfes.GetNDofs();
   broken_to_local_dof.resize(element_to_dof.Size_of_connections());
   std::copy_n(element_to_dof.GetJ(), broken_to_local_dof.size(),
               broken_to_local_dof.begin());
   num_true_dofs = pfes.GetTrueVSize();
   global_true_dofs = pfes.GlobalTrueVSize();
   true_partition.SetSize(HYPRE_AssumedPartitionCheck() ? 2 : element_offsets.size());
   copy_n(pfes.GetTrueDofOffsets(), true_partition.Size(), true_partition.GetData());
   local_to_true.resize(num_local_dofs);
   for (int i = 0; i < num_local_dofs; ++i)
   {
      local_to_true[i] = pfes.GetGlobalTDofNumber(pfes.DofToVDof(i, 0));
   }
}

VoxelGraph::VoxelGraph(const VoxelSpace &fes, const VoxelReference &reference)
    : space(&fes), comm(fes.Comm()),
      reference_fes(reference), global_true_dofs(fes.GlobalSize()), num_true_dofs(fes.TrueSize())
{
    MPI_Comm_rank(comm, &rank);
    element_offsets = RankOffsets(comm, Cells().size());
    true_partition.SetSize(HYPRE_AssumedPartitionCheck() ? 2 : element_offsets.size());
    copy_n(fes.TruePartition(), true_partition.Size(), true_partition.GetData());
}

void VoxelGraph::EnsureAdjacency() const
{
    if (space && graph.Size() < 0) { space->BuildAdjacency(graph, off_rank_neighbors); }
}

int VoxelGraph::ElementRank(int global_e) const
{
   return OffsetRank(element_offsets, global_e);
}

void VoxelGraph::FindOffRankNeighbors(const ParFiniteElementSpace &pfes)
{
   ParMesh &pmesh = *pfes.GetParMesh();
   const GroupTopology &gtopo = pmesh.gtopo;
   const int nranks = element_offsets.size() - 1;
   unique_ptr<Table> vertex_to_element(pmesh.GetVertexToElementTable());

   // Identify each shared vertex across ranks by the global true dof number
   // of its vertex dof.
   auto global_vertex = [&](int v)
   {
      Array<int> dofs;
      pfes.GetVertexDofs(v, dofs);
      const int vdof = pfes.DofToVDof(dofs[0], 0);
      return static_cast<int>(pfes.GetGlobalTDofNumber(vdof) / pfes.GetVDim());
   };

   // Send [global vertex, global element] for every local element at every
   // shared vertex to every other rank sharing that vertex. Group 0 is the
   // local group.
   vector<vector<int>> send(nranks);
   unordered_map<int, int> shared_vertex; // global vertex -> local vertex
   for (int group = 1; group < pmesh.GetNGroups(); ++group)
   {
      const int *group_ranks = gtopo.GetGroup(group);
      const int group_size = gtopo.GetGroupSize(group);
      for (int i = 0; i < pmesh.GroupNVertices(group); ++i)
      {
         const int v = pmesh.GroupVertex(group, i);
         const int gv = global_vertex(v);
         shared_vertex[gv] = v;
         for (int j = 0; j < group_size; ++j)
         {
            const int r = gtopo.GetNeighborRank(group_ranks[j]);
            if (r == rank) { continue; }
            const int *row = vertex_to_element->GetRow(v);
            for (int k = 0; k < vertex_to_element->RowSize(v); ++k)
            {
               send[r].insert(send[r].end(),
                              {gv, GlobalElementNumber(row[k])});
            }
         }
      }
   }

   vector<int> recv_counts;
   const vector<int> recv = Exchange(comm, send, recv_counts);

   // Every local element at a received vertex neighbors the remote element.
   Array<Connection> edges;
   for (size_t pos = 0; pos < recv.size(); pos += 2)
   {
      const int v = shared_vertex.at(recv[pos]);
      const int remote_e = recv[pos + 1];
      const int *row = vertex_to_element->GetRow(v);
      for (int k = 0; k < vertex_to_element->RowSize(v); ++k)
      {
         edges.Append(Connection(row[k], remote_e));
      }
   }
   edges.Sort();
   edges.Unique();
   off_rank_neighbors.MakeFromList(graph.Size(), edges);
}

VoxelGraph VoxelGraph::CoarsenGraph(const CellOwnership &ownership,
                                    int coarse_level)
{
   if (space && Device::Allows(Backend::CUDA_MASK | Backend::HIP_MASK))
   {
      vector<int> offsets;
      vector<CellIndex> cells;
      Table local, remote;
      if (BuildFirstVoxelGraph(*space, offsets, cells, fine_to_coarse_element_map, local, remote))
      {
         return VoxelGraph(comm, std::move(offsets), std::move(local), std::move(remote),
                           std::move(cells), reference_fes);
      }
   }
   EnsureAdjacency();
   const int nranks = element_offsets.size() - 1;
   const int fine_level = coarse_level + 1;
   const int ne = graph.Size();
   const bool device = Device::Allows(Backend::CUDA_MASK | Backend::HIP_MASK);
   if (device && nranks == 1)
   {
      vector<CellIndex> parents;
      Table local, remote;
      if (DeviceLocalQuotient(graph,off_rank_neighbors,Cells(),parents,fine_to_coarse_element_map,
                              local,remote))
      {
         vector<int> offsets{0,int(parents.size())};
         return VoxelGraph(comm,std::move(offsets),std::move(local),std::move(remote),
                           std::move(parents),reference_fes);
      }
   }
   if (!device || nranks > 1)
   {
      graph.HostReadJ();
      off_rank_neighbors.HostReadJ();
   }

   const int first = element_offsets[rank];
   struct Child
   {
      int global;
      CellIndex cell; // parent grid cell
      int record;     // offset of a received row, or -1 for local children
   };
   vector<Child> children;
   vector<int> local_index(ne, -1);
   vector<vector<int>> to_owner(nranks);
   auto local_neighbors = [&](int e, auto visit)
   {
      for (int k = 0; k < graph.RowSize(e); ++k)
      {
         visit(first + graph.GetRow(e)[k]);
      }
      for (int k = 0; k < off_rank_neighbors.RowSize(e); ++k)
      {
         visit(off_rank_neighbors.GetRow(e)[k]);
      }
   };
   for (int e = 0; e < ne; ++e)
   {
      const CellIndex cell = AncestorCell(Cells()[e], fine_level, coarse_level);
      const int owner = ownership.GetOwner(coarse_level, cell);
      if (owner == rank)
      {
         local_index[e] = children.size();
         children.push_back({first + e, cell, -1});
      }
      else
      {
         auto &buf = to_owner[owner];
         buf.insert(buf.end(), {first + e, cell[0], cell[1], cell[2],
                                graph.RowSize(e) + off_rank_neighbors.RowSize(e)});
         local_neighbors(e, [&](int neighbor) { buf.push_back(neighbor); });
      }
   }
   vector<int> recv_counts;
   const vector<int> recv = Exchange(comm, to_owner, recv_counts);
   to_owner.clear();
   unordered_map<int, int> incoming;
   for (int pos = 0; pos < (int)recv.size(); pos += 5 + recv[pos + 4])
   {
      incoming.emplace(recv[pos], children.size());
      children.push_back({recv[pos], CellIndex(recv[pos+1], recv[pos+2], recv[pos+3]), pos});
   }
   auto neighbors = [&](const Child &child, auto visit)
   {
      if (child.record < 0) { local_neighbors(child.global - first, visit); }
      else
      {
         const int pos = child.record;
         for (int k = 0; k < recv[pos + 4]; ++k) { visit(recv[pos + 5 + k]); }
      }
   };
   auto is_local = [&](int global) { return global >= first && global < first + ne; };
   auto child_index = [&](int global)
   {
      if (is_local(global)) { return local_index[global - first]; }
      const auto it = incoming.find(global);
      return it == incoming.end() ? -1 : it->second;
   };

   unordered_map<int, int> ghost_coarse;
   vector<CellIndex> coarse_element_to_cell;
   vector<int> fine_to_coarse(children.size());
   Array<int> codes;
   if (device)
   {
      codes.SetSize(children.size());
      Array<CellCoordinates> cells(children.size());
      auto collect_ghost = [&](int g)
      {
         if (!is_local(g) && incoming.find(g) == incoming.end()) { ghost_coarse.emplace(g,-1); }
      };
      for (int i = 0; i < int(children.size()); ++i)
      {
         const auto &child = children[i];
         cells[i] = child.cell.ijk;
         codes[i] = child.record < 0 ? child.global-first : -1-child.record;
         if (nranks == 1) { continue; }
         if (child.record >= 0) { neighbors(child,collect_ghost); }
         else
         {
            const int e = child.global-first;
            for (int j = 0; j < off_rank_neighbors.RowSize(e); ++j)
            { collect_ghost(off_rank_neighbors.GetRow(e)[j]); }
         }
      }
      const int n = DeviceParentComponents(first,graph,off_rank_neighbors,codes,cells,
                                           local_index,recv,incoming,fine_to_coarse);
      coarse_element_to_cell.resize(n);
      for (int i = 0; i < int(children.size()); ++i)
      { coarse_element_to_cell[fine_to_coarse[i]] = children[i].cell; }
   }
   else
   {
      DisjointSets components(children.size());
      for (int i = 0; i < int(children.size()); ++i)
      {
         neighbors(children[i], [&](int global)
         {
            const int j = child_index(global);
            if (j >= 0 && j < i && children[i].cell == children[j].cell) { components.Join(i,j); }
            if (j < 0 && !is_local(global)) { ghost_coarse.emplace(global,-1); }
         });
      }
      vector<int> root_parent(children.size(),-1);
      for (int i = 0; i < int(children.size()); ++i)
      {
         int &parent = root_parent[components.Root(i)];
         if (parent < 0)
         {
            parent = coarse_element_to_cell.size();
            coarse_element_to_cell.push_back(children[i].cell);
         }
         fine_to_coarse[i] = parent;
      }
   }
   const int coarse_ne = coarse_element_to_cell.size();
   vector<int> coarse_offsets = RankOffsets(comm, coarse_ne);
   const int coarse_offset = coarse_offsets[rank];
   vector<vector<int>> assignments(nranks);
   fine_to_coarse_element_map.assign(ne, -1);
   Table parent_children;
   parent_children.MakeI(coarse_ne);
   for (int parent : fine_to_coarse) { parent_children.AddAColumnInRow(parent); }
   parent_children.MakeJ();
   for (int i = 0; i < (int)children.size(); ++i)
   {
      const int global = children[i].global;
      const int parent = coarse_offset + fine_to_coarse[i];
      parent_children.AddConnection(fine_to_coarse[i], i);
      if (is_local(global)) { fine_to_coarse_element_map[global - first] = parent; }
      else
      {
         auto &buf = assignments[ElementRank(global)];
         buf.insert(buf.end(), {global, parent});
      }
   }
   parent_children.ShiftUpI();
   const vector<int> recv_assignments = Exchange(comm, assignments, recv_counts);
   for (size_t pos = 0; pos < recv_assignments.size(); pos += 2)
   {
      fine_to_coarse_element_map[recv_assignments[pos] - first] = recv_assignments[pos + 1];
   }

   // Ask the ranks holding the ghost neighbors for their global coarse
   // elements. Replies come back in the order of the queries.
   vector<vector<int>> queries(nranks);
   for (const auto &[neighbor, parent] : ghost_coarse)
   {
      queries[ElementRank(neighbor)].push_back(neighbor);
   }
   const vector<int> recv_queries = Exchange(comm, queries, recv_counts);

   vector<vector<int>> answers(nranks);
   for (int src = 0, pos = 0; src < nranks; ++src)
   {
      for (const int end = pos + recv_counts[src]; pos < end; ++pos)
      {
         const int e = recv_queries[pos] - element_offsets[rank];
         answers[src].push_back(fine_to_coarse_element_map[e]);
      }
   }
   const vector<int> recv_answers = Exchange(comm, answers, recv_counts);
   answers.clear();

   for (int src = 0, pos = 0; src < nranks; ++src)
   {
      for (int neighbor : queries[src])
      {
         ghost_coarse[neighbor] = recv_answers[pos++];
      }
   }
   queries.clear();

   if (device)
   {
      vector<pair<int,int>> ghost_parents(ghost_coarse.begin(), ghost_coarse.end());
      for (const auto &[global, index] : incoming)
      {
         ghost_parents.emplace_back(global, coarse_offset + fine_to_coarse[index]);
      }
      Table local, remote;
      Array<int> parent_map(fine_to_coarse_element_map.data(),ne);
      if (BuildDeviceAdjacency(first, coarse_offset, graph, off_rank_neighbors, parent_children,
                               codes, parent_map, recv, ghost_parents, local, remote))
      {
         return VoxelGraph(comm, std::move(coarse_offsets), std::move(local), std::move(remote),
                           std::move(coarse_element_to_cell), reference_fes);
      }
   }

   graph.HostReadJ();
   off_rank_neighbors.HostReadJ();
   // Traverse the children of one parent at a time, keeping only distinct
   // coarse neighbors in each adjacency row.
   Array<Connection> local_edges, off_rank_edges;
   vector<int> row;
   for (int parent = 0; parent < coarse_ne; ++parent)
   {
      row.clear();
      for (int k = 0; k < parent_children.RowSize(parent); ++k)
      {
         neighbors(children[parent_children.GetRow(parent)[k]], [&](int global)
         {
            int other;
            if (is_local(global)) { other = fine_to_coarse_element_map[global - first]; }
            else
            {
               const auto it = incoming.find(global);
               other = it == incoming.end() ? ghost_coarse.at(global)
                                            : coarse_offset + fine_to_coarse[it->second];
            }
            if (other != coarse_offset + parent) { row.push_back(other); }
         });
      }
      sort(row.begin(), row.end());
      row.erase(unique(row.begin(), row.end()), row.end());
      for (int other : row)
      {
         const int local = other - coarse_offset;
         if (local >= 0 && local < coarse_ne) { local_edges.Append(Connection(parent, local)); }
         else { off_rank_edges.Append(Connection(parent, other)); }
      }
   }

   return VoxelGraph(comm, std::move(coarse_offsets),
                     Table(coarse_ne, local_edges),
                     Table(coarse_ne, off_rank_edges),
                     std::move(coarse_element_to_cell), reference_fes);
}

VoxelGraph VoxelGraph::CoarsenNaive(const CellOwnership &ownership, int level)
{
   vector<CellIndex> owned;
   unordered_map<CellIndex, int> numbers;
   for (const auto &child : Cells())
   {
      const auto cell = AncestorCell(child, level+1, level);
      if (numbers.emplace(cell,-1).second && ownership.GetOwner(level,cell) == rank)
      { owned.push_back(cell); }
   }
   const int ne = owned.size();
   auto offsets = RankOffsets(comm, ne);
   const int first = offsets[rank];
   const int dz_max = reference_fes.Dimension() == 3 ? 1 : 0;
   auto visit_neighbors = [&](const CellIndex &cell, auto visit)
   {
      for (int dz = -dz_max; dz <= dz_max; ++dz)
         for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx)
            {
               if (dx || dy || dz)
               {
                  visit(CellIndex(cell[0] + dx, cell[1] + dy, cell[2] + dz));
               }
            }
   };

   // Query each distinct parent or neighboring grid position once per rank.
   for (const auto &cell : owned)
   {
      visit_neighbors(cell, [&](const CellIndex &other) { numbers.emplace(other, -1); });
   }
   ownership.LookupElementNumbers(level, owned, first, numbers);

   fine_to_coarse_element_map.resize(Size());
   for (int e = 0; e < Size(); ++e)
   {
      const int parent = numbers.at(AncestorCell(Cells()[e], level + 1, level));
      MFEM_VERIFY(parent >= 0, "Missing occupied parent cell.");
      fine_to_coarse_element_map[e] = parent;
   }
   Array<Connection> local_edges, off_rank_edges;
   for (int e = 0; e < ne; ++e)
   {
      visit_neighbors(owned[e], [&](const CellIndex &other)
      {
         const int id = numbers.at(other);
         if (id < 0) { return; }
         if (id >= first && id < first + ne) { local_edges.Append(Connection(e, id - first)); }
         else { off_rank_edges.Append(Connection(e, id)); }
      });
   }
   return VoxelGraph(comm, std::move(offsets), Table(ne, local_edges),
                     Table(ne, off_rank_edges), std::move(owned), reference_fes);
}

VoxelGraph::VoxelGraph(MPI_Comm comm_, vector<int> element_offsets_,
                       Table graph_, Table off_rank_neighbors_,
                       vector<CellIndex> element_to_cell_,
                       const VoxelReference &reference_fes_)
    : comm(comm_),
      element_offsets(std::move(element_offsets_)),
      element_to_cell(std::move(element_to_cell_)),
      reference_fes(reference_fes_)
{
    MPI_Comm_rank(comm, &rank);
    graph.Swap(graph_);
    off_rank_neighbors.Swap(off_rank_neighbors_);
    CreateReferenceDofMap();
    if (Device::Allows(Backend::CUDA_MASK | Backend::HIP_MASK))
    {
        num_local_dofs = DeviceLocalDofs(graph,Cells(),reference_fes.Dimension(),
                                         local_to_neighbor_dof_map,broken_to_local_dof);
    }
    else { CreateBrokenToLocalDofMap(); }
    NumberTrueDofs();
}

void VoxelGraph::CreateReferenceDofMap()
{
    reference_fes.NeighborDofs(local_to_neighbor_dof_map);
}

void VoxelGraph::CreateBrokenToLocalDofMap()
{
    const int dofs_per_elem = reference_fes.Dofs();
    const int ne = graph.Size();
    const int nbdofs = dofs_per_elem * ne;
    DisjointSets components(nbdofs);
    for (int e = 0; e < ne; ++e)
    {
        for (int k = 0; k < graph.RowSize(e); ++k)
        {
            const int neighbor = graph.GetRow(e)[k];
            if (neighbor >= e) { continue; }
            for (int i = 0; i < dofs_per_elem; ++i)
            {
                const int j = GetNeighborDof(e, i, neighbor);
                if (j >= 0) { components.Join(e * dofs_per_elem + i, neighbor * dofs_per_elem + j); }
            }
        }
    }

    broken_to_local_dof.assign(nbdofs, -1);
    for (int i = 0; i < nbdofs; ++i)
    {
        int &dof = broken_to_local_dof[components.Root(i)];
        if (dof < 0) { dof = num_local_dofs++; }
        broken_to_local_dof[i] = dof;
    }
}

void VoxelGraph::PropagateSharedLabels(vector<int> &label) const
{
    const int nranks = element_offsets.size() - 1;
    if (GlobalNE() == 0 || ElementRank(0) == ElementRank(GlobalNE() - 1)) { return; }
    const int ndof = reference_fes.Dofs();

    off_rank_neighbors.HostReadJ();
    // Exchange the element geometry and local dof numbers once. The graph
    // is symmetric, so both ends discover the same shared pairs.
    vector<vector<int>> geometry(nranks);
    for (int e = 0; e < Size(); ++e)
    {
        const auto &cell = Cells()[e];
        for (int k = 0; k < off_rank_neighbors.RowSize(e); ++k)
        {
            const int neighbor = off_rank_neighbors.GetRow(e)[k];
            auto &msg = geometry[ElementRank(neighbor)];
            msg.insert(msg.end(), {neighbor, cell[0], cell[1], cell[2]});
            const auto first = broken_to_local_dof.begin() + e * ndof;
            msg.insert(msg.end(), first, first + ndof);
        }
    }
    vector<int> peers;
    vector<vector<int>> messages;
    for (int r = 0; r < nranks; ++r)
    {
        if (geometry[r].empty()) { continue; }
        peers.push_back(r);
        messages.push_back(std::move(geometry[r]));
    }
    MPI_Comm neighbors;
    const int degree = peers.size();
    MPI_Dist_graph_create_adjacent(comm, degree, peers.data(), MPI_UNWEIGHTED,
        degree, peers.data(), MPI_UNWEIGHTED, MPI_INFO_NULL, 0, &neighbors);
    vector<int> counts;
    const auto records = Exchange(neighbors, messages, counts, /*neighborhood=*/true);
    messages.clear();

    vector<int> send_dofs, send_counts, send_starts, recv_counts, recv_starts;
    vector<pair<int, int>> targets; // received label slot -> matching local dof
    int recv_size = 0, pos = 0;
    for (int count : counts)
    {
        vector<pair<int, int>> pairs; // (remote dof, local dof)
        const int end = pos + count;
        for (; pos < end; pos += 4 + ndof)
        {
            const int e = records[pos] - element_offsets[rank];
            const CellIndex cell(records[pos + 1], records[pos + 2], records[pos + 3]);
            for (int i = 0; i < ndof; ++i)
            {
                const int j = GetNeighborDof(element_to_cell[e], i, cell);
                if (j >= 0)
                {
                    pairs.emplace_back(records[pos + 4 + j], broken_to_local_dof[e * ndof + i]);
                }
            }
        }
        sort(pairs.begin(), pairs.end());
        pairs.erase(unique(pairs.begin(), pairs.end()), pairs.end());
        send_starts.push_back(send_dofs.size());
        recv_starts.push_back(recv_size);
        int previous = -1;
        for (const auto &[remote, local] : pairs)
        {
            if (previous != remote) { ++recv_size; previous = remote; }
            targets.emplace_back(recv_size - 1, local);
            send_dofs.push_back(local);
        }
        // Each peer expects our distinct local dofs in ascending order.
        auto first = send_dofs.begin() + send_starts.back();
        sort(first, send_dofs.end());
        send_dofs.erase(unique(first, send_dofs.end()), send_dofs.end());
        send_counts.push_back(send_dofs.size() - send_starts.back());
        recv_counts.push_back(recv_size - recv_starts.back());
    }

    vector<int> send(send_dofs.size()), recv(recv_size);
    int changed;
    do
    {
        for (size_t i = 0; i < send.size(); ++i) { send[i] = label[send_dofs[i]]; }
        MPI_Neighbor_alltoallv(send.data(), send_counts.data(), send_starts.data(), MPI_INT,
                               recv.data(), recv_counts.data(), recv_starts.data(), MPI_INT,
                               neighbors);
        changed = 0;
        for (const auto &[slot, local] : targets)
        {
            if (recv[slot] < label[local])
            {
                label[local] = recv[slot];
                changed = 1;
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, &changed, 1, MPI_INT, MPI_LOR, comm);
    } while (changed);
    MPI_Comm_free(&neighbors);
}

void VoxelGraph::NumberTrueDofs()
{
    const int nranks = element_offsets.size() - 1;
    const int ndofs = num_local_dofs;

    if (nranks == 1)
    {
        const int vd = reference_fes.GetVDim();
        MFEM_VERIFY(ndofs <= std::numeric_limits<int>::max()/vd,"Too many local vector DOFs");
        num_true_dofs = ndofs*vd;
        global_true_dofs = num_true_dofs;
        true_partition.SetSize(2);
        true_partition[0] = 0;
        true_partition[1] = num_true_dofs;
        local_to_true.resize(ndofs);
        for (int i = 0; i < ndofs; ++i) { local_to_true[i] = i*vd; }
        return;
    }

    // 1. Label each local dof with its global number.
    const vector<int> dof_offsets = RankOffsets(comm, ndofs);
    vector<int> label(ndofs);
    for (int dof = 0; dof < ndofs; ++dof)
    {
        label[dof] = dof_offsets[rank] + dof;
    }

    PropagateSharedLabels(label);

    // 3. A local dof still labeled with its own global number holds the
    //    smallest label among the copies of its true dof, so this rank owns
    //    that true dof.
    auto owned = [&](int dof) { return label[dof] == dof_offsets[rank] + dof; };

    local_to_true.resize(ndofs);
    int ntruedofs = 0;
    for (int dof = 0; dof < ndofs; ++dof)
    {
        if (owned(dof)) { local_to_true[dof] = ntruedofs++; }
    }
    const vector<int> truedof_offsets = RankOffsets(comm, ntruedofs);
    for (int dof = 0; dof < ndofs; ++dof)
    {
        if (owned(dof)) { local_to_true[dof] += truedof_offsets[rank]; }
    }

    // Ask the rank holding the smallest label of each remaining dof for its
    // true dof number. The answers from each rank come back in the order of
    // the queries sent to it.
    // Sends [label]
    vector<vector<int>> queries(nranks);
    for (int dof = 0; dof < ndofs; ++dof)
    {
        if (!owned(dof))
        {
            queries[OffsetRank(dof_offsets, label[dof])].push_back(label[dof]);
        }
    }
    vector<int> query_counts;
    const vector<int> recv_queries = Exchange(comm, queries, query_counts);

    // Sends [true dof]
    vector<vector<HYPRE_BigInt>> answers(nranks);
    {
        int pos = 0;
        for (int src = 0; src < nranks; ++src)
        {
            for (int k = 0; k < query_counts[src]; ++k, ++pos)
            {
                const int dof = recv_queries[pos] - dof_offsets[rank];
                answers[src].push_back(local_to_true[dof]);
            }
        }
    }
    vector<int> answer_counts;
    const auto recv_answers = Exchange(comm, answers, answer_counts);

    vector<int> next_answer(nranks, 0);
    for (int r = 1; r < nranks; ++r)
    {
        next_answer[r] = next_answer[r - 1] + answer_counts[r - 1];
    }
    for (int dof = 0; dof < ndofs; ++dof)
    {
        if (!owned(dof))
        {
            const int r = OffsetRank(dof_offsets, label[dof]);
            local_to_true[dof] = recv_answers[next_answer[r]++];
        }
    }

    const int vdim = reference_fes.GetVDim();
    num_true_dofs = vdim * ntruedofs;
    global_true_dofs = HYPRE_BigInt(truedof_offsets.back()) * vdim;
    true_partition = HyprePartitioning(truedof_offsets, rank);
    for (auto &offset : true_partition) { offset *= vdim; }
    for (auto &dof : local_to_true) { dof *= vdim; }
}

unique_ptr<HypreParMatrix> VoxelGraph::MakeBrokenToTrueDofMatrix() const
{
    const int ndof = reference_fes.Dofs();
    const int vdim = reference_fes.GetVDim();
    const int n = Size() * ndof * vdim;
    auto rows = HyprePartitioning(element_offsets, rank);
    for (auto &offset : rows) { offset *= ndof * vdim; }
    Array<int> I(n + 1);
    Array<HYPRE_BigInt> J(n);
    Vector ones(n);
    ones = 1.0;
    // MFEM element matrices order the scalar nodes within each component.
    int row = 0;
    for (int e = 0; e < Size(); ++e)
    {
        for (int c = 0; c < vdim; ++c)
        {
            for (int i = 0; i < ndof; ++i, ++row)
            {
                I[row] = row;
                J[row] = GlobalTrueDof(e * ndof + i, c);
            }
        }
    }
    I[n] = n;
    return make_unique<HypreParMatrix>(comm, n, HYPRE_BigInt(GlobalNE()) * ndof * vdim,
                                       GlobalTrueSize(), I.GetData(), J.GetData(),
                                       ones.GetData(), rows.GetData(), TruePartition());
}

int VoxelGraph::GetNeighborDof(const CellIndex &e_cell, int e_dof,
                               const CellIndex &neighbor_cell) const
{
    int neighbor_ref_element = neighbor_cell[0] - e_cell[0] + 1
                             + 3 * (neighbor_cell[1] - e_cell[1] + 1);
    if (reference_fes.Dimension() == 3)
    {
        neighbor_ref_element += 9 * (neighbor_cell[2] - e_cell[2] + 1);
    }
    return local_to_neighbor_dof_map(e_dof, neighbor_ref_element);
}
