#include "voxel_graph.hpp"
#include "mfem.hpp"
#include "voxel_image.hpp"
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

// Returns offsets with offsets[r] the global number of the first of the n
// elements on rank r, and offsets[nranks] the global count.
vector<int> GlobalOffsets(MPI_Comm comm, int n)
{
   int nranks;
   MPI_Comm_size(comm, &nranks);
   vector<int> counts(nranks);
   MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
   vector<int> offsets(nranks + 1, 0);
   long long total = 0;
   for (int r = 0; r < nranks; ++r)
   {
      total += counts[r];
      offsets[r + 1] = total;
   }
   return offsets;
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

// Returns the boolean parallel matrix whose local row i has a single 1 in
// global column cols[i]. Rows and columns are partitioned by row_offsets and
// col_offsets from GlobalOffsets.
unique_ptr<HypreParMatrix> BooleanParMatrix(MPI_Comm comm,
                                            const vector<int> &row_offsets,
                                            const vector<int> &col_offsets,
                                            const vector<int> &cols)
{
   int rank;
   MPI_Comm_rank(comm, &rank);
   const int nranks = row_offsets.size() - 1;
   const int nrows = cols.size();

   Array<int> I(nrows + 1);
   Array<HYPRE_BigInt> J(nrows);
   Vector data(nrows);
   for (int i = 0; i < nrows; ++i)
   {
      I[i] = i;
      J[i] = cols[i];
   }
   I[nrows] = nrows;
   data = 1.0;

   const Array<HYPRE_BigInt> rows = HyprePartitioning(row_offsets, rank);
   const Array<HYPRE_BigInt> col_part = HyprePartitioning(col_offsets, rank);
   return make_unique<HypreParMatrix>(comm, nrows, row_offsets[nranks],
                                      col_offsets[nranks], I.GetData(),
                                      J.GetData(), data.GetData(),
                                      rows.GetData(), col_part.GetData());
}
}

VoxelGraph::VoxelGraph(const ParFiniteElementSpace &pfes,
                       vector<CellIndex> element_to_cell_,
                       const FiniteElementSpace &reference_fes_)
    : comm(pfes.GetComm()), rank(pfes.GetMyRank()),
      element_to_cell(std::move(element_to_cell_)),
      reference_fes(reference_fes_)
{
   // Element-to-element table is (element-to-dof) * (dof-to-element)
   const Table &element_to_dof = pfes.GetElementToDofTable();
   unique_ptr<Table> dof_to_element(Transpose(element_to_dof));
   Table new_graph;
   Mult(element_to_dof, *dof_to_element, new_graph);
   graph = RemoveSelfConnections(new_graph);

   element_offsets = GlobalOffsets(comm, graph.Size());
   FindOffRankNeighbors(pfes);

   // Create maps between grid cells and elements
   for (int e = 0; e < (int)element_to_cell.size(); ++e)
   {
      const CellIndex &cell = element_to_cell[e];
      vector<int> &elements = cell_to_elements[cell];
      if (elements.empty()) { grid_cells.push_back(cell); }
      elements.push_back(e);
   }

   // The H1 element-to-dof table already uses MFEM's local numbering.
   num_local_dofs = pfes.GetNDofs();
   broken_to_local_dof.resize(element_to_dof.Size_of_connections());
   std::copy_n(element_to_dof.GetJ(), broken_to_local_dof.size(),
               broken_to_local_dof.begin());
   dof_truedof = pfes.Dof_TrueDof_Matrix();
   CreateBrokenToTrueDofMatrix();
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
      const HYPRE_BigInt gv = pfes.GetGlobalTDofNumber(dofs[0]);
      return (int)gv;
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
   const int nranks = element_offsets.size() - 1;
   const int fine_level = coarse_level + 1;
   const int ne = graph.Size();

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
      const CellIndex cell = AncestorCell(element_to_cell[e], fine_level, coarse_level);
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

   DisjointSets components(children.size());
   unordered_map<int, int> ghost_coarse;
   for (int i = 0; i < (int)children.size(); ++i)
   {
      neighbors(children[i], [&](int global)
      {
         const int j = child_index(global);
         if (j >= 0 && j < i && children[i].cell == children[j].cell)
         {
            components.Join(i, j);
         }
         if (j < 0 && !is_local(global)) { ghost_coarse.emplace(global, -1); }
      });
   }

   vector<CellIndex> coarse_grid_cells, coarse_element_to_cell;
   unordered_map<CellIndex, vector<int>> coarse_cell_to_elements;
   vector<int> root_parent(children.size(), -1), fine_to_coarse(children.size());
   for (int i = 0; i < (int)children.size(); ++i)
   {
      int &parent = root_parent[components.Root(i)];
      if (parent < 0)
      {
         parent = coarse_element_to_cell.size();
         const CellIndex &cell = children[i].cell;
         coarse_element_to_cell.push_back(cell);
         auto &elements = coarse_cell_to_elements[cell];
         if (elements.empty()) { coarse_grid_cells.push_back(cell); }
         elements.push_back(parent);
      }
      fine_to_coarse[i] = parent;
   }
   const int coarse_ne = coarse_element_to_cell.size();
   vector<int> coarse_offsets = GlobalOffsets(comm, coarse_ne);
   const int coarse_offset = coarse_offsets[rank];
   vector<vector<int>> assignments(nranks);
   fine_to_coarse_element_map.assign(ne, -1);
   coarse_to_fine_elements_map.assign(coarse_ne, {});
   for (int i = 0; i < (int)children.size(); ++i)
   {
      const int global = children[i].global;
      const int parent = coarse_offset + fine_to_coarse[i];
      coarse_to_fine_elements_map[fine_to_coarse[i]].insert(global);
      if (is_local(global)) { fine_to_coarse_element_map[global - first] = parent; }
      else
      {
         auto &buf = assignments[ElementRank(global)];
         buf.insert(buf.end(), {global, parent});
      }
   }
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

   // Traverse the children of one parent at a time, keeping only distinct
   // coarse neighbors in each adjacency row.
   Array<Connection> local_edges, off_rank_edges;
   vector<int> row;
   for (int parent = 0; parent < coarse_ne; ++parent)
   {
      row.clear();
      for (int child : coarse_to_fine_elements_map[parent])
      {
         neighbors(children[child_index(child)], [&](int global)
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
                     std::move(coarse_grid_cells),
                     std::move(coarse_cell_to_elements),
                     std::move(coarse_element_to_cell), reference_fes);
}

VoxelGraph::VoxelGraph(MPI_Comm comm_, vector<int> element_offsets_,
                       Table graph_, Table off_rank_neighbors_,
                       vector<CellIndex> grid_cells_,
                       unordered_map<CellIndex, vector<int>> cell_to_elements_,
                       vector<CellIndex> element_to_cell_,
                       const FiniteElementSpace &reference_fes_)
    : comm(comm_),
      element_offsets(std::move(element_offsets_)),
      grid_cells(std::move(grid_cells_)),
      cell_to_elements(std::move(cell_to_elements_)),
      element_to_cell(std::move(element_to_cell_)),
      reference_fes(reference_fes_)
{
    MPI_Comm_rank(comm, &rank);
    graph.Swap(graph_);
    off_rank_neighbors.Swap(off_rank_neighbors_);
    CreateReferenceDofMap();
    CreateBrokenToLocalDofMap();
    CreateDofTrueDofMatrix();
    CreateBrokenToTrueDofMatrix();
}

void VoxelGraph::CreateReferenceDofMap()
{
    const int dofs_per_elem = reference_fes.GetFE(0)->GetDof();
    const int d = reference_fes.GetMesh()->Dimension();

    local_to_neighbor_dof_map.SetSize(dofs_per_elem, pow(3,d));
    local_to_neighbor_dof_map = -1;

    Array<int> ref_dofs;
    int central_element = 0.5 * (pow(3,d)-1);
    reference_fes.GetElementDofs(central_element, ref_dofs);

    // For each local dof of reference element, find the neighboring elements
    // who share the dof, and list the corresponding local dof number on
    // neighbor.
    for (int i = 0; i < dofs_per_elem; ++i)
    {
        int dof = ref_dofs[i];
        for (int e = 0; e < pow(3,d); ++e)
        {
            if (e == central_element) { continue; }
            Array<int> neighbor_dofs;
            reference_fes.GetElementDofs(e, neighbor_dofs);
            for (int j = 0; j < neighbor_dofs.Size(); ++j)
            {
                if (neighbor_dofs[j] == dof)
                {
                    local_to_neighbor_dof_map(i,e) = j;
                    break;
                }
            }
        }
    }
}

void VoxelGraph::CreateBrokenToLocalDofMap()
{
    const int dofs_per_elem = reference_fes.GetFE(0)->GetDof();
    const int ne = graph.Size();
    const int nbdofs = dofs_per_elem * ne;
    Array<int> dof_labeling;

    std::vector<int> element_component_index(nbdofs);
    std::vector<std::set<int>> connected_components(nbdofs);

    // Initialize E_i = { i } and component index
    for (int i = 0; i < nbdofs; ++i)
    {
        connected_components[i].emplace(i);
        element_component_index[i] = i;
    }

    // Method to merge connected component j into connected component i
    auto merge = [&](int i, int j)
    {
        const int ci = element_component_index[i];
        const int cj = element_component_index[j];
        if (ci == cj) { return; }
        for (int member : connected_components[cj])
        {
            element_component_index[member] = ci;
        }
        connected_components[ci].merge(connected_components[cj]);
        connected_components[cj].clear();
    };

    for (int e = 0; e < ne; ++e)
    {
        Array<int> connected_elements;
        graph.GetRow(e, connected_elements);

        for (int e_dof = 0; e_dof < dofs_per_elem; ++e_dof)
        {
            for (int neighbor : connected_elements)
            {
                int neighbor_dof = GetNeighborDof(e, e_dof, neighbor);
                if (neighbor_dof != -1)
                {
                    int e_index = dofs_per_elem * e + e_dof;
                    int neighbor_index = dofs_per_elem * neighbor
                                         + neighbor_dof;
                    int ci = element_component_index[e_index];
                    int cj = element_component_index[neighbor_index];
                    if (ci != cj)
                    {
                        merge(e_index, neighbor_index);
                    }
                }
            }
        }
    }

    // Build map from broken dof number to local dof number. Each nonempty
    // connected component becomes one local dof.
    broken_to_local_dof.assign(nbdofs, -1);
    int dof = 0;
    for (int i = 0; i < nbdofs; ++i)
    {
        if (connected_components[i].empty()) { continue; }
        for (int broken_dof : connected_components[i])
        {
            broken_to_local_dof[broken_dof] = dof;
        }
        ++dof;
    }
    num_local_dofs = dof;
}

void VoxelGraph::CreateDofTrueDofMatrix()
{
    const int nranks = element_offsets.size() - 1;
    const int dofs_per_elem = reference_fes.GetFE(0)->GetDof();
    const int ndofs = num_local_dofs;

    // 1. Label each local dof with its global number.
    const vector<int> dof_offsets = GlobalOffsets(comm, ndofs);
    vector<int> label(ndofs);
    for (int dof = 0; dof < ndofs; ++dof)
    {
        label[dof] = dof_offsets[rank] + dof;
    }

    // 2. Lower each label to the smallest label of the matching dofs on
    //    off-rank neighbors until no label changes anywhere.
    // Sends [neighbor global element, i, j, k, labels of the
    //        element's dofs]
    const int message_size = 4 + dofs_per_elem;
    bool changed = true;
    while (changed)
    {
        vector<vector<int>> send(nranks);
        Array<int> neighbors;
        for (int e = 0; e < Size(); ++e)
        {
            const CellIndex &cell = element_to_cell[e];
            off_rank_neighbors.GetRow(e, neighbors);
            for (int neighbor : neighbors)
            {
                vector<int> &buf = send[ElementRank(neighbor)];
                buf.insert(buf.end(), {neighbor, cell[0], cell[1], cell[2]});
                for (int i = 0; i < dofs_per_elem; ++i)
                {
                    buf.push_back(label[broken_to_local_dof[e * dofs_per_elem + i]]);
                }
            }
        }
        vector<int> recv_counts;
        const vector<int> recv = Exchange(comm, send, recv_counts);

        int local_changed = 0;
        for (size_t pos = 0; pos < recv.size(); pos += message_size)
        {
            const int e = recv[pos] - element_offsets[rank];
            const CellIndex neighbor_cell(recv[pos + 1], recv[pos + 2],
                                          recv[pos + 3]);
            const int *neighbor_labels = &recv[pos + 4];
            for (int e_dof = 0; e_dof < dofs_per_elem; ++e_dof)
            {
                const int neighbor_dof =
                    GetNeighborDof(element_to_cell[e], e_dof, neighbor_cell);
                if (neighbor_dof == -1) { continue; }
                int &l = label[broken_to_local_dof[e * dofs_per_elem + e_dof]];
                if (neighbor_labels[neighbor_dof] < l)
                {
                    l = neighbor_labels[neighbor_dof];
                    local_changed = 1;
                }
            }
        }
        int global_changed = 0;
        MPI_Allreduce(&local_changed, &global_changed, 1, MPI_INT, MPI_LOR, comm);
        changed = global_changed;
    }

    // 3. A local dof still labeled with its own global number holds the
    //    smallest label among the copies of its true dof, so this rank owns
    //    that true dof.
    auto owned = [&](int dof) { return label[dof] == dof_offsets[rank] + dof; };

    vector<int> dof_to_truedof(ndofs, -1);
    int ntruedofs = 0;
    for (int dof = 0; dof < ndofs; ++dof)
    {
        if (owned(dof)) { dof_to_truedof[dof] = ntruedofs++; }
    }
    const vector<int> truedof_offsets = GlobalOffsets(comm, ntruedofs);
    for (int dof = 0; dof < ndofs; ++dof)
    {
        if (owned(dof)) { dof_to_truedof[dof] += truedof_offsets[rank]; }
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
    vector<vector<int>> answers(nranks);
    {
        int pos = 0;
        for (int src = 0; src < nranks; ++src)
        {
            for (int k = 0; k < query_counts[src]; ++k, ++pos)
            {
                const int dof = recv_queries[pos] - dof_offsets[rank];
                answers[src].push_back(dof_to_truedof[dof]);
            }
        }
    }
    vector<int> answer_counts;
    const vector<int> recv_answers = Exchange(comm, answers, answer_counts);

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
            dof_to_truedof[dof] = recv_answers[next_answer[r]++];
        }
    }

    owned_dof_truedof = BooleanParMatrix(comm, dof_offsets, truedof_offsets,
                                         dof_to_truedof);
    dof_truedof = owned_dof_truedof.get();
}

void VoxelGraph::CreateBrokenToTrueDofMatrix()
{
    const int dofs_per_elem = reference_fes.GetFE(0)->GetDof();
    const int nbdofs = Size() * dofs_per_elem;

    // Broken dofs are numbered globally element by element, and local dofs
    // rank by rank (as in GetDofTrueDofMatrix).
    vector<int> broken_offsets(element_offsets);
    for (int &offset : broken_offsets) { offset *= dofs_per_elem; }
    const vector<int> local_offsets = GlobalOffsets(comm, num_local_dofs);

    vector<int> broken_to_global_local_dof(nbdofs);
    for (int bdof = 0; bdof < nbdofs; ++bdof)
    {
        broken_to_global_local_dof[bdof] =
            local_offsets[rank] + broken_to_local_dof[bdof];
    }
    const unique_ptr<HypreParMatrix> broken_to_local = BooleanParMatrix(
        comm, broken_offsets, local_offsets, broken_to_global_local_dof);

    broken_to_truedof.reset(ParMult(broken_to_local.get(), dof_truedof, true));
}

int VoxelGraph::GetNeighborDof(const CellIndex &e_cell, int e_dof,
                               const CellIndex &neighbor_cell) const
{
    int d = reference_fes.GetMesh()->Dimension();
    int neighbor_ref_element = 0;
    for (int i = 0; i < d; ++i)
    {
        neighbor_ref_element += (neighbor_cell[i] - e_cell[i] + 1) * pow(3, i);
    }
    return local_to_neighbor_dof_map(e_dof, neighbor_ref_element);
}
