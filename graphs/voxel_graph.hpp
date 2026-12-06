#pragma once

#include "cell_ownership.hpp"
#include "space.hpp"
#include "reference.hpp"
#include "mfem.hpp"
#include <unordered_map>

using namespace mfem;
using namespace std;

enum class Coarsening { Graph, Naive };

class VoxelGraph
{
public:
    // Create a graph where each vertex of the graph corresponds to an occupied
    // pixel/voxel in the image, and edges are created using vertex adjacency
    // of the pixels/voxels. element_to_cell gives the grid cell of each
    // element of pfes's mesh. Each rank holds the elements of its part of the 
    // mesh, and neighbors on other ranks are found through the shared mesh 
    // vertices.
    VoxelGraph(const ParFiniteElementSpace &pfes,
               vector<CellIndex> element_to_cell,
               const VoxelReference &reference_fes);

    VoxelGraph(const VoxelSpace &space, const VoxelReference &reference);

    // Returns the graph over a coarsened mesh. Each grid cell of the coarse 
    // mesh is obtained by coarsening a 2x2(x2) block of grid cells in the finer
    // mesh. Each connected component of the graph over a coarse grid cell 
    // becomes a new vertex in the coarse graph.
    //
    // All of the coarsening work for a coarse grid cell (connected components
    // and coarse adjacency) is done on the cell's owner from ownership, and
    // the resulting coarse elements live on that rank:
    //   1. Only children of remotely owned cells are sent to their owners
    //      with their neighbor lists. Local children use the graph directly.
    //   2. Each owner labels the connected components of its cells, and tells
    //      the rank holding each fine element which coarse element it joined.
    //   3. Each owner asks the ranks holding neighbors outside its cells for
    //      their coarse elements, then builds the coarse adjacency.
    VoxelGraph CoarsenGraph(const CellOwnership &ownership, int coarse_level);

    // One element per occupied parent cell. All touching parents share DOFs.
    VoxelGraph CoarsenNaive(const CellOwnership &ownership, int coarse_level);

    // Global number of local element e. Elements are numbered contiguously by
    // rank (like the values in CSR format).
    int GlobalElementNumber(int e) const { return element_offsets[rank] + e; }

    // Rank holding the element with global number global_e.
    int ElementRank(int global_e) const;

    int GlobalNE() const { return element_offsets.back(); }

    // Adjacency between local elements, in local element numbering.
    const Table &GetGraph() const { EnsureAdjacency(); graph.HostReadJ(); return graph; }

    // Global numbers of the neighbors of each local element that live on
    // other ranks (one row per local element).
    const Table &GetOffRankNeighbors() const
    {
        EnsureAdjacency();
        off_rank_neighbors.HostReadJ();
        return off_rank_neighbors;
    }

    MPI_Comm GetComm() const { return comm; }

    // True dofs have one contiguous range per rank.
    const HYPRE_BigInt *TruePartition() const { return true_partition.GetData(); }
    HYPRE_BigInt FirstTrueDof() const
    {
        return true_partition[HYPRE_AssumedPartitionCheck() ? 0 : rank];
    }
    int TrueSize() const { return num_true_dofs; }
    HYPRE_BigInt GlobalTrueSize() const { return global_true_dofs; }
    // True DOFs are interleaved by component at each scalar node.
    HYPRE_BigInt GlobalTrueDof(int broken_dof, int component = 0) const
    {
        return (space ? space->GlobalDof(broken_dof) : local_to_true[broken_to_local_dof[broken_dof]]) + component;
    }

    // Boolean assembly map, constructed only when assembling a coarse matrix.
    unique_ptr<HypreParMatrix> MakeBrokenToTrueDofMatrix() const;

    // Global number of the coarse element containing each local element.
    const vector<int> &GetFineToCoarseElementMap() const 
    { 
        return fine_to_coarse_element_map;
    }

    const CellIndex &GetElementCell(int e) const { return Cells()[e]; }

    int Size() const { return Cells().size(); }

private:
    const VoxelSpace *space = nullptr;
    MPI_Comm comm;
    int rank;

    // element_offsets[r] is the global number of the first element on rank r;
    // size is nranks + 1.
    vector<int> element_offsets;

    // Graph structure. graph holds edges between local elements;
    // off_rank_neighbors holds the global numbers of neighbors on other ranks.
    // The Q1 mask path needs no finest-level edge table. Materialize it only
    // for callers inspecting fine adjacency or using the generic coarsener.
    void EnsureAdjacency() const;
    mutable Table graph;
    mutable Table off_rank_neighbors;
    vector<CellIndex> element_to_cell;
    const vector<CellIndex> &Cells() const
    { return space ? space->Partition().cells : element_to_cell; }

    // Fine-to-coarse element map. This is the "labeling" of each fine element
    // that determines which coarse element it belongs to (global coarse
    // numbering).
    vector<int> fine_to_coarse_element_map;

    // Reference FES needed to determine DoF identification
    const VoxelReference &reference_fes;

    // Number of distinct dofs on this rank.
    int num_local_dofs = 0;

    // Maps each broken dof index to the local dof index.
    // Size is (ne * dofs_per_element).
    vector<int> broken_to_local_dof;

    // Global true DOF of component zero for each local scalar node.
    vector<HYPRE_BigInt> local_to_true;
    Array<HYPRE_BigInt> true_partition;
    HYPRE_BigInt global_true_dofs;
    int num_true_dofs;

    // Matrix whose (i,j) entry denotes the local dof number on reference
    // element j which is identified with the local dof i on
    // the central reference element.
    DenseMatrix local_to_neighbor_dof_map;    

    VoxelGraph(MPI_Comm comm, vector<int> element_offsets, Table graph,
               Table off_rank_neighbors,
               vector<CellIndex> element_to_cell, 
               const VoxelReference &reference_fes);

    // Finds off_rank_neighbors: elements on other ranks sharing a mesh vertex
    // with a local element. Collective.
    void FindOffRankNeighbors(const ParFiniteElementSpace &pfes);

    // Creates the matrix whose ith row represents a local dof number
    // and jth column represents a reference element in the reference mesh.
    void CreateReferenceDofMap();
    
    // Identifies broken dofs shared between neighboring local elements, then
    // builds broken_to_local_dof and sets num_local_dofs.
    void CreateBrokenToLocalDofMap();

    // Propagate minimum labels across shared dofs until every rank agrees.
    void PropagateSharedLabels(vector<int> &label) const;

    // Numbers true dofs on a coarse level by identifying local dofs
    // with the matching dofs of neighboring elements on other ranks.
    //   1. Each local dof is labeled with a global number given by its local 
    //      number plus the number of local dofs on lower ranks.
    //   2. Each rank sends the labels of local dofs on every element with 
    //      off-rank neighbors to the neighbors' ranks. Each received label 
    //      replaces the label of the matching local dof if it is smaller. This 
    //      repeats until no label changes, so every copy of a dof ends with the
    //      smallest label among its copies.
    //   3. The rank holding the local dof with that smallest label owns the
    //      true dof. Owned true dofs are numbered globally, and the other ranks
    //      ask the owners for the true dof numbers of their copies.
    void NumberTrueDofs();

    // Returns the local dof number on neighbor element that corresponds
    // to the local dof number e_dof on element e. If the dof is not shared
    // between elements, returns -1
    int GetNeighborDof(int e, int e_dof, int neighbor) const
    {
        return GetNeighborDof(element_to_cell[e], e_dof,
                              element_to_cell[neighbor]);
    }

    // Same as above, for elements in grid cells e_cell and neighbor_cell.
    int GetNeighborDof(const CellIndex &e_cell, int e_dof,
                       const CellIndex &neighbor_cell) const;
};
