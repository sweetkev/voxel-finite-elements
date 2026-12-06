# pragma once

#include "mfem.hpp"
#include "voxel_graph.hpp"

enum class CoarseOperator { Galerkin, Rediscretized };

class VoxelGraphOperator
{
public:
    // The fine operator supplies the common voxel matrix for coarsening.
    VoxelGraphOperator(const VoxelReference &reference_fes_, VoxelGraph &graph_,
                       const DenseMatrix &element_matrix);

    // Constructor for coarser levels which uses the finer operator. graph_ is
    // the coarsening of fine_operator's graph, and local_prolongation(k) is
    // the prolongation from a coarse element to its child with ChildIndex k.
    VoxelGraphOperator(const VoxelReference &reference_fes_, VoxelGraph &graph_,
                       VoxelGraphOperator &fine_operator,
                       const DenseTensor &local_prolongation,
                       CoarseOperator method = CoarseOperator::Galerkin);

    // Assemble the same element blocks used by the first coarse matrix-free apply.
    VoxelGraphOperator(const VoxelReference &reference_fes_, VoxelGraph &graph_,
                       const DenseTensor &blocks, const Array<int> &element_blocks);

    // Parallel matrix A_par = Λᵀ Â Λ in the graph's true dof numbering.
    unique_ptr<HypreParMatrix> TakeParMatrix() { return std::move(A_par); }

private:
    DenseMatrix A_ref;
    const VoxelReference &reference_fes;

    SparseMatrix A_hat;

    unique_ptr<HypreParMatrix> A_par;

    VoxelGraph &graph;

    // The Galerkin element matrix of coarse element E is
    //     A_E = sum_{f} P_fᵀ A_f P_f,
    // where A_f is the element matrix of fine element f and P_f the local
    // prolongation for f's position in E. Each rank sums its terms for E
    // before sending a single block to E's owner. Rediscretization instead
    // integrates over the full voxel using all reference child positions.
    void BuildAHat(VoxelGraphOperator &fine_operator,
                   const DenseTensor &local_prolongation, CoarseOperator method);

    // Broken CSR assembled from a single shared block, per-element blocks,
    // or a table indexed by element_blocks.
    void SetElementBlocks(const DenseTensor &blocks, const Array<int> *element_blocks = nullptr);

    // Assembles A_par = Λᵀ Â Λ, with Λ the graph's broken to true dof matrix.
    void ParallelAssemble();
};
