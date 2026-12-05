# pragma once

#include "mfem.hpp"
#include "voxel_graph.hpp"
#include "voxel_graph_operator.hpp"
#include "cell_ownership.hpp"
#include "device_prolongation.hpp"

using namespace mfem;
using namespace std;

class VoxelGraphHierarchy
{
public:
    // The finest level uses the shared voxel element matrix,
    // and coarser levels use either Galerkin or full-voxel element matrices.
    // ownership gives the rank that coarsens each coarse grid cell.
    VoxelGraphHierarchy(unique_ptr<VoxelGraph> fine_graph, Array<int> &fine_ess_dofs, int nlevels,
                        const CellOwnership &ownership,
                        FiniteElementSpace &reference_fes,
                        const DenseMatrix &element_matrix, Operator &fine_A,
                        bool timings = false, Coarsening coarsening = Coarsening::Graph,
                        CoarseOperator operator_method = CoarseOperator::Galerkin,
                        bool assemble_first_coarse = true);

    // Parallel operator on the given level (0 is coarsest). On the finest
    // level this is fine_A.
    Operator &GetParOperator(int level)
    {
        if (level == (int)coarse_matrices.size()) { return fine_A; }
        if (first_coarse_apply && level == (int)coarse_matrices.size() - 1)
        {
            return *first_coarse_apply;
        }
        return GetCoarseMatrix(level);
    }

    HypreParMatrix &GetCoarseMatrix(int level)
    {
        MFEM_ASSERT(level >= 0 && level < (int)coarse_matrices.size(),
                    "Expected an assembled coarse level.");
        MFEM_VERIFY(coarse_matrices[level], "Matrix-free level was built without an assembled matrix.");
        return *coarse_matrices[level];
    }

    // BoomerAMG on level zero, symmetric l1GS on intermediate levels.
    unique_ptr<Solver> CreateCoarseSmoother(int level);

    // Parallel prolongation from level to level + 1 (true dofs to true dofs),
    // with the essential true dofs of both levels eliminated.
    Operator &GetTransferOperator(int level);
    HYPRE_BigInt GetGlobalCoarseSize(int level) const;
    // Explicit matrix access assembles the compact finest transfer on demand.
    // As with other parallel assembly operations, all ranks must call this.
    HypreParMatrix &GetParProlongation(int level);

    // Essential true dofs (rank-local true dof indices) on the given level.
    const Array<int> &GetEssentialTrueDofs(int level) const
    {
        return ess_true_dofs[level];
    }

private:
    // Essential true dofs (rank-local true dof indices) on each level
    vector<Array<int>> ess_true_dofs;
    // Prolongations from level i to level i + 1 (true dof numbering)
    vector<unique_ptr<HypreParMatrix>> prolongations;
    unique_ptr<DeviceProlongation> finest_transfer;
    unique_ptr<RectangularConstrainedOperator> constrained_transfer;
    vector<unique_ptr<HypreParMatrix>> coarse_matrices;
    // Matrix-free first Galerkin coarsening for device applies.
    unique_ptr<Operator> first_coarse_apply;
    // Constrained finest-level operator, owned by the caller.
    Operator &fine_A;

    FiniteElementSpace &reference_fes;
    DenseTensor local_prolongation;

    // Builds the local prolongation matrices obtained by refining a single
    // element.
    void CreateLocalProlongation(int dim);

    // Interpolate each owned fine true dof using a child stencil and its
    // parent's global columns.
    unique_ptr<HypreParMatrix> CreateProlongation(
        const VoxelGraph &coarse_graph, const VoxelGraph &fine_graph, bool compact);
};

// Builds the mesh which contains all neighbor information for a single element.
// In a 2D mesh, this is the 3x3 square. For a 3D mesh, this is the 3x3x3 cube.
Mesh CreateReferenceMesh(int dim);
