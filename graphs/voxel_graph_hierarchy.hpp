# pragma once

#include "mfem.hpp"
#include "voxel_graph.hpp"
#include "cell_ownership.hpp"
#include "stencil_prolongation.hpp"

using namespace mfem;
using namespace std;

enum class GraphCoarseSolver { AMG, Direct, DirectRoot };

// Returns nullptr if the requested solver is available on the current device.
const char *CoarseSolverUnavailable(GraphCoarseSolver method, MPI_Comm comm);

enum class CoarseOperator { Galerkin, Rediscretized };

class VoxelGraphHierarchy
{
public:
    // The finest level uses the shared voxel element matrix,
    // and coarser levels use either Galerkin or full-voxel element matrices.
    VoxelGraphHierarchy(unique_ptr<VoxelGraph> fine_graph, Array<int> &fine_ess_dofs, int nlevels,
                        const VoxelReference &reference_fes,
                        const DenseMatrix &element_matrix, Operator &fine_A,
                        Coarsening coarsening = Coarsening::Graph,
                        CoarseOperator operator_method = CoarseOperator::Galerkin,
                        HYPRE_BigInt coarse_target = 0);

    int Levels() const { return coarse_operators.size() + 1; }

    // Parallel operator on the given level (0 is coarsest). On the finest
    // level this is fine_A.
    Operator &GetParOperator(int level)
    {
        if (level == (int)coarse_operators.size()) { return fine_A; }
        return *coarse_operators[level];
    }

    HypreParMatrix &GetCoarseMatrix(int level)
    {
        MFEM_ASSERT(level >= 0 && level < (int)coarse_operators.size(),
                    "Expected an assembled coarse level.");
        auto *matrix = dynamic_cast<HypreParMatrix *>(coarse_operators[level].get());
        MFEM_VERIFY(matrix, "Matrix-free level was built without an assembled matrix.");
        return *matrix;
    }

    // Solver on the assembled coarsest grid.
    unique_ptr<Solver> CreateCoarseSolver(GraphCoarseSolver method = GraphCoarseSolver::AMG);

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
    unique_ptr<StencilProlongation> finest_transfer;
    unique_ptr<RectangularConstrainedOperator> constrained_transfer;
    vector<unique_ptr<Operator>> coarse_operators;
    // Constrained finest-level operator, owned by the caller.
    Operator &fine_A;

    const VoxelReference &reference_fes;
    DenseTensor local_prolongation;

    // Interpolate each owned fine true dof using a child stencil and its
    // parent's global columns.
    unique_ptr<StencilProlongation> CreateProlongation(
        const VoxelGraph &coarse_graph, const VoxelGraph &fine_graph, bool build_halo);
};
