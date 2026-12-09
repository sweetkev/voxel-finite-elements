#include "voxel_graph_hierarchy.hpp"
#include "element_block_operator.hpp"
#include "root_rank_solver.hpp"
#include "galerkin_setup.hpp"
#include "mfem.hpp"
#include "voxel_graph.hpp"
#ifdef MFEM_USE_CUDSS
#include <dlfcn.h>
#endif

namespace
{
bool SolveOnRoot(GraphCoarseSolver method, MPI_Comm comm)
{
    int nranks;
    MPI_Comm_size(comm, &nranks);
    return method == GraphCoarseSolver::DirectRoot || nranks == 1;
}

// Cholesky solves are self-adjoint, including when used through MultTranspose.
#ifdef MFEM_USE_CUDSS
class CholeskySolver : public CuDSSSolver
{
public:
    using CuDSSSolver::CuDSSSolver;
    void MultTranspose(const Vector &x, Vector &y) const override { Mult(x, y); }
};

unique_ptr<Solver> MakeCuDSS(const Operator &matrix, MPI_Comm comm = MPI_COMM_NULL)
{
    auto solver = comm == MPI_COMM_NULL ? make_unique<CholeskySolver>()
                                        : make_unique<CholeskySolver>(comm);
    solver->SetMatrixSymType(CuDSSSolver::SYMMETRIC_POSITIVE_DEFINITE);
    solver->SetOperator(matrix);
    return solver;
}
#endif

#ifdef MFEM_USE_MUMPS
unique_ptr<Solver> MakeMUMPS(const HypreParMatrix &matrix)
{
    auto solver = make_unique<MUMPSSolver>(matrix.GetComm());
    solver->SetMatrixSymType(MUMPSSolver::SYMMETRIC_POSITIVE_DEFINITE);
    solver->SetOperator(matrix);
    return solver;
}
#endif

unique_ptr<Solver> MakeSerialDirect(SparseMatrix &matrix)
{
#ifdef MFEM_USE_CUDSS
    if (Device::Allows(Backend::CUDA_MASK)) { return MakeCuDSS(matrix); }
#endif
#ifdef MFEM_USE_SUITESPARSE
    return make_unique<UMFPackSolver>(matrix);
#elif defined(MFEM_USE_MUMPS)
    // MUMPS copies the matrix during factorization.
    HYPRE_BigInt rows[] = {0, matrix.Height()};
    HypreParMatrix local(MPI_COMM_SELF, rows[1], rows, &matrix);
    return MakeMUMPS(local);
#else
    MFEM_ABORT("No serial CPU direct solver configured in MFEM.");
    return nullptr;
#endif
}

// Keep the multigrid vectors in the original partition. Omitting zero-length
// partitions preserves every global column number and every local row index.
class CoarseSolver : public Solver
{
    const int vdim;
    const GraphCoarseSolver method;
    MPI_Comm active = MPI_COMM_NULL;
    unique_ptr<HypreParMatrix> active_matrix;
    unique_ptr<Solver> solver;

    void Clear()
    {
        solver.reset();
        active_matrix.reset();
        if (active != MPI_COMM_NULL) { MPI_Comm_free(&active); }
    }

public:
    CoarseSolver(HypreParMatrix &A, int vdim_, GraphCoarseSolver method_)
        : vdim(vdim_), method(method_)
    {
        SetOperator(A);
    }
    ~CoarseSolver() override { Clear(); }

    void SetOperator(const Operator &op) override
    {
        Clear();
        const auto &A = dynamic_cast<const HypreParMatrix &>(op);
        height = A.Height();
        width = A.Width();
        MPI_Comm comm = A.GetComm();
        int any_empty = height == 0;
        MPI_Allreduce(MPI_IN_PLACE, &any_empty, 1, MPI_INT, MPI_LOR, comm);
        if (any_empty)
        {
            int rank, nranks;
            MPI_Comm_rank(comm, &rank);
            MPI_Comm_size(comm, &nranks);
            MPI_Comm_split(comm, height ? 0 : MPI_UNDEFINED, rank, &active);
            if (!height) { return; }

            auto *part = A.GetRowStarts();
            Array<HYPRE_BigInt> compact;
            if (!HYPRE_AssumedPartitionCheck())
            {
                compact.Append(part[0]);
                for (int r = 0; r < nranks; ++r)
                {
                    if (part[r + 1] > part[r]) { compact.Append(part[r + 1]); }
                }
                part = compact.GetData();
            }
            SparseMatrix diag, offd;
            HYPRE_BigInt *columns;
            A.GetDiag(diag);
            A.GetOffd(offd, columns);
            const auto n = A.GetGlobalNumRows();
            // GetDiag/GetOffd return temporary host views. Give the compact
            // matrix its own CSR storage, including its device copies.
            active_matrix = make_unique<HypreParMatrix>(active, n, n, part, part,
                new SparseMatrix(diag), new SparseMatrix(offd), columns, true);
            active_matrix->CopyRowStarts();
            active_matrix->CopyColStarts();
        }

        auto &matrix = active_matrix ? *active_matrix : A;
        if (method == GraphCoarseSolver::Direct)
        {
#ifdef MFEM_USE_CUDSS
            if (Device::Allows(Backend::CUDA_MASK))
            {
                solver = MakeCuDSS(matrix, matrix.GetComm());
                return;
            }
#endif
#ifdef MFEM_USE_MUMPS
            solver = MakeMUMPS(matrix);
#else
            MFEM_ABORT("No distributed CPU direct solver configured in MFEM.");
#endif
            return;
        }
        auto amg = make_unique<HypreBoomerAMG>(matrix);
        if (vdim > 1) { amg->SetSystemsOptions(vdim, /*order_bynodes=*/false); }
        amg->SetPrintLevel(0);
        solver = std::move(amg);
    }

    void Mult(const Vector &x, Vector &y) const override
    {
        if (solver)
        {
            solver->iterative_mode = iterative_mode;
            solver->Mult(x, y);
        }
    }

    void MultTranspose(const Vector &x, Vector &y) const override
    {
        if (solver)
        {
            solver->iterative_mode = iterative_mode;
            solver->MultTranspose(x, y);
        }
    }
};
}

const char *CoarseSolverUnavailable(GraphCoarseSolver method, MPI_Comm comm)
{
    if (method == GraphCoarseSolver::AMG) { return nullptr; }
    if (Device::Allows(Backend::HIP_MASK)) { return "GPU direct solves require CUDA and cuDSS."; }
    if (Device::Allows(Backend::CUDA_MASK))
    {
#ifndef MFEM_USE_CUDSS
        return "CUDA direct solves require MFEM_USE_CUDSS=YES.";
#else
        if (SolveOnRoot(method, comm)) { return nullptr; }
        const char *library = GetEnv("CUDSS_COMM_LIB");
#ifdef MFEM_CUDSS_COMM_LIB
        if (!library) { library = MFEM_CUDSS_COMM_LIB; }
#endif
        // Resolve paths and sonames on every rank before entering cuDSS collectives.
        void *handle = library && *library ? dlopen(library, RTLD_NOW | RTLD_LOCAL) : nullptr;
        int available = handle != nullptr;
        if (handle) { dlclose(handle); }
        MPI_Allreduce(MPI_IN_PLACE, &available, 1, MPI_INT, MPI_MIN, comm);
        return available ? nullptr :
               "Distributed cuDSS requires its MPI communication library. Check CUDSS_COMM_LIB.";
#endif
    }
#ifdef MFEM_USE_MUMPS
    return nullptr;
#else
    if (!SolveOnRoot(method, comm)) { return "Distributed CPU direct solves require MFEM_USE_MUMPS=YES."; }
#ifdef MFEM_USE_SUITESPARSE
    return nullptr;
#else
    return "Serial CPU direct solves require MFEM_USE_SUITESPARSE=YES or MFEM_USE_MUMPS=YES.";
#endif
#endif
}

unique_ptr<Solver> VoxelGraphHierarchy::CreateCoarseSolver(GraphCoarseSolver method)
{
    auto &matrix = GetCoarseMatrix(0);
    if (method != GraphCoarseSolver::AMG && SolveOnRoot(method, matrix.GetComm()))
    {
        return make_unique<RootRankSolver>(matrix, MakeSerialDirect);
    }
    return make_unique<CoarseSolver>(matrix, reference_fes.GetVDim(), method);
}

// Propagate essential true dofs through nonzero interpolation weights before
// eliminating constrained rows and columns. Collective on all ranks.
static void MarkCoarseEssentialDofs(const Operator &P, Array<int> &coarse_ess_true_dofs,
                                    const Array<int> &fine_ess_true_dofs)
{
    // Identify the coarse essential true dofs: a coarse true dof is essential
    // if it has a nonzero contribution to any fine essential true dof.
    Vector fine_ess_marker(P.Height());
    fine_ess_marker.UseDevice(true);
    fine_ess_marker = 0.0;
    fine_ess_marker.SetSubVector(fine_ess_true_dofs, 1.0);
    Vector coarse_ess_weight(P.Width());
    P.AbsMultTranspose(fine_ess_marker, coarse_ess_weight);
    coarse_ess_true_dofs.DeleteAll();
    const auto weights = coarse_ess_weight.HostRead();
    for (int i = 0; i < coarse_ess_weight.Size(); ++i)
    {
        if (weights[i] > 1e-12) { coarse_ess_true_dofs.Append(i); }
    }
}

Operator &VoxelGraphHierarchy::GetTransferOperator(int level)
{
    if (finest_transfer && level == int(prolongations.size())-1)
    {
        if (constrained_transfer) { return *constrained_transfer; }
        return *finest_transfer;
    }
    return *prolongations[level];
}

HYPRE_BigInt VoxelGraphHierarchy::GetGlobalCoarseSize(int level) const
{
    if (finest_transfer && level == int(prolongations.size())-1)
    {
        return finest_transfer->GlobalWidth();
    }
    return prolongations[level]->GetGlobalNumCols();
}

HypreParMatrix &VoxelGraphHierarchy::GetParProlongation(int level)
{
    if (!prolongations[level])
    {
        if (constrained_transfer)
        {
            prolongations[level] = finest_transfer->Assemble(&ess_true_dofs[level+1],
                                                              &ess_true_dofs[level]);
        }
        else { prolongations[level] = finest_transfer->Assemble(); }
    }
    return *prolongations[level];
}

VoxelGraphHierarchy::VoxelGraphHierarchy(unique_ptr<VoxelGraph> fine_graph,
                    Array<int> &fine_ess_dofs,
                    int nlevels,
                    const VoxelReference &reference_fes_,
                    const DenseMatrix &element_matrix, Operator &fine_A_,
                    Coarsening coarsening, CoarseOperator operator_method, HYPRE_BigInt coarse_target)
                    : fine_A(fine_A_),
                      reference_fes(reference_fes_)
{
    unique_ptr<CellOwnership> ownership;
    if (coarsening == Coarsening::Graph)
    {
        ownership = make_unique<CellOwnership>(fine_graph->GetComm(), fine_graph->Cells(), nlevels);
    }
    reference_fes.ChildInterpolation(local_prolongation);

    ess_true_dofs.resize(nlevels);
    prolongations.resize(nlevels - 1);
    coarse_operators.resize(nlevels - 1);
    ess_true_dofs.back() = fine_ess_dofs;
    int constrained = fine_ess_dofs.Size() > 0;
    MPI_Allreduce(MPI_IN_PLACE, &constrained, 1, MPI_INT, MPI_LOR, fine_graph->GetComm());

    DenseMatrix full_voxel_matrix;
    if (operator_method == CoarseOperator::Rediscretized)
    {
        full_voxel_matrix = element_matrix;
        full_voxel_matrix.HostRead(); // reference child projections use host dense algebra
    }
    const ElementBlockOperator *fine_blocks = nullptr;
    vector<double> times(3 * (nlevels - 1));
    for (int i = nlevels - 2; i >= 0; --i)
    {
        const double start = MPI_Wtime();
        auto coarse_graph = make_unique<VoxelGraph>(coarsening == Coarsening::Naive
            ? fine_graph->CoarsenNaive() : fine_graph->CoarsenGraph(*ownership, i));
#if defined(HYPRE_USING_CUSPARSE) && MFEM_HYPRE_VERSION == 30100
        // With HYPRE 3.1 and cuSPARSE (CUDA 12.9), SpMV can lose the
        // diagonal contribution on a rank owning a single coarse row.
        // The HYPRE implementation is a process-local library setting.
        if (Device::Allows(Backend::CUDA_MASK) &&
            (coarse_graph->TrueSize() == 1 || fine_graph->TrueSize() == 1))
        {
            HYPRE_SetSpMVUseVendor(0);
        }
#endif
        const double graph_end = MPI_Wtime();
        {
            const bool compact = i == nlevels - 2;
            auto transfer = CreateProlongation(*coarse_graph, *fine_graph, compact || constrained);
            if (constrained)
            {
                MarkCoarseEssentialDofs(*transfer, ess_true_dofs[i], ess_true_dofs[i+1]);
            }
            if (compact)
            {
                finest_transfer = std::move(transfer);
                if (constrained)
                {
                    constrained_transfer = make_unique<RectangularConstrainedOperator>(
                        finest_transfer.get(), ess_true_dofs[i], ess_true_dofs[i+1]);
                }
            }
            else if (constrained)
            {
                prolongations[i] = transfer->Assemble(&ess_true_dofs[i+1], &ess_true_dofs[i]);
            }
            else { prolongations[i] = transfer->Assemble(); }
        }
        const double transfer_end = MPI_Wtime();
        Array<int> ids;
        DenseTensor blocks;
        if (operator_method == CoarseOperator::Galerkin)
        {
            if (fine_blocks)
            {
                const auto &fine_ids = fine_blocks->ElementBlocks();
                blocks = CoarsenElementBlocks(*coarse_graph, *fine_graph, fine_blocks->Blocks(),
                                              fine_ids.Size() ? &fine_ids : nullptr, local_prolongation);
            }
            else
            {
                blocks = CoarsenUniformElementBlocks(*coarse_graph, *fine_graph, element_matrix,
                                                     local_prolongation, ids);
            }
        }
        else
        {
            // A full voxel includes every reference child, occupied or not.
            DenseMatrix next(full_voxel_matrix.Height()), child_matrix;
            next = 0.0;
            for (int child = 0; child < local_prolongation.SizeK(); ++child)
            {
                RAP(full_voxel_matrix, local_prolongation(child), child_matrix);
                next += child_matrix;
            }
            full_voxel_matrix.Swap(next);
            const int n = full_voxel_matrix.Height();
            blocks.SetSize(n, n, 1);
            blocks(0) = full_voxel_matrix;
        }

        const bool coarsest = i == 0 || (coarse_target > 0 && coarse_graph->GlobalTrueSize() <= coarse_target);
        if (coarsest)
        {
            auto matrix = AssembleBlockMatrix(*coarse_graph, blocks, ids.Size() ? &ids : nullptr);
            if (constrained) { matrix->EliminateBC(ess_true_dofs[i], Operator::DIAG_ONE); }
            coarse_operators[i] = std::move(matrix);
        }
        else
        {
            auto op = make_unique<ElementBlockOperator>(*coarse_graph, reference_fes.GetVDim(),
                                                        std::move(blocks), std::move(ids));
            fine_blocks = op.get();
            coarse_operators[i] = std::move(op);
            if (constrained)
            {
                coarse_operators[i] = make_unique<ConstrainedOperator>(
                    coarse_operators[i].release(), ess_true_dofs[i], true, Operator::DIAG_ONE);
            }
        }
        fine_graph = std::move(coarse_graph);
        times[3*i] = graph_end - start;
        times[3*i + 1] = transfer_end - graph_end;
        times[3*i + 2] = MPI_Wtime() - transfer_end;
        if (coarsest && i > 0)
        {
            // The graph size is known only after splitting disconnected parents.
            // Reindex the completed levels so the assembled coarse matrix has index zero.
            // MFEM constrained operators borrow the storage of their index lists.
            for (int j = i; j < nlevels; ++j) { ess_true_dofs[j-i].Swap(ess_true_dofs[j]); }
            ess_true_dofs.resize(nlevels-i);
            prolongations.erase(prolongations.begin(), prolongations.begin() + i);
            coarse_operators.erase(coarse_operators.begin(), coarse_operators.begin() + i);
            times.erase(times.begin(), times.begin() + 3*i);
            nlevels -= i;
            break;
        }
    }
    if (!times.empty())
    {
        vector<double> maxima(times.size());
        MPI_Comm comm = fine_graph->GetComm();
        MPI_Reduce(times.data(), maxima.data(), times.size(), MPI_DOUBLE, MPI_MAX, 0, comm);
        int rank;
        MPI_Comm_rank(comm, &rank);
        if (rank == 0)
        {
            cout << "Level  Graph (s)  Prolongation (s)  Coarse operator (s) [max over ranks]\n";
            for (int i = nlevels - 2; i >= 0; --i)
            {
                cout << i << "  " << maxima[3*i] << "  " << maxima[3*i + 1]
                     << "  " << maxima[3*i + 2] << '\n';
            }
        }
    }
}

unique_ptr<StencilProlongation> VoxelGraphHierarchy::CreateProlongation(
    const VoxelGraph &coarse_graph, const VoxelGraph &fine_graph, bool build_halo)
{
    const auto &parents = fine_graph.GetFineToCoarseElementMap();
    const int ndof = reference_fes.Dofs();
    const int vdim = reference_fes.GetVDim();
    const int nrows = fine_graph.TrueSize();
    const auto first = fine_graph.FirstTrueDof();

    // Traces of the child interpolation agree on shared nodes. Use one
    // incident element for all components of an owned scalar node.
    vector<int> representative(nrows / vdim, -1);
    for (int i = 0; i < fine_graph.Size() * ndof; ++i)
    {
        const auto row = fine_graph.GlobalTrueDof(i) - first;
        if (row >= 0 && row < nrows) { representative[row / vdim] = i; }
    }

    // Fetch the coarse true columns of each remote parent needed by this rank.
    MPI_Comm comm = fine_graph.GetComm();
    int nranks;
    MPI_Comm_size(comm, &nranks);
    const int first_parent = coarse_graph.GlobalElementNumber(0);
    auto local_parent = [&](int parent)
    {
        return parent >= first_parent && parent < first_parent + coarse_graph.Size();
    };
    vector<vector<int>> requests(nranks);
    unordered_map<int, int> remote_offset;
    for (int i : representative)
    {
        MFEM_VERIFY(i >= 0, "Owned true dof has no incident element.");
        const int parent = parents[i / ndof];
        if (!local_parent(parent) && remote_offset.emplace(parent, 0).second)
        {
            requests[coarse_graph.ElementRank(parent)].push_back(parent);
        }
    }
    vector<int> counts;
    const auto requested = Exchange(comm, requests, counts);
    vector<vector<HYPRE_BigInt>> replies(nranks);
    int pos = 0, offset = 0;
    for (int rank = 0; rank < nranks; ++rank)
    {
        for (int parent : requests[rank])
        {
            remote_offset.at(parent) = offset;
            offset += ndof;
        }
        for (int k = 0; k < counts[rank]; ++k)
        {
            const int base = (requested[pos++] - first_parent) * ndof;
            for (int j = 0; j < ndof; ++j)
            {
                replies[rank].push_back(coarse_graph.GlobalTrueDof(base + j));
            }
        }
    }
    const auto remote_columns = Exchange(comm, replies, counts);

    return make_unique<StencilProlongation>(coarse_graph, fine_graph, ndof, vdim,
        local_prolongation, representative, remote_offset, remote_columns, build_halo);
}
