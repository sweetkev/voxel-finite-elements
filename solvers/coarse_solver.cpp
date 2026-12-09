#include "coarse_solver.hpp"
#include "root_rank_solver.hpp"
#ifdef MFEM_USE_CUDSS
#include <dlfcn.h>
#endif

using namespace mfem;
using namespace std;

namespace
{
bool SolveOnRoot(CoarseSolverType method, MPI_Comm comm)
{
    int nranks;
    MPI_Comm_size(comm, &nranks);
    return method == CoarseSolverType::DirectRoot || nranks == 1;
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
    const CoarseSolverType method;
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
    CoarseSolver(HypreParMatrix &A, int vdim_, CoarseSolverType method_)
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
        if (method == CoarseSolverType::Direct)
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

const char *CoarseSolverUnavailable(CoarseSolverType method, MPI_Comm comm)
{
    if (method == CoarseSolverType::AMG) { return nullptr; }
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

unique_ptr<Solver> MakeCoarseSolver(HypreParMatrix &matrix, int vdim, CoarseSolverType method)
{
    if (method != CoarseSolverType::AMG && SolveOnRoot(method, matrix.GetComm()))
    {
        return make_unique<RootRankSolver>(matrix, MakeSerialDirect);
    }
    return make_unique<CoarseSolver>(matrix, vdim, method);
}
