#include "root_rank_solver.hpp"
#include "exchange.hpp"
#include <numeric>
#include <utility>

using namespace mfem;
using namespace std;

RootRankSolver::RootRankSolver(HypreParMatrix &a, Factory factory_)
    : factory(std::move(factory_))
{
    SetOperator(a);
}

void RootRankSolver::SetOperator(const Operator &op)
{
    const auto &a = dynamic_cast<const HypreParMatrix &>(op);
    MFEM_VERIFY(a.GetGlobalNumRows() == a.GetGlobalNumCols() && a.Height() == a.Width(),
                "RootRankSolver requires matching row and column partitions.");
    solver.reset(); // A local solver may borrow the previously gathered matrix.
    matrix.reset();
    comm = a.GetComm();
    MPI_Comm_rank(comm, &rank);
    height = width = a.Height();
    offsets = RankOffsets(comm, height);
    counts.resize(offsets.size()-1);
    adjacent_difference(offsets.begin()+1, offsets.end(), counts.begin());

    // MergeDiagAndOffd copies the local rows into CSR with global column indices.
    SparseMatrix local;
    const_cast<HypreParMatrix &>(a).MergeDiagAndOffd(local);
    const int nnz = local.NumNonZeroElems();
    const auto nz_offsets = RankOffsets(comm, nnz);
    vector<int> nz_counts(counts.size());
    adjacent_difference(nz_offsets.begin()+1, nz_offsets.end(), nz_counts.begin());

    const int n = offsets.back();
    Array<int> lengths(height);
    const int *i = local.HostReadI();
    for (int row = 0; row < height; ++row) { lengths[row] = i[row+1] - i[row]; }
    unique_ptr<int[]> rows, columns;
    unique_ptr<real_t[]> values;
    if (rank == 0)
    {
        rows = make_unique<int[]>(n+1);
        columns = make_unique<int[]>(nz_offsets.back());
        values = make_unique<real_t[]>(nz_offsets.back());
    }
    MPI_Gatherv(lengths.GetData(), height, MPI_INT, rank ? nullptr : rows.get()+1,
                counts.data(), offsets.data(), MPI_INT, 0, comm);
    MPI_Gatherv(local.HostReadJ(), nnz, MPI_INT, columns.get(), nz_counts.data(),
                nz_offsets.data(), MPI_INT, 0, comm);
    const auto scalar = MPITypeMap<real_t>::mpi_type;
    MPI_Gatherv(local.HostReadData(), nnz, scalar, values.get(), nz_counts.data(),
                nz_offsets.data(), scalar, 0, comm);
    if (rank == 0)
    {
        partial_sum(rows.get(), rows.get()+n+1, rows.get());
        matrix = make_unique<SparseMatrix>(rows.release(), columns.release(), values.release(), n, n);
        solver = factory(*matrix);
        MFEM_VERIFY(solver && solver->Height() == n && solver->Width() == n,
                    "The root solver must act on the gathered matrix.");
        rhs.SetSize(n);
        solution.SetSize(n);
    }
}

void RootRankSolver::Apply(const Vector &b, Vector &x, bool transpose) const
{
    const auto scalar = MPITypeMap<real_t>::mpi_type;
    MPI_Gatherv(b.HostRead(), height, scalar, rank ? nullptr : rhs.HostWrite(),
                counts.data(), offsets.data(), scalar, 0, comm);
    if (iterative_mode)
    {
        MPI_Gatherv(x.HostRead(), height, scalar, rank ? nullptr : solution.HostWrite(),
                    counts.data(), offsets.data(), scalar, 0, comm);
    }
    if (rank == 0)
    {
        solver->iterative_mode = iterative_mode;
        if (transpose) { solver->MultTranspose(rhs, solution); }
        else { solver->Mult(rhs, solution); }
    }
    MPI_Scatterv(rank ? nullptr : solution.HostRead(), counts.data(), offsets.data(), scalar,
                 x.HostWrite(), height, scalar, 0, comm);
}

void RootRankSolver::Mult(const Vector &b, Vector &x) const { Apply(b, x, false); }

void RootRankSolver::MultTranspose(const Vector &b, Vector &x) const { Apply(b, x, true); }
