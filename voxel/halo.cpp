#include "halo.hpp"

using namespace mfem;
using namespace std;

unique_ptr<HypreParMatrix> BuildGhostGather(MPI_Comm comm, HYPRE_BigInt global_size,
                                            const HYPRE_BigInt *true_partition,
                                            const HYPRE_BigInt *columns, int nr)
{
    int ranks, rank;
    MPI_Comm_size(comm, &ranks);
    MPI_Comm_rank(comm, &rank);
    vector<int> counts(ranks);
    MPI_Allgather(&nr, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
    vector<HYPRE_BigInt> offsets(ranks+1, 0);
    for (int r = 0; r < ranks; ++r) { offsets[r+1] = offsets[r] + counts[r]; }
    if (offsets.back() == 0) { return nullptr; }

    Array<int> rows(nr+1);
    for (int i = 0; i <= nr; ++i) { rows[i] = i; }
    Vector ones(nr);
    ones = 1.0;
    const auto *partition = offsets.data() + (HYPRE_AssumedPartitionCheck() ? rank : 0);
    auto halo = make_unique<HypreParMatrix>(comm, nr, offsets.back(), global_size,
        rows.GetData(), columns, ones.GetData(), partition, true_partition);
    halo->CopyRowStarts();
    halo->CopyColStarts();
    return halo;
}
