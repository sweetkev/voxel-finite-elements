#include "exchange.hpp"
#include <limits>

using namespace mfem;
using namespace std;

std::vector<int> RankOffsets(MPI_Comm comm, int n)
{
   int nranks;
   MPI_Comm_size(comm, &nranks);
   std::vector<int> counts(nranks);
   MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
   std::vector<int> offsets(nranks + 1, 0);
   long long total = 0;
   for (int r = 0; r < nranks; ++r)
   {
      total += counts[r];
      MFEM_VERIFY(total <= std::numeric_limits<int>::max(), "Graph index exceeds int range");
      offsets[r + 1] = total;
   }
   return offsets;
}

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
