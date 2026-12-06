#pragma once

#include "mfem.hpp"
#include <vector>
#include <limits>

// All-to-all exchange: send[r] goes to rank r. Returns the
// concatenation of all received buffers ordered by source rank, with the number
// of values received from each rank in recv_counts. On a graph communicator,
// neighborhood exchanges index buffers in the communicator's neighbor order.
template <typename T>
std::vector<T> Exchange(MPI_Comm comm, const std::vector<std::vector<T>> &send,
                        std::vector<int> &recv_counts, bool neighborhood = false)
{
    const MPI_Datatype type = mfem::MPITypeMap<T>::mpi_type;
    const int nranks = send.size();
    std::vector<int> send_counts(nranks), send_displs(nranks + 1, 0);
    for (int r = 0; r < nranks; ++r)
    {
        send_counts[r] = send[r].size();
        send_displs[r + 1] = send_displs[r] + send_counts[r];
    }

    recv_counts.assign(nranks, 0);
    if (neighborhood)
    {
        MPI_Neighbor_alltoall(send_counts.data(), 1, MPI_INT,
                              recv_counts.data(), 1, MPI_INT, comm);
    }
    else
    {
        MPI_Alltoall(send_counts.data(), 1, MPI_INT, recv_counts.data(), 1, MPI_INT, comm);
    }

    std::vector<int> recv_displs(nranks + 1, 0);
    for (int r = 0; r < nranks; ++r)
    {
        recv_displs[r + 1] = recv_displs[r] + recv_counts[r];
    }

    std::vector<T> send_buf(send_displs[nranks]);
    for (int r = 0; r < nranks; ++r)
    {
        std::copy(send[r].begin(), send[r].end(), send_buf.begin() + send_displs[r]);
    }

    std::vector<T> recv_buf(recv_displs[nranks]);
    if (neighborhood)
    {
        MPI_Neighbor_alltoallv(send_buf.data(), send_counts.data(), send_displs.data(), type,
                               recv_buf.data(), recv_counts.data(), recv_displs.data(), type, comm);
    }
    else
    {
        MPI_Alltoallv(send_buf.data(), send_counts.data(), send_displs.data(), type,
                      recv_buf.data(), recv_counts.data(), recv_displs.data(), type, comm);
    }
    return recv_buf;
}


// Returns offsets with offsets[r] the global number of the first of the n
// elements on rank r, and offsets[nranks] the global count.
inline std::vector<int> RankOffsets(MPI_Comm comm, int n)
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
