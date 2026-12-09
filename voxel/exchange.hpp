#pragma once

#include "mfem.hpp"
#include <algorithm>
#include <memory>
#include <vector>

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
std::vector<int> RankOffsets(MPI_Comm comm, int n);

// Gather selected global true DOFs into local ghost rows. The transpose
// accumulates ghost contributions back to owners. Collective on comm.
std::unique_ptr<mfem::HypreParMatrix> BuildGhostGather(
    MPI_Comm comm, HYPRE_BigInt global_size, const HYPRE_BigInt *true_partition,
    const HYPRE_BigInt *columns, int count);
