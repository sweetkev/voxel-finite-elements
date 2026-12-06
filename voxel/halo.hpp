#pragma once

#include "mfem.hpp"
#include <memory>

// Gather selected global true DOFs into local ghost rows. The transpose
// accumulates ghost contributions back to owners. Collective on comm.
std::unique_ptr<mfem::HypreParMatrix> BuildGhostGather(
    MPI_Comm comm, HYPRE_BigInt global_size, const HYPRE_BigInt *true_partition,
    const HYPRE_BigInt *columns, int count);
