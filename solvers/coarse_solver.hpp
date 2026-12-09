#pragma once

#include "mfem.hpp"
#include <memory>

enum class CoarseSolverType { AMG, Direct, DirectRoot };

// Returns nullptr if the requested solver is available on the current device.
const char *CoarseSolverUnavailable(CoarseSolverType method, MPI_Comm comm);

std::unique_ptr<mfem::Solver> MakeCoarseSolver(mfem::HypreParMatrix &matrix, int vdim,
                                              CoarseSolverType method);
