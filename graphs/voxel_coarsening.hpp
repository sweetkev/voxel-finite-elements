#pragma once

#include "voxel_graph.hpp"

// Graph mode checks child contacts at the first Q1 coarsening and can
// decline sparse boxes. Naive mode connects full parents at every level.
bool BuildVoxelCoarsening(MPI_Comm comm, int dim, const std::vector<CellIndex> &fine_cells,
                          Coarsening method, std::vector<int> &offsets,
                          std::vector<CellIndex> &cells, std::vector<int> &parents,
                          mfem::Table &local, mfem::Table &remote);
