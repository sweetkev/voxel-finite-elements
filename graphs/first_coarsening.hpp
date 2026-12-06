#pragma once

#include "space.hpp"

// For Q1 vertex adjacency the occupied children of a first-level parent
// all touch its center. Build the quotient graph directly from occupancy.
bool BuildFirstVoxelGraph(const VoxelSpace &space, std::vector<int> &offsets,
                          std::vector<CellIndex> &cells, std::vector<int> &parents,
                          mfem::Table &local, mfem::Table &remote);
