#pragma once

#include "mfem.hpp"
#include <vector>

// Local part of distributed coarsening, after parent assignments have arrived.
// A child code is its local fine element, or -1 minus its received record offset.
// Returns false if the irregular rows exceed available workspace.
// An empty child_codes array denotes identity local child numbering.
bool BuildDeviceAdjacency(int first_fine, int first_coarse,
    const mfem::Table &fine, const mfem::Table &off_rank, const mfem::Table &children,
    const mfem::Array<int> &child_codes, const mfem::Array<int> &parents,
    const std::vector<int> &received, std::vector<std::pair<int,int>> &ghost_parents,
    mfem::Table &local, mfem::Table &remote);
