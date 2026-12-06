#pragma once

#include "lattice.hpp"
#include <unordered_map>

// Child codes identify local fine rows or complemented offsets in the received
// rows from other ranks. Components can contain only children of the same cell.
int LabelParentComponents(int first, const mfem::Table &local, const mfem::Table &remote,
                           const mfem::Array<int> &codes, const mfem::Array<CellCoordinates> &cells,
                           const std::vector<int> &local_index, const std::vector<int> &received,
                           const std::unordered_map<int,int> &incoming, std::vector<int> &labels);

int LabelLocalDofs(const mfem::Table &graph, const std::vector<CellIndex> &cells, int dim,
                    const mfem::DenseMatrix &neighbor_dofs, std::vector<int> &broken_to_local);

// Single-rank quotient: all child rows are local and their parent keys,
// component labels and incidence can stay in the selected memory space through contraction.
void BuildLocalQuotient(const mfem::Table &graph, const mfem::Table &remote,
                         const std::vector<CellIndex> &cells, std::vector<CellIndex> &coarse_cells,
                         std::vector<int> &parents, mfem::Table &local_out, mfem::Table &remote_out);
