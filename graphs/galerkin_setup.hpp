#pragma once

#include "voxel_graph.hpp"

// If ids is present, fine_blocks is a table shared by multiple fine elements.
// Otherwise each fine element owns its own dense block.
DenseTensor CoarsenElementBlocks(const VoxelGraph &coarse, const VoxelGraph &fine,
                                 const DenseTensor &fine_blocks, const Array<int> *ids,
                                 const DenseTensor &prolongation);

// Assemble Λᵀ diag(K_e) Λ from the dense blocks without linked-list insertion.
unique_ptr<HypreParMatrix> AssembleBlockMatrix(const VoxelGraph &graph,
                                               const DenseTensor &blocks,
                                               const Array<int> *ids = nullptr);
