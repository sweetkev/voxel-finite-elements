#pragma once

#include "voxel_graph.hpp"

// Build one block per occupied-child mask and record each coarse element's block index.
DenseTensor CoarsenUniformElementBlocks(const VoxelGraph &coarse, const VoxelGraph &fine,
                                       const DenseMatrix &fine_matrix,
                                       const DenseTensor &child_prolongation, Array<int> &element_blocks);

// If ids is present, fine_blocks is a table shared by multiple fine elements.
// Otherwise each fine element owns its own dense block.
DenseTensor CoarsenElementBlocks(const VoxelGraph &coarse, const VoxelGraph &fine,
                                 const DenseTensor &fine_blocks, const Array<int> *ids,
                                 const DenseTensor &prolongation);

// Assemble Λᵀ diag(K_e) Λ from the dense blocks without linked-list insertion.
unique_ptr<HypreParMatrix> AssembleBlockMatrix(const VoxelGraph &graph,
                                               const DenseTensor &blocks,
                                               const Array<int> *ids = nullptr);
