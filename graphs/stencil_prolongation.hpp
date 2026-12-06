#pragma once

#include "voxel_graph.hpp"

// One row per owned scalar node. Each row selects a reference interpolation
// stencil and the node columns of a coarse parent. All components share it.
class StencilProlongation : public Operator
{
public:
    // Unconstrained matrix-only construction can skip the stencil halo setup.
    StencilProlongation(const VoxelGraph &coarse, const VoxelGraph &fine, int nd, int vdim,
                       const DenseTensor &interpolation, const vector<int> &representatives,
                       const unordered_map<int,int> &remote_offsets,
                       const vector<HYPRE_BigInt> &remote_columns, bool build_halo);

    MemoryClass GetMemoryClass() const override { return Device::GetMemoryClass(); }
    void Mult(const Vector &x, Vector &y) const override;
    void MultTranspose(const Vector &x, Vector &y) const override { Transpose(x, y, false); }
    void AbsMultTranspose(const Vector &x, Vector &y) const override { Transpose(x, y, true); }
    // Constrained assembly is collective, including ranks with empty DOF lists.
    unique_ptr<HypreParMatrix> Assemble(const Array<int> *fine_ess = nullptr,
                                        const Array<int> *coarse_ess = nullptr) const;
    HYPRE_BigInt GlobalWidth() const { return global_cols; }

    // Shared implementation of transpose and absolute transpose.
    void Transpose(const Vector &x, Vector &y, bool absolute) const;

private:
    MPI_Comm comm;
    int components;
    HYPRE_BigInt global_rows, global_cols;
    Array<HYPRE_BigInt> row_partition, col_partition, colmap;
    Array<int> bases, stencils, columns, offsets, entries;
    Vector weights;
    unique_ptr<HypreParMatrix> halo;
    mutable Vector ghosts;
};
