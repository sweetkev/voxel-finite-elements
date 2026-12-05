#pragma once

#include "voxel_graph.hpp"

// Galerkin apply on the first coarsening of a uniform voxel operator.
// Element matrices are shared by graph components with the same child mask.
class FirstCoarseOperator : public Operator
{
public:
    FirstCoarseOperator(const VoxelGraph &coarse, const VoxelGraph &fine,
                        int vdim, const DenseMatrix &fine_matrix,
                        const DenseTensor &child_prolongation);

    const Array<int> &ElementBlocks() const { return element_blocks; }
    const DenseTensor &Blocks() const { return blocks; }
    MemoryClass GetMemoryClass() const override { return Device::GetMemoryClass(); }
    void Mult(const Vector &x, Vector &y) const override { Apply(x, y, 1.0, false); }
    void AddMult(const Vector &x, Vector &y, real_t a = 1.0) const override
    { Apply(x, y, a, true); }
    void AssembleDiagonal(Vector &diagonal) const override;
    // Both the diffusion and elasticity forms are symmetric.
    void MultTranspose(const Vector &x, Vector &y) const override { Mult(x, y); }

private:
    int vdim, nodes_per_element;
    DenseTensor blocks;
    Array<int> element_blocks, element_nodes;
    Table node_to_element_dofs;
    unique_ptr<HypreParMatrix> halo;
    mutable Vector element_x, element_y, ghost_x, ghost_y;

    void BuildHalo(const VoxelGraph &coarse);
    void Apply(const Vector &x, Vector &y, real_t scale, bool add) const;
    template<int VDim, int Q1Nodes>
    void ApplyElements(const Vector &x, Vector &y, real_t scale, bool add) const;
};
