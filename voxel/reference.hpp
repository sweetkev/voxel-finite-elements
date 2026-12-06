#pragma once

#include "cell_index.hpp"
#include "mfem.hpp"

// Tensor-product H1 element data shared by all cells. No mesh is needed.
class VoxelReference
{
public:
    VoxelReference(int dimension, int order, int components);
    int Dimension() const { return dim; }
    int GetVDim() const { return vdim; }
    int Dofs() const { return fe.GetDof(); }
    void ChildInterpolation(mfem::DenseTensor &blocks) const;
    void NeighborDofs(mfem::DenseMatrix &map) const;
    void ElementMatrix(double h, bool elasticity, mfem::DenseMatrix &matrix) const;

private:
    int dim, vdim;
    mfem::Geometry::Type geometry;
    mfem::H1_FECollection collection;
    const mfem::FiniteElement &fe;
};
