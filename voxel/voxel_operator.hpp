#pragma once

#include "mfem.hpp"
#include "space.hpp"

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

// Symmetric H1 operator on congruent voxels with constant coefficients.
// MFEM uses the space's prolongation and restriction to form the true-DOF system.
class VoxelOperator : public mfem::Operator
{
public:
    explicit VoxelOperator(const mfem::ParBilinearForm &form);

    VoxelOperator(const VoxelSpace &space, const VoxelReference &reference, bool elasticity);

    mfem::MemoryClass GetMemoryClass() const override
    { return mfem::Device::GetMemoryClass(); }
    const mfem::DenseMatrix &GetElementMatrix() const { return element_matrix; }
    const mfem::Operator *GetProlongation() const override
    { return space ? space->Prolongation() : fes->GetProlongationMatrix(); }
    const mfem::Operator *GetRestriction() const override
    { return space ? space->Restriction() : fes->GetRestrictionOperator(); }

    // The input and output vectors must have disjoint storage.
    void Mult(const mfem::Vector &x, mfem::Vector &y) const override;
    void MultTranspose(const mfem::Vector &x, mfem::Vector &y) const override
    { Mult(x, y); }
    void AssembleDiagonal(mfem::Vector &diagonal) const override;

private:
    const VoxelSpace *space = nullptr;
    const mfem::ParFiniteElementSpace *fes = nullptr;
    const mfem::ElementRestrictionOperator *restriction = nullptr;
    const mfem::ElementRestriction *nodal_restriction = nullptr;
    mfem::DenseMatrix element_matrix;
    mutable mfem::Vector broken_x, broken_y;
};

// Constant domain load in local numbering. FormLinearSystem applies P transpose.
void AssembleVoxelLoad(const VoxelSpace &space, const mfem::Vector &force, mfem::Vector &load);
