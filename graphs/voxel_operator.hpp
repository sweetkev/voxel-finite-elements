#pragma once

#include "mfem.hpp"

// Symmetric H1 operator on congruent voxels with constant coefficients.
// MFEM uses the space's prolongation and restriction to form the true-DOF system.
class VoxelOperator : public mfem::Operator
{
public:
    explicit VoxelOperator(const mfem::ParBilinearForm &form);

    mfem::MemoryClass GetMemoryClass() const override
    { return mfem::Device::GetMemoryClass(); }
    const mfem::DenseMatrix &GetElementMatrix() const { return element_matrix; }
    const mfem::Operator *GetProlongation() const override
    { return fes.GetProlongationMatrix(); }
    const mfem::Operator *GetRestriction() const override
    { return fes.GetRestrictionOperator(); }

    void Mult(const mfem::Vector &x, mfem::Vector &y) const override;
    void MultTranspose(const mfem::Vector &x, mfem::Vector &y) const override
    { Mult(x, y); }
    void AssembleDiagonal(mfem::Vector &diagonal) const override;

private:
    const mfem::ParFiniteElementSpace &fes;
    const mfem::ElementRestrictionOperator &restriction;
    const mfem::ElementRestriction *device_restriction;
    mfem::DenseMatrix element_matrix;
    mutable mfem::Vector broken_x, broken_y;
};
