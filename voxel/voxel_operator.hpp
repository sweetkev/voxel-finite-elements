#pragma once

#include "mfem.hpp"
#include "space.hpp"
#include "reference.hpp"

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

    void Mult(const mfem::Vector &x, mfem::Vector &y) const override;
    void MultTranspose(const mfem::Vector &x, mfem::Vector &y) const override
    { Mult(x, y); }
    void AssembleDiagonal(mfem::Vector &diagonal) const override;

private:
    const VoxelSpace *space = nullptr;
    const mfem::ParFiniteElementSpace *fes = nullptr;
    const mfem::ElementRestrictionOperator *restriction = nullptr;
    const mfem::ElementRestriction *device_restriction = nullptr;
    mfem::DenseMatrix element_matrix;
    mutable mfem::Vector broken_x, broken_y;
};
