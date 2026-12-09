#pragma once

#include "mfem.hpp"
#include <vector>

enum class PolynomialCycle { V, AMLI2, AMLI3 };

// Symmetric V-cycle or polynomial coarse corrections for a Galerkin hierarchy.
// The caller owns the level operators, symmetric coarse solver and smoothers.
// Level zero is coarsest. Each smoother starts from zero.
class PolynomialMultigrid : public mfem::Solver
{
public:
    PolynomialMultigrid(const mfem::Array<mfem::Operator*> &operators,
                        const mfem::Array<mfem::Operator*> &transfers,
                        const mfem::Array<mfem::Solver*> &smoothers, PolynomialCycle cycle);

    void Mult(const mfem::Vector &b, mfem::Vector &x) const override;
    void MultTranspose(const mfem::Vector &b, mfem::Vector &x) const override
    { Mult(b, x); }
    void SetOperator(const mfem::Operator &) override
    { MFEM_ABORT("Rebuild the polynomial cycle when the hierarchy changes."); }

private:
    struct Work
    {
        mfem::Vector residual, update;
        mfem::Vector coarse_rhs, coarse_solution, coarse_residual, coarse_update;
    };
    const mfem::Array<mfem::Operator*> &operators, &transfers;
    const mfem::Array<mfem::Solver*> &smoothers;
    mutable std::vector<Work> work;
    const PolynomialCycle cycle;

    void Apply(int level, const mfem::Vector &b, mfem::Vector &x) const;
};
