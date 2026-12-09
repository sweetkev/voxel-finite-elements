#pragma once

#include "mfem.hpp"
#include <functional>
#include <memory>
#include <vector>

// Apply a serial solver to a square, row-partitioned HypreParMatrix.
// The factory runs on rank zero and may borrow the gathered matrix.
class RootRankSolver : public mfem::Solver
{
public:
    using Factory = std::function<std::unique_ptr<mfem::Solver>(mfem::SparseMatrix &)>;
    RootRankSolver(mfem::HypreParMatrix &matrix, Factory factory_);
    void SetOperator(const mfem::Operator &op) override;
    void Mult(const mfem::Vector &b, mfem::Vector &x) const override;
    void MultTranspose(const mfem::Vector &b, mfem::Vector &x) const override;

private:
    Factory factory;
    MPI_Comm comm;
    int rank;
    std::vector<int> counts, offsets;
    std::unique_ptr<mfem::SparseMatrix> matrix;
    std::unique_ptr<mfem::Solver> solver;
    mutable mfem::Vector rhs, solution;
    void Apply(const mfem::Vector &b, mfem::Vector &x, bool transpose) const;
};
