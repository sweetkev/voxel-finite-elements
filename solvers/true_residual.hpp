#pragma once

#include "mfem.hpp"
#include <cmath>

inline mfem::real_t RelativeResidual(const mfem::Operator &A, const mfem::Vector &b,
                                     const mfem::Vector &x, MPI_Comm comm)
{
    mfem::Vector r(b.Size());
    A.Mult(x, r);
    r -= b;
    const mfem::real_t b2 = mfem::InnerProduct(comm, b, b);
    return std::sqrt(mfem::InnerProduct(comm, r, r) / (b2 > 0 ? b2 : 1));
}

class TrueResidualController : public mfem::IterativeSolverController
{
    const mfem::Operator &A;
    const mfem::Vector &b;
    MPI_Comm comm;
    mfem::real_t tolerance, threshold;
    bool check = false;
public:
    TrueResidualController(const mfem::Operator &A_, const mfem::Vector &b_,
                           MPI_Comm comm_, mfem::real_t tol)
        : A(A_), b(b_), comm(comm_), tolerance(tol),
          threshold(tol * tol * mfem::InnerProduct(comm, b, b)) { }
    void MonitorResidual(int, mfem::real_t, const mfem::Vector &r, bool final) override
    {
        check = !final && mfem::InnerProduct(comm, r, r) <= threshold;
    }
    void MonitorSolution(int, mfem::real_t, const mfem::Vector &x, bool) override
    {
        if (check) { converged = RelativeResidual(A, b, x, comm) <= tolerance; }
    }
    bool RequiresUpdatedSolution() const override { return true; }
};
