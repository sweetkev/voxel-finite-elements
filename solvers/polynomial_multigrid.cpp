#include "polynomial_multigrid.hpp"

using namespace mfem;

PolynomialMultigrid::PolynomialMultigrid(const Array<Operator*> &ops,
        const Array<Operator*> &p, const Array<Solver*> &s, PolynomialCycle cycle_)
    : Solver(ops.Last()->Height()), operators(ops), transfers(p), smoothers(s),
      work(ops.Size()), cycle(cycle_)
{
    MFEM_VERIFY(p.Size() + 1 == ops.Size() && s.Size() == ops.Size(),
                "Inconsistent multigrid hierarchy.");
    for (int level = 1; level < ops.Size(); ++level)
    {
        auto &w = work[level];
        for (auto *v : {&w.residual, &w.update})
        {
            v->SetSize(ops[level]->Height());
            v->UseDevice(true);
        }
        for (auto *v : {&w.coarse_rhs, &w.coarse_solution})
        {
            v->SetSize(p[level - 1]->Width());
            v->UseDevice(true);
        }
        if (cycle != PolynomialCycle::V && level > 1)
        {
            for (auto *v : {&w.coarse_residual, &w.coarse_update})
            {
                v->SetSize(p[level - 1]->Width());
                v->UseDevice(true);
            }
        }
    }
}

void PolynomialMultigrid::Mult(const Vector &b, Vector &x) const
{
    Apply(operators.Size() - 1, b, x);
}

void PolynomialMultigrid::Apply(int level, const Vector &b, Vector &x) const
{
    smoothers[level]->Mult(b, x);
    if (level == 0) { return; }

    auto &w = work[level];
    auto &transfer = *transfers[level - 1];
    w.residual = b;
    operators[level]->AddMult(x, w.residual, -1.0);
    transfer.MultTranspose(w.residual, w.coarse_rhs);
    Apply(level - 1, w.coarse_rhs, w.coarse_solution);

    // For x in (0,1], both 1-(1-1.7x)^2 and 1-(1-x)(1-3x)^2
    // stay in (0,1]. Apply these polynomials in the preconditioned
    // coarse operator by fixed Richardson steps, with no inner reductions.
    if (cycle != PolynomialCycle::V && level > 1)
    {
        const int depth = operators.Size() - 1 - level;
        const bool three_steps = cycle == PolynomialCycle::AMLI3 && depth % 2 == 0;
        w.coarse_solution *= three_steps ? 3.0 : 1.7;
        for (int step = 1; step < (three_steps ? 3 : 2); ++step)
        {
            w.coarse_residual = w.coarse_rhs;
            operators[level - 1]->AddMult(w.coarse_solution, w.coarse_residual, -1.0);
            Apply(level - 1, w.coarse_residual, w.coarse_update);
            const real_t weight = three_steps ? (step == 1 ? 1.0 : 3.0) : 1.7;
            w.coarse_solution.Add(weight, w.coarse_update);
        }
    }
    transfer.Mult(w.coarse_solution, w.update);
    x += w.update;
    w.residual = b;
    operators[level]->AddMult(x, w.residual, -1.0);
    smoothers[level]->MultTranspose(w.residual, w.update);
    x += w.update;
}
