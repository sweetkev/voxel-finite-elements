#include "mfem.hpp"
#include "voxel_image.hpp"
#include "voxel_graph.hpp"
#include "voxel_operator.hpp"
#include "voxel_graph_hierarchy.hpp"
#include "graph_polynomial_cycle.hpp"
#include <cstdlib>
#include <initializer_list>
#include <utility>

using namespace mfem;
using namespace std;

template <typename Enum>
static Enum StringToEnum(const char *option, const string &value,
                         initializer_list<pair<const char *, Enum>> choices)
{
    for (const auto &[name, setting] : choices)
    {
        if (value == name) { return setting; }
    }
    if (Mpi::Root())
    {
        cerr << "Invalid value '" << value << "' for " << option << ". Expected one of";
        for (const auto &choice : choices) { cerr << ' ' << choice.first; }
        cerr << ".\n";
    }
    std::exit(EXIT_FAILURE);
}

static real_t RelativeResidual(const Operator &A, const Vector &b, const Vector &x,
                               MPI_Comm comm)
{
    Vector r(b.Size());
    A.Mult(x, r);
    r -= b;
    const real_t b2 = InnerProduct(comm, b, b);
    return sqrt(InnerProduct(comm, r, r) / (b2 > 0 ? b2 : 1));
}

class TrueResidualController : public IterativeSolverController
{
    const Operator &A;
    const Vector &b;
    MPI_Comm comm;
    real_t tolerance, threshold;
    bool check = false;
public:
    TrueResidualController(const Operator &A_, const Vector &b_, MPI_Comm comm_, real_t tol)
        : A(A_), b(b_), comm(comm_), tolerance(tol),
          threshold(tol * tol * InnerProduct(comm, b, b)) { }
    void MonitorResidual(int, real_t, const Vector &r, bool final) override
    {
        check = !final && InnerProduct(comm, r, r) <= threshold;
    }
    void MonitorSolution(int, real_t, const Vector &x, bool) override
    {
        if (check) { converged = RelativeResidual(A, b, x, comm) <= tolerance; }
    }
    bool RequiresUpdatedSolution() const override { return true; }
};

int main(int argc, char *argv[])
{
    // Initialize MPI and hypre.
    Mpi::Init();
    Hypre::Init();

    // Parse options
    int nlevels = -1;
    int order = 1;
    string graph_cycle = "v";
    string coarse_solver = "amg";
    string problem = "poisson";
    string coarsening = "graph";
    string coarse_operator = "galerkin";
    string chebyshev_kind = "first";
    real_t true_rtol = 0.0;
    bool dirichlet = true;
    string device_config = "cpu";
    string prefix;
    int boundary_attribute = 0;

    OptionsParser args(argc, argv);
    args.AddOption(&boundary_attribute, "-ba", "--boundary-attribute", "Dirichlet face label (0 for the whole boundary).");
    args.AddOption(&device_config, "-d", "--device", "MFEM device configuration (cpu, omp or cuda).");
    args.AddOption(&prefix, "-m", "--mesh", "Prefix of rank-numbered MFEM or binary voxel partitions.");
    args.AddOption(&coarsening, "-c", "--coarsening", "Coarsening method: graph or naive.");
    args.AddOption(&coarse_operator, "-co", "--coarse-operator",
                   "Coarse operator: galerkin or rediscretized.");
    args.AddOption(&coarse_solver, "-cs", "--coarse-solver",
                   "Solver on the coarsest graph grid: amg, direct (distributed), or direct-root.");
    args.AddOption(&graph_cycle, "-gc", "--graph-cycle",
                   "Multigrid cycle: v, amli2, or amli3 (alternating cubic and quadratic).");
    args.AddOption(&chebyshev_kind, "-ck", "--chebyshev-kind",
                   "Degree-2 Chebyshev smoother on each Chebyshev level: first or fourth kind.");
    args.AddOption(&true_rtol, "-tr", "--true-rtol",
                   "Stop at this relative Euclidean residual when positive.");
    args.AddOption(&nlevels, "-nl", "--nlevels", "number of multigrid levels");
    args.AddOption(&order, "-o", "--order", "polynomial order");
    args.AddOption(&problem, "-p", "--problem", "Problem: poisson (p) or elasticity (e).");
    args.AddOption(&dirichlet, "-dbc", "--dirichlet", "-n", "--neumann",
                   "Dirichlet or Neumann BCs");
    args.ParseCheck();
    enum class Problem { Poisson, Elasticity };
    const bool elasticity = StringToEnum<Problem>("--problem", problem, {
        {"poisson", Problem::Poisson}, {"p", Problem::Poisson},
        {"elasticity", Problem::Elasticity}, {"e", Problem::Elasticity}}) == Problem::Elasticity;
    const auto method = StringToEnum<Coarsening>("--coarsening", coarsening, {
        {"graph", Coarsening::Graph}, {"naive", Coarsening::Naive}});
    const auto operator_method = StringToEnum<CoarseOperator>("--coarse-operator", coarse_operator, {
        {"galerkin", CoarseOperator::Galerkin}, {"rediscretized", CoarseOperator::Rediscretized}});
    const auto coarse_method = StringToEnum<GraphCoarseSolver>("--coarse-solver", coarse_solver, {
        {"amg", GraphCoarseSolver::AMG}, {"direct", GraphCoarseSolver::Direct},
        {"direct-root", GraphCoarseSolver::DirectRoot}});
    const auto cycle = StringToEnum<GraphCycle>("--graph-cycle", graph_cycle, {
        {"v", GraphCycle::V}, {"amli2", GraphCycle::AMLI2}, {"amli3", GraphCycle::AMLI3}});
    const auto kind = StringToEnum<ChebyshevKind>("--chebyshev-kind", chebyshev_kind, {
        {"first", ChebyshevKind::First}, {"fourth", ChebyshevKind::Fourth}});

    Device device(device_config);
#if defined(HYPRE_USING_GPU_AWARE_MPI) && MFEM_HYPRE_VERSION >= 23100
    HYPRE_SetGpuAwareMPI(Device::GetGPUAwareMPI());
#endif
    if (Mpi::Root()) { device.Print(); }
    const bool graph_galerkin = method == Coarsening::Graph && operator_method == CoarseOperator::Galerkin;
    if (coarse_method != GraphCoarseSolver::AMG && !graph_galerkin)
    {
        if (Mpi::Root()) { cerr << "Direct solves require graph coarsening and Galerkin operators.\n"; }
        return 1;
    }
    if (const char *error = CoarseSolverUnavailable(coarse_method, MPI_COMM_WORLD))
    {
        if (Mpi::Root()) { cerr << "--coarse-solver " << coarse_solver << ": " << error << '\n'; }
        return 1;
    }
    MFEM_VERIFY(cycle == GraphCycle::V || graph_galerkin,
                "AMLI cycles require graph coarsening and Galerkin coarse operators.");
    // Repeated AMLI visits become latency dominated on very small grids.
    // An explicit level count overrides the automatic coarse solver cutoff.
    const int coarse_target = cycle != GraphCycle::V && nlevels < 0 ? 25000 : 0;
    MFEM_VERIFY(true_rtol >= 0, "--true-rtol must be nonnegative.");

    const auto report = [](const char *stage)
    {
        if (Mpi::Root()) { cout << stage << endl; }
    };

    MFEM_VERIFY(boundary_attribute >= 0 && order >= 1 && (nlevels == -1 || nlevels > 0),
                "Invalid boundary attribute, order or level count");
    const MPI_Comm comm = MPI_COMM_WORLD;
    const double frontend_start = MPI_Wtime();
    const bool binary = VoxelPartition::IsBinary(prefix, comm);
    report(binary ? "Using binary Q1 voxel input and voxel RHS assembly"
                  : "Using MFEM mesh input and MFEM RHS assembly");
    unique_ptr<ParMesh> mesh;
    unique_ptr<H1_FECollection> fec;
    unique_ptr<ParFiniteElementSpace> pfes;
    unique_ptr<VoxelSpace> space;
    int dim;
    int vdim;
    if (binary)
    {
        MFEM_VERIFY(order == 1, "Binary voxel input requires Q1");
        auto partition = VoxelPartition::Read(prefix, comm);
        dim = partition.dim;
        vdim = elasticity ? dim : 1;
        space = make_unique<VoxelSpace>(comm, std::move(partition), vdim);
    }
    else
    {
        const string name = MakeParFilename(prefix + ".", Mpi::WorldRank());
        ifstream part(name);
        MFEM_VERIFY(part, "Cannot open mesh partition " << name);
        mesh = make_unique<ParMesh>(comm, part, false);
        dim = mesh->Dimension();
        vdim = elasticity ? dim : 1;
        fec = make_unique<H1_FECollection>(order, dim);
        pfes = make_unique<ParFiniteElementSpace>(mesh.get(), fec.get(), vdim,
                                                   Ordering::byVDIM);
        if (order == 1) { space = make_unique<VoxelSpace>(*pfes); }
    }
    VoxelReference reference(dim, order, vdim);
    unique_ptr<VoxelOperator> voxel_op;
    vector<CellIndex> higher_order_cells;
    if (space)
    {
        voxel_op = make_unique<VoxelOperator>(*space, reference, elasticity);
        if (nlevels < 0) { nlevels = space->Levels(); }
    }
    else
    {
        // Higher orders retain the MFEM restriction and native element layout.
        ConstantCoefficient one(1), lambda(3846), mu(5769);
        ParBilinearForm a(pfes.get());
        const auto &rule = IntRules.Get(mesh->GetTypicalElementGeometry(), 2*order);
        if (elasticity)
        {
            auto *integrator = new ElasticityIntegrator(lambda, mu);
            integrator->SetIntRule(&rule);
            a.AddDomainIntegrator(integrator);
            a.AddDomainIntegrator(new VectorMassIntegrator(one, &rule));
        }
        else
        {
            a.AddDomainIntegrator(new DiffusionIntegrator(&rule));
            a.AddDomainIntegrator(new MassIntegrator(&rule));
        }
        voxel_op = make_unique<VoxelOperator>(a);
        real_t h = Mpi::Root() ? mesh->GetElementSize(0) : 0;
        MPI_Bcast(&h, 1, MPITypeMap<real_t>::mpi_type, 0, comm);
        higher_order_cells = ComputeElementCells(*mesh, h);
        if (nlevels < 0)
        {
            Vector lo, hi;
            mesh->GetBoundingBox(lo, hi, 0);
            hi -= lo;
            nlevels = 1;
            while (pow(2,nlevels-1) < hi.Min()/h) { ++nlevels; }
        }
    }
    MFEM_VERIFY(nlevels <= 33, "Voxel lattice indices support at most 32 coarsenings");
    if (!coarse_target && Mpi::Root()) { cout << "Using " << nlevels << " levels" << endl; }
    if (coarse_method != GraphCoarseSolver::AMG && nlevels == 1)
    {
        if (Mpi::Root()) { cerr << "Direct solves require an assembled coarse level.\n"; }
        return 1;
    }
    Array<int> ess_dofs;
    if (dirichlet)
    {
        if (space) { space->EssentialDofs(ess_dofs, boundary_attribute); }
        else if (!boundary_attribute) { pfes->GetBoundaryTrueDofs(ess_dofs); }
        else
        {
            Array<int> marker(mesh->bdr_attributes.Size() ? mesh->bdr_attributes.Max() : 0);
            marker = 0;
            if (boundary_attribute <= marker.Size()) { marker[boundary_attribute-1] = 1; }
            pfes->GetEssentialTrueDofs(marker, ess_dofs);
        }
    }
    Vector x(voxel_op->Width()), b(voxel_op->Height()), force(vdim);
    x = 0.0;
    force = 0.0;
    force[vdim-1] = elasticity ? -235.0 : 1.0;
    report("Assembling right-hand side");
    if (binary) { AssembleVoxelLoad(*space, force, b); }
    else
    {
        ConstantCoefficient one(1);
        VectorConstantCoefficient body_force(force);
        ParLinearForm form(pfes.get());
        if (elasticity) { form.AddDomainIntegrator(new VectorDomainLFIntegrator(body_force)); }
        else { form.AddDomainIntegrator(new DomainLFIntegrator(one)); }
        form.UseFastAssembly(true);
        form.Assemble();
        b = form;
    }
    Operator *system = nullptr;
    Vector X, B;
    voxel_op->FormLinearSystem(ess_dofs, x, b, system, X, B);
    unique_ptr<Operator> A(system);
    const auto global_size = space ? space->GlobalSize() : pfes->GlobalTrueVSize();
    if (space) { pfes.reset(); fec.reset(); mesh.reset(); }

    const double setup_start = MPI_Wtime();
    auto graph_hierarchy = [&]()
    {
        report("Constructing fine voxel graph");
        auto fine_graph = space ? make_unique<VoxelGraph>(*space, reference)
            : make_unique<VoxelGraph>(*pfes, std::move(higher_order_cells), reference);
        report("Building multigrid graph hierarchy");
        return VoxelGraphHierarchy(std::move(fine_graph), ess_dofs, nlevels,
                reference, voxel_op->GetElementMatrix(), *A, method, operator_method, coarse_target);
    }();

    nlevels = graph_hierarchy.Levels();
    if (coarse_target && Mpi::Root()) { cout << "Using " << nlevels << " levels" << endl; }
    report("Setting up multigrid operators and smoothers");
    Array<Operator*> operators(nlevels);
    Array<Solver*> smoothers(nlevels);
    Array<Operator*> prolongations(nlevels - 1);

    for (int level = 0; level < nlevels - 1; ++level)
    {
        prolongations[level] = &graph_hierarchy.GetTransferOperator(level);
    }

    // GeneralChebyshevSmoother borrows its Jacobi preconditioner.
    vector<unique_ptr<OperatorJacobiSmoother>> jacobi(nlevels);

    vector<unique_ptr<Solver>> level_smoothers(nlevels);

    // Set operators and smoothers for each level
    for (int level = 0; level < nlevels; level++)
    {
        operators[level] = &graph_hierarchy.GetParOperator(level);
        const HYPRE_BigInt ndofs = level == nlevels - 1 ? global_size
            : graph_hierarchy.GetGlobalCoarseSize(level);
        if (Mpi::Root()) { cout << "Level " << level << ": " << ndofs << " DOFs" << endl; }

        if (level == 0 && nlevels > 1)
        {
            level_smoothers[level] = graph_hierarchy.CreateCoarseSolver(coarse_method);
            smoothers[level] = level_smoothers[level].get();
            continue;
        }
        auto &op = *operators[level];
        Vector diagonal(op.Height());
        op.AssembleDiagonal(diagonal);
        jacobi[level] = make_unique<OperatorJacobiSmoother>(
            diagonal, graph_hierarchy.GetEssentialTrueDofs(level));
        ProductOperator scaled(jacobi[level].get(), &op, false, false);
        Vector eigenvector(op.Width());
        const real_t lambda = PowerMethod(comm).EstimateLargestEigenvalue(scaled, eigenvector);
        // MFEM's original first-kind window and Lottes's fourth-kind interval
        // use the same padded upper estimate of rho(D^{-1} A).
        const real_t lower = kind == ChebyshevKind::Fourth ? 0.0 : 0.3 * lambda;
        auto coeffs = ComputeChebyshevCoefficients(2, lower, 1.2 * lambda, kind);
        level_smoothers[level] = make_unique<GeneralChebyshevSmoother>(op, *jacobi[level], coeffs);
        smoothers[level] = level_smoothers[level].get();
    }

    GraphPolynomialCycle mg(operators, prolongations, smoothers, cycle);

    CGSolver cg(MPI_COMM_WORLD);
    cg.SetRelTol(1e-12);
    unique_ptr<TrueResidualController> controller;
    if (true_rtol > 0)
    {
        controller = make_unique<TrueResidualController>(*A, B, comm, true_rtol);
        cg.SetController(*controller);
        cg.SetRelTol(0.0);
    }
    cg.SetMaxIter(20000);
    cg.SetPrintLevel(1);
    cg.SetOperator(graph_hierarchy.GetParOperator(nlevels - 1));
    cg.SetPreconditioner(mg);
    report("Starting conjugate gradient solve");
    const double solve_start = MPI_Wtime();
    cg.Mult(B, X);
    const double solve_end = MPI_Wtime();
    const double elapsed[] = {solve_start - frontend_start, solve_start - setup_start,
                              solve_end - solve_start};
    double maxima[3];
    MPI_Reduce(elapsed, maxima, 3, MPI_DOUBLE, MPI_MAX, 0, comm);
    const real_t residual = RelativeResidual(*A, B, X, comm);
    if (Mpi::Root())
    {
        cout << "Input to CG (s) " << maxima[0] << '\n';
        cout << "Multigrid setup (s) " << maxima[1] << '\n';
        cout << "CG solve (s) " << maxima[2] << '\n';
        cout << "Final relative residual " << residual << '\n';
    }
}
