#include "mfem.hpp"
#include "voxel_image.hpp"
#include "voxel_graph.hpp"
#include "voxel_graph_operator.hpp"
#include "voxel_operator.hpp"
#include "voxel_graph_hierarchy.hpp"
#include "cell_ownership.hpp"

using namespace mfem;
using namespace std;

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

ParMesh LoadParMesh(const string &prefix)
{
    const string name = MakeParFilename(prefix + ".", Mpi::WorldRank());
    ifstream part(name);
    MFEM_VERIFY(part, "Cannot open mesh partition " << name);
    return ParMesh(MPI_COMM_WORLD, part, false);
}

int main(int argc, char *argv[])
{
    // Initialize MPI and hypre.
    Mpi::Init();
    Hypre::Init();

    // Parse options
    int nlevels = -1;
    int order = 1;
    string problem = "poisson";
    string coarsening = "graph";
    string coarse_operator = "galerkin";
    string first_coarse_smoother = "chebyshev";
    string chebyshev_kind = "first";
    real_t true_rtol = 0.0;
    bool dirichlet = true;
    bool timings = false;
    string device_config = "cpu";
    string prefix;

    OptionsParser args(argc, argv);
    args.AddOption(&device_config, "-d", "--device", "MFEM device configuration (cpu or cuda).");
    args.AddOption(&prefix, "-m", "--mesh", "Mesh prefix");
    args.AddOption(&prefix, "-pm", "--partitioned-mesh", "Prefix of rank-numbered MFEM mesh files.");
    args.AddOption(&coarsening, "-c", "--coarsening", "Coarsening method: graph or naive.");
    args.AddOption(&coarse_operator, "-co", "--coarse-operator",
                   "Coarse operator: galerkin or rediscretized.");
    args.AddOption(&first_coarse_smoother, "-fcs", "--first-coarse-smoother",
                   "Smoother on the level below the finest (above the bottom): l1gs or chebyshev.");
    args.AddOption(&chebyshev_kind, "-ck", "--chebyshev-kind",
                   "Degree-2 Chebyshev smoother on each Chebyshev level: first or fourth kind.");
    args.AddOption(&true_rtol, "-tr", "--true-rtol",
                   "Stop at this relative Euclidean residual when positive.");
    args.AddOption(&nlevels, "-nl", "--nlevels", "number of multigrid levels");
    args.AddOption(&order, "-o", "--order", "polynomial order");
    args.AddOption(&problem, "-p", "--problem", "Problem: poisson (p) or elasticity (e).");
    args.AddOption(&dirichlet, "-dbc", "--dirichlet", "-n", "--neumann",
                   "Dirichlet or Neumann BCs");
    args.AddOption(&timings, "-t", "--timings", "-nt", "--no-timings",
                   "Report setup and solve times.");
    args.ParseCheck();
    Device device(device_config);
#if defined(HYPRE_USING_GPU_AWARE_MPI) && MFEM_HYPRE_VERSION >= 23100
    HYPRE_SetGpuAwareMPI(Device::GetGPUAwareMPI());
#endif
    if (Mpi::Root()) { device.Print(); }
    const bool elasticity = problem == "elasticity" || problem == "e";
    MFEM_VERIFY(elasticity || problem == "poisson" || problem == "p",
                "--problem expects poisson or elasticity.");
    MFEM_VERIFY(coarsening == "graph" || coarsening == "naive",
                "--coarsening expects graph or naive.");
    MFEM_VERIFY(coarse_operator == "galerkin" || coarse_operator == "rediscretized",
                "--coarse-operator expects galerkin or rediscretized.");
    MFEM_VERIFY(first_coarse_smoother == "l1gs" || first_coarse_smoother == "chebyshev",
                "--first-coarse-smoother expects l1gs or chebyshev.");
    MFEM_VERIFY(chebyshev_kind == "first" || chebyshev_kind == "fourth",
                "--chebyshev-kind expects first or fourth.");
    const auto kind = chebyshev_kind == "fourth" ? ChebyshevKind::Fourth : ChebyshevKind::First;
    MFEM_VERIFY(true_rtol >= 0, "--true-rtol must be nonnegative.");
    const auto operator_method = coarse_operator == "rediscretized"
        ? CoarseOperator::Rediscretized : CoarseOperator::Galerkin;
    const auto method = coarsening == "naive" ? Coarsening::Naive : Coarsening::Graph;

    const auto report = [](const char *stage)
    {
        if (Mpi::Root()) { cout << stage << endl; }
    };

    // ParMesh pmesh = LoadParMesh(dir + "/level_0");
    report("Loading parallel mesh");
    ParMesh pmesh = LoadParMesh(prefix);

    // All elements are identical squares/cubes with side length h
    // const real_t h = image.GetCellSize();
    // Use the same spacing for cell indices and the level count on every rank.
    real_t h = Mpi::Root() ? pmesh.GetElementSize(0) : 0.0;
    MPI_Bcast(&h, 1, MPITypeMap<real_t>::mpi_type, 0, pmesh.GetComm());

    // If nlevels was not specified, coarsen until smallest dimension is 1
    if (nlevels < 0)
    {
        Vector bb_min;
        Vector bb_max;
        pmesh.GetBoundingBox(bb_min, bb_max, 0);
        Vector lengths(bb_max);
        lengths -= bb_min;
        real_t n = lengths.Min() / h;

        nlevels = 0;
        while (pow(2, nlevels) < n) { ++nlevels; }
        // One more level than coarsenings
        nlevels += 1;
        
        if (Mpi::Root()) { cout << "new nlevels: " << nlevels << endl; }
    }

    // Set up problem in parallel
    report("Constructing parallel finite element space");
    H1_FECollection fec(order, pmesh.Dimension());
    const int vdim = elasticity ? pmesh.Dimension() : 1;
    ParFiniteElementSpace pfes(&pmesh, &fec, vdim, Ordering::byVDIM);

    Array<int> ess_dofs;
    if (dirichlet)
    {
        pfes.GetBoundaryTrueDofs(ess_dofs);
    }

    report("Building fine voxel operator");
    ConstantCoefficient one(1.0), lambda(3846.0), mu(5769.0);
    ParBilinearForm a(&pfes);
    // On affine voxels both integrands have degree at most 2*order per axis.
    const auto &rule = IntRules.Get(pmesh.GetTypicalElementGeometry(), 2 * order);
    if (elasticity)
    {
        auto *stiffness = new ElasticityIntegrator(lambda, mu);
        stiffness->SetIntRule(&rule);
        a.AddDomainIntegrator(stiffness);
        a.AddDomainIntegrator(new VectorMassIntegrator(one, &rule));
    }
    else
    {
        a.AddDomainIntegrator(new DiffusionIntegrator(&rule));
        a.AddDomainIntegrator(new MassIntegrator(&rule));
    }
    VoxelOperator voxel_op(a);

    ParGridFunction x(&pfes);
    x = 0.0;

    report("Assembling right-hand side");
    Vector force(vdim);
    force = 0.0;
    force[vdim - 1] = -235.0;
    VectorConstantCoefficient body_force(force);
    ParLinearForm b(&pfes);
    if (elasticity) { b.AddDomainIntegrator(new VectorDomainLFIntegrator(body_force)); }
    else { b.AddDomainIntegrator(new DomainLFIntegrator(one)); }
    b.UseFastAssembly(Device::Allows(Backend::DEVICE_MASK));
    b.Assemble();

    Operator *system = nullptr;
    Vector X, B;
    report("Forming parallel linear system");
    voxel_op.FormLinearSystem(ess_dofs, x, b, system, X, B);
    unique_ptr<Operator> A(system);

    //create reference mesh for fespace
    Mesh reference_mesh = CreateReferenceMesh(pmesh.Dimension());
    H1_FECollection reference_fec(order, reference_mesh.Dimension());
    FiniteElementSpace reference_fes(&reference_mesh, &reference_fec, vdim, Ordering::byVDIM);

    const double setup_start = timings ? MPI_Wtime() : 0.0;
    // Create multigrid hierarchy
    // Grid cell of each local element, computed from its coordinates
    report("Mapping mesh elements to voxel cells");
    vector<CellIndex> element_to_cell = ComputeElementCells(pmesh, h);

    auto graph_hierarchy = [&]()
    {
        // Owner rank of each coarse grid cell on every coarse level: the lowest
        // rank holding fine elements in the cell.
        report("Determining coarse cell ownership");
        CellOwnership ownership(MPI_COMM_WORLD, element_to_cell, nlevels);

        report("Constructing fine voxel graph");
        auto fine_graph = make_unique<VoxelGraph>(pfes, std::move(element_to_cell), reference_fes);
        report("Building multigrid graph hierarchy");
        return VoxelGraphHierarchy(std::move(fine_graph), ess_dofs, nlevels,
                                            ownership, reference_fes, voxel_op.GetElementMatrix(), *A, timings, method,
                                   operator_method, first_coarse_smoother == "l1gs");
    }();

    report("Setting up multigrid operators and smoothers");
    Array<Operator*> operators(nlevels);
    Array<Solver*> smoothers(nlevels);
    Array<Operator*> prolongations(nlevels - 1);
    Array<bool> own_operators(nlevels);
    Array<bool> own_smoothers(nlevels);
    Array<bool> own_prolongations(nlevels - 1);

    own_operators = false;
    own_smoothers = true;
    own_prolongations = false;

    for (int level = 0; level < nlevels - 1; ++level)
    {
        prolongations[level] = &graph_hierarchy.GetTransferOperator(level);
    }

    // GeneralChebyshevSmoother borrows its Jacobi preconditioner.
    vector<unique_ptr<OperatorJacobiSmoother>> jacobi(nlevels);

    // Set operators and smoothers for each level
    for (int level = 0; level < nlevels; level++)
    {
        operators[level] = &graph_hierarchy.GetParOperator(level);
        const HYPRE_BigInt ndofs = level == nlevels - 1 ? pfes.GlobalTrueVSize()
            : graph_hierarchy.GetGlobalCoarseSize(level);
        if (Mpi::Root()) { cout << "Level " << level << ": " << ndofs << " DOFs" << endl; }

        if (level < nlevels - 1 &&
            (level == 0 || (level == nlevels - 2 && first_coarse_smoother == "l1gs")))
        {
            smoothers[level] = graph_hierarchy.CreateCoarseSmoother(level).release();
            continue;
        }
        auto &op = *operators[level];
        Vector diagonal(op.Height());
        op.AssembleDiagonal(diagonal);
        jacobi[level] = make_unique<OperatorJacobiSmoother>(
            diagonal, graph_hierarchy.GetEssentialTrueDofs(level));
        ProductOperator scaled(jacobi[level].get(), &op, false, false);
        Vector eigenvector(op.Width());
        const real_t lambda = PowerMethod(pfes.GetComm()).EstimateLargestEigenvalue(scaled, eigenvector);
        // MFEM's original first-kind window and Lottes's fourth-kind interval
        // use the same padded upper estimate of rho(D^{-1} A).
        const real_t lower = kind == ChebyshevKind::Fourth ? 0.0 : 0.3 * lambda;
        auto coeffs = ComputeChebyshevCoefficients(2, lower, 1.2 * lambda, kind);
        smoothers[level] = new GeneralChebyshevSmoother(op, *jacobi[level], coeffs);
    }

    Multigrid mg(operators, smoothers, prolongations, own_operators,
                 own_smoothers, own_prolongations);

    //solve problem
    CGSolver cg(MPI_COMM_WORLD);
    cg.SetRelTol(1e-12);
    unique_ptr<TrueResidualController> controller;
    if (true_rtol > 0)
    {
        controller = make_unique<TrueResidualController>(*A, B, pfes.GetComm(), true_rtol);
        cg.SetController(*controller);
        cg.SetRelTol(0.0);
    }
    cg.SetMaxIter(2000);
    cg.SetPrintLevel(1);
    cg.SetOperator(graph_hierarchy.GetParOperator(nlevels - 1));
    cg.SetPreconditioner(mg);
    report("Starting conjugate gradient solve");
    const double solve_start = timings ? MPI_Wtime() : 0.0;
    cg.Mult(B, X);
    if (timings)
    {
        double elapsed[] = {solve_start - setup_start, MPI_Wtime() - solve_start};
        double maxima[2];
        MPI_Reduce(elapsed, maxima, 2, MPI_DOUBLE, MPI_MAX, 0, pfes.GetComm());
        const real_t residual = RelativeResidual(*A, B, X, pfes.GetComm());
        if (Mpi::Root())
        {
            cout << "Multigrid setup (s) " << maxima[0] << "\nCG solve (s) " << maxima[1] << '\n';
            cout << "Final relative residual " << residual << '\n';
        }
    }

    // voxel_op.RecoverFEMSolution(X,b,x);
    // x.SaveAsOne("sol.gf");
    // pmesh.SaveAsOne("mesh.mesh");
}
