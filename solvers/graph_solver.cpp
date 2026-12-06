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
    string frontend = "mfem", rhs = "auto";
    int boundary_attribute = 0;

    OptionsParser args(argc, argv);
    args.AddOption(&frontend, "-fe", "--frontend", "Fine space input: mfem or voxel (partitioned binary Q1).");
    args.AddOption(&rhs, "-rhs", "--rhs", "Domain load assembly: mfem, voxel or auto (use input frontend).");
    args.AddOption(&boundary_attribute, "-ba", "--boundary-attribute", "Dirichlet face label (0 for the whole boundary).");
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

    const bool binary = frontend == "voxel";
    MFEM_VERIFY(binary || frontend == "mfem", "--frontend expects mfem or voxel");
    if (rhs == "auto") { rhs = frontend; }
    MFEM_VERIFY(rhs == "voxel" || rhs == "mfem", "--rhs expects mfem, voxel, or auto");
    MFEM_VERIFY(!binary || (order == 1 && rhs == "voxel"), "Binary voxel input requires Q1 and voxel RHS");
    MFEM_VERIFY(rhs != "voxel" || order == 1, "Voxel RHS requires Q1");
    MFEM_VERIFY(boundary_attribute >= 0 && order >= 1 && (nlevels == -1 || nlevels > 0),
                "Invalid boundary attribute, order or level count");
    const MPI_Comm comm = MPI_COMM_WORLD;
    const double frontend_start = MPI_Wtime();
    unique_ptr<ParMesh> mesh;
    unique_ptr<H1_FECollection> fec;
    unique_ptr<ParFiniteElementSpace> pfes;
    unique_ptr<VoxelSpace> space;
    int dim;
    if (binary)
    {
        report("Reading partitioned voxel input");
        auto partition = VoxelPartition::Read(prefix, comm);
        dim = partition.dim;
        space = make_unique<VoxelSpace>(comm, std::move(partition), elasticity ? dim : 1);
    }
    else
    {
        report("Loading parallel mesh");
        mesh = make_unique<ParMesh>(LoadParMesh(prefix));
        dim = mesh->Dimension();
        fec = make_unique<H1_FECollection>(order, dim);
        pfes = make_unique<ParFiniteElementSpace>(mesh.get(), fec.get(), elasticity ? dim : 1,
                                                   Ordering::byVDIM);
        if (order == 1) { space = make_unique<VoxelSpace>(*pfes); }
    }
    const int vdim = elasticity ? dim : 1;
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
    if (Mpi::Root()) { cout << "Using " << nlevels << " levels" << endl; }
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
    if (rhs == "voxel") { AssembleVoxelLoad(*space, force, b); }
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
    report("Determining coarse cell ownership");
    auto graph_hierarchy = [&]()
    {
        CellOwnership ownership(comm, space ? space->Partition().cells : higher_order_cells, nlevels);
        report("Constructing fine voxel graph");
        auto fine_graph = space ? make_unique<VoxelGraph>(*space, reference)
            : make_unique<VoxelGraph>(*pfes, std::move(higher_order_cells), reference);
        report("Building multigrid graph hierarchy");
        return VoxelGraphHierarchy(std::move(fine_graph), ess_dofs, nlevels, ownership,
                reference, voxel_op->GetElementMatrix(), *A, timings, method, operator_method,
                first_coarse_smoother == "l1gs");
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
        const HYPRE_BigInt ndofs = level == nlevels - 1 ? global_size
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
        const real_t lambda = PowerMethod(comm).EstimateLargestEigenvalue(scaled, eigenvector);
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
        controller = make_unique<TrueResidualController>(*A, B, comm, true_rtol);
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
        double elapsed[] = {solve_start - setup_start, MPI_Wtime() - solve_start, solve_start - frontend_start};
        double maxima[3];
        MPI_Reduce(elapsed, maxima, 3, MPI_DOUBLE, MPI_MAX, 0, comm);
        const real_t residual = RelativeResidual(*A, B, X, comm);
        if (Mpi::Root())
        {
            cout << "Input to CG (s) " << maxima[2] << '\n';
            cout << "Multigrid setup (s) " << maxima[0] << "\nCG solve (s) " << maxima[1] << '\n';
            cout << "Final relative residual " << residual << '\n';
        }
    }
}
