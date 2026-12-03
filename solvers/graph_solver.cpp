#include "mfem.hpp"
#include "voxel_image.hpp"
#include "voxel_graph.hpp"
#include "voxel_graph_operator.hpp"
#include "voxel_operator.hpp"
#include "voxel_graph_hierarchy.hpp"
#include "cell_ownership.hpp"

using namespace mfem;
using namespace std;

int main(int argc, char *argv[])
{
    // Initialize MPI and hypre.
    Mpi::Init();
    Hypre::Init();

    // Parse options
    string file = "../pgm_files/australia.pgm";
    int nlevels = -1;
    int order = 1;
    bool dirichlet = true;
    bool timings = false;
    string mesh_file = "";

    OptionsParser args(argc, argv);
    args.AddOption(&file, "-f", "--file", "image file to use");
    args.AddOption(&mesh_file, "-m", "--mesh", "mesh file to use instead of image");
    args.AddOption(&nlevels, "-nl", "--nlevels", "number of multigrid levels");
    args.AddOption(&order, "-o", "--order", "polynomial order");
    args.AddOption(&dirichlet, "-d", "--dirichlet", "-n", "--neumann",
                   "Dirichlet or Neumann BCs");
    args.AddOption(&timings, "-t", "--timings", "-nt", "--no-timings",
                   "Report setup and solve times.");
    args.ParseCheck();

    // Generate fine mesh from image or mesh file
    unique_ptr<VoxelImage> image_ptr;
    if (mesh_file.empty())
    {
        image_ptr = make_unique<VoxelImage>(file);
    }
    else
    {
        image_ptr = make_unique<VoxelImage>(Mesh(mesh_file));
    }
    VoxelImage &image = *image_ptr;
    Mesh mesh = image.MakeMesh();

    // All elements are identical squares/cubes with side length h
    const real_t h = image.GetCellSize();

    // If nlevels was not specified, coarsen until smallest dimension is 1
    if (nlevels < 0)
    {
        Vector bb_min;
        Vector bb_max;
        mesh.GetBoundingBox(bb_min, bb_max, 0);
        Vector lengths(bb_max);
        lengths -= bb_min;
        real_t n = lengths.Min() / h;

        nlevels = 0;
        while (pow(2, nlevels) < n) { ++nlevels; }
        // One more level than coarsenings
        nlevels += 1;
        
        if(Mpi::Root()) { cout << "new nlevels: " << nlevels << "\n"; }
    }

    // Set up problem in parallel
    ParMesh pmesh(MPI_COMM_WORLD, mesh);
    H1_FECollection fec(order, mesh.Dimension());
    ParFiniteElementSpace pfes(&pmesh, &fec);

    Array<int> ess_dofs;
    if (dirichlet)
    {
        pfes.GetBoundaryTrueDofs(ess_dofs);
    }

    ParBilinearForm a(&pfes);
    // On affine voxels both integrands have degree at most 2*order per axis.
    const auto &rule = IntRules.Get(pmesh.GetTypicalElementGeometry(), 2 * order);
    a.AddDomainIntegrator(new DiffusionIntegrator(&rule));
    a.AddDomainIntegrator(new MassIntegrator(&rule));
    VoxelOperator voxel_op(a);

    ParGridFunction x(&pfes);
    x = 0.0;

    ConstantCoefficient one(1.0);
    ParLinearForm b(&pfes);
    b.AddDomainIntegrator(new DomainLFIntegrator(one));
    b.Assemble();

    Operator *system = nullptr;
    Vector X, B;
    voxel_op.FormLinearSystem(ess_dofs, x, b, system, X, B);
    unique_ptr<Operator> A(system);

    //create reference mesh for fespace
    Mesh reference_mesh = CreateReferenceMesh(mesh.Dimension());
    H1_FECollection reference_fec(order, reference_mesh.Dimension());
    FiniteElementSpace reference_fes(&reference_mesh, &reference_fec);

    const double setup_start = timings ? MPI_Wtime() : 0.0;
    // Create multigrid hierarchy
    // Grid cell of each local element, computed from its coordinates
    vector<CellIndex> element_to_cell = ComputeElementCells(pmesh, h);

    auto graph_hierarchy = [&]()
    {
        // Owner rank of each coarse grid cell on every coarse level: the lowest
        // rank holding fine elements in the cell.
        CellOwnership ownership(MPI_COMM_WORLD, element_to_cell, nlevels);

        return VoxelGraphHierarchy(
            make_unique<VoxelGraph>(pfes, std::move(element_to_cell), reference_fes), ess_dofs,
            nlevels, ownership, reference_fes, voxel_op.GetElementMatrix(), *A, timings);
    }();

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
        prolongations[level] = &graph_hierarchy.GetParProlongation(level);
    }

    // The Chebyshev smoother retains a reference to the fine diagonal.
    Vector fine_diagonal(pfes.GetTrueVSize());
    A->AssembleDiagonal(fine_diagonal);

    // Set operators and smoothers for each level
    for (int level = 0; level < nlevels; level++)
    {
        operators[level] = &graph_hierarchy.GetParOperator(level);
        const HYPRE_BigInt ndofs = level == nlevels - 1 ? pfes.GlobalTrueVSize()
            : graph_hierarchy.GetCoarseMatrix(level).GetGlobalNumRows();
        if (Mpi::Root()) { std::cout << "Level " << level << ": " << ndofs << " DOFs\n"; }

        if (level == nlevels - 1)
        {
            smoothers[level] = new OperatorChebyshevSmoother(
                *operators[level], fine_diagonal, ess_dofs, 2, pfes.GetComm());
            continue;
        }

        smoothers[level] = graph_hierarchy.CreateCoarseSmoother(level).release();
    }


    Multigrid mg(operators, smoothers, prolongations, own_operators,
                 own_smoothers, own_prolongations);

    //solve problem
    CGSolver cg(MPI_COMM_WORLD);
    cg.SetRelTol(1e-12);
    cg.SetMaxIter(2000);
    cg.SetPrintLevel(1);
    cg.SetOperator(graph_hierarchy.GetParOperator(nlevels - 1));
    cg.SetPreconditioner(mg);
    const double solve_start = timings ? MPI_Wtime() : 0.0;
    cg.Mult(B, X);
    if (timings)
    {
        double elapsed[] = {solve_start - setup_start, MPI_Wtime() - solve_start};
        double maxima[2];
        MPI_Reduce(elapsed, maxima, 2, MPI_DOUBLE, MPI_MAX, 0, pfes.GetComm());
        if (Mpi::Root())
        {
            cout << "Multigrid setup (s) " << maxima[0] << "\nCG solve (s) " << maxima[1] << '\n';
        }
    }

    voxel_op.RecoverFEMSolution(X,b,x);
    x.SaveAsOne("sol.gf");
    pmesh.SaveAsOne("mesh.mesh");
}
