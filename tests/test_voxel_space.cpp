#include "voxel_graph_hierarchy.hpp"
#include "polynomial_multigrid.hpp"
#include "root_rank_solver.hpp"
#include "voxel_operator.hpp"
#include "galerkin_setup.hpp"
#include "element_block_operator.hpp"
#include <map>
#include <set>

using namespace mfem;
using namespace std;

namespace
{
// Rank zero can own no coarse rows and still host the serial solver.
void CheckRootRankSolver()
{
    const int rank = Mpi::WorldRank(), nranks = Mpi::WorldSize();
    Array<HYPRE_BigInt> offsets(nranks+1);
    offsets[0] = 0;
    for (int r = 0; r < nranks; ++r)
    {
        offsets[r+1] = offsets[r] + (r == 0 && nranks > 1 ? 0 : 2);
    }
    const int n = offsets.Last(), local = offsets[rank+1]-offsets[rank];
    auto part = offsets.GetData() + (HYPRE_AssumedPartitionCheck() ? rank : 0);
    Array<int> rows(local+1);
    Array<HYPRE_BigInt> columns;
    Vector values;
    rows[0] = 0;
    for (int i = 0; i < local; ++i)
    {
        int g = offsets[rank]+i;
        if (g > 0) { columns.Append(g-1); }
        columns.Append(g);
        if (g+1 < n) { columns.Append(g+1); }
        rows[i+1] = columns.Size();
    }
    values.SetSize(columns.Size());
    for (int i = 0; i < local; ++i)
    {
        for (int j = rows[i]; j < rows[i+1]; ++j)
        {
            values[j] = columns[j] == offsets[rank]+i ? 3.0 : -1.0;
        }
    }
    HypreParMatrix a(MPI_COMM_WORLD, local, n, n, rows, columns, values.GetData(), part, part);
    RootRankSolver root(a, [](SparseMatrix &matrix)
    {
        auto cg = make_unique<CGSolver>();
        cg->SetOperator(matrix);
        cg->SetRelTol(1e-13);
        cg->SetMaxIter(matrix.Height()+2);
        cg->SetPrintLevel(-1);
        return cg;
    });
    Vector x(local), rhs(local), result(local);
    for (int i = 0; i < local; ++i) { x[i] = offsets[rank]+i+1; }
    for (int step = 0; step < 2; ++step)
    {
        if (step) { a *= 2.0; root.SetOperator(a); }
        // Apply the tridiagonal stencil analytically to x[g] = g+1.
        for (int i = 0; i < local; ++i)
        {
            const int g = offsets[rank]+i;
            rhs[i] = (step+1)*(3*(g+1) - g - (g+1 < n ? g+2 : 0));
        }
        root.Mult(rhs, result);
        result -= x;
        MFEM_VERIFY(InnerProduct(MPI_COMM_WORLD,result,result) <=
                    1e-20*InnerProduct(MPI_COMM_WORLD,x,x), "Root-rank solve mismatch");
    }
}

Mesh Fixture(int dim)
{
    // A cavity and an additional cell joined at just one vertex. Translate
    // away from the origin to exercise signed lattice and child indices.
    Mesh mesh(dim, dim == 2 ? 19 : 71, dim == 2 ? 9 : 27);
    map<array<int,3>,int> vertices;
    auto add = [&](CellIndex cell)
    {
        int v[8];
        for (int j = 0; j < (1 << dim); ++j)
        {
            auto k = cell;
            for (int d = 0; d < dim; ++d) { k[d] += (CornerBits(j) >> d)&1; }
            auto [it, fresh] = vertices.emplace(k.ijk, vertices.size());
            if (fresh)
            {
                double x[] = {0.25*k[0]-0.9, 0.25*k[1]+0.07, 0.25*k[2]};
                mesh.AddVertex(x);
            }
            v[j] = it->second;
        }
        if (dim == 2) { mesh.AddQuad(v); }
        else { mesh.AddHex(v); }
    };
    for (int z = 0; z < (dim == 2 ? 1 : 3); ++z)
        for (int y = 0; y < 3; ++y)
            for (int x = 0; x < 3; ++x)
                if (x != 1 || y != 1 || (dim == 3 && z != 1)) { add({x,y,z}); }
    add({3,3,dim == 3 ? 3 : 0});
    mesh.FinalizeMesh();
    for (int b = 0; b < mesh.GetNBE(); ++b)
    {
        mesh.GetBdrElement(b)->SetAttribute(1+b%3);
    }
    mesh.SetAttributes();
    return mesh;
}

set<int> Row(const Table &t, int i)
{
    set<int> row;
    for (int j = 0; j < t.RowSize(i); ++j) { row.insert(t.GetRow(i)[j]); }
    return row;
}

void Check(const VoxelSpace &space, ParFiniteElementSpace &fes, const VoxelReference &ref,
           const Vector &input, const Vector &expected_action, const Vector &expected_diagonal,
           const Vector &expected_load, const VoxelGraph &expected_graph)
{
    const int vd = space.Components(), nc = 1 << space.Partition().dim;
    const auto &p = space.Partition();
    const auto *mesh = fes.GetParMesh();
    map<array<int,3>,int> vertices;
    for (int i = 0; i < mesh->GetNV(); ++i)
    {
        CellIndex k;
        for (int d = 0; d < p.dim; ++d) { k[d] = lround((mesh->GetVertex(i)[d]-p.origin[d])/p.h); }
        vertices.emplace(k.ijk,i);
    }
    vector<int> permutation(space.Nodes());
    for (int e = 0; e < int(p.cells.size()); ++e)
    {
        for (int j = 0; j < nc; ++j)
        {
            CellIndex k = p.cells[e];
            for (int d = 0; d < p.dim; ++d) { k[d] += (CornerBits(j) >> d)&1; }
            permutation[space.CellNodes()[e*nc+j]] = vertices.at(k.ijk);
        }
    }
    Vector local(space.LocalSize()), t(space.TrueSize());
    const auto *P = space.Prolongation();
    auto compare = [&](const Vector &expected)
    {
        auto actual = local.HostRead(), want = expected.HostRead();
        for (int i = 0; i < space.Nodes(); ++i)
        {
            for (int c = 0; c < vd; ++c)
            {
                const double a = actual[i*vd+c], b = want[permutation[i]*vd+c];
                MFEM_VERIFY(abs(a-b) <= 1e-9*(1+abs(b)), "Q1 mismatch: " << a << " vs " << b);
            }
        }
    };
    for (int i = 0; i < space.Nodes(); ++i)
        for (int c = 0; c < vd; ++c) { local[i*vd+c] = input[permutation[i]*vd+c]; }
    if (P) { space.Restriction()->Mult(local,t); }
    else { t = local; }
    VoxelOperator op(space,ref,vd > 1);
    Array<int> empty;
    Operator *ptr = nullptr;
    op.FormSystemOperator(empty,ptr);
    unique_ptr<Operator> A(ptr);
    Vector result(space.TrueSize());
    auto expand = [&]()
    {
        if (P) { P->Mult(result,local); }
        else { local = result; }
    };
    A->Mult(t,result);
    expand();
    compare(expected_action);
    A->AssembleDiagonal(result);
    expand();
    compare(expected_diagonal);
    Vector load(space.LocalSize()), f(vd);
    f = 0.0;
    f[vd-1] = vd == 1 ? 1.0 : -235.0;
    AssembleVoxelLoad(space,f,load);
    if (P) { P->MultTranspose(load,result); }
    else { result = load; }
    expand();
    compare(expected_load);

    for (int label : {0,1,2,3})
    {
        Array<int> marker(3), native_dofs, dofs;
        marker = label == 0 ? 1 : 0;
        if (label) { marker[label-1] = 1; }
        fes.GetEssentialTrueDofs(marker,native_dofs);
        Vector native(fes.GetTrueVSize());
        native = 0.;
        native.SetSubVector(native_dofs,1.);
        ParGridFunction expected(&fes);
        expected.SetFromTrueDofs(native);
        space.EssentialDofs(dofs,label);
        result = 0.;
        result.SetSubVector(dofs,1.);
        expand();
        compare(expected);
    }
    VoxelGraph graph(space,ref);
    for (int e = 0; e < graph.Size(); ++e)
    {
        MFEM_VERIFY(Row(graph.GetGraph(),e) == Row(expected_graph.GetGraph(),e) &&
                    Row(graph.GetOffRankNeighbors(),e) == Row(expected_graph.GetOffRankNeighbors(),e),
                    "Incorrect local or remote vertex adjacency");
    }
}

// The production reference uses tensor-product coordinates. Compare its
// child order and orientation with MFEM's actual uniform refinement.
void CheckInterpolation(int dim, int order)
{
    Mesh mesh = dim == 2 ? Mesh::MakeCartesian2D(1,1,Element::QUADRILATERAL)
                         : Mesh::MakeCartesian3D(1,1,1,Element::HEXAHEDRON);
    H1_FECollection fec(order,dim);
    const auto geom = mesh.GetTypicalElementGeometry();
    const auto &fe = *fec.FiniteElementForGeometry(geom);
    mesh.UniformRefinement();
    auto &points = mesh.GetRefinementTransforms().point_matrices[geom];
    DenseTensor blocks;
    VoxelReference(dim,order,1).ChildInterpolation(blocks);
    IsoparametricTransformation tr;
    tr.SetIdentityTransformation(geom);
    DenseMatrix expected(fe.GetDof());
    for (int child = 0; child < blocks.SizeK(); ++child)
    {
        tr.SetPointMat(points(child));
        fe.GetLocalInterpolation(tr,expected);
        expected -= blocks(child);
        MFEM_VERIFY(expected.MaxMaxNorm() < 1e-12, "Incorrect reference child interpolation");
    }
}

// CG needs a fixed, symmetric positive action even when the coarse solve is
// approximate. Exercise recursive scratch reuse on independent right-hand sides.
void CheckPolynomialCycle(VoxelGraphHierarchy &hierarchy, MPI_Comm comm)
{
    const int levels = hierarchy.Levels();
    Array<Operator*> operators(levels), transfers(levels-1);
    Array<Solver*> smoothers(levels);
    vector<unique_ptr<Solver>> relaxation(levels);
    for (int l = 0; l < levels; ++l)
    {
        operators[l] = &hierarchy.GetParOperator(l);
        Vector d(operators[l]->Height());
        operators[l]->AssembleDiagonal(d);
        relaxation[l] = make_unique<OperatorJacobiSmoother>(d,
                            hierarchy.GetEssentialTrueDofs(l), 0.05);
        smoothers[l] = relaxation[l].get();
        if (l > 0) { transfers[l-1] = &hierarchy.GetTransferOperator(l-1); }
    }
    const int n = operators.Last()->Height();
    Vector x(n), y(n), bx(n), by(n), rhs(n), result(n);
    x.Randomize(11 + Mpi::WorldRank());
    y.Randomize(29 + Mpi::WorldRank());
    for (auto mode : {PolynomialCycle::V, PolynomialCycle::AMLI2, PolynomialCycle::AMLI3})
    {
        PolynomialMultigrid cycle(operators, transfers, smoothers, mode);
        cycle.Mult(x, bx);
        if (mode == PolynomialCycle::V)
        {
            Array<bool> own_levels(levels), own_transfers(levels-1);
            own_levels = false;
            own_transfers = false;
            Multigrid reference(operators, smoothers, transfers, own_levels, own_levels, own_transfers);
            reference.Mult(x, result);
            result -= bx;
            MFEM_VERIFY(InnerProduct(comm,result,result) <= 1e-24*InnerProduct(comm,bx,bx),
                        "V-cycle differs from MFEM's V-cycle");
        }
        cycle.Mult(y, by);
        const real_t scale = sqrt(InnerProduct(comm,x,bx) * InnerProduct(comm,y,by));
        MFEM_VERIFY(InnerProduct(comm,x,bx) > 0 && InnerProduct(comm,y,by) > 0,
                    "Nonpositive multigrid cycle");
        MFEM_VERIFY(abs(InnerProduct(comm,x,by)-InnerProduct(comm,bx,y)) < 1e-10*scale,
                    "Asymmetric multigrid cycle");
        add(x, -1.5, y, rhs);
        cycle.Mult(rhs, result);
        result -= bx;
        result.Add(1.5, by);
        MFEM_VERIFY(InnerProduct(comm,result,result) < 1e-20*InnerProduct(comm,bx,bx),
                    "Nonlinear multigrid cycle");
    }
}

void CheckGalerkin(const VoxelSpace &space, const VoxelReference &ref,
                   ParFiniteElementSpace &fes, HypreParMatrix &fine, bool test_direct)
{
    const int levels = 4;
    const auto &cells = space.Partition().cells;
    Array<int> essential;
    DenseMatrix element;
    ref.ElementMatrix(space.Partition().h, space.Components() > 1, element);
    VoxelGraphHierarchy hierarchy(make_unique<VoxelGraph>(fes, cells, ref), essential,
                                 levels, ref, element, fine);
    auto check = [&](const char *name, const Vector &actual, const Vector &expected)
    {
        Vector error(actual);
        error -= expected;
        const auto comm = space.Comm();
        const real_t diff = sqrt(InnerProduct(comm,error,error));
        const real_t scale = 1 + sqrt(InnerProduct(comm,expected,expected));
        MFEM_VERIFY(diff < 1e-9*scale, name << " disagrees with assembled reference: " << diff/scale);
    };
    for (int level = levels-2; level >= 0; --level)
    {
        auto &transfer = hierarchy.GetTransferOperator(level);
        auto &P = hierarchy.GetParProlongation(level);
        Vector x(P.Width()), y(P.Height()), px(P.Height()), pt(P.Width());
        x.Randomize(17+Mpi::WorldRank());
        y.Randomize(31+Mpi::WorldRank());
        Vector want(P.Height());
        P.Mult(x,want);
        transfer.Mult(x,px);
        check("Prolongation",px,want);
        want.SetSize(P.Width());
        P.MultTranspose(y,want);
        transfer.MultTranspose(y,pt);
        check("Restriction",pt,want);

        // Apply P^T A P to each global basis vector. This also checks each
        // diagonal entry with the independently assembled fine-grid matrix.
        auto &finer = hierarchy.GetParOperator(level+1);
        auto &op = hierarchy.GetParOperator(level);
        Vector diagonal(P.Width()), ax(P.Height());
        op.AssembleDiagonal(diagonal);
        const auto first = P.GetColStarts()[HYPRE_AssumedPartitionCheck() ? 0 : Mpi::WorldRank()];
        for (HYPRE_BigInt col = 0; col < P.GetGlobalNumCols(); ++col)
        {
            x = 0.0;
            const auto local = col-first;
            if (local >= 0 && local < x.Size()) { x.HostReadWrite()[local] = 1.0; }
            P.Mult(x,px);
            finer.Mult(px,ax);
            P.MultTranspose(ax,want);
            op.Mult(x,pt);
            check("Coarse operator",pt,want);
            if (local >= 0 && local < x.Size())
            {
                const real_t d = want.HostRead()[local];
                MFEM_VERIFY(abs(diagonal.HostRead()[local]-d) < 1e-9*(1+abs(d)),
                            "Incorrect coarse diagonal");
            }
        }
    }

    CheckPolynomialCycle(hierarchy, space.Comm());
    if (test_direct)
    {
        auto &coarse_matrix = hierarchy.GetCoarseMatrix(0);
        for (auto method : {CoarseSolverType::Direct, CoarseSolverType::DirectRoot})
        {
            auto factor = hierarchy.CreateCoarseSolver(method);
            Vector x(coarse_matrix.Height()), rhs(x.Size()), solution(x.Size()), residual(x.Size());
            for (int seed : {7,19})
            {
                x.Randomize(seed + Mpi::WorldRank());
                coarse_matrix.Mult(x, rhs);
                if (seed == 7) { factor->Mult(rhs, solution); }
                else { factor->MultTranspose(rhs, solution); }
                coarse_matrix.Mult(solution, residual);
                check("Direct coarse solve", residual, rhs);
            }
        }
    }

    // Constrain only rank zero so ranks with empty lists still participate in
    // exchanging coarse column constraints for both assembled transfers.
    if (Mpi::Root())
    {
        for (int i = 0; i < fine.Height(); i += 2) { essential.Append(i); }
    }
    VoxelGraphHierarchy constrained(make_unique<VoxelGraph>(fes, cells, ref), essential,
                                    levels, ref, element, fine);
    // Force an early handoff and verify the constraint storage after reindexing.
    VoxelGraphHierarchy truncated(make_unique<VoxelGraph>(fes, cells, ref), essential,
        levels, ref, element, fine, Coarsening::Graph, CoarseOperator::Galerkin,
        hierarchy.GetGlobalCoarseSize(levels-2));
    MFEM_VERIFY(truncated.Levels() == 2, "Automatic graph hierarchy cutoff");
    for (int level = levels-2; level >= 0; --level)
    {
        auto &P = hierarchy.GetParProlongation(level);
        Vector marker(P.Height()), weights(P.Width());
        marker = 0.0;
        marker.SetSubVector(essential, 1.0);
        P.AbsMultTranspose(marker, weights);
        const auto *w = weights.HostRead();
        Array<int> coarse_essential;
        for (int j = 0; j < weights.Size(); ++j)
        {
            if (w[j] > 1e-12) { coarse_essential.Append(j); }
        }
        RectangularConstrainedOperator expected(&P, coarse_essential, essential);
        auto &actual = constrained.GetParProlongation(level);
        Vector x(P.Width()), y(P.Height()), px(P.Height()), pt(P.Width());
        Vector want(P.Height());
        x.Randomize(17+Mpi::WorldRank());
        y.Randomize(31+Mpi::WorldRank());
        expected.Mult(x, want);
        actual.Mult(x, px);
        check("Constrained prolongation", px, want);
        if (level == levels-2)
        {
            truncated.GetTransferOperator(0).Mult(x,px);
            check("Truncated constrained prolongation", px, want);
        }
        want.SetSize(P.Width());
        expected.MultTranspose(y, want);
        actual.MultTranspose(y, pt);
        check("Constrained restriction", pt, want);
        essential = std::move(coarse_essential);
    }
}

// A constant unit displacement has zero strain. Its mass energy equals
// the volume of the full coarse voxels, including their unoccupied children.
void CheckRediscretization(const VoxelSpace &space, const VoxelReference &ref,
                           ParFiniteElementSpace &fes, Operator &fine)
{
    const auto &part = space.Partition();
    const int levels = 3, vd = space.Components();
    DenseMatrix element;
    ref.ElementMatrix(part.h, vd > 1, element);
    element.ReadWrite(); // the reference matrix can arrive in device memory
    Array<int> essential;
    auto graph = make_unique<VoxelGraph>(fes, part.cells, ref);
    VoxelGraphHierarchy hierarchy(make_unique<VoxelGraph>(fes, part.cells, ref),
                                 essential, levels, ref, element, fine,
                                 Coarsening::Naive, CoarseOperator::Rediscretized);
    double h = part.h;
    for (int level = levels-2; level >= 0; --level)
    {
        graph = make_unique<VoxelGraph>(graph->CoarsenNaive());
        h *= 2;
        auto &op = hierarchy.GetParOperator(level);
        Vector x(op.Width()), ax(op.Height());
        for (int i = 0; i < x.Size(); ++i) { x[i] = i%vd == 0; }
        op.Mult(x,ax);
        const auto energy = InnerProduct(space.Comm(),x,ax);
        const auto volume = graph->GlobalNE()*pow(h,part.dim);
        MFEM_VERIFY(abs(energy-volume) < 1e-8*volume, "Full-voxel mass energy " << energy << " (expected " << volume
                    << ", level " << level << ", dim " << part.dim << ", components " << vd << ")");

        if (level == 0) { continue; }
        const auto &apply = dynamic_cast<const ElementBlockOperator&>(op);
        MFEM_VERIFY(apply.Blocks().SizeK() == 1 && apply.ElementBlocks().Size() == 0,
                    "Expected one shared rediscretized block");
        DenseMatrix direct;
        ref.ElementMatrix(h,vd > 1,direct);
        DenseTensor block(direct.Data(),direct.Height(),direct.Width(),1);
        auto assembled = AssembleBlockMatrix(*graph,block);
        Vector expected(x.Size());
        x.Randomize(27+Mpi::WorldRank());
        assembled->Mult(x,expected);
        op.Mult(x,ax);
        auto check = [&]()
        {
            ax -= expected;
            MFEM_VERIFY(ax.Normlinf() < 1e-9*(1+expected.Normlinf()),
                        "Rediscretized operator differs from full-voxel assembly");
        };
        check();
        ax = 1.0;
        op.AddMult(x,ax,0.5);
        expected *= 0.5;
        expected += 1.0;
        check();
        op.AssembleDiagonal(ax);
        assembled->AssembleDiagonal(expected);
        check();
    }
}

// Check the gather-map and generic restriction paths against MFEM assembly.
void CheckNativeOperator(ParFiniteElementSpace &fes)
{
    const int vd = fes.GetVDim();
    ParBilinearForm form(&fes);
    ConstantCoefficient one(1);
    if (vd == 1) { form.AddDomainIntegrator(new MassIntegrator(one)); }
    else { form.AddDomainIntegrator(new VectorMassIntegrator(one)); }
    form.Assemble();
    form.Finalize();
    VoxelOperator op(form);
    Vector x(fes.GetVSize()), expected(x.Size()), actual(x.Size());
    x.Randomize(21 + Mpi::WorldRank());
    form.SpMat().Mult(x,expected);
    op.Mult(x,actual);
    actual -= expected;
    MFEM_VERIFY(actual.Normlinf() <= 1e-12*(1+expected.Normlinf()), "Native operator mismatch");
    form.SpMat().GetDiag(expected);
    op.AssembleDiagonal(actual);
    actual -= expected;
    MFEM_VERIFY(actual.Normlinf() <= 1e-12*(1+expected.Normlinf()), "Native diagonal mismatch");
}

void Test(int dim, const string &prefix, bool test_direct)
{
    CheckInterpolation(dim,1);
    CheckInterpolation(dim,2);
    Mesh serial = Fixture(dim);
    Array<int> assignment(serial.GetNE());
    for (int i = 0; i < assignment.Size(); ++i) { assignment[i] = i % Mpi::WorldSize(); }
    ParMesh mesh(MPI_COMM_WORLD, serial, assignment);
    H1_FECollection quadratic(2,dim);
    for (auto ordering : {Ordering::byNODES, Ordering::byVDIM})
    {
        ParFiniteElementSpace q2(&mesh,&quadratic,dim,ordering);
        CheckNativeOperator(q2);
    }
    L2_FECollection discontinuous(2,dim);
    ParFiniteElementSpace l2(&mesh,&discontinuous);
    CheckNativeOperator(l2);

    auto part = VoxelPartition::FromMesh(mesh, MPI_COMM_WORLD);
    part.Write(prefix, Mpi::WorldRank(), Mpi::WorldSize(), VoxelPartition::NewFileSet(MPI_COMM_WORLD));

    for (int vd : {1,dim})
    {
        H1_FECollection fec(1,dim);
        ParFiniteElementSpace fes(&mesh,&fec,vd,Ordering::byVDIM);
        VoxelReference ref(dim,1,vd);
        ConstantCoefficient one(1), lambda(3846), mu(5769);
        ParBilinearForm a(&fes);
        ParLinearForm b(&fes);
        Vector f(vd);
        f = 0.;
        f[vd-1] = vd == 1 ? 1. : -235.;
        VectorConstantCoefficient force(f);
        if (vd == 1)
        {
            a.AddDomainIntegrator(new DiffusionIntegrator(one));
            a.AddDomainIntegrator(new MassIntegrator(one));
            b.AddDomainIntegrator(new DomainLFIntegrator(one));
        }
        else
        {
            a.AddDomainIntegrator(new ElasticityIntegrator(lambda,mu));
            a.AddDomainIntegrator(new VectorMassIntegrator(one));
            b.AddDomainIntegrator(new VectorDomainLFIntegrator(force));
        }
        a.Assemble();
        a.Finalize();
        b.Assemble();
        unique_ptr<HypreParMatrix> A(a.ParallelAssemble());
        ParGridFunction input(&fes), action(&fes), diagonal(&fes), load(&fes);
        for (int i = 0; i < mesh.GetNV(); ++i)
        {
            const auto *x = mesh.GetVertex(i);
            for (int c = 0; c < vd; ++c)
            { input[i*vd+c] = sin((c+1)*x[0]+x[1]) + (dim == 3 ? cos(3*x[2]) : 0); }
        }
        Vector t, result(fes.GetTrueVSize());
        input.GetTrueDofs(t);
        A->Mult(t,result);
        action.SetFromTrueDofs(result);
        A->GetDiag(result);
        diagonal.SetFromTrueDofs(result);
        b.ParallelAssemble(result);
        load.SetFromTrueDofs(result);

        VoxelGraph native_graph(fes,part.cells,ref);
        VoxelSpace from_fes(fes);
        CheckGalerkin(from_fes,ref,fes,*A,test_direct);
        CheckRediscretization(from_fes,ref,fes,*A);
        Check(from_fes,fes,ref,input,action,diagonal,load,native_graph);
        VoxelSpace binary(MPI_COMM_WORLD,VoxelPartition::Read(prefix,MPI_COMM_WORLD),vd);
        Check(binary,fes,ref,input,action,diagonal,load,native_graph);
    }
}
}

void CheckGraphHierarchy(int dim, bool sparse);

int main(int argc,char **argv)
{
    Mpi::Init();
    Hypre::Init();
    const bool test_direct = argc == 4 && string(argv[3]) == "direct";
    MFEM_VERIFY(argc == 3 || test_direct,
                "Usage: voxel_space_test <temporary output prefix> <cpu|omp|cuda> [direct]");
    Device device(argv[2]);
#if defined(HYPRE_USING_GPU_AWARE_MPI) && MFEM_HYPRE_VERSION >= 23100
    HYPRE_SetGpuAwareMPI(Device::GetGPUAwareMPI());
#endif
    CheckRootRankSolver();
    Test(2,string(argv[1])+".2d",test_direct);
    Test(3,string(argv[1])+".3d",test_direct);
    for (int dim : {2,3})
    {
        CheckGraphHierarchy(dim,false);
        CheckGraphHierarchy(dim,true);
    }
    if (Mpi::Root()) { cout << "Voxel space matches native MFEM in 2D and 3D" << endl; }
}
