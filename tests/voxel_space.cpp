#include "voxel_graph.hpp"
#include "voxel_operator.hpp"
#include <map>
#include <set>

using namespace mfem;
using namespace std;

namespace
{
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

void Test(int dim, const string &prefix)
{
    CheckInterpolation(dim,1);
    CheckInterpolation(dim,2);
    Mesh serial = Fixture(dim);
    Array<int> assignment(serial.GetNE());
    for (int i = 0; i < assignment.Size(); ++i) { assignment[i] = i % Mpi::WorldSize(); }
    ParMesh mesh(MPI_COMM_WORLD, serial, assignment);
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
    MFEM_VERIFY(argc == 3,"Usage: voxel_space_test <temporary output prefix> <cpu|cuda>");
    Device device(argv[2]);
    Test(2,string(argv[1])+".2d");
    Test(3,string(argv[1])+".3d");
    for (int dim : {2,3})
    {
        CheckGraphHierarchy(dim,false);
        CheckGraphHierarchy(dim,true);
    }
    if (Mpi::Root()) { cout << "Voxel space matches native MFEM in 2D and 3D" << endl; }
}
