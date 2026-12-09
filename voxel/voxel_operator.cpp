#include "voxel_operator.hpp"
#include "lattice.hpp"
#include "general/forall.hpp"
#include "linalg/kernels.hpp"

using namespace mfem;

VoxelReference::VoxelReference(int dimension, int order, int components)
    : dim(dimension), vdim(components), geometry(dim == 2 ? Geometry::SQUARE : Geometry::CUBE),
      collection(order, dim), fe(*collection.FiniteElementForGeometry(geometry)) { }

void VoxelReference::ElementMatrix(double h, bool elasticity, DenseMatrix &matrix) const
{
    IsoparametricTransformation tr;
    tr.SetIdentityTransformation(geometry);
    DenseMatrix points(tr.GetPointMat());
    points *= h;
    tr.SetPointMat(points);
    const auto &rule = IntRules.Get(geometry, 2*fe.GetOrder());
    DenseMatrix mass;
    ConstantCoefficient one(1), lambda(3846), mu(5769);
    if (elasticity)
    {
        ElasticityIntegrator stiffness(lambda, mu);
        stiffness.SetIntRule(&rule);
        stiffness.AssembleElementMatrix(fe, tr, matrix);
        VectorMassIntegrator(one, &rule).AssembleElementMatrix(fe, tr, mass);
    }
    else
    {
        DiffusionIntegrator(&rule).AssembleElementMatrix(fe, tr, matrix);
        MassIntegrator(&rule).AssembleElementMatrix(fe, tr, mass);
    }
    matrix += mass;
}

void VoxelReference::ChildInterpolation(DenseTensor &blocks) const
{
    const int n = Dofs();
    blocks.SetSize(n*vdim, n*vdim, 1 << dim);
    blocks = 0.0;
    Vector shape(n);
    for (int child = 0; child < blocks.SizeK(); ++child)
    {
        const int bits = CornerBits(child);
        for (int i = 0; i < n; ++i)
        {
            IntegrationPoint point = fe.GetNodes().IntPoint(i);
            point.x = (point.x + (bits & 1))/2;
            point.y = (point.y + ((bits >> 1) & 1))/2;
            if (dim == 3) { point.z = (point.z + (bits >> 2))/2; }
            fe.CalcShape(point, shape);
            for (int c = 0; c < vdim; ++c)
            {
                for (int j = 0; j < n; ++j) { blocks(child)(c*n+i, c*n+j) = shape[j]; }
            }
        }
    }
}

void VoxelReference::NeighborDofs(DenseMatrix &map) const
{
    int count = dim == 2 ? 9 : 27;
    map.SetSize(Dofs(), count);
    map = -1;
    for (int e = 0; e < count; ++e)
    {
        if (e == count/2) { continue; }
        const int dx = e%3-1, dy = (e/3)%3-1, dz = dim == 3 ? e/9-1 : 0;
        for (int i = 0; i < Dofs(); ++i)
        {
            const auto &p = fe.GetNodes().IntPoint(i);
            for (int j = 0; j < Dofs(); ++j)
            {
                const auto &q = fe.GetNodes().IntPoint(j);
                if (std::abs(p.x-q.x-dx) < 1e-12 && std::abs(p.y-q.y-dy) < 1e-12 &&
                    (dim == 2 || std::abs(p.z-q.z-dz) < 1e-12))
                {
                    map(i,e) = j;
                    break;
                }
            }
        }
    }
}

VoxelOperator::VoxelOperator(const ParBilinearForm &form)
    : Operator(form.Height()), fes(form.ParFESpace()),
      restriction(fes->GetElementRestriction(ElementDofOrdering::NATIVE)),
      nodal_restriction(dynamic_cast<const ElementRestriction*>(restriction))
{
    if (!nodal_restriction)
    {
        broken_x.SetSize(restriction->Height(), Device::GetDeviceMemoryType());
        broken_y.SetSize(restriction->Height(), Device::GetDeviceMemoryType());
    }
    form.ComputeElementMatrix(0, element_matrix);
    MFEM_VERIFY(element_matrix.Height() == fes->GetFE(0)->GetDof() * fes->GetVDim(),
                "Element matrix must act on all components of the voxel space.");
}

VoxelOperator::VoxelOperator(const VoxelSpace &fes, const VoxelReference &reference, bool elasticity)
    : Operator(fes.LocalSize()), space(&fes)
{
    MFEM_VERIFY(reference.Dimension() == fes.Partition().dim &&
                reference.Dofs() == (1 << reference.Dimension()) &&
                reference.GetVDim() == fes.Components() &&
                fes.Components() == (elasticity ? reference.Dimension() : 1),
                "Incompatible Q1 space, reference element, or problem dimension");
    reference.ElementMatrix(fes.Partition().h, elasticity, element_matrix);
}

namespace
{
struct ElementMap
{
    const int *nodes;
    int nd, node_stride, component_stride;

    MFEM_HOST_DEVICE int Index(int e, int row, real_t &sign) const
    {
        const int node = nodes[e*nd + row%nd];
        sign = node < 0 ? -1.0 : 1.0;
        return (node < 0 ? -1-node : node)*node_stride + (row/nd)*component_stride;
    }
};

// A warp gathers one Q1 element into shared memory, applies its matrix,
// and accumulates the rows directly into the local finite-element vector.
template<int N>
void ApplyQ1(int ne, ElementMap map, const real_t *matrix, const real_t *x, real_t *y)
{
    constexpr int batch = 8;
    mfem::forall_3D((ne+batch-1)/batch, 32, batch, 1, [=] MFEM_HOST_DEVICE(int block)
    {
        MFEM_SHARED real_t values[batch][N];
        MFEM_FOREACH_THREAD(k, y, batch)
        {
            const int e = block*batch+k;
            MFEM_FOREACH_THREAD(row, x, N)
            {
                real_t sign;
                if (e < ne)
                {
                    const int i = map.Index(e, row, sign);
                    values[k][row] = sign*x[i];
                }
            }
        }
        MFEM_SYNC_THREAD;
        MFEM_FOREACH_THREAD(k, y, batch)
        {
            const int e = block*batch+k;
            MFEM_FOREACH_THREAD(row, x, N)
            {
                if (e >= ne) { continue; }
                real_t sum = 0.0, sign;
                for (int j = 0; j < N; ++j) { sum += matrix[row+j*N]*values[k][j]; }
                const int i = map.Index(e, row, sign);
                AtomicAdd(y[i], sign*sum);
            }
        }
    });
}
}

void VoxelOperator::Mult(const Vector &x, Vector &y) const
{
    const int n = element_matrix.Width();
    const auto matrix = element_matrix.Read();
    if (space || nodal_restriction)
    {
        if (&x == &y)
        {
            Vector input(x);
            Mult(input, y);
            return;
        }
        const int vd = space ? space->Components() : fes->GetVDim();
        const int ne = space ? int(space->Partition().cells.size()) : fes->GetNE();
        const bool interleaved = space || fes->GetOrdering() == Ordering::byVDIM;
        const ElementMap map{space ? space->CellNodes().Read() : nodal_restriction->GatherMap().Read(), n/vd,
                             interleaved ? vd : 1, interleaved ? 1 : fes->GetNDofs()};
        const auto input = x.Read();
        y.UseDevice(true);
        y = 0.0;
        auto output = y.ReadWrite();
        if (n == 24) { ApplyQ1<24>(ne, map, matrix, input, output); }
        else if (n == 8) { ApplyQ1<8>(ne, map, matrix, input, output); }
        else if (n == 4) { ApplyQ1<4>(ne, map, matrix, input, output); }
        else
        {
            mfem::forall(ne*n, [=] MFEM_HOST_DEVICE(int i)
            {
                const int e = i/n, row = i%n;
                real_t sum = 0.0, sign;
                for (int j = 0; j < n; ++j)
                {
                    const int col = map.Index(e, j, sign);
                    sum += matrix[row+j*n]*(sign*input[col]);
                }
                const int dest = map.Index(e, row, sign);
                AtomicAdd(output[dest], sign*sum);
            });
        }
        return;
    }

    restriction->Mult(x, broken_x);
    const auto input = broken_x.Read();
    auto output = broken_y.Write();
    mfem::forall(fes->GetNE(), [=] MFEM_HOST_DEVICE (int e)
    {
        kernels::Mult(n, n, matrix, input + e*n, output + e*n);
    });
    restriction->MultTranspose(broken_y, y);
}

void VoxelOperator::AssembleDiagonal(Vector &diagonal) const
{
    const int n = element_matrix.Width();
    const auto matrix = element_matrix.Read();
    if (space)
    {
        // Reflection symmetry makes every Q1 corner diagonal identical for
        // each displacement component on an isotropic voxel.
        const int vd = space->Components(), nd = n/vd;
        const auto count = space->Multiplicity().Read();
        auto out = diagonal.Write();
        mfem::forall(height, [=] MFEM_HOST_DEVICE(int i)
        { out[i] = count[i/vd] * matrix[(i%vd)*nd*(n+1)]; });
        return;
    }
    if (nodal_restriction)
    {
        const int vd = fes->GetVDim(), nd = n/vd, nodes = fes->GetNDofs();
        const bool interleaved = fes->GetOrdering() == Ordering::byVDIM;
        const auto offsets = nodal_restriction->Offsets().Read();
        const auto incident = nodal_restriction->Indices().Read();
        auto out = diagonal.Write();
        mfem::forall(nodes, [=] MFEM_HOST_DEVICE(int node)
        {
            for (int c = 0; c < vd; ++c)
            {
                real_t sum = 0.0;
                for (int j = offsets[node]; j < offsets[node+1]; ++j)
                {
                    const int i = incident[j];
                    const int row = (i < 0 ? -1-i : i)%nd + c*nd;
                    sum += matrix[row*(n+1)];
                }
                out[interleaved ? node*vd+c : node+c*nodes] = sum;
            }
        });
        return;
    }
    auto output = broken_y.Write();
    mfem::forall(broken_y.Size(), [=] MFEM_HOST_DEVICE (int i)
    {
        output[i] = matrix[(i % n) * (n + 1)];
    });
    restriction->MultTranspose(broken_y, diagonal);
}

void AssembleVoxelLoad(const VoxelSpace &space, const Vector &force, Vector &load)
{
    const int vd = space.Components(), dim = space.Partition().dim;
    MFEM_VERIFY(force.Size() == vd, "Expected one constant load per component");
    const real_t weight = pow(space.Partition().h, dim)/(1 << dim);
    load.SetSize(space.LocalSize());
    load.UseDevice(true);
    auto count = space.Multiplicity().Read();
    auto f = force.Read();
    auto out = load.Write();
    mfem::forall(load.Size(), [=] MFEM_HOST_DEVICE(int i)
    { out[i] = weight * count[i/vd] * f[i%vd]; });
}
