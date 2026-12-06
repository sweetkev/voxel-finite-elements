#include "reference.hpp"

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
