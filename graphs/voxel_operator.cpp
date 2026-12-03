#include "voxel_operator.hpp"
#include "general/forall.hpp"
#include "linalg/kernels.hpp"

using namespace mfem;

VoxelOperator::VoxelOperator(const ParBilinearForm &form)
    : Operator(form.Height()), fes(*form.ParFESpace()),
      restriction(*fes.GetElementRestriction(ElementDofOrdering::NATIVE)),
      broken_x(restriction.Height(), Device::GetDeviceMemoryType()),
      broken_y(restriction.Height(), Device::GetDeviceMemoryType())
{
    form.ComputeElementMatrix(0, element_matrix);
    MFEM_VERIFY(element_matrix.Height() == fes.GetFE(0)->GetDof() * fes.GetVDim(),
                "Element matrix must act on all components of the voxel space.");
}

void VoxelOperator::Mult(const Vector &x, Vector &y) const
{
    // Native restriction puts each element's DOFs in element_matrix order.
    restriction.Mult(x, broken_x);
    const int n = element_matrix.Width();
    const auto matrix = element_matrix.Read();
    const auto input = broken_x.Read();
    auto output = broken_y.Write();
    mfem::forall(fes.GetNE(), [=] MFEM_HOST_DEVICE (int e)
    {
        kernels::Mult(n, n, matrix, input + e*n, output + e*n);
    });
    restriction.MultTranspose(broken_y, y);
}

void VoxelOperator::AssembleDiagonal(Vector &diagonal) const
{
    const int n = element_matrix.Width();
    const auto matrix = element_matrix.Read();
    auto output = broken_y.Write();
    mfem::forall(fes.GetNE(), [=] MFEM_HOST_DEVICE (int e)
    {
        for (int i = 0; i < n; ++i) { output[e*n + i] = matrix[i + i*n]; }
    });
    restriction.MultTranspose(broken_y, diagonal);
}
