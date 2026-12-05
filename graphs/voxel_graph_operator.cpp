#include "mfem.hpp"
#include "voxel_graph_operator.hpp"
#include "voxel_graph.hpp"
#include "cell_ownership.hpp"

VoxelGraphOperator::VoxelGraphOperator(FiniteElementSpace &reference_fes_,
                                       VoxelGraph &graph_, const DenseMatrix &element_matrix)
    : A_ref(element_matrix), reference_fes(reference_fes_), graph(graph_)
{
    // Dense Galerkin assembly reads this copy on the host.
    A_ref.HostRead();
}

VoxelGraphOperator::VoxelGraphOperator(FiniteElementSpace &reference_fes_,
                                       VoxelGraph &graph_,
                                       VoxelGraphOperator &fine_operator,
                                       const DenseTensor &local_prolongation,
                                       CoarseOperator method)
                                       : reference_fes(reference_fes_), graph(graph_)
{
    BuildAHat(fine_operator, local_prolongation, method);
    ParallelAssemble();
    // A_ref alone supplies the next level's rediscretized element matrix.
    if (method == CoarseOperator::Rediscretized) { A_hat.Clear(); }
}

VoxelGraphOperator::VoxelGraphOperator(FiniteElementSpace &reference_fes_, VoxelGraph &graph_,
                                       const DenseTensor &blocks, const Array<int> &element_blocks)
    : reference_fes(reference_fes_), graph(graph_)
{
    SetElementBlocks(blocks, &element_blocks);
    ParallelAssemble();
}

void VoxelGraphOperator::ParallelAssemble()
{
    auto lambda = graph.MakeBrokenToTrueDofMatrix();
    MPI_Comm comm = graph.GetComm();
    HypreParMatrix broken(comm, lambda->GetGlobalNumRows(),
                          lambda->RowPart(), &A_hat);
    A_par.reset(RAP(&broken, lambda.get()));
    A_par->CopyRowStarts();
    A_par->CopyColStarts();
}

void VoxelGraphOperator::BuildAHat(VoxelGraphOperator &fine_operator,
                                   const DenseTensor &local_prolongation, CoarseOperator method)
{
    const int dofs_per_elem = local_prolongation.SizeI();

    // For a uniform element matrix only the child position affects its
    // contribution to a parent.
    vector<DenseMatrix> child_blocks;
    if (fine_operator.A_ref.Height())
    {
        child_blocks.resize(local_prolongation.SizeK());
        for (int child = 0; child < local_prolongation.SizeK(); ++child)
        {
            RAP(fine_operator.A_ref, local_prolongation(child), child_blocks[child]);
        }
    }

    if (method == CoarseOperator::Rediscretized)
    {
        // For the constant-coefficient form, integrating the coarse basis on
        // the whole voxel equals summing its integrals over all reference
        // children, including positions that were empty on the fine mesh.
        MFEM_VERIFY(!child_blocks.empty(), "Rediscretization requires a uniform element matrix.");
        A_ref.SetSize(dofs_per_elem);
        A_ref = 0.0;
        for (const auto &block : child_blocks) { A_ref += block; }
        SetElementBlocks(DenseTensor(A_ref.Data(), dofs_per_elem, dofs_per_elem, 1));
        return;
    }

    // Owned parents accumulate locally. For a remote parent, accumulate
    // directly in its destination's send buffer, in the order of send_elements.
    const VoxelGraph &fine_graph = fine_operator.graph;
    const auto &fine_to_coarse = fine_graph.GetFineToCoarseElementMap();
    const int ne = graph.Size();
    const int block_size = dofs_per_elem * dofs_per_elem;
    MPI_Comm comm = graph.GetComm();
    int nranks;
    MPI_Comm_size(comm, &nranks);
    const int first_element = graph.GlobalElementNumber(0);
    vector<real_t> owned_blocks(static_cast<size_t>(ne) * block_size, 0.0);
    vector<vector<int>> send_elements(nranks);
    vector<vector<real_t>> send_blocks(nranks);
    unordered_map<int, size_t> remote_offsets;
    auto parent_block = [&](int parent) -> real_t *
    {
        const int local = parent - first_element;
        if (local >= 0 && local < ne)
        {
            return owned_blocks.data() + static_cast<size_t>(local) * block_size;
        }
        const int dest = graph.ElementRank(parent);
        auto &blocks = send_blocks[dest];
        auto [it, inserted] = remote_offsets.emplace(parent, blocks.size());
        if (inserted)
        {
            send_elements[dest].push_back(parent);
            blocks.resize(blocks.size() + block_size, 0.0);
        }
        return blocks.data() + it->second;
    };

    if (child_blocks.empty())
    {
        // HYPRE can reorder the broken CSR on the device during assembly.
        // GetSubMatrix reads these arrays on the host for the next level.
        fine_operator.A_hat.HostReadI();
        fine_operator.A_hat.HostReadJ();
        fine_operator.A_hat.HostReadData();
    }
    Array<int> fine_dofs(dofs_per_elem);
    DenseMatrix A_f(dofs_per_elem);
    DenseMatrix C_f;
    for (int f = 0; f < fine_graph.Size(); ++f)
    {
        const int child = ChildIndex(fine_graph.GetElementCell(f));
        DenseMatrix sum(parent_block(fine_to_coarse[f]), dofs_per_elem, dofs_per_elem);
        if (!child_blocks.empty())
        {
            sum += child_blocks[child];
            continue;
        }

        for (int i = 0; i < dofs_per_elem; ++i)
        {
            fine_dofs[i] = f * dofs_per_elem + i;
        }
        fine_operator.A_hat.GetSubMatrix(fine_dofs, fine_dofs, A_f);
        RAP(A_f, local_prolongation(child), C_f);
        sum += C_f;
    }

    if (nranks > 1)
    {
        vector<int> recv_counts;
        const vector<int> recv_elements = Exchange(comm, send_elements, recv_counts);
        const vector<real_t> recv_blocks = Exchange(comm, send_blocks, recv_counts);
        for (size_t j = 0; j < recv_elements.size(); ++j)
        {
            const int local = recv_elements[j] - first_element;
            DenseMatrix sum(owned_blocks.data() + static_cast<size_t>(local) * block_size,
                            dofs_per_elem, dofs_per_elem);
            sum += recv_blocks.data() + j * block_size;
        }
    }

    SetElementBlocks(DenseTensor(owned_blocks.data(), dofs_per_elem, dofs_per_elem, ne));
}

void VoxelGraphOperator::SetElementBlocks(const DenseTensor &blocks, const Array<int> *element_blocks)
{
    const int dofs_per_elem = reference_fes.GetFE(0)->GetDof() * reference_fes.GetVDim();
    const int ne = graph.Size();
    const int nbdofs = ne * dofs_per_elem;
    A_hat = SparseMatrix(nbdofs, nbdofs);
    Array<int> coarse_dofs(dofs_per_elem);
    for (int e = 0; e < ne; ++e)
    {
        for (int i = 0; i < dofs_per_elem; ++i)
        {
            coarse_dofs[i] = e * dofs_per_elem + i;
        }
        const int block = element_blocks ? (*element_blocks)[e] : (blocks.SizeK() == 1 ? 0 : e);
        A_hat.AddSubMatrix(coarse_dofs, coarse_dofs, blocks(block));
    }
    A_hat.Finalize();
}
