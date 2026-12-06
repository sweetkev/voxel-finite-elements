#include "halo.hpp"
#include "first_coarse_operator.hpp"
#include "general/forall.hpp"

FirstCoarseOperator::FirstCoarseOperator(const VoxelGraph &coarse, const VoxelGraph &fine,
                                         int vdim_, const DenseMatrix &fine_matrix,
                                         const DenseTensor &child_prolongation)
    : Operator(coarse.TrueSize()), vdim(vdim_), nodes_per_element(fine_matrix.Width()/vdim),
      element_blocks(coarse.Size()), element_nodes(coarse.Size()*nodes_per_element),
      element_x(coarse.Size()*fine_matrix.Width()), element_y(element_x.Size())
{
    MFEM_VERIFY(vdim >= 1 && vdim <= 3, "Expected a scalar, 2D, or 3D vector field.");
    // A parent ID denotes a connected component, including on rank boundaries.
    // Send child positions to that component's owner before assigning a local table index.
    int ranks;
    MPI_Comm_size(coarse.GetComm(), &ranks);
    vector<vector<int>> outgoing(ranks);
    const int first = coarse.GlobalElementNumber(0);
    element_blocks = 0;
    for (int e = 0; e < fine.Size(); ++e)
    {
        const int parent = fine.GetFineToCoarseElementMap()[e];
        const int bit = 1 << ChildIndex(fine.GetElementCell(e));
        if (parent >= first && parent < first + coarse.Size())
        {
            element_blocks[parent-first] |= bit;
        }
        else
        {
            auto &message = outgoing[coarse.ElementRank(parent)];
            message.push_back(parent);
            message.push_back(bit);
        }
    }
    vector<int> counts;
    const auto received = Exchange(coarse.GetComm(), outgoing, counts);
    for (size_t i = 0; i < received.size(); i += 2)
    {
        element_blocks[received[i]-first] |= received[i+1];
    }

    const int nchildren = child_prolongation.SizeK();
    vector<int> ids(1 << nchildren, -1), masks;
    for (int &mask : element_blocks)
    {
        MFEM_VERIFY(mask != 0, "Coarse component has no children.");
        if (ids[mask] < 0)
        {
            ids[mask] = masks.size();
            masks.push_back(mask);
        }
        mask = ids[mask];
    }
    vector<DenseMatrix> contributions(nchildren);
    for (int j = 0; j < nchildren; ++j)
    {
        RAP(fine_matrix, child_prolongation(j), contributions[j]);
    }
    blocks.SetSize(fine_matrix.Height(), fine_matrix.Width(), masks.size());
    blocks = 0.0;
    for (size_t i = 0; i < masks.size(); ++i)
    {
        auto &block = blocks(i);
        for (int j = 0; j < nchildren; ++j)
        {
            if (masks[i] & (1 << j)) { block += contributions[j]; }
        }
    }
    BuildHalo(coarse);
    element_x.UseDevice(true);
    element_y.UseDevice(true);
}

void FirstCoarseOperator::BuildHalo(const VoxelGraph &coarse)
{
    // Number locally owned nodes first, followed by one slot per ghost node.
    // Only the latter participate in the Boolean halo gather and its transpose.
    const auto first = coarse.FirstTrueDof();
    const int owned = height/vdim;
    unordered_map<HYPRE_BigInt, int> ghosts;
    vector<HYPRE_BigInt> columns;
    for (int i = 0; i < element_nodes.Size(); ++i)
    {
        const auto dof = coarse.GlobalTrueDof(i);
        if (dof >= first && dof < first + height)
        {
            element_nodes[i] = (dof-first)/vdim;
        }
        else
        {
            const auto [it, inserted] = ghosts.emplace(dof, ghosts.size());
            if (inserted)
            {
                for (int c = 0; c < vdim; ++c) { columns.push_back(dof+c); }
            }
            element_nodes[i] = owned + it->second;
        }
    }
    const int nodes = owned + ghosts.size();
    node_to_element_dofs.MakeI(nodes);
    for (int node : element_nodes) { node_to_element_dofs.AddAColumnInRow(node); }
    node_to_element_dofs.MakeJ();
    for (int i = 0; i < element_nodes.Size(); ++i)
    {
        node_to_element_dofs.AddConnection(element_nodes[i], i);
    }
    node_to_element_dofs.ShiftUpI();

    const int nr = columns.size();
    halo = BuildGhostGather(coarse.GetComm(), coarse.GlobalTrueSize(), coarse.TruePartition(),
                                columns.data(), nr);
    ghost_x.SetSize(nr);
    ghost_y.SetSize(nr);
    ghost_x.UseDevice(true);
    ghost_y.UseDevice(true);
}

namespace
{
template<int VDim, int FixedNodes>
void GatherNodes(int ndofs, int owned, const Array<int> &element_nodes,
                 const Vector &x, const Vector &ghost_x, Vector &element_x)
{
    const int nd = FixedNodes ? FixedNodes : ndofs;
    const int n = nd*VDim;
    const int *nodes = element_nodes.Read();
    const auto *input = x.Read();
    const auto *ghost = ghost_x.Read();
    auto *local_x = element_x.Write();
    mfem::forall(element_nodes.Size(), [=] MFEM_HOST_DEVICE (int i)
    {
        const int node = nodes[i];
        const int slot = (i/nd)*n + i%nd;
        const real_t *src = node < owned ? input + node*VDim : ghost + (node-owned)*VDim;
        for (int c = 0; c < VDim; ++c) { local_x[slot+c*nd] = src[c]; }
    });
}

template<int FixedSize>
void ApplyBlocks(int size, const Array<int> &element_blocks, const DenseTensor &blocks,
                 const Vector &element_x, Vector &element_y)
{
    const int n = FixedSize ? FixedSize : size;
    const auto *local_x = element_x.Read();
    const auto *ids = element_blocks.Read();
    const auto *matrices = blocks.Read();
    auto *local_y = element_y.Write();
    mfem::forall(element_y.Size(), [=] MFEM_HOST_DEVICE (int i)
    {
        const int e = i/n;
        const auto *row = matrices + ids[e]*n*n + i%n;
        real_t sum = 0.0;
        for (int j = 0; j < n; ++j) { sum += row[j*n]*local_x[e*n+j]; }
        local_y[i] = sum;
    });
}

template<int VDim, int FixedNodes>
void ScatterNodes(int ndofs, int owned, const Table &node_to_element_dofs,
                  const Vector &element_y, Vector &y, Vector &ghost_y, real_t scale, bool add)
{
    const int nd = FixedNodes ? FixedNodes : ndofs;
    const int n = nd*VDim;
    const auto *local_y = element_y.Read();
    const int *offsets = node_to_element_dofs.ReadI();
    const int *incident = node_to_element_dofs.ReadJ();
    auto *output = add ? y.ReadWrite() : y.Write();
    auto *outgoing = ghost_y.Write();
    mfem::forall(node_to_element_dofs.Size(), [=] MFEM_HOST_DEVICE (int node)
    {
        real_t sum[VDim] = {};
        for (int k = offsets[node]; k < offsets[node+1]; ++k)
        {
            const int i = incident[k];
            const int slot = (i/nd)*n + i%nd;
            for (int c = 0; c < VDim; ++c) { sum[c] += local_y[slot+c*nd]; }
        }
        auto *dest = node < owned ? output + node*VDim : outgoing + (node-owned)*VDim;
        for (int c = 0; c < VDim; ++c)
        {
            dest[c] = (add && node < owned ? dest[c] : 0.0) + scale*sum[c];
        }
    });
}
}

template<int VDim, int FixedNodes>
void FirstCoarseOperator::ApplyElements(const Vector &x, Vector &y, real_t scale, bool add) const
{
    const int owned = height/VDim;
    GatherNodes<VDim, FixedNodes>(nodes_per_element, owned, element_nodes, x, ghost_x, element_x);
    ApplyBlocks<VDim*FixedNodes>(nodes_per_element*VDim, element_blocks, blocks, element_x, element_y);
    ScatterNodes<VDim, FixedNodes>(nodes_per_element, owned, node_to_element_dofs,
                                   element_y, y, ghost_y, scale, add);
}

void FirstCoarseOperator::Apply(const Vector &x, Vector &y, real_t scale, bool add) const
{
    if (halo) { halo->Mult(x, ghost_x); }
    // Specialize the eight-node 3D Q1 kernels for elasticity and Poisson.
    if (vdim == 3 && nodes_per_element == 8) { ApplyElements<3, 8>(x, y, scale, add); }
    else if (vdim == 1 && nodes_per_element == 8) { ApplyElements<1, 8>(x, y, scale, add); }
    else if (vdim == 3) { ApplyElements<3, 0>(x, y, scale, add); }
    else if (vdim == 2) { ApplyElements<2, 0>(x, y, scale, add); }
    else { ApplyElements<1, 0>(x, y, scale, add); }
    if (halo) { halo->AddMultTranspose(ghost_y, y); }
}

void FirstCoarseOperator::AssembleDiagonal(Vector &diagonal) const
{
    const int nd = nodes_per_element;
    const int components = vdim;
    const int n = nd*components;
    const int *offsets = node_to_element_dofs.ReadI();
    const int *incident = node_to_element_dofs.ReadJ();
    const int *ids = element_blocks.Read();
    const auto *matrices = blocks.Read();
    const int owned_dofs = height;
    diagonal.SetSize(height);
    auto *output = diagonal.Write();
    auto *outgoing = ghost_y.Write();
    mfem::forall(node_to_element_dofs.Size()*components, [=] MFEM_HOST_DEVICE (int dof)
    {
        const int node = dof/components, component = dof%components;
        real_t sum = 0.0;
        for (int k = offsets[node]; k < offsets[node+1]; ++k)
        {
            const int i = incident[k];
            const int j = i%nd + component*nd;
            sum += matrices[ids[i/nd]*n*n + (n+1)*j];
        }
        if (dof < owned_dofs) { output[dof] = sum; }
        else { outgoing[dof-owned_dofs] = sum; }
    });
    if (halo) { halo->AddMultTranspose(ghost_y, diagonal); }
}
