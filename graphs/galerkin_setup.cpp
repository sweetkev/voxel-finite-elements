#include "galerkin_setup.hpp"
#include "general/forall.hpp"
#include <limits>

namespace
{
// Project each distinct (block, child position) once. P and the element
// matrices are column-major; the two kernels compute K P and Pᵀ (K P).
DenseTensor ProjectBlocks(const DenseTensor &blocks, const DenseTensor &prolongation,
                          const Array<int> &block_ids, const Array<int> &positions)
{
    const int n = blocks.SizeI();
    DenseTensor tmp(n, n, block_ids.Size()), projected(n, n, block_ids.Size());
    const int *ids = block_ids.Read(), *child = positions.Read();
    const real_t *K = blocks.Read(), *P = prolongation.Read();
    real_t *work = tmp.Write(), *out = projected.Write();
    mfem::forall(tmp.TotalSize(), [=] MFEM_HOST_DEVICE(int i)
    {
        const int row = i%n, col = (i/n)%n, b = i/(n*n);
        const real_t *k = K + ids[b]*n*n + row;
        const real_t *p = P + (child[b]*n+col)*n;
        real_t sum = 0;
        for (int j = 0; j < n; ++j) { sum += k[j*n]*p[j]; }
        work[i] = sum;
    });
    mfem::forall(projected.TotalSize(), [=] MFEM_HOST_DEVICE(int i)
    {
        const int row = i%n, col = (i/n)%n, b = i/(n*n);
        const real_t *p = P + (child[b]*n+row)*n;
        const real_t *w = work + (b*n+col)*n;
        real_t sum = 0;
        for (int j = 0; j < n; ++j) { sum += p[j]*w[j]; }
        out[i] = sum;
    });
    return projected;
}

void SumBlocks(const Table &rows, const DenseTensor &source, DenseTensor &dest, bool add)
{
    const int stride = source.SizeI()*source.SizeJ();
    const int *I = rows.ReadI(), *J = rows.ReadJ();
    const real_t *blocks = source.Read();
    real_t *out = add ? dest.ReadWrite() : dest.Write();
    mfem::forall(dest.TotalSize(), [=] MFEM_HOST_DEVICE(int i)
    {
        const int e = i/stride;
        real_t sum = add ? out[i] : 0.0;
        for (int j = I[e]; j < I[e+1]; ++j) { sum += blocks[J[j]*stride + i%stride]; }
        out[i] = sum;
    });
}

Table Incidence(int nrows, const Array<int> &parents, const Array<int> *block_ids = nullptr)
{
    Table table;
    table.MakeI(nrows);
    for (int e : parents) { table.AddAColumnInRow(e); }
    table.MakeJ();
    for (int i = 0; i < parents.Size(); ++i)
    {
        table.AddConnection(parents[i], block_ids ? (*block_ids)[i] : i);
    }
    table.ShiftUpI();
    return table;
}

// MPI uses host buffers on this cluster. Stage only the already reduced
// off-rank blocks; owned blocks remain on the device.
void ExchangeBlocks(MPI_Comm comm, const vector<int> &send_sizes, const vector<int> &recv_sizes,
                    const DenseTensor &send, DenseTensor &recv)
{
    const int nranks = send_sizes.size(), stride = send.SizeI()*send.SizeJ();
    vector<int> sc(nranks), rc(nranks), sd(nranks+1), rd(nranks+1);
    for (int r = 0; r < nranks; ++r)
    {
        sc[r] = send_sizes[r]*stride;
        rc[r] = recv_sizes[r]*stride;
        sd[r+1] = sd[r] + sc[r];
        rd[r+1] = rd[r] + rc[r];
    }
    MPI_Alltoallv(send.HostRead(), sc.data(), sd.data(), MPITypeMap<real_t>::mpi_type,
                  recv.HostWrite(), rc.data(), rd.data(), MPITypeMap<real_t>::mpi_type, comm);
}
}

DenseTensor CoarsenElementBlocks(const VoxelGraph &coarse, const VoxelGraph &fine,
                                 const DenseTensor &fine_blocks, const Array<int> *ids,
                                 const DenseTensor &prolongation)
{
    const int n = prolongation.SizeI(), ne = fine.Size();
    int nranks;
    MPI_Comm_size(coarse.GetComm(), &nranks);
    const auto &parents = fine.GetFineToCoarseElementMap();
    const int first = coarse.GlobalElementNumber(0);
    vector<vector<int>> send_ids(nranks);
    unordered_map<int, int> remote;
    Array<int> local_parent, local_block, remote_parent, remote_block;
    Array<int> projected_id, position;
    Array<int> lookup(ids ? fine_blocks.SizeK()*prolongation.SizeK() : 0);
    lookup = -1;
    for (int e = 0; e < ne; ++e)
    {
        const int child = ChildIndex(fine.GetElementCell(e));
        int block = e;
        if (ids)
        {
            const int mask = (*ids)[e];
            int &index = lookup[mask*prolongation.SizeK()+child];
            if (index < 0)
            {
                index = projected_id.Size();
                projected_id.Append(mask);
                position.Append(child);
            }
            block = index;
        }
        else
        {
            projected_id.Append(e);
            position.Append(child);
        }

        const int parent = parents[e];
        if (parent >= first && parent < first+coarse.Size())
        {
            local_parent.Append(parent-first);
            local_block.Append(block);
        }
        else
        {
            if (remote.emplace(parent, 0).second) { send_ids[coarse.ElementRank(parent)].push_back(parent); }
            remote_parent.Append(parent);
            remote_block.Append(block);
        }
    }
    vector<int> sc(nranks), rc;
    int offset = 0;
    for (int r = 0; r < nranks; ++r)
    {
        sc[r] = send_ids[r].size();
        for (int p : send_ids[r]) { remote.at(p) = offset++; }
    }
    for (int &p : remote_parent) { p = remote.at(p); }

    auto projected = ProjectBlocks(fine_blocks, prolongation, projected_id, position);
    DenseTensor owned(n,n,coarse.Size());
    SumBlocks(Incidence(coarse.Size(), local_parent, &local_block), projected, owned, false);
    if (nranks > 1)
    {
        const auto recv_ids = Exchange(coarse.GetComm(), send_ids, rc);
        DenseTensor send(n,n,offset), recv(n,n,recv_ids.size());
        SumBlocks(Incidence(offset, remote_parent, &remote_block), projected, send, false);
        ExchangeBlocks(coarse.GetComm(), sc, rc, send, recv);
        if (!recv_ids.empty())
        {
            Array<int> received(recv_ids.size());
            for (int i = 0; i < received.Size(); ++i) { received[i] = recv_ids[i]-first; }
            SumBlocks(Incidence(coarse.Size(), received), recv, owned, true);
        }
    }
    return owned;
}

unique_ptr<HypreParMatrix> AssembleBlockMatrix(const VoxelGraph &graph, const DenseTensor &blocks,
                                               const Array<int> *ids)
{
    const int n = blocks.SizeI();
    MFEM_VERIFY(static_cast<long long>(graph.Size())*n*n <= std::numeric_limits<int>::max(),
                "Broken CSR exceeds the supported local index range.");
    const int rows = graph.Size()*n;
    SparseMatrix csr(rows, rows, n);
    auto J = csr.WriteJ();
    auto data = csr.WriteData();
    const auto indices = ids ? ids->Read() : nullptr;
    const bool uniform = blocks.SizeK() == 1;
    const auto K = blocks.Read();
    mfem::forall(rows*n, [=] MFEM_HOST_DEVICE(int i)
    {
        const int row = i/n, col = i%n, e = row/n;
        J[i] = e*n+col;
        data[i] = K[(indices ? indices[e] : (uniform ? 0 : e))*n*n + col*n + row%n];
    });
    auto lambda = graph.MakeBrokenToTrueDofMatrix();
    HypreParMatrix broken(graph.GetComm(), lambda->GetGlobalNumRows(), lambda->RowPart(), &csr);
    unique_ptr<HypreParMatrix> matrix(RAP(&broken, lambda.get()));
    matrix->CopyRowStarts();
    matrix->CopyColStarts();
    return matrix;
}
