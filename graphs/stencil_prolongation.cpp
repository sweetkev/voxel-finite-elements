#include "exchange.hpp"
#include "stencil_prolongation.hpp"
#include "general/forall.hpp"
#include "general/scan.hpp"
#include <map>

namespace
{
// Preserve the device row offsets. Only the last offset determines J and data sizes.
void AllocateEntries(SparseMatrix &csr)
{
    const int nnz = csr.HostReadI()[csr.Height()];
    csr.GetMemoryJ().Delete();
    csr.GetMemoryData().Delete();
    csr.GetMemoryJ().New(nnz);
    csr.GetMemoryData().New(nnz);
}
}

StencilProlongation::StencilProlongation(const VoxelGraph &coarse, const VoxelGraph &fine,
    int nd, int vdim, const DenseTensor &interpolation, const vector<int> &representatives,
    const unordered_map<int,int> &remote_offsets, const vector<HYPRE_BigInt> &remote_columns,
    bool build_halo)
    : Operator(fine.TrueSize(), coarse.TrueSize()), comm(fine.GetComm()), components(vdim),
      global_rows(fine.GlobalTrueSize()), global_cols(coarse.GlobalTrueSize()),
      bases(representatives.size()), stencils(representatives.size()),
      columns(coarse.Size()*nd + remote_columns.size())
{
    int ranks;
    MPI_Comm_size(comm, &ranks);
    const int plen = HYPRE_AssumedPartitionCheck() ? 2 : ranks+1;
    row_partition.SetSize(plen);
    col_partition.SetSize(plen);
    std::copy_n(fine.TruePartition(), plen, row_partition.GetData());
    std::copy_n(coarse.TruePartition(), plen, col_partition.GetData());
    const int local_size = coarse.Size()*nd;
    // Nonnegative entries index an owned column; negative entries encode a ghost.
    const auto first = coarse.FirstTrueDof();
    std::map<HYPRE_BigInt,int> ghost_nodes;
    for (int i = 0; i < columns.Size(); ++i)
    {
        const auto global = i < local_size ? coarse.GlobalTrueDof(i) : remote_columns[i-local_size];
        if (global >= first && global < first+coarse.TrueSize()) { columns[i] = global-first; }
        else { columns[i] = -1 - ghost_nodes.emplace(global, ghost_nodes.size()).first->second; }
    }
    colmap.SetSize(ghost_nodes.size()*vdim);
    Array<int> sorted(ghost_nodes.size());
    int offset = 0;
    for (const auto &[global,index] : ghost_nodes)
    {
        sorted[index] = offset;
        for (int c = 0; c < vdim; ++c) { colmap[offset++] = global+c; }
    }
    for (int &col : columns) { if (col < 0) { col = -1 - sorted[-1-col]; } }

    const int first_parent = coarse.GlobalElementNumber(0);
    for (int r = 0; r < bases.Size(); ++r)
    {
        const int dof = representatives[r], e = dof/nd;
        const int parent = fine.GetFineToCoarseElementMap()[e];
        bases[r] = parent >= first_parent && parent < first_parent+coarse.Size()
                 ? (parent-first_parent)*nd : local_size+remote_offsets.at(parent);
        stencils[r] = ChildIndex(fine.GetElementCell(e))*nd + dof%nd;
    }

    // Only the reference child positions have different weights. Store their
    // scalar rows once, omitting zero entries (including higher-order zeros).
    Array<real_t> values;
    offsets.Append(0);
    for (int child = 0; child < interpolation.SizeK(); ++child)
    {
        const auto &P = interpolation(child);
        for (int i = 0; i < nd; ++i)
        {
            for (int j = 0; j < nd; ++j)
            {
                if (P(i,j) == 0.0) { continue; }
                entries.Append(j);
                values.Append(P(i,j));
            }
            offsets.Append(entries.Size());
        }
    }
    weights.SetSize(values.Size());
    std::copy_n(values.GetData(), values.Size(), weights.HostWrite());
    if (build_halo)
    {
        halo = BuildGhostGather(coarse.GetComm(), coarse.GlobalTrueSize(), coarse.TruePartition(),
                                colmap.GetData(), colmap.Size());
        ghosts.SetSize(colmap.Size());
        ghosts.UseDevice(true);
    }
}

void StencilProlongation::Mult(const Vector &x, Vector &y) const
{
    if (halo) { halo->Mult(x, ghosts); }
    const int vd = components;
    const int *base = bases.Read(), *stencil = stencils.Read(), *col = columns.Read();
    const int *I = offsets.Read(), *J = entries.Read();
    const real_t *w = weights.Read(), *in = x.Read(), *remote = ghosts.Read();
    real_t *out = y.Write();
    mfem::forall(height, [=] MFEM_HOST_DEVICE(int row)
    {
        const int node = row/vd, c = row%vd, s = stencil[node];
        real_t sum = 0.0;
        for (int k = I[s]; k < I[s+1]; ++k)
        {
            const int j = col[base[node]+J[k]];
            sum += w[k]*(j >= 0 ? in[j+c] : remote[-1-j+c]);
        }
        out[row] = sum;
    });
}

void StencilProlongation::Transpose(const Vector &x, Vector &y, bool absolute) const
{
    y.UseDevice(true);
    y = 0.0;
    ghosts = 0.0;
    const int vd = components;
    const int *base = bases.Read(), *stencil = stencils.Read(), *col = columns.Read();
    const int *I = offsets.Read(), *J = entries.Read();
    const real_t *w = weights.Read(), *in = x.Read();
    real_t *out = y.ReadWrite(), *remote = ghosts.ReadWrite();
    mfem::forall(height, [=] MFEM_HOST_DEVICE(int row)
    {
        const int node = row/vd, c = row%vd, s = stencil[node];
        const real_t value = in[row];
        for (int k = I[s]; k < I[s+1]; ++k)
        {
            const int j = col[base[node]+J[k]];
            real_t *dest = j >= 0 ? out+(j+c) : remote+(-1-j+c);
            AtomicAdd(*dest, (absolute ? fabs(w[k]) : w[k])*value);
        }
    });
    if (halo) { halo->AddMultTranspose(ghosts, y); }
}

unique_ptr<HypreParMatrix> StencilProlongation::Assemble(const Array<int> *fine_ess,
                                                        const Array<int> *coarse_ess) const
{
    const int rows = height, vdim = components;
    Vector fine_mask, coarse_mask;
    const real_t *fine_bc = nullptr, *coarse_bc = nullptr, *remote_bc = nullptr;
    if (fine_ess)
    {
        fine_mask.SetSize(rows);
        fine_mask.UseDevice(true);
        fine_mask = 0.0;
        fine_mask.SetSubVector(*fine_ess, 1.0);
        fine_bc = fine_mask.Read();
    }
    if (coarse_ess)
    {
        coarse_mask.SetSize(width);
        coarse_mask.UseDevice(true);
        coarse_mask = 0.0;
        coarse_mask.SetSubVector(*coarse_ess, 1.0);
        coarse_bc = coarse_mask.Read();
        if (halo)
        {
            halo->Mult(coarse_mask, ghosts);
            remote_bc = ghosts.Read();
        }
    }

    auto diag = make_unique<SparseMatrix>(rows, width, 0);
    auto offd = make_unique<SparseMatrix>(rows, colmap.Size(), 0);
    auto D = diag->WriteI(), O = offd->WriteI();
    const auto base = bases.Read(), stencil = stencils.Read(), cols = columns.Read();
    const auto I = offsets.Read(), J = entries.Read();
    const auto w = weights.Read();
    mfem::forall(rows+1, [=] MFEM_HOST_DEVICE(int row)
    {
        int local = 0, remote = 0;
        if (row > 0)
        {
            const int s = (row-1)/vdim;
            for (int k = I[stencil[s]]; k < I[stencil[s]+1]; ++k)
            {
                if (cols[base[s]+J[k]] >= 0) { ++local; }
                else { ++remote; }
            }
        }
        D[row] = local;
        O[row] = remote;
    });
    InclusiveScan(true, D, D, rows+1);
    InclusiveScan(true, O, O, rows+1);
    AllocateEntries(*diag);
    AllocateEntries(*offd);
    const int *di = diag->ReadI(), *oi = offd->ReadI();
    int *dj = diag->WriteJ(), *oj = offd->WriteJ();
    real_t *dv = diag->WriteData(), *ov = offd->WriteData();
    mfem::forall(rows, [=] MFEM_HOST_DEVICE(int row)
    {
        int d = di[row], o = oi[row];
        const int s = row/vdim, c = row%vdim;
        for (int k = I[stencil[s]]; k < I[stencil[s]+1]; ++k)
        {
            const int col = cols[base[s]+J[k]];
            const bool remote = col < 0;
            const int j = (remote ? -1-col : col)+c;
            const auto bc = remote ? remote_bc : coarse_bc;
            const bool constrained = (fine_bc && fine_bc[row]) || (bc && bc[j]);
            const real_t weight = constrained ? 0.0 : w[k];
            if (remote) { oj[o] = j; ov[o++] = weight; }
            else { dj[d] = j; dv[d++] = weight; }
        }
    });

    HYPRE_BigInt *map = nullptr;
    Array<HYPRE_BigInt> map_copy(colmap);
    map_copy.StealData(&map);
    auto matrix = make_unique<HypreParMatrix>(comm, global_rows,
        global_cols, const_cast<HYPRE_BigInt*>(row_partition.GetData()),
        const_cast<HYPRE_BigInt*>(col_partition.GetData()), diag.release(), offd.release(), map, true);
    matrix->SetOwnerFlags(matrix->OwnsDiag(), matrix->OwnsOffd(), 1);
    matrix->CopyRowStarts();
    matrix->CopyColStarts();
    return matrix;
}
