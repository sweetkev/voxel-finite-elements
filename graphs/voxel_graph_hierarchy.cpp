#include "voxel_graph_hierarchy.hpp"
#include "mfem.hpp"
#include "voxel_graph.hpp"
#include "voxel_graph_operator.hpp"

namespace
{
// Keep the multigrid vectors in the original partition. Omitting zero-length
// partitions preserves every global column number and every local row index.
class CoarseSmoother : public Solver
{
    const bool coarsest;
    const int vdim;
    MPI_Comm active = MPI_COMM_NULL;
    unique_ptr<HypreParMatrix> active_matrix;
    unique_ptr<Solver> smoother;

    void Clear()
    {
        smoother.reset();
        active_matrix.reset();
        if (active != MPI_COMM_NULL) { MPI_Comm_free(&active); }
    }

public:
    CoarseSmoother(HypreParMatrix &A, bool coarsest_, int vdim_)
        : coarsest(coarsest_), vdim(vdim_)
    {
        SetOperator(A);
    }
    ~CoarseSmoother() override { Clear(); }

    void SetOperator(const Operator &op) override
    {
        Clear();
        const auto &A = dynamic_cast<const HypreParMatrix &>(op);
        height = A.Height();
        width = A.Width();
        MPI_Comm comm = A.GetComm();
        int any_empty = height == 0;
        MPI_Allreduce(MPI_IN_PLACE, &any_empty, 1, MPI_INT, MPI_LOR, comm);
        if (any_empty)
        {
            int rank, nranks;
            MPI_Comm_rank(comm, &rank);
            MPI_Comm_size(comm, &nranks);
            MPI_Comm_split(comm, height ? 0 : MPI_UNDEFINED, rank, &active);
            if (!height) { return; }

            auto *part = A.GetRowStarts();
            Array<HYPRE_BigInt> compact;
            if (!HYPRE_AssumedPartitionCheck())
            {
                compact.Append(part[0]);
                for (int r = 0; r < nranks; ++r)
                {
                    if (part[r + 1] > part[r]) { compact.Append(part[r + 1]); }
                }
                part = compact.GetData();
            }
            SparseMatrix diag, offd;
            HYPRE_BigInt *columns;
            A.GetDiag(diag);
            A.GetOffd(offd, columns);
            const auto n = A.GetGlobalNumRows();
            active_matrix = make_unique<HypreParMatrix>(active, n, n, part, part,
                                                        &diag, &offd, columns);
            active_matrix->CopyRowStarts();
            active_matrix->CopyColStarts();
        }

        auto &matrix = active_matrix ? *active_matrix : A;
        if (coarsest)
        {
            auto amg = make_unique<HypreBoomerAMG>(matrix);
            if (vdim > 1) { amg->SetSystemsOptions(vdim, /*order_bynodes=*/false); }
            amg->SetPrintLevel(0);
            smoother = std::move(amg);
        }
        else
        {
            auto gs = make_unique<HypreSmoother>(matrix, HypreSmoother::l1GS);
            gs->SetOperatorSymmetry(true);
            smoother = std::move(gs);
        }
    }

    void Mult(const Vector &x, Vector &y) const override
    {
        if (smoother)
        {
            smoother->iterative_mode = iterative_mode;
            smoother->Mult(x, y);
        }
    }

    void MultTranspose(const Vector &x, Vector &y) const override
    {
        if (smoother)
        {
            smoother->iterative_mode = iterative_mode;
            smoother->MultTranspose(x, y);
        }
    }
};
}

unique_ptr<Solver> VoxelGraphHierarchy::CreateCoarseSmoother(int level)
{
    return make_unique<CoarseSmoother>(GetCoarseMatrix(level), level == 0, reference_fes.GetVDim());
}

// Zeros the rows of P for the fine essential true dofs and the columns for the
// coarse essential true dofs. Collective, because EliminateCols is.
void EliminateProlongationEssentialDofs(HypreParMatrix &P,
                                        const Array<int> &coarse_ess_true_dofs,
                                        const Array<int> &fine_ess_true_dofs)
{
    P.EliminateRows(fine_ess_true_dofs);
    delete P.EliminateCols(coarse_ess_true_dofs);
}

VoxelGraphHierarchy::VoxelGraphHierarchy(unique_ptr<VoxelGraph> fine_graph,
                    Array<int> &fine_ess_dofs,
                    int nlevels,
                    const CellOwnership &ownership,
                    FiniteElementSpace &reference_fes_,
                    const DenseMatrix &element_matrix, Operator &fine_A_, bool timings,
                    Coarsening coarsening, CoarseOperator operator_method)
                    : fine_A(fine_A_),
                      reference_fes(reference_fes_)
{
    CreateLocalProlongation(reference_fes.GetMesh()->Dimension());

    ess_true_dofs.resize(nlevels);
    prolongations.resize(nlevels - 1);
    coarse_matrices.resize(nlevels - 1);
    ess_true_dofs.back() = fine_ess_dofs;
    auto fine_operator = make_unique<VoxelGraphOperator>(
        reference_fes, *fine_graph, element_matrix);

    vector<double> times(timings ? 3 * (nlevels - 1) : 0);
    for (int i = nlevels - 2; i >= 0; --i)
    {
        const double start = timings ? MPI_Wtime() : 0.0;
        auto coarse_graph = make_unique<VoxelGraph>(coarsening == Coarsening::Naive
            ? fine_graph->CoarsenNaive(ownership, i) : fine_graph->CoarsenGraph(ownership, i));
        const double graph_end = timings ? MPI_Wtime() : 0.0;
        prolongations[i] = CreateProlongation(*coarse_graph, *fine_graph,
                                              ess_true_dofs[i], ess_true_dofs[i + 1]);
        EliminateProlongationEssentialDofs(*prolongations[i], ess_true_dofs[i],
                                           ess_true_dofs[i + 1]);
        const double transfer_end = timings ? MPI_Wtime() : 0.0;
        auto coarse_operator = make_unique<VoxelGraphOperator>(
            reference_fes, *coarse_graph, *fine_operator, local_prolongation, operator_method);
        coarse_matrices[i] = coarse_operator->TakeParMatrix();
        coarse_matrices[i]->EliminateBC(ess_true_dofs[i], Operator::DIAG_ONE);
        fine_operator = std::move(coarse_operator);
        fine_graph = std::move(coarse_graph);
        if (timings)
        {
            times[3*i] = graph_end - start;
            times[3*i + 1] = transfer_end - graph_end;
            times[3*i + 2] = MPI_Wtime() - transfer_end;
        }
    }
    if (timings && !times.empty())
    {
        vector<double> maxima(times.size());
        MPI_Comm comm = fine_graph->GetComm();
        MPI_Reduce(times.data(), maxima.data(), times.size(), MPI_DOUBLE, MPI_MAX, 0, comm);
        int rank;
        MPI_Comm_rank(comm, &rank);
        if (rank == 0)
        {
            cout << "Level  Graph (s)  Prolongation (s)  Coarse operator (s) [max over ranks]\n";
            for (int i = nlevels - 2; i >= 0; --i)
            {
                cout << i << "  " << maxima[3*i] << "  " << maxima[3*i + 1]
                     << "  " << maxima[3*i + 2] << '\n';
            }
        }
    }
}

void VoxelGraphHierarchy::CreateLocalProlongation(int dim)
{
    Mesh element;
    Geometry::Type geom;
    if (dim == 2)
    {
        element = Mesh::MakeCartesian2D(1, 1, Element::QUADRILATERAL);
    }
    else if (dim == 3)
    {
        element = Mesh::MakeCartesian3D(1, 1, 1, Element::HEXAHEDRON);
    }
    else
    {
        MFEM_ABORT("Unsupported dimension.");
    }
    geom = element.GetTypicalElementGeometry();

    element.UniformRefinement();

    // Create local prolongation by refining a single element.
    const CoarseFineTransformations &rtrans = element.GetRefinementTransforms();
    const DenseTensor &pmats = rtrans.point_matrices[geom];
    const int nmat = pmats.SizeK();

    const FiniteElement *fe = reference_fes.GetFE(0);
    const int ldof = fe->GetDof();

    IsoparametricTransformation isotr;
    isotr.SetIdentityTransformation(geom);

    const int vdim = reference_fes.GetVDim();
    local_prolongation.SetSize(ldof * vdim, ldof * vdim, nmat);
    local_prolongation = 0.0;
    DenseMatrix scalar_block(ldof);

    for (int i = 0; i < nmat; i++)
    {
        isotr.SetPointMat(pmats(i));
        fe->GetLocalInterpolation(isotr, scalar_block);
        auto &block = local_prolongation(i);
        for (int c = 0; c < vdim; ++c)
        {
            block.SetSubMatrix(c * ldof, c * ldof, scalar_block);
        }
    }
}

unique_ptr<HypreParMatrix> VoxelGraphHierarchy::CreateProlongation(
    const VoxelGraph &coarse_graph, const VoxelGraph &fine_graph,
    Array<int> &coarse_ess_true_dofs, const Array<int> &fine_ess_true_dofs)
{
    const auto &parents = fine_graph.GetFineToCoarseElementMap();
    const int ndof = reference_fes.GetFE(0)->GetDof();
    const int vdim = reference_fes.GetVDim();
    const int nrows = fine_graph.TrueSize();
    const auto first = fine_graph.FirstTrueDof();

    // Traces of the child interpolation agree on shared nodes. Use one
    // incident element for all components of an owned scalar node.
    vector<int> representative(nrows / vdim, -1);
    for (int i = 0; i < fine_graph.Size() * ndof; ++i)
    {
        const auto row = fine_graph.GlobalTrueDof(i) - first;
        if (row >= 0 && row < nrows) { representative[row / vdim] = i; }
    }

    // Fetch the coarse true columns of each remote parent needed by this rank.
    MPI_Comm comm = fine_graph.GetComm();
    int nranks;
    MPI_Comm_size(comm, &nranks);
    const int first_parent = coarse_graph.GlobalElementNumber(0);
    auto local_parent = [&](int parent)
    {
        return parent >= first_parent && parent < first_parent + coarse_graph.Size();
    };
    vector<vector<int>> requests(nranks);
    unordered_map<int, int> remote_offset;
    for (int i : representative)
    {
        MFEM_VERIFY(i >= 0, "Owned true dof has no incident element.");
        const int parent = parents[i / ndof];
        if (!local_parent(parent) && remote_offset.emplace(parent, 0).second)
        {
            requests[coarse_graph.ElementRank(parent)].push_back(parent);
        }
    }
    vector<int> counts;
    const auto requested = Exchange(comm, requests, counts);
    vector<vector<HYPRE_BigInt>> replies(nranks);
    int pos = 0, offset = 0;
    for (int rank = 0; rank < nranks; ++rank)
    {
        for (int parent : requests[rank])
        {
            remote_offset.at(parent) = offset;
            offset += ndof;
        }
        for (int k = 0; k < counts[rank]; ++k)
        {
            const int base = (requested[pos++] - first_parent) * ndof;
            for (int j = 0; j < ndof; ++j)
            {
                replies[rank].push_back(coarse_graph.GlobalTrueDof(base + j));
            }
        }
    }
    const auto remote_columns = Exchange(comm, replies, counts);

    Array<int> I(nrows + 1);
    Array<HYPRE_BigInt> J;
    Array<real_t> values;
    I[0] = 0;
    int row = 0;
    for (int i : representative)
    {
        const int e = i / ndof, ldof = i % ndof;
        const int parent = parents[e];
        const bool local = local_parent(parent);
        const int base = local ? (parent - first_parent) * ndof : remote_offset.at(parent);
        const auto &block = local_prolongation(ChildIndex(fine_graph.GetElementCell(e)));
        // Each component uses the same scalar interpolation stencil.
        for (int c = 0; c < vdim; ++c)
        {
            for (int j = 0; j < ndof; ++j)
            {
                const real_t weight = block(ldof, j);
                if (weight == 0.0) { continue; }
                const auto column = local ? coarse_graph.GlobalTrueDof(base + j)
                                          : remote_columns[base + j];
                J.Append(column + c);
                values.Append(weight);
            }
            I[++row] = J.Size();
        }
    }
    auto P = make_unique<HypreParMatrix>(comm, nrows, fine_graph.GlobalTrueSize(),
        coarse_graph.GlobalTrueSize(), I.GetData(), J.GetData(), values.GetData(),
        fine_graph.TruePartition(), coarse_graph.TruePartition());

    // Identify the coarse essential true dofs: a coarse true dof is essential
    // if it has a nonzero contribution to any fine essential true dof.
    Vector fine_ess_marker(P->Height());
    fine_ess_marker = 0.0;
    for (int ess_dof : fine_ess_true_dofs) { fine_ess_marker[ess_dof] = 1.0; }
    Vector coarse_ess_weight(P->Width());
    P->AbsMultTranspose(fine_ess_marker, coarse_ess_weight);
    coarse_ess_true_dofs.DeleteAll();
    for (int i = 0; i < coarse_ess_weight.Size(); ++i)
    {
        if (coarse_ess_weight[i] > 1e-12) { coarse_ess_true_dofs.Append(i); }
    }

    return P;
}

Mesh CreateReferenceMesh(int dim)
{
    if (dim == 2)
    {
        return Mesh::MakeCartesian2D(3, 3, Element::QUADRILATERAL, false,
                                     1.0, 1.0, false);
    }
    else if (dim == 3)
    {
        return Mesh::MakeCartesian3D(3, 3, 3, Element::HEXAHEDRON,
                                     1.0, 1.0, 1.0, false);
    }
    else
    {
        MFEM_ABORT("Unsupported dimension.");
    }
}
