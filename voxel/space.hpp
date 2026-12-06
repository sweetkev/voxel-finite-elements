#pragma once

#include "partition.hpp"
#include <memory>

// Local vectors contain one tuple per locally present vertex. True vectors
// contain one tuple per owned vertex. Components are interleaved in both.
class VoxelSpace
{
public:
    VoxelSpace(MPI_Comm comm, VoxelPartition partition, int components);
    explicit VoxelSpace(const mfem::ParFiniteElementSpace &fes);
    const VoxelPartition &Partition() const { return part; }
    MPI_Comm Comm() const { return comm; }
    int Components() const { return vdim; }
    int Nodes() const { return multiplicity.Size(); }
    int LocalSize() const { return Nodes()*vdim; }
    int TrueSize() const { return owned*vdim; }
    HYPRE_BigInt GlobalSize() const { return true_offsets.back(); }
    const HYPRE_BigInt *TruePartition() const;
    const mfem::Array<int> &CellNodes() const { return corners; }
    HYPRE_BigInt GlobalDof(int corner) const { return global.empty() ? HYPRE_BigInt(corners[corner])*vdim : global[corners[corner]]; }
    const mfem::Operator *Prolongation() const { return prolongation.get(); }
    const mfem::Operator *Restriction() const { return restriction.get(); }
    const mfem::Array<unsigned char> &Multiplicity() const { return multiplicity; }
    void EssentialDofs(mfem::Array<int> &dofs, int attribute = 0) const;
    void BuildAdjacency(mfem::Table &local, mfem::Table &remote) const;
    int Levels() const;

private:
    void Build(const mfem::ParFiniteElementSpace *fes);
    MPI_Comm comm;
    VoxelPartition part;
    int vdim, rank, owned;
    mfem::Array<int> corners;
    mfem::Array<unsigned char> multiplicity;
    std::vector<unsigned char> star;
    std::vector<HYPRE_BigInt> global, true_offsets;
    std::vector<std::pair<int,int>> remote_incident; // local node, global element
    std::unique_ptr<mfem::Operator> prolongation, restriction;
};

// Constant domain load in local numbering. FormLinearSystem applies P transpose.
void AssembleVoxelLoad(const VoxelSpace &space, const mfem::Vector &force, mfem::Vector &load);
