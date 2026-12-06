#pragma once

#include "cell_index.hpp"
#include "mfem.hpp"
#include <vector>
#include <cstdint>

struct VoxelFace
{
    int element, side, attribute; // side = 2*axis + upper
};

struct VoxelPartition
{
    int dim = 0;
    double h = 0;
    std::array<double,3> origin{};
    std::vector<CellIndex> cells;
    std::vector<VoxelFace> faces; // sparse overrides of default boundary attribute 1

    static VoxelPartition FromMesh(const mfem::Mesh &mesh, MPI_Comm comm,
                                   mfem::Array<int> *corners = nullptr);
    // Collectively detect binary voxel input from the header of rank zero's partition.
    static bool IsBinary(const std::string &prefix, MPI_Comm comm);
    static VoxelPartition Read(const std::string &prefix, MPI_Comm comm);
    // Generate once per conversion. Readers can detect a mix of old and new shards.
    static uint64_t NewFileSet(MPI_Comm comm);
    void Write(const std::string &prefix, int rank, int nranks, uint64_t file_set) const;
};
