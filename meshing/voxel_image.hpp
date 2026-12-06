#pragma once

#include "ppm.hpp"
#include "mfem.hpp"
#include <iostream>
#include <array>
#include <memory>
#include <unordered_map>
#include <tuple>

using namespace mfem;
using namespace std;

#include "cell_index.hpp"

// Returns the grid cell containing each element of the mesh, computed from the
// element's vertex coordinates. The grid cell (i,j,k) is the element whose 
// lower left corner is nearest to h*(i,j,k).
vector<CellIndex> ComputeElementCells(const Mesh &mesh, real_t h);

class VoxelImage 
{
public:

    // Create mesh structure from image file.
    VoxelImage(string file_);
    // Create structure for graph operations from mesh file.
    VoxelImage(const Mesh &mesh_);

    // Returns the mesh read from the image file, or a copy of the input mesh.
    Mesh MakeMesh();

    // Returns the side length of elements.
    real_t GetCellSize() const
    {
        return h;
    }

private:
    string file;
    unique_ptr<Mesh> input_mesh; // Set only when constructed from a mesh

    real_t h = 0.0; // Set by the constructor or MakeMesh()

    string GetFileType();
    Mesh ReadPgm();
    Mesh ReadNrrd();
};