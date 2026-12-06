#pragma once

#include "partition.hpp"

using CellCoordinates = std::array<int,3>;
inline mfem::Array<CellCoordinates> PackCells(const std::vector<CellIndex> &cells)
{
    mfem::Array<CellCoordinates> packed(cells.size());
    for (int i = 0; i < packed.Size(); ++i) { packed[i] = cells[i].ijk; }
    return packed;
}

// Integer coordinates on a rank-local dense box. Size zero selects the sparse
// path when the extent or workspace would be disproportionate to the input.
struct VoxelLattice
{
    CellIndex lo, extent;
    int size = 0;

    VoxelLattice(const int bounds[6], size_t cells);
    MFEM_HOST_DEVICE int Index(const CellIndex &x) const
    {
        return x[0]-lo[0] + extent[0]*((x[1]-lo[1]) + extent[1]*(x[2]-lo[2]));
    }
    MFEM_HOST_DEVICE CellIndex Position(int i) const
    {
        return {lo[0] + i%extent[0], lo[1] + (i/extent[0])%extent[1],
                lo[2] + i/(extent[0]*extent[1])};
    }
};

// Inclusive compact numbering of nonempty slots; empty slots carry the
// previous number. Returns the total without transferring the entire scan.
int NumberOccupied(const mfem::Array<int> &masks, mfem::Array<int> &numbers);

MFEM_HOST_DEVICE inline int SetMaskBits(int &mask, int bits)
{
#ifdef MFEM_DEVICE_COMPILE
    return atomicOr(&mask,bits);
#else
    int old = mask;
    mask |= bits;
    return old;
#endif
}
