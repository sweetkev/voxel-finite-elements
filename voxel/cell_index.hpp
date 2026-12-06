#pragma once

#include "config/config.hpp"
#include <array>
#include <functional>

struct CellIndex
{
   std::array<int,3> ijk{};   // k == 0 for 2D cells
   MFEM_HOST_DEVICE CellIndex() = default;
   MFEM_HOST_DEVICE explicit CellIndex(const std::array<int,3> &x) : ijk(x) { }
   MFEM_HOST_DEVICE CellIndex(int i, int j, int k = 0) : ijk({i, j, k}) { }
   MFEM_HOST_DEVICE int &operator[](int i) { return ijk[i]; }
   MFEM_HOST_DEVICE int operator[](int i) const { return ijk[i]; }
   MFEM_HOST_DEVICE bool operator==(const CellIndex &other) const { return ijk[0] == other[0] && ijk[1] == other[1] && ijk[2] == other[2]; }
   bool operator!=(const CellIndex &other) const { return ijk != other.ijk; }
};

template<> struct std::hash<CellIndex>
{
    std::size_t operator()(const CellIndex &c) const noexcept
    {
        std::size_t h = 0;
        for (int x : c.ijk) {
            h ^= std::hash<int>{}(x) + 0x9e3779b9 + (h << 6) + (h >> 2);
        }
        return h;
    }
};

// Corner numbering of MFEM squares and cubes.
MFEM_HOST_DEVICE inline int CornerBits(int corner) { return corner ^ ((corner & 2) >> 1); }

MFEM_HOST_DEVICE inline CellIndex ParentCell(const std::array<int,3> &x)
{
    CellIndex p;
    for (int d = 0; d < 3; ++d) { p[d] = x[d]/2 - (x[d]%2 < 0); }
    return p;
}
