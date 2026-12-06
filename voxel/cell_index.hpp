#pragma once

#include <array>
#include <functional>

struct CellIndex
{
   std::array<int,3> ijk{};   // k == 0 for 2D cells
   CellIndex() = default;
   CellIndex(int i, int j, int k = 0) : ijk({i, j, k}) { }
   int &operator[](int i) { return ijk[i]; }
   int operator[](int i) const { return ijk[i]; }
   bool operator==(const CellIndex &other) const { return ijk == other.ijk; }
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
inline int CornerBits(int corner) { return corner ^ ((corner & 2) >> 1); }
