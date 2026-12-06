#include "cell_ownership.hpp"
#include <algorithm>
#include <cstdint>
#include <unordered_set>

namespace
{
int DirectoryRank(int level, const CellIndex &cell, int nranks)
{
    std::uint32_t hash = level;
    for (int coord : cell.ijk)
    {
        hash = (hash ^ static_cast<std::uint32_t>(coord)) * 16777619u;
    }
    return (hash ^ (hash >> 16)) % nranks;
}
}

CellIndex AncestorCell(const CellIndex &cell, int current_level, int coarse_level)
{
    // Each coarsening halves the cell index, so the ancestor is
    // floor(i / 2^(current_level - coarse_level)) componentwise. C++ integer
    // division truncates toward zero, so negative indices are rounded down
    // explicitly.
    const int64_t div = int64_t(1) << (current_level - coarse_level);
    CellIndex ancestor;
    for (int d = 0; d < 3; ++d)
    {
        const int64_t i = cell[d];
        ancestor[d] = (i >= 0) ? i / div : -((-i + div - 1) / div);
    }
    return ancestor;
}

int ChildIndex(const CellIndex &cell)
{
    // Lexicographic child position (x fastest) to refinement ordering. The
    // first 4 entries are the quad ordering; all 8 are the hex ordering.
    const CellIndex parent = AncestorCell(cell, 1, 0);
    const int dx = cell[0] - 2 * parent[0];
    const int dy = cell[1] - 2 * parent[1];
    const int dz = cell[2] - 2 * parent[2];
    return CornerBits(dx + 2*dy + 4*dz);
}

CellOwnership::CellOwnership(MPI_Comm comm_, const vector<CellIndex> &fine_cells,
                             int nlevels_)
    : comm(comm_), nlevels(nlevels_)
{
    int nranks;
    MPI_Comm_size(comm, &nranks);

    const int fine_level = nlevels - 1;
    // One coarse level per coarsening: 0, ..., fine_level - 1
    const int ncoarsenings = fine_level;
    if (nranks == 1 || ncoarsenings <= 0) { return; }
    owner.resize(ncoarsenings);

    // 1. Send each distinct (level, ancestor cell) to its directory rank.
    // Sends vectors [level, i, j, k]
    vector<vector<int>> requests(nranks);
    {
        vector<unordered_set<CellIndex>> seen(ncoarsenings);
        for (const CellIndex &fine_cell : fine_cells)
        {
            // First coarse level to the coarsest.
            for (int level = ncoarsenings - 1; level >= 0; --level)
            {
                const CellIndex cell = AncestorCell(fine_cell, fine_level, level);
                // If this ancestor was already seen, so were all coarser ones.
                if (!seen[level].insert(cell).second) { break; }
                vector<int> &buf = requests[DirectoryRank(level, cell, nranks)];
                buf.insert(buf.end(), {level, cell[0], cell[1], cell[2]});
            }
        }
    }
    vector<int> request_counts;
    const vector<int> recv_requests = Exchange(comm, requests, request_counts);

    // Requests are grouped by source rank. The first contributor owns the cell.
    vector<unordered_map<CellIndex, int>> directory(ncoarsenings);
    vector<vector<int>> replies(nranks);
    int pos = 0;
    for (int src = 0; src < nranks; ++src)
    {
        const int end = pos + request_counts[src];
        for (; pos < end; pos += 4)
        {
            const int level = recv_requests[pos];
            const CellIndex cell(recv_requests[pos + 1], recv_requests[pos + 2],
                                 recv_requests[pos + 3]);
            auto entry = directory[level].emplace(cell, src);
            replies[src].push_back(entry.first->second);
        }
    }
    directory.clear();

    vector<int> reply_counts;
    const vector<int> owners = Exchange(comm, replies, reply_counts);
    pos = 0;
    for (const auto &request : requests)
    {
        for (size_t j = 0; j < request.size(); j += 4)
        {
            const CellIndex cell(request[j + 1], request[j + 2], request[j + 3]);
            owner[request[j]].emplace(cell, owners[pos++]);
        }
    }
}

void CellOwnership::LookupElementNumbers(int level, const vector<CellIndex> &owned,
                                         int first, unordered_map<CellIndex, int> &numbers) const
{
    int nranks;
    MPI_Comm_size(comm, &nranks);
    if (nranks == 1)
    {
        for (int e = 0; e < int(owned.size()); ++e) { numbers[owned[e]] = first + e; }
        return;
    }
    vector<vector<int>> publish(nranks), queries(nranks);
    for (int e = 0; e < (int)owned.size(); ++e)
    {
        const auto &cell = owned[e];
        numbers[cell] = first + e;
        auto &buf = publish[DirectoryRank(level, cell, nranks)];
        buf.insert(buf.end(), {cell[0], cell[1], cell[2], first + e});
    }

    for (const auto &[cell, id] : numbers)
    {
        if (id >= 0) { continue; }
        auto &buf = queries[DirectoryRank(level, cell, nranks)];
        buf.insert(buf.end(), cell.ijk.begin(), cell.ijk.end());
    }
    vector<int> counts;
    const auto records = Exchange(comm, publish, counts);
    unordered_map<CellIndex, int> directory;
    for (size_t i = 0; i < records.size(); i += 4)
    {
        directory.emplace(CellIndex(records[i], records[i+1], records[i+2]), records[i+3]);
    }
    const auto requests = Exchange(comm, queries, counts);
    vector<vector<int>> replies(nranks);
    for (int r = 0, i = 0; r < nranks; ++r)
    {
        for (int end = i + counts[r]; i < end; i += 3)
        {
            auto it = directory.find(CellIndex(requests[i], requests[i+1], requests[i+2]));
            replies[r].push_back(it == directory.end() ? -1 : it->second);
        }
    }
    const auto ids = Exchange(comm, replies, counts);
    size_t pos = 0;
    for (const auto &buf : queries)
    {
        for (size_t i = 0; i < buf.size(); i += 3)
        {
            numbers.at(CellIndex(buf[i], buf[i+1], buf[i+2])) = ids[pos++];
        }
    }
}
