#include "partition.hpp"
#include <climits>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <random>
#include <unordered_set>
#include <cstdio>

using namespace mfem;
using namespace std;

namespace
{
constexpr char voxel_magic[] = "VOXELQ1"; // The file signature includes the terminating NUL.

template <typename T> void Put(ostream &out, const T &v)
{
    out.write(reinterpret_cast<const char*>(&v), sizeof(v));
}
template <typename T> T Get(istream &in)
{
    T v{};
    MFEM_VERIFY(in.read(reinterpret_cast<char*>(&v), sizeof(v)), "Truncated voxel file");
    return v;
}

void CheckLayout()
{
    const uint32_t one = 1;
    static_assert(sizeof(int) == 4 && sizeof(double) == 8 &&
                  sizeof(CellIndex) == 12 && sizeof(VoxelFace) == 12);
    MFEM_VERIFY(*reinterpret_cast<const uint8_t*>(&one) == 1, "Little-endian host required");
}
}

uint64_t VoxelPartition::NewFileSet(MPI_Comm comm)
{
    int rank;
    MPI_Comm_rank(comm, &rank);
    uint64_t id = 0;
    if (!rank)
    {
        random_device entropy;
        id = (uint64_t(entropy()) << 32) | entropy();
    }
    MPI_Bcast(&id, 1, MPI_UINT64_T, 0, comm);
    return id;
}

void VoxelPartition::Write(const string &prefix, int rank, int nranks, uint64_t file_set) const
{
    CheckLayout();
    const string name = MakeParFilename(prefix + ".", rank);
    const string temporary = name+".tmp."+to_string(file_set);
    ofstream out(temporary, ios::binary);
    MFEM_VERIFY(out, "Cannot create " << name);
    out.write(voxel_magic, sizeof(voxel_magic));
    for (int n : {1, dim, rank, nranks}) { Put(out, n); }
    Put(out, file_set);
    Put(out, h);
    for (double x : origin) { Put(out, x); }
    Put(out, uint64_t(cells.size()));
    Put(out, uint64_t(faces.size()));
    out.write(reinterpret_cast<const char*>(cells.data()), cells.size()*sizeof(CellIndex));
    out.write(reinterpret_cast<const char*>(faces.data()), faces.size()*sizeof(VoxelFace));
    out.close();
    if (!out || std::rename(temporary.c_str(),name.c_str()) != 0)
    {
        std::remove(temporary.c_str());
        MFEM_ABORT("Failed publishing " << name);
    }
}

bool VoxelPartition::IsBinary(const string &prefix, MPI_Comm comm)
{
    int rank;
    MPI_Comm_rank(comm, &rank);
    bool binary = false;
    if (rank == 0)
    {
        const string name = MakeParFilename(prefix + ".", 0);
        ifstream in(name, ios::binary);
        char header[sizeof(voxel_magic)];
        MFEM_VERIFY(in.read(header, sizeof(header)), "Cannot read mesh partition header in " << name);
        binary = memcmp(header, voxel_magic, sizeof(header)) == 0;
    }
    MPI_Bcast(&binary, 1, MPI_C_BOOL, 0, comm);
    return binary;
}

VoxelPartition VoxelPartition::Read(const string &prefix, MPI_Comm comm)
{
    CheckLayout();
    int rank, nranks;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nranks);
    const string name = MakeParFilename(prefix + ".", rank);
    ifstream in(name, ios::binary);
    MFEM_VERIFY(in, "Cannot open " << name);
    char magic[sizeof(voxel_magic)];
    in.read(magic, sizeof(magic));
    MFEM_VERIFY(in && memcmp(magic, voxel_magic, sizeof(magic)) == 0 && Get<int>(in) == 1,
                "Invalid voxel partition header in " << name);
    VoxelPartition part;
    part.dim = Get<int>(in);
    const int file_rank = Get<int>(in), file_size = Get<int>(in);
    MFEM_VERIFY((part.dim == 2 || part.dim == 3) && file_rank == rank && file_size == nranks,
                "Partition dimension, rank, or MPI size mismatch in " << name);
    const uint64_t file_set = Get<uint64_t>(in);
    uint64_t common_set = file_set;
    MPI_Bcast(&common_set, 1, MPI_UINT64_T, 0, comm);
    MFEM_VERIFY(file_set == common_set, "Partitions come from different conversions");
    part.h = Get<double>(in);
    for (auto &x : part.origin) { x = Get<double>(in); }
    double metadata[] = {double(part.dim), part.h, part.origin[0], part.origin[1], part.origin[2]};
    double common[5];
    copy_n(metadata, 5, common);
    MPI_Bcast(common, 5, MPI_DOUBLE, 0, comm);
    MFEM_VERIFY(equal(metadata, metadata+5, common) && all_of(metadata, metadata+5, [](double x){ return isfinite(x); }) && part.h > 0,
                "Inconsistent voxel partition geometry");
    const auto ne = Get<uint64_t>(in), nf = Get<uint64_t>(in);
    MFEM_VERIFY(ne <= uint64_t(INT_MAX >> part.dim) && nf <= ne*2*part.dim,
                "Invalid voxel partition size");
    const auto start = in.tellg();
    in.seekg(0, ios::end);
    MFEM_VERIFY(in.tellg()-start == streamoff(ne*sizeof(CellIndex) + nf*sizeof(VoxelFace)),
                "Voxel file length mismatch in " << name);
    in.seekg(start);
    part.cells.resize(ne);
    part.faces.resize(nf);
    in.read(reinterpret_cast<char*>(part.cells.data()), ne*sizeof(CellIndex));
    in.read(reinterpret_cast<char*>(part.faces.data()), nf*sizeof(VoxelFace));
    MFEM_VERIFY(in, "Failed reading " << name);
    for (const auto &c : part.cells)
    {
        MFEM_VERIFY((part.dim == 3 || c[2] == 0) &&
                    all_of(c.ijk.begin(), c.ijk.end(), [](int x){ return x > INT_MIN+1 && x < INT_MAX-1; }),
                    "Invalid voxel coordinates");
    }
    for (const auto &f : part.faces)
    {
        MFEM_VERIFY(f.element >= 0 && uint64_t(f.element) < ne && f.side >= 0 &&
                    f.side < 2*part.dim && f.attribute > 0, "Invalid voxel face label");
    }
    return part;
}

VoxelPartition VoxelPartition::FromMesh(const Mesh &mesh, MPI_Comm comm, Array<int> *corners)
{
    VoxelPartition part;
    part.dim = mesh.Dimension();
    const int dim = part.dim, ne = mesh.GetNE(), nc = 1 << dim;
    MFEM_VERIFY((dim == 2 || dim == 3) && mesh.SpaceDimension() == dim && mesh.Conforming() &&
                (!mesh.GetNodes() || mesh.GetNodes()->FESpace()->GetMaxElementOrder() <= 1),
                "Expected affine square or cube elements");
    double lower[3] = {INFINITY, INFINITY, INFINITY};
    for (int i = 0; i < mesh.GetNV(); ++i)
    {
        for (int d = 0; d < dim; ++d) { lower[d] = min(lower[d], double(mesh.GetVertex(i)[d])); }
    }
    MPI_Allreduce(MPI_IN_PLACE, lower, dim, MPI_DOUBLE, MPI_MIN, comm);
    double h = INFINITY;
    if (ne)
    {
        Array<int> verts;
        mesh.GetElementVertices(0, verts);
        double lo = INFINITY, hi = -INFINITY;
        for (int v : verts)
        {
            lo = min(lo, double(mesh.GetVertex(v)[0]));
            hi = max(hi, double(mesh.GetVertex(v)[0]));
        }
        h = hi-lo;
    }
    MPI_Allreduce(MPI_IN_PLACE, &h, 1, MPI_DOUBLE, MPI_MIN, comm);
    MFEM_VERIFY(isfinite(h) && h > 0, "Empty mesh or invalid voxel width");
    part.h = h;
    for (int d = 0; d < dim; ++d) { part.origin[d] = lower[d] - h*floor(lower[d]/h + 0.5); }
    vector<CellIndex> vertices(mesh.GetNV());
    for (int v = 0; v < mesh.GetNV(); ++v)
    {
        for (int d = 0; d < dim; ++d)
        {
            const double x = (mesh.GetVertex(v)[d] - part.origin[d])/h;
            MFEM_VERIFY(isfinite(x) && abs(x-round(x)) <= 1e-4 && abs(x) < INT_MAX-2,
                        "Vertex does not belong to a uniform voxel lattice");
            vertices[v][d] = int(round(x));
        }
    }
    part.cells.resize(ne);
    if (corners)
    {
        MFEM_VERIFY(ne <= INT_MAX/nc, "Too many local Q1 element corners");
        corners->SetSize(ne*nc);
    }
    Array<int> verts;
    for (int e = 0; e < ne; ++e)
    {
        mesh.GetElementVertices(e, verts);
        MFEM_VERIFY(verts.Size() == nc, "Expected quadrilaterals or hexahedra");
        auto &lo = part.cells[e];
        lo = vertices[verts[0]];
        for (int v : verts)
        {
            for (int d = 0; d < dim; ++d) { lo[d] = min(lo[d], vertices[v][d]); }
        }
        unsigned mask = 0;
        for (int v : verts)
        {
            int bits = 0;
            for (int d = 0; d < dim; ++d)
            {
                const int offset = vertices[v][d] - lo[d];
                MFEM_VERIFY(offset == 0 || offset == 1, "Non-unit lattice cell");
                bits |= offset << d;
            }
            mask |= 1u << bits;
            if (corners) { (*corners)[e*nc + CornerBits(bits)] = v; }
        }
        MFEM_VERIFY(mask == (1u << nc)-1, "Invalid voxel corners");
    }
    // MFEM can explicitly tag an interior face (also across partitions).
    // Only exterior attribute 1 is implicit in the binary representation.
    unordered_set<int> interfaces;
    if (auto parallel = dynamic_cast<const ParMesh*>(&mesh))
    {
        for (int s = 0; s < parallel->GetNSharedFaces(); ++s)
        { interfaces.insert(parallel->GetSharedFace(s)); }
    }
    for (int b = 0; b < mesh.GetNBE(); ++b)
    {
        const int attribute = mesh.GetBdrAttribute(b);
        const int face = mesh.GetBdrElementFaceIndex(b);
        if (attribute == 1 && !mesh.FaceIsInterior(face) && !interfaces.count(face)) { continue; }
        int e, info;
        mesh.GetBdrElementAdjacentElement(b, e, info);
        mesh.GetBdrElementVertices(b, verts);
        for (int d = 0; d < dim; ++d)
        {
            const int x = vertices[verts[0]][d];
            if (all_of(verts.begin(), verts.end(), [&](int v){ return vertices[v][d] == x; }))
            {
                part.faces.push_back({e, 2*d + x-part.cells[e][d], attribute});
                break;
            }
        }
    }
    return part;
}
