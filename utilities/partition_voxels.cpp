#include "partition.hpp"
#include <climits>
#include <fstream>
#include <numeric>
#include <sstream>

using namespace std;
using namespace mfem;

namespace
{
string Trim(const string &s)
{
    const auto a = s.find_first_not_of(" \t\r");
    return a == string::npos ? "" : s.substr(a, s.find_last_not_of(" \t\r")-a+1);
}

vector<double> Numbers(string s, int n)
{
    for (char &c : s) { if (c == '(' || c == ')' || c == ',') { c = ' '; } }
    istringstream in(s);
    vector<double> result(n);
    for (double &v : result) { MFEM_VERIFY(in >> v && isfinite(v), "Invalid NRRD geometry"); }
    string extra;
    MFEM_VERIFY(!(in >> extra), "Unexpected NRRD geometry values");
    return result;
}

// Read the occupied lattice directly; no intermediate hex mesh or dense
// vertex table. NRRD direction vectors are physical steps between samples.
VoxelPartition ReadNrrd(const string &path)
{
    ifstream header(path, ios::binary), detached;
    string line;
    getline(header,line);
    MFEM_VERIFY(line.rfind("NRRD000",0) == 0, "Invalid NRRD header");
    map<string,string> fields;
    while (getline(header,line))
    {
        line = Trim(line);
        if (line.empty()) { break; }
        if (line[0] == '#') { continue; }
        auto pos = line.find(':');
        MFEM_VERIFY(pos != string::npos, "Invalid NRRD field");
        fields[Trim(line.substr(0,pos))] = Trim(line.substr(pos+1));
    }
    VoxelPartition p;
    istringstream(fields["dimension"]) >> p.dim;
    MFEM_VERIFY(p.dim == 2 || p.dim == 3, "Expected a scalar 2D/3D NRRD");
    MFEM_VERIFY(fields["encoding"] == "raw", "Expected raw NRRD encoding");
    const map<string,int> widths = {
        {"uchar",1},{"unsigned char",1},{"uint8",1},{"uint8_t",1},{"char",1},{"signed char",1},
        {"int8",1},{"int8_t",1},{"ushort",2},{"unsigned short",2},{"uint16",2},{"uint16_t",2},
        {"short",2},{"int16",2},{"int16_t",2},{"uint",4},{"unsigned int",4},{"uint32",4},
        {"uint32_t",4},{"int",4},{"int32",4},{"int32_t",4}
    };
    auto type = widths.find(fields["type"]);
    MFEM_VERIFY(type != widths.end(), "Expected an integer occupancy NRRD");
    for (const char *field : {"byte skip","line skip"})
    { MFEM_VERIFY(!fields.count(field) || fields[field] == "0", "Unsupported NRRD " << field); }
    const auto sizes = Numbers(fields["sizes"],p.dim);
    CellIndex dims(1,1,1);
    uint64_t total = 1;
    for (int d = 0; d < p.dim; ++d)
    {
        MFEM_VERIFY(sizes[d] >= 1 && sizes[d] < INT_MAX && floor(sizes[d]) == sizes[d],
                    "Invalid NRRD sizes");
        dims[d] = sizes[d];
        MFEM_VERIFY(total <= UINT64_MAX/dims[d], "NRRD size overflow");
        total *= dims[d];
    }
    vector<double> spacing(p.dim,1);
    if (fields.count("space directions"))
    {
        const auto directions = Numbers(fields["space directions"],p.dim*p.dim);
        for (int d = 0; d < p.dim; ++d)
        {
            spacing[d] = directions[d*p.dim+d];
            for (int j = 0; j < p.dim; ++j)
            { MFEM_VERIFY(j == d || directions[d*p.dim+j] == 0, "Expected axis-aligned voxels"); }
        }
    }
    else if (fields.count("spacings")) { spacing = Numbers(fields["spacings"],p.dim); }
    p.h = spacing[0];
    for (double step : spacing)
    { MFEM_VERIFY(p.h > 0 && abs(step-p.h) <= 1e-10*p.h, "Expected positive isotropic spacing"); }
    if (fields.count("space origin"))
    {
        const auto origin = Numbers(fields["space origin"],p.dim);
        for (int d = 0; d < p.dim; ++d) { p.origin[d] = origin[d]-p.h/2; }
    }
    // Use the same physical lattice anchor as the MFEM converter, including
    // for translated images. Changing this index shift changes coarse parents.
    CellIndex first_cell;
    for (int d = 0; d < p.dim; ++d)
    {
        const double shift = floor(p.origin[d]/p.h + 0.5);
        MFEM_VERIFY(shift > INT_MIN+1 && shift+dims[d] < INT_MAX-1, "NRRD lattice out of range");
        first_cell[d] = int(shift);
        p.origin[d] -= shift*p.h;
    }
    istream *in = &header;
    if (fields.count("data file"))
    {
        string data = fields["data file"];
        MFEM_VERIFY(!data.empty(), "Missing NRRD data filename");
        if (data.front() != '/') { data = path.substr(0,path.find_last_of('/')+1)+data; }
        detached.open(data,ios::binary);
        MFEM_VERIFY(detached, "Cannot open " << data);
        in = &detached;
    }
    const int width = type->second;
    vector<char> buffer(65536*width);
    for (uint64_t first = 0; first < total;)
    {
        const int n = min<uint64_t>(65536,total-first);
        MFEM_VERIFY(in->read(buffer.data(),n*width), "Truncated NRRD data");
        for (int i = 0; i < n; ++i)
        {
            if (all_of(buffer.data()+i*width,buffer.data()+(i+1)*width,[](char b){ return b == 0; }))
            { continue; }
            const auto index = first+i, row = index/dims[0];
            p.cells.emplace_back(first_cell[0]+int(index%dims[0]),
                                 first_cell[1]+int(row%dims[1]),
                                 first_cell[2]+int(row/dims[1]));
        }
        first += n;
    }
    return p;
}

// Recursive coordinate bisection balances occupied cells, even in sparse images.
void Bisect(const vector<CellIndex> &cells, vector<int>::iterator begin, vector<int>::iterator end,
            int dim, int first, int parts, vector<int> &owner)
{
    if (parts == 1)
    {
        for (auto it = begin; it != end; ++it) { owner[*it] = first; }
        return;
    }
    CellIndex lo = cells[*begin], hi = lo;
    for (auto it = begin; it != end; ++it)
    {
        for (int d = 0; d < dim; ++d)
        { lo[d] = min(lo[d],cells[*it][d]); hi[d] = max(hi[d],cells[*it][d]); }
    }
    int axis = 0;
    for (int d = 1; d < dim; ++d)
    { if (int64_t(hi[d])-lo[d] > int64_t(hi[axis])-lo[axis]) { axis = d; } }
    int left = parts/2;
    auto middle = begin+(end-begin)*left/parts;
    nth_element(begin,middle,end,[&](int a, int b)
    {
        for (int j = 0; j < dim; ++j)
        {
            const int d = (axis+j)%dim;
            if (cells[a][d] != cells[b][d]) { return cells[a][d] < cells[b][d]; }
        }
        return a < b;
    });
    Bisect(cells,begin,middle,dim,first,left,owner);
    Bisect(cells,middle,end,dim,first+left,parts-left,owner);
}
}

int main(int argc, char **argv)
{
    Mpi::Init();
    string input, output;
    int nranks = 1;
    OptionsParser args(argc,argv);
    args.AddOption(&input,"-m","--mesh","Serial MFEM mesh or raw .nrrd/.nhdr image.",true);
    args.AddOption(&output,"-o","--output","Output partition prefix.",true);
    args.AddOption(&nranks,"-np","--num-parts","Number of partitions.");
    args.ParseCheck();
    MFEM_VERIFY(Mpi::WorldSize() == 1, "Run this preprocessor as one process");
    const auto ext = input.substr(input.find_last_of('.')+1);
    VoxelPartition p;
    if (ext == "nrrd" || ext == "nhdr") { p = ReadNrrd(input); }
    else { Mesh mesh(input,1,1); p = VoxelPartition::FromMesh(mesh,MPI_COMM_SELF); }
    MFEM_VERIFY(nranks > 0 && size_t(nranks) <= p.cells.size() && p.cells.size() <= INT_MAX,
                "Expected at least one occupied cell per output partition");
    vector<int> order(p.cells.size()), owner(order.size());
    iota(order.begin(),order.end(),0);
    Bisect(p.cells,order.begin(),order.end(),p.dim,0,nranks,owner);
    vector<VoxelPartition> parts(nranks);
    for (auto &out : parts) { out.dim = p.dim; out.h = p.h; out.origin = p.origin; }
    for (int e = 0; e < int(p.cells.size()); ++e)
    {
        auto &out = parts[owner[e]];
        order[e] = out.cells.size();
        out.cells.push_back(p.cells[e]);
    }
    for (auto f : p.faces)
    {
        auto &out = parts[owner[f.element]];
        f.element = order[f.element];
        out.faces.push_back(f);
    }
    const auto file_set = VoxelPartition::NewFileSet(MPI_COMM_SELF);
    for (int r = 0; r < nranks; ++r) { parts[r].Write(output,r,nranks,file_set); }
}
