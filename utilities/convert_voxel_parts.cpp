#include "partition.hpp"
#include <fstream>

using namespace mfem;
using namespace std;

int main(int argc, char **argv)
{
    Mpi::Init();
    string input, output;
    OptionsParser args(argc, argv);
    args.AddOption(&input, "-m", "--mesh", "Partitioned MFEM mesh prefix.", true);
    args.AddOption(&output, "-o", "--output", "Binary voxel partition prefix.", true);
    args.ParseCheck();
    MFEM_VERIFY(input != output, "Use a distinct binary output prefix");
    const int rank = Mpi::WorldRank();
    ifstream in(MakeParFilename(input+".", rank));
    MFEM_VERIFY(in, "Cannot read MFEM mesh partition for rank " << rank);
    ParMesh mesh(MPI_COMM_WORLD, in, false);
    auto part = VoxelPartition::FromMesh(mesh, MPI_COMM_WORLD);
    part.Write(output, rank, Mpi::WorldSize(), VoxelPartition::NewFileSet(MPI_COMM_WORLD));
}
