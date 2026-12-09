# voxel-finite-elements
C++ code for computing finite element solutions from a voxel image domain

The default, `--problem poisson`, solves scalar diffusion with unit mass.
Use `--problem elasticity` for 2D or 3D isotropic linear elasticity with
Lamé parameters λ = 3846 and μ = 5769. The elasticity mode uses the voxel
miniapp's unit vector mass term and a body force of −235 in the last coordinate
direction. Both modes support the driver's Dirichlet and Neumann options.

Use `graph_solver --coarsening graph` (the default) to keep connected
components separate, or `--coarsening naive` to create one element for each
occupied parent voxel and connect all touching parents. Both methods build
the hierarchy in parallel.

Select the coarse operator independently with `--coarse-operator galerkin`
(the default) or `--coarse-operator rediscretized`. Galerkin assembly sums
the contributions of occupied children. Rediscretization integrates the
driver's stiffness and mass terms over the entire coarse element, including
any volume filled by coarsening.

For an MFEM mesh already split into `mesh.000000`, `mesh.000001`, etc., use
one MPI rank per part and pass the common prefix:

```sh
mpirun -np 4 ./graph_solver -m mesh --coarsening naive --coarse-operator rediscretized
```

## Partitioned Q1 voxel input

Run `make` from the repository root to build `graph_solver` and the utilities.
The commands below run from that directory. Each binary partition contains the cells owned by one MPI rank.
The MPI size at solve time must match the number of partitions.

Convert an existing set of MFEM partitions once, preserving the element order
and partition assignment. Supply distinct input and output prefixes.

```sh
srun -n 64 ./utilities/convert_voxel_parts -m /data/Bone72kVoxel64/level_0.mesh -o /data/bone.q1
srun -n 64 ./graph_solver -m /data/bone.q1 -n -p e
```

To preprocess a serial MFEM mesh or occupancy image, run one process and specify
the number of output parts. Recursive coordinate bisection balances occupied
cells and keeps nearby cells together. The input and partitioning workspace must
fit in host memory on the preprocessing node.

```sh
./utilities/partition_voxels -m voxel_data/bone_72k.mesh -np 4 -o /data/bone4.q1
./utilities/partition_voxels -m voxel_data/cube.nhdr -np 4 -o /data/cube4.q1
srun -N 1 -n 4 --gpus-per-task=1 ./graph_solver -m /data/cube4.q1 -d cuda
```

The image reader accepts attached raw NRRD (`.nrrd`) and detached raw NRRD
(`.nhdr`) with 8-, 16-, or 32-bit integer samples. Every nonzero sample is
occupied. `space directions` or `spacings` specify the physical voxel width.
The grid must have positive, uniform spacing and axis-aligned square or cubic
cells. A supplied `space origin` locates the center of the first sample. With
no origin, the first lower corner is zero. Detached data paths are relative to
the header.

The solver detects the input format from the header of rank zero's partition.
Both formats use `VoxelSpace` for Q1. The binary path builds connectivity, shared-node ownership,
and physical boundaries directly from integer cell indices. It runs without
constructing an MFEM mesh or FE space. Coincident fine vertices share a node,
including at edge-only and corner-only contacts. The MFEM front end also
supports higher orders through the native FE space.

MFEM input uses native MFEM fast assembly for the right-hand side. Binary input
uses the constant voxel load. The default Dirichlet condition covers
the entire physical boundary, including cavities. Use `--boundary-attribute N`
to constrain just label `N`. Converters preserve MFEM boundary labels. Exterior
faces of an occupancy image have label 1.

### Binary layout

Version 1 uses little-endian integers and IEEE binary64. Files are named
`prefix.000000`, `prefix.000001`, and so on. Each file contains, consecutively,

- Eight magic bytes `VOXELQ1\0`, followed by four 32-bit integers for version,
  dimension, rank, and partition count.
- An unsigned 64-bit conversion identifier shared by all parts.
- The cell width and three lattice origin coordinates as four binary64 values.
  The lower corner of cell `k` is `origin + h*k`.
- Two unsigned 64-bit counts giving the number of cells and the number of
  explicitly labelled faces.
- Three signed 32-bit indices per owned cell, with zero z in 2D.
- Three signed 32-bit integers per face record giving the local cell index,
  side (`2*axis + upper`), and positive boundary attribute. Attribute 1 is
  implicit on exposed faces.

The distributed regression test compares the two constructors to assembled
MFEM matrices, loads, essential DOFs, and fine graphs in 2D and 3D. Run it
with a temporary output prefix for its partition files.

```sh
make build/voxel_space_test
work=$(mktemp -d)
srun -n 4 ./build/voxel_space_test "$work/check" cpu
```

## Solver backend

Select the MFEM backend with `-d cpu` (the default), `-d omp` in an
OpenMP build, or `-d cuda`. The boundary-condition flags are `-dbc` for
Dirichlet and `-n` for Neumann. All three backends use the same kernels for
voxel setup, fine operator application, diagonal and load assembly, and graph
multigrid. When an MFEM space supplies a nodal gather map, the fine operator
uses it directly. Other restrictions use MFEM's gather and transpose.

For Q1 voxel spaces, lattice occupancy identifies vertices and builds the
element-to-vertex map. The first graph coarsening uses child occupancy masks
to find neighboring parents directly when the partition fits a compact box.
Sparse partitions can use tiled vertex indexing and general graph coarsening.
The general coarsener finds connected components in each parent cell, builds
their adjacency, and identifies shared local DOFs. MPI exchanges for partition
interfaces and distributed numbering use host buffers. Single-rank runs skip
the ownership directory. Naive coarsening uses full-parent occupancy at every
level, with sorted coordinates for sparse rank-local boxes. Each parent belongs
to the lowest rank contributing a child.

The first Galerkin level stores one element matrix per occupied-child pattern
and one table index per graph component. Deeper Galerkin levels project one
dense block per element. Each rank sums contributions to a remote parent
before sending the block to its owner. Chebyshev applies the element blocks
directly on every intermediate Galerkin level. Rediscretization uses the same
operator with one full-voxel matrix shared by every element at that level. The
coarsest level assembles a HYPRE matrix for BoomerAMG. The finest transfer uses compact interpolation
stencils for both problems and shares them across displacement components in
elasticity.

For a four-part mesh on a Slurm GPU node, bind one visible GPU per rank:

```sh
srun -N 1 -n 4 --gpus-per-task=1 ./graph_solver -m mesh -p e -n -d cuda
```

The graph solver uses degree-2 diagonally scaled Chebyshev smoothing on every
noncoarsest level and BoomerAMG on the assembled coarsest grid. Select the
polynomial with `--chebyshev-kind first` (default) or `--chebyshev-kind fourth`.
For each level's power-method estimate ρ of the largest eigenvalue of the
Jacobi-scaled operator, the first-kind interval is [0.3ρ, 1.2ρ] and the
fourth-kind interval is [0, 1.2ρ]. Each run reports setup and solve timings
and recomputes the final relative residual. For timing comparisons across Chebyshev kinds,
`--true-rtol 1e-10` stops CG at a recomputed relative Euclidean residual.

For traction or mixed elasticity, `--graph-cycle amli2` and `--graph-cycle amli3`
apply fixed polynomial coarse corrections in the existing Galerkin graph
hierarchy. They use the same fine operator, interpolation and Chebyshev smoothers
as the default V-cycle. Both work with ordinary CG. The quadratic cycle uses
two coarse Richardson steps with weight 1.7. The cubic variant uses weights
(3, 1, 3) on alternating levels, starting at the finest. The last transfer
always applies the coarse solver once. The automatic AMLI hierarchy stops at the
first coarse grid with at most 25,000 global DOFs, or at the usual depth limit.
The default V-cycle (`--graph-cycle v`) uses the full hierarchy. An explicit
`-nl N` sets the depth for any cycle.

`--coarse-solver amg` uses BoomerAMG (default). `--coarse-solver direct`
factors the coarse matrix on the MPI ranks that own coarse rows.
`--coarse-solver direct-root` gathers the matrix on rank zero and uses a
serial direct solver there. Each solve gathers the right-hand side and
scatters the solution through host MPI buffers. With a V-cycle, both direct
solvers work with graph or naive coarsening and Galerkin or rediscretized
operators, provided the hierarchy has an assembled coarse level.

On CUDA, both options use cuDSS (`MFEM_USE_CUDSS=YES`). Distributed cuDSS
also requires its MPI communication layer and a CUDA-aware MPI installation.
On CPU, distributed solves use MUMPS (`MFEM_USE_MUMPS=YES`). Root-rank and
one-rank solves use UMFPACK (`MFEM_USE_SUITESPARSE=YES`) if enabled, or
MUMPS on a single rank. The voxel build inherits these settings from MFEM.

```sh
make graph_solver
srun -N1 -n4 --gpus=4 --gpu-bind=single:1 ./graph_solver \
  -m /path/to/bone.q1 -d cuda -p e -ba 1 -gc amli3 -cs direct -tr 1e-8
```

The [four-GPU benchmark data](solvers/graph_cycle_benchmarks.csv) give the true
residual, iteration count, setup and solve times, elapsed input-through-solve
time, maximum rank RSS and maximum device memory sampled at 100 ms. Each row is
a single run on four L40S GPUs. The historical Cholesky measurements used the
rank-zero implementation, labelled `direct-root` in the data. The L31 slab retains voxel layers
`1562 <= z < 1811`, partitions at z = 1626, 1685 and 1748, and clamps the
lower cut faces (label 99) for the mixed run. The alternative Bone37M load uses
cell-constant components proportional to sin(qᵢ + 2qᵢ₊₁) cos(qᵢ₊₂), with cyclic
indices and each cell-center coordinate scaled to [0, 2π] across the mesh.
