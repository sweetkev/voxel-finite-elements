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
mpirun -np 4 ./graph_solver --partitioned-mesh mesh --coarsening naive --coarse-operator rediscretized
```

Select the MFEM backend with `-d cpu` (the default) or `-d cuda` in
`graph_solver`. The short boundary-condition flags are `-dbc` for Dirichlet
and `-n` for Neumann. CUDA runs the fine voxel operator, diagonal, and load
assembly on the GPU. The fine H1 operator gathers local DOFs, applies the
element matrix, and sums directly into the output vector. The finest elasticity
prolongation and its transpose share scalar interpolation stencils across all
displacement components and exchange only the required ghost values. CUDA
also builds coarse graph adjacency and the remaining prolongation matrices.
Component discovery, distributed numbering, and ownership exchanges use the host.

On the first Galerkin level below the finest, CUDA stores one element matrix
per occupied-child pattern and one table index per graph component. Chebyshev
uses this table directly. Gauss–Seidel and the bottom solver also require an
assembled matrix. To build the next level, the GPU projects each distinct
pattern at each child position once. Deeper levels project dense element
blocks on the GPU. Each rank sums contributions to a remote parent before
staging its block on the host for MPI. HYPRE assembles the resulting true-DOF
operators using its configured backend.

For a four-part mesh on a Slurm GPU node, bind one visible GPU per rank:

```sh
srun -N 1 -n 4 --gpus-per-task=1 ./graph_solver -pm mesh -p e -n -d cuda -t
```

The graph solver uses degree-2 diagonally scaled Chebyshev smoothing on every
noncoarsest level and BoomerAMG on the assembled bottom grid. Select the
polynomial with `--chebyshev-kind first` (default) or `--chebyshev-kind fourth`.
For each level's power-method estimate ρ of the largest eigenvalue of the
Jacobi-scaled operator, the first-kind interval is [0.3ρ, 1.2ρ] and the
fourth-kind interval is [0, 1.2ρ]. To use ℓ₁
Gauss–Seidel on just the level immediately below the finest, pass
`--first-coarse-smoother l1gs`. For timing comparisons across smoothers,
`--true-rtol 1e-10` stops CG at a recomputed relative Euclidean residual.
