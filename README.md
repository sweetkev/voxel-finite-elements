# voxel-finite-elements
C++ code for computing finite element solutions from a voxel image domain

Use `graph_solver --coarsening graph` (the default) to keep connected
components separate, or `--coarsening naive` to create one element for each
occupied parent voxel and connect all touching parents. Both methods build
the hierarchy in parallel.

Select the coarse operator independently with `--coarse-operator galerkin`
(the default) or `--coarse-operator rediscretized`. Galerkin assembly sums
the contributions of occupied children. Rediscretization integrates the
driver's diffusion and mass terms over the entire coarse element, including
any volume filled by coarsening.

For an MFEM mesh already split into `mesh.000000`, `mesh.000001`, etc., use
one MPI rank per part and pass the common prefix:

```sh
mpirun -np 4 ./graph_solver --partitioned-mesh mesh --coarsening naive --coarse-operator rediscretized
```
