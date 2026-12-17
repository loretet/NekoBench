# Example: local CPU test

The case of `../abl_cbl` on a 4 x 4 x 4 element mesh, 2 and 4 MPI ranks,
10 steps, four variants, with `mpirun` and no scheduler. It checks the whole
chain (make, submit, analyse) in a few minutes on a workstation with a CPU
build of Neko. The numbers themselves mean nothing.

    export NEKO_PREFIX=/path/to/neko/install       # used by neko_env_local.sh
    # (json-fortran and HDF5 libraries must be on LD_LIBRARY_PATH as for any Neko run)
    nekobench make examples/local_cpu/config.json --out bench_local
    nekobench submit bench_local
    nekobench analyse bench_local

`base_set` replaces the `wall_model_flux` boundary condition (Neko PR #2938,
not in develop as of December 2026) by a prescribed surface heat flux.
