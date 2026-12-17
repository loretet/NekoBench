# Example: convective boundary layer on Arrhenius

`base.case` and `user.f90` are a convective atmospheric boundary layer
(shear-convective set-up of Huusko et al. 2025, AGU JAMES) with temperature,
TKE (Deardorff SGS model) and 7 passive scalars, statistics, profiles and probe
planes. The configuration runs a weak-scaling series at 3.15 M GLL points per
GPU on 1 to 32 nodes, with eight variants that switch one feature on at a time.

Requirements of the case: Neko with HDF5 (checkpoints with several scalars) and
the `wall_model_flux` boundary condition (Neko PR #2938). Without that PR,
replace it as in `../local_cpu/config.json` (`base_set`).

Before use: change the account in `../../templates/slurm_arrhenius.sh` and
`env_script` in `config.json`.

Cost on Arrhenius (December 2026): about 45 GPU-hours for the whole series,
most of it in the 32-node job.
