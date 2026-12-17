# nekobench

> **Status:** work in progress, the API may still change.

Measure how much time and memory a [Neko](https://github.com/ExtremeFLOW/neko)
case needs on a given cluster, and how both change with the number of nodes,
scalars, statistics, probes and restarts.

You give your own case file, user file and batch-script template. nekobench
writes one short test run (a few hundred time steps) per combination of mesh
size and variant, runs them in one job per size, logs the memory of every MPI
rank, and turns the logs into plain-text tables.

```
nekobench make config.json --out bench     # write the test cases and job scripts
nekobench submit bench                     # build executable and meshes, submit the jobs
nekobench analyse bench                    # tables: bench/results.md and results.csv
nekobench cost --elements 64 64 64 ...     # estimate a full run (time, memory, disk)
```

The tables can be pasted into an issue, a support ticket or a chat with an
assistant as they are.

## What it measures

For every size (mesh and node count) and every variant:

- whether the run ended normally,
- setup time (from start to the first time step),
- median wall time per time step, and its fluid and scalar parts,
- peak host memory of each MPI rank (`VmHWM`), largest and mean,
- peak GPU memory (with `nvidia-smi`, or any command you set),
- GPU-hours (ranks × time) per 1000 steps.

And two comparisons:

- **step time against size**: with the same points per rank in every size
  (a weak-scaling series), the ratio to the smallest size shows what running on
  more nodes costs; 1.00 is ideal;
- **memory against a baseline variant**: what each feature adds per rank.

## Estimating a full run

`nekobench cost` turns a fitted model into an estimate for a production run:
GPU-hours, wall time, memory per GPU and per node, the cheapest node count that
fits, and the disk use of field files and checkpoints. The default
coefficients come from Arrhenius (GH200); see [docs/COST.md](docs/COST.md) for
what they rest on and how to use your own.

## Requirements

- Python ≥ 3.8, standard library only (on the login node and in the job).
- Neko with `makeneko` and `genmeshbox` (or your own mesh files).
- A batch system that runs a shell script (Slurm, PBS, ... or none: `bash`).

Install:

```
git clone <this repository> nekobench && cd nekobench
pip install --user -e .          # or run as: python3 -m nekobench ...
```

## Quick start

1. Copy `examples/abl_cbl/config.json` (GPU cluster, Slurm) or
   `examples/local_cpu/config.json` (workstation, Open MPI) next to your case.
2. Set `base_case`, `user_file`, the sizes and the variants
   ([docs/CONFIG.md](docs/CONFIG.md)).
3. Write a job template from `templates/` for your cluster: your usual batch
   header with placeholders and a `{{BODY}}` line ([docs/CLUSTERS.md](docs/CLUSTERS.md)).
4. `nekobench make config.json --out bench`, check one `bench/<size>/job.sh`.
5. `nekobench submit bench` (or `--dry-run` first).
6. When the jobs are done: `nekobench analyse bench`
   ([docs/RESULTS.md](docs/RESULTS.md)).

Try the local example first: it runs in a few minutes on a laptop with a CPU
build of Neko and shows the whole chain.

## Variants

A variant changes the base case in a few ways, for example:

```json
"variants": {
  "bare":    {"scalars": ["temperature"], "simcomps": {"keep": ["les_model"]}},
  "restart": {"scalars": ["temperature"], "simcomps": {"keep": ["les_model"]}, "restart_from": "bare"},
  "stats":   {"simcomps": {"drop": ["probes"]}},
  "probes":  {"probes": {"points_per_side": 512, "heights": [100.0, 500.0]}},
  "full":    {}
}
```

- `scalars`: which scalars to keep (others are removed, with every simulation
  component field that uses them),
- `simcomps`: which simulation components to keep or drop,
- `probes`: probe planes generated for each mesh, or your own point file,
- `restart_from`: restart from the checkpoint another variant writes,
- `set`: any other change, by path, e.g.
  `"fluid.boundary_conditions[type=wall_model].sampling": {"type": "gll", "value": 1}`.

## Status

Version 0.1.0. The case manipulation, scripts and analysis are covered by unit
tests (`python3 -m pytest tests`), and the local example was run end to end
with a CPU build of Neko (develop, December 2026). The GPU and Slurm parts
follow scripts that were used for a scaling study on the Arrhenius GH200
partition, but this package as such has not yet run on a cluster.

## Limits

- Only Neko's own log lines are parsed: `Total time for step`, `Fluid step time`,
  `Scalar step time`, `Normal end.`; a change of these in Neko needs a change in
  `nekobench/analyse.py`.
- Restarts: one level (a variant restarts from a variant that does not restart).
- Generated meshes are boxes (`genmeshbox`); other meshes are given as files per size.
- Host memory is read from `/proc` (Linux).

## License

MIT, see [LICENSE](LICENSE).
