"""
Read and check a benchmark configuration (JSON).

The configuration describes:
  - the base case (a Neko .case file) and how to build the executable,
  - the sizes (meshes and node counts) to run,
  - the variants (what to switch on or off in the case),
  - the job script (any scheduler, through a template).
See docs/CONFIG.md for every key.
"""
import json
import os

DEFAULTS = {
    "steps": 20,
    "timestep": None,                 # fixed time step [s]; None: take it from the base case
    "skip_steps": 5,                  # first steps left out of the median step time
    "checkpoint_file": "fluid00000.h5",
    "baseline": None,                 # variant the memory differences are taken against
    "log_filters": ["Differ from interpolated"],
    "extra_files": [],
    "user_file": None,
    "neko_executable": None,
    "build_command": None,            # shell command run in the benchmark folder that writes ./neko
    "polynomial_order": None,         # None: take it from the base case
    "base_set": {},                   # changes to the base case for every variant (see case.set_path)
    "simcomp_every_steps": 5,         # simulation components compute (and write) every this many steps
}

JOB_DEFAULTS = {
    "template": None,                 # job script template (required)
    "time": "01:00:00",
    "ranks_per_node": 4,
    "gpus_per_node": 4,
    "launch": "srun --unbuffered",
    "env_script": None,               # sourced at the start of the job and of prepare.sh
    "local_rank_var": "SLURM_LOCALID",
    "global_rank_var": "SLURM_PROCID",
    "job_id_var": "SLURM_JOB_ID",
    "gpu_bind_var": "CUDA_VISIBLE_DEVICES",   # null: no binding by the wrapper
    "rank_env": {},                   # extra environment per rank, e.g. {"NEKO_THP_DISABLE": "1"}
    "rank_prefix": "",                # e.g. "numactl --membind=$LOCAL_RANK"
    "gpu_memory_cmd": "nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total "
                      "--format=csv,noheader,nounits -l 5",
    "accounting_cmd": "sacct -j $JOB_ID --format=JobID%15,MaxRSS,MaxVMSize,Elapsed,State",
    "submit_cmd": "sbatch",
    "memory_log_interval_s": 2,
    "variant_time_limit_s": 1800,     # each variant is stopped after this time
}

KNOWN_VARIANT_KEYS = {"repeat_of", "scalars", "simcomps", "probes", "restart_from", "set", "sizes", "steps", "env",
                      "repeat", "field_output_every", "checkpoint_every", "drop_fields"}


def _abs(base_dir, path):
    return path if (path is None or os.path.isabs(path)) else os.path.normpath(os.path.join(base_dir, path))


def load(path):
    """Read a configuration file and fill in defaults. Paths become absolute.

    Returns a dict. Raises ValueError with a readable message on a bad config.
    """
    base_dir = os.path.dirname(os.path.abspath(path))
    with open(path) as f:
        cfg = json.load(f)
    cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}       # "_comment" keys
    out = dict(DEFAULTS)
    out.update(cfg)
    out["job"] = dict(JOB_DEFAULTS, **{k: v for k, v in cfg.get("job", {}).items() if not k.startswith("_")})
    out["config_dir"] = base_dir

    for key in ("base_case", "user_file", "neko_executable"):
        out[key] = _abs(base_dir, out.get(key))
    out["extra_files"] = [_abs(base_dir, p) for p in out["extra_files"]]
    for key in ("template", "env_script"):
        out["job"][key] = _abs(base_dir, out["job"][key])
    out["sizes"] = expand_sizes(out, base_dir)
    variants = {k: v for k, v in out.get("variants", {"default": {}}).items() if not k.startswith("_")}
    out["variants"] = expand_repeats(variants)
    check(out)
    return out
