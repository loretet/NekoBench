"""
Estimate time, GPU-hours, memory and disk use of a full Neko run.

The model is linear in the load per GPU and in the number of scalars, with a
factor for the node count. The default coefficients were fitted on Arrhenius
(4 x GH200 per node, polynomial order 7, double precision); for another
cluster or set-up, fit your own from a benchmark and pass them as JSON
(docs/COST.md).

  nekobench cost --elements 64 64 64 --domain 5000 5000 2000 --scalars 9 \\
                 --end-time 18000 --u-ref 10 --field-every 300 --checkpoints 2

P is the number of GLL points per GPU in millions, n_s the number of
transported scalars (temperature and TKE included).
"""
import json
import math

# Arrhenius fit (2026-12): time on 1-4 nodes, node penalty on 1-32 nodes at one
# load, host memory and load limits from 1-node runs with the new Neko hash table
# (PR #2935), disk from one 32^3 run. See docs/COST.md for what each number rests on.
# `nekobench fit` replaces these with numbers from your own benchmark.
COEF = {
    "A_F": 0.0239, "B_F": 0.00958,     # fluid work per step: s, s per Mpt per GPU
    "A_S": 0.00036, "B_S": 0.00098,    # per scalar: s, s per Mpt per GPU
    "OUTPUT_FACTOR": 1.10,             # output and statistics steps
    "STATS_TIME_FACTOR": 1.0,          # step time with statistics over without (measured: no difference)
    "C_DT": 0.02,                      # dt = C_DT * delta_el / u_ref
    "G0": 0.69, "G_F": 1.81, "G_S": 0.56,   # GPU memory: GiB, GiB per Mpt, GiB per Mpt per scalar
    "STATS_GPU_PER_MPT": 1.43,         # extra GPU memory of the statistics [GiB per Mpt]
    # host memory per rank: 0.6 + 4.1 P GiB measured with 9 scalars and statistics only
    # (1 node, 4.2-10.5 M points per GPU); used for every set-up, so likely high with few scalars
    "H0": 0.6, "H_F": 4.1, "H_S": 0.0,      # GiB, GiB per Mpt, GiB per Mpt per scalar
    "H_STATS_PER_MPT": 0.0,            # host memory of the statistics [GiB per Mpt] (included in H_F)
    "H_FEATURES": 3.0,                 # restart, probes, distance sampling, at most [GiB per rank]
    "MAX_P_STATS": 10.5,               # largest load that ran with statistics + 9 scalars [Mpt]
    "MAX_P": 10.5,                     # largest load tested [Mpt]
    # step time relative to 1 node at the same load: [2 scalars, 9 scalars with statistics]
    # measured at 3.15 M points per GPU; NODE_PENALTY_BY_LOAD (from nekobench fit),
    # {"<load>": {"<nodes>": [..]}}, replaces it and is interpolated in the load
    "NODE_PENALTY": {"1": [1.00, 1.00], "2": [1.04, 1.07], "4": [1.19, 1.19],
                     "8": [1.37, 1.38], "16": [1.65, 1.65], "32": [2.03, 1.84]},
    "CHKP_B_PER_PT": 211.0,            # checkpoint with 2 scalars, measured [B per point]
    "CHKP_B_PER_PT_PER_SCALAR": 40.0,  # per extra scalar (one CPU run, 9 scalars, HDF5: 489 B per point)
    "WRITE_GBPS_FIELD": None,          # write bandwidth of a field file [GB/s]; None: write time not counted
    "WRITE_GBPS_CHKP": None,           # write bandwidth of a checkpoint [GB/s]
    # cluster
    "GPUS_PER_NODE": 4,
    "GPU_MEM_GIB": 96.0,
    "HOST_MEM_GIB_PER_NODE": 410.0,
    "SAFETY": 0.85,                    # use at most this fraction of each memory
}


def step_time(p_mpt, n_s, c=COEF):
    """Wall time of one step [s] at p_mpt million points per GPU and n_s scalars, on one node."""
    return c["A_F"] + c["B_F"] * p_mpt + n_s * (c["A_S"] + c["B_S"] * p_mpt)


def gpu_memory(p_mpt, n_s, stats, c=COEF):
    """GPU memory per GPU [GiB]."""
    return c["G0"] + p_mpt * (c["G_F"] + c["G_S"] * n_s + (c["STATS_GPU_PER_MPT"] if stats else 0.0))


def host_memory(p_mpt, n_s, stats, c=COEF):
    """Host memory per rank [GiB]."""
    return c["H0"] + p_mpt * (c["H_F"] + c["H_S"] * n_s + (c["H_STATS_PER_MPT"] if stats else 0.0)) \
        + c["H_FEATURES"]
