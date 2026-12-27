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


def node_penalty(nodes, n_s, c=COEF, p_mpt=None):
    """Factor on the step time for `nodes` nodes, n_s scalars and p_mpt million points per GPU.

    Linear in log(nodes) between the tabulated node counts and linear in n_s
    between 2 and 9 scalars; beyond the last node count the last slope is
    continued (a guess). With NODE_PENALTY_BY_LOAD the factor is interpolated
    linearly in log(load) between the tabulated loads and taken from the
    nearest one outside them. Returns (factor, inside_table: bool)."""
    by_load = c.get("NODE_PENALTY_BY_LOAD")
    if by_load and p_mpt:
        vals = sorted((float(k), _penalty_table(tab, nodes, n_s)) for k, tab in by_load.items())
        lo, hi = vals[0][0], vals[-1][0]
        near = 0.8 * lo <= p_mpt <= 1.25 * hi          # within 20-25 % of the measured loads
        if p_mpt <= lo or len(vals) == 1:
            return vals[0][1][0], vals[0][1][1] and near
        if p_mpt >= hi:
            return vals[-1][1][0], vals[-1][1][1] and near
        for (l0, (f0, i0)), (l1, (f1, i1)) in zip(vals, vals[1:]):
            if l0 <= p_mpt <= l1:
                w = math.log(p_mpt / l0) / math.log(l1 / l0)
                return f0 + w * (f1 - f0), i0 and i1
    return _penalty_table(c["NODE_PENALTY"], nodes, n_s)


def _penalty_table(table, nodes, n_s):
    """Interpolate one table {"<nodes>": [few scalars, many scalars]} (see node_penalty)."""
    tab = sorted((int(k), v) for k, v in table.items())
    w_s = min(max((n_s - 2) / 7.0, 0.0), 1.0)
    pen = [(n, v[0] + w_s * (v[1] - v[0])) for n, v in tab]
    if nodes <= pen[0][0]:
        return pen[0][1], True
    for (n0, f0), (n1, f1) in zip(pen, pen[1:]):
        if n0 <= nodes <= n1:
            w = math.log(nodes / n0) / math.log(n1 / n0)
            return f0 + w * (f1 - f0), True
    (n0, f0), (n1, f1) = pen[-2], pen[-1]
    return f1 + (f1 - f0) * math.log(nodes / n1) / math.log(n1 / n0), False


def element_size(elements, domain):
    """Horizontal edge of one element [m] and the vertical/horizontal ratio.

    elements: (nx, ny, nz); domain: (Lx, Ly, Lz) in m. The edge is that of the
    whole element, not the filter width."""
    dx = min(domain[0] / elements[0], domain[1] / elements[1])
    return dx, (domain[2] / elements[2]) / dx


def evaluate(n_points, n_s, steps, nodes, stats, c=COEF, gpus_per_node=None, extra_s=0.0):
    """Time and memory of one run on `nodes` nodes. Returns a dict.

    extra_s: time outside the time steps, e.g. writing files [s]."""
    gpn = gpus_per_node or c["GPUS_PER_NODE"]
    n_gpu = gpn * nodes
    p = n_points / n_gpu / 1e6
    pen, inside = node_penalty(nodes, n_s, c, p)
    t = step_time(p, n_s, c) * c["OUTPUT_FACTOR"] * (c.get("STATS_TIME_FACTOR", 1.0) if stats else 1.0) * pen
    wall_h = (t * steps + extra_s) / 3600.0
    return dict(nodes=nodes, p_mpt=p, step_s=t, wall_h=wall_h, gpu_h=wall_h * n_gpu,
                gpu_gib=gpu_memory(p, n_s, stats, c),
                host_node_gib=gpn * host_memory(p, n_s, stats, c),
                penalty=pen, penalty_measured=inside)


def disk_usage(n_points, n_fields, n_files, n_s, precision="single", checkpoints=1, c=COEF):
    """Disk use of field files and checkpoints [bytes].

    A field file holds n_fields values per point (u, v, w, p count as 4) in
    single (4 B) or double (8 B) precision; the first file also holds the 3
    coordinates. Header and per-element metadata (< 1 %) are not counted.
    Plane-averaged statistics are small and not counted either."""
    b_val = 4 if precision == "single" else 8
    field_file = b_val * n_points * n_fields
    coords = b_val * n_points * 3 if n_files > 0 else 0
    chkp = n_points * (c["CHKP_B_PER_PT"] + c["CHKP_B_PER_PT_PER_SCALAR"] * (n_s - 2))
    fields_all = n_files * field_file + coords
    return dict(field_file=field_file, fields_all=fields_all, chkp=chkp,
                chkp_all=checkpoints * chkp, total=fields_all + checkpoints * chkp)


def write_time(d, n_files, n_chkp_writes, c=COEF):
    """Time to write the field files and checkpoints [s], or None if no bandwidth is known.

    d: result of disk_usage; n_chkp_writes: checkpoints written during the run."""
    bw_f, bw_c = c.get("WRITE_GBPS_FIELD"), c.get("WRITE_GBPS_CHKP")
    if not bw_f and not bw_c:
        return None
    t = 0.0
    if bw_f:
        t += n_files * d["field_file"] / 1e9 / bw_f
    if bw_c:
        t += n_chkp_writes * d["chkp"] / 1e9 / bw_c
    return t


def print_disk(d, n_fields, n_files, n_s, precision, checkpoints, c=COEF):
    """Print the result of disk_usage in GB and GiB."""
    def gb(b):
        return f"{b / 1e9:9.1f} GB ({b / 2**30:8.1f} GiB)"
    assumed = n_s != 2 and c["CHKP_B_PER_PT_PER_SCALAR"] == COEF["CHKP_B_PER_PT_PER_SCALAR"]
    print(f"\ndisk ({precision} precision field files, {n_fields} fields each):")
    print(f"  one field file              {gb(d['field_file'])}")
    print(f"  {n_files:5d} field files (+coords) {gb(d['fields_all'])}")
    print(f"  one checkpoint              {gb(d['chkp'])}" + ("   (scalar growth assumed)" if assumed else ""))
    print(f"  {checkpoints:5d} checkpoint(s) kept    {gb(d['chkp_all'])}")
    print(f"  total                       {gb(d['total'])}")


def print_nodes(n_points, n_s, steps, stats, max_wall_h, max_nodes, max_p, c=COEF, extra_s=0.0):
    """Print the table over node counts and the cheapest one that fits.

    extra_s: time spent writing files [s], added to every node count."""
    raise NotImplementedError


def main(args):
    """Entry point of `nekobench cost` (arguments from cli.py)."""
    c = dict(COEF)
    if args.coefficients:
        with open(args.coefficients) as f:
            c.update({k: v for k, v in json.load(f).items() if not k.startswith("_")})
    n_el = args.elements[0] * args.elements[1] * args.elements[2]
    n_points = n_el * (args.order + 1) ** 3
    delta_el = args.delta_el
    if args.domain and not delta_el:
        delta_el, ratio = element_size(args.elements, args.domain)
        print(f"element size: {args.domain[0] / args.elements[0]:.1f} x {args.domain[1] / args.elements[1]:.1f}"
              f" x {args.domain[2] / args.elements[2]:.1f} m (delta_el = {delta_el:.1f} m)")
        if ratio < 0.25:                 # fitted runs had dz/dx = 0.4
            print("WARNING: dz/dx of the elements < 0.25; dt was fitted at dz/dx = 0.4 and "
                  "may here be limited by the vertical spacing")
    n_fields = args.field_fields or 4 + args.scalars
    n_files = args.field_files
    if n_files is None and args.field_every and args.end_time:
        n_files = int(args.end_time / args.field_every)

    d = disk_usage(n_points, n_fields, n_files or 0, args.scalars, args.precision, args.checkpoints, c)
    n_chkp_writes = args.checkpoint_writes if args.checkpoint_writes is not None else args.checkpoints
    t_write = write_time(d, n_files or 0, n_chkp_writes, c) if n_files is not None else None
    if args.end_time and (args.dt or (delta_el and args.u_ref)):
        dt = args.dt or c["C_DT"] * delta_el / args.u_ref
        steps = args.end_time / dt
        print(f"{n_el} elements, {n_points / 1e6:.1f} M points, {args.scalars} scalars, "
              f"{steps:,.0f} steps (dt = {dt:.4g} s)\n")
        stats = not args.no_stats
        max_p = min(c["MAX_P_STATS"] if (stats and args.scalars > 2) else c["MAX_P"], args.max_p or 1e9)
        print_nodes(n_points, args.scalars, steps, stats, args.max_wall_h, args.max_nodes, max_p, c,
                    extra_s=t_write or 0.0)
        if n_files is not None and t_write is None:
            print("Writing files not included: no write bandwidth known (WRITE_GBPS_*, from nekobench fit).")
    elif n_files is None:
        raise ValueError("need --end-time and --dt (or --domain/--delta-el and --u-ref), "
                         "or --field-files for disk only")
    else:
        print(f"{n_el} elements, {n_points / 1e6:.1f} M points, {args.scalars} scalars")
    if n_files is not None:
        print_disk(d, n_fields, n_files, args.scalars, args.precision, args.checkpoints, c)
        if t_write is not None:
            print(f"  time writing {n_files} field files and {n_chkp_writes} checkpoint(s): {t_write / 3600:.2f} h")
