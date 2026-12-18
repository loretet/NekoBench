"""
Turn the base Neko case into the short test case of one variant.

A variant is a dict with any of these keys (see docs/CONFIG.md):
  scalars       "all" (default) or a list of scalar names to keep
  simcomps      "all" (default), "none", {"keep": [types]} or {"drop": [types]}
  drop_fields   extra field names to remove from simulation components
  probes        false (remove probe components), or a dict
                {"points_per_side": 256, "heights": [300.0]} (planes, generated)
                or {"file": "points.csv"} (your own points)
  restart_from  name of another variant: this one restarts from its checkpoint
  set           {"path.to.key": value}: any other change (see set_path)
  sizes         list of size names to run this variant on (default: all)
  steps         number of time steps (default: the global "steps")
  field_output_every   write a fluid field file every this many steps
  checkpoint_every     write a checkpoint every this many steps
  env, repeat   used by the job script and the configuration, not here

All variants are short runs: a fixed time step, no field output (unless
field_output_every is set), simulation components computed every few steps from
t = 0 so that their cost is measured. The changes in "set" are applied last, so
they override everything else.
"""
import copy
import json

SCALAR_FIELD_KEYS = ("field", "scalar", "field_name")


def _removed(name, gone):
    """True if a field name belongs to a removed scalar (s, s_*, *_s)."""
    return any(name == s or name.startswith(s + "_") or name.endswith("_" + s) for s in gone)


def keep_scalars(case, keep, drop_fields=()):
    """Remove scalars not in `keep` and every simulation component field that uses them.

    case : dict, the content of case["case"] (changed in place)
    keep : "all" or list of scalar names
    Returns the list of removed scalar names.
    """
    scalars = case.get("scalars", [])
    if keep == "all" or keep is None:
        gone = []
    else:
        names = [s.get("name", s.get("field_name")) for s in scalars]
        missing = set(keep) - set(names)
        if missing:
            raise ValueError(f"scalars {sorted(missing)} are not in the base case (it has {names})")
        gone = [n for n in names if n not in keep]
        case["scalars"] = [s for s in scalars if s.get("name", s.get("field_name")) in keep]
    extra = set(drop_fields)
    kept = []
    for sc in case.get("simulation_components", []):
        if any(sc.get(k) in gone for k in SCALAR_FIELD_KEYS if isinstance(sc.get(k), str)):
            continue
        if isinstance(sc.get("fields"), list):
            sc["fields"] = [f for f in sc["fields"] if not _removed(f, gone) and f not in extra]
            if not sc["fields"]:
                continue
        kept.append(sc)
    case["simulation_components"] = kept
    return gone


def select_simcomps(case, rule):
    """Keep or drop simulation components by type. rule: "all", "none", {"keep": [...]}, {"drop": [...]}."""
    comps = case.get("simulation_components", [])
    if rule in (None, "all"):
        return
    if rule == "none":
        case["simulation_components"] = []
    elif isinstance(rule, dict) and "keep" in rule:
        case["simulation_components"] = [c for c in comps if c["type"] in rule["keep"]]
    elif isinstance(rule, dict) and "drop" in rule:
        case["simulation_components"] = [c for c in comps if c["type"] not in rule["drop"]]
    else:
        raise ValueError(f"simcomps must be 'all', 'none', {{'keep': [...]}} or {{'drop': [...]}}, got {rule}")


def set_probes(case, probes, points_file):
    """Remove probe components (probes false), or point them to `points_file`.

    The base case must contain a "probes" component to take its settings from.
    """
    comps = case.get("simulation_components", [])
    if probes is False:
        case["simulation_components"] = [c for c in comps if c["type"] != "probes"]
        return
    if probes in (None, True):
        return
    found = [c for c in comps if c["type"] == "probes"]
    if not found:
        raise ValueError("probes requested, but the base case has no 'probes' simulation component to copy")
    for c in found:
        c["points"] = [{"type": "file", "file_name": points_file}]


def _split(path):
    """'fluid.boundary_conditions[type=wall_model].sampling' -> ['fluid', 'boundary_conditions', ('type', 'wall_model'), 'sampling']"""
    parts = []
    for p in path.split("."):
        while "[" in p:
            head, rest = p.split("[", 1)
            if head:
                parts.append(head)
            sel, p = rest.split("]", 1)
            if "=" in sel:
                k, v = sel.split("=", 1)
                parts.append((k, v))
            else:
                parts.append(int(sel))
        if p:
            parts.append(p)
    return parts


def set_path(case, path, value):
    """Set case[...] = value along a path, e.g.

    "time.timestep"                                       -> case["time"]["timestep"]
    "fluid.boundary_conditions[type=wall_model].sampling" -> every boundary condition with
                                                             type wall_model gets "sampling"
    "scalars[0].cp"                                       -> list index
    Selectors [key=value] match every dict in the list whose key equals value (as text).
    """
    parts = _split(path)
    targets = [case]
    for i, p in enumerate(parts):
        last = i == len(parts) - 1
        nxt = []
        for t in targets:
            if isinstance(p, tuple):
                k, v = p
                nxt += [d for d in t if isinstance(d, dict) and str(d.get(k)) == v]
            elif isinstance(p, int):
                nxt.append(t[p])
            elif last:
                t[p] = copy.deepcopy(value)
            else:
                nxt.append(t.setdefault(p, {}))
        if not last:
            if not nxt:
                raise ValueError(f"set: nothing matches '{path}' (stopped at {p})")
            targets = nxt
        elif isinstance(p, (tuple, int)):
            raise ValueError(f"set: path must end with a key, not a selector: '{path}'")


def short_run(case, name, dt_s, steps, every_steps, time_limit_s, writes_checkpoint, restart_file=None,
              start_time=0.0, field_every=None, checkpoint_every=None):
    """Make the case a short run of `steps` steps of `dt_s`, writing into folder `name`.

    field_every, checkpoint_every: write a field file / checkpoint every this many
    steps (None: no field files; a checkpoint only at the end if writes_checkpoint)."""
    t = case.setdefault("time", {})
    t["variable_timestep"] = False
    t["timestep"] = dt_s
    t["end_time"] = start_time + steps * dt_s
    case["output_directory"] = name
    case["output_at_start"] = False
    case["output_at_end"] = writes_checkpoint
    case["output_checkpoints"] = writes_checkpoint or bool(checkpoint_every)
    if checkpoint_every:
        case["checkpoint_control"] = "tsteps"
        case["checkpoint_value"] = int(checkpoint_every)
    elif writes_checkpoint:
        case["checkpoint_control"] = "never"          # one checkpoint, at the end
    h, rest = divmod(int(time_limit_s), 3600)
    case["job_timelimit"] = f"{h:02d}:{rest // 60:02d}:{rest % 60:02d}"
    if "fluid" in case:
        if field_every:
            case["fluid"]["output_control"] = "tsteps"
            case["fluid"]["output_value"] = int(field_every)
        else:
            case["fluid"]["output_control"] = "never"
    for sc in case.get("simulation_components", []):
        if "start_time" in sc:
            sc["start_time"] = 0.0
        for ctl, val in (("compute_control", "compute_value"), ("output_control", "output_value")):
            if sc.get(ctl) == "simulationtime":
                sc[val] = every_steps * dt_s
            elif sc.get(ctl) == "tsteps":
                sc[val] = every_steps
    if restart_file:
        case["restart_file"] = restart_file


def make_variant(base, name, variant, dt_s, steps, every_steps, time_limit_s, writes_checkpoint,
                 checkpoint_file, mesh_file, points_file=None, restart_steps=None):
    """Full case dict (with the top-level "case" key) of one variant."""
    v = copy.deepcopy(base)
    case = v["case"]
    case["mesh_file"] = mesh_file
    keep_scalars(case, variant.get("scalars", "all"), variant.get("drop_fields", ()))
    select_simcomps(case, variant.get("simcomps", "all"))
    set_probes(case, variant.get("probes"), points_file)
    src = variant.get("restart_from")
    restart_file = f"{src}/{checkpoint_file}" if src else None
    start = (restart_steps or 0) * dt_s if src else 0.0
    short_run(case, name, dt_s, steps, every_steps, time_limit_s, writes_checkpoint, restart_file, start,
              variant.get("field_output_every"), variant.get("checkpoint_every"))
    for path, value in variant.get("set", {}).items():          # last: overrides everything
        set_path(case, path, value)
    return v


def base_timestep(base):
    """Time step of the base case [s]."""
    return float(base["case"]["time"]["timestep"])


def load_case(path):
    with open(path) as f:
        return json.load(f)
