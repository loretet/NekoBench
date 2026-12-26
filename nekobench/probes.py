"""
Probe points on horizontal planes, for the probes simulation component.

The points form n x n uniform grids at the given heights, inside a box
[x0, x0 + lx] x [y0, y0 + ly], with half a spacing from the sides.
"""


def plane_points(origin, domain, n_per_side, heights_m):
    """List of (x, y, z) [m]: n_per_side^2 points per height, heights in order.

    origin, domain : (x0, y0, z0), (lx, ly, lz) [m]
    """
    raise NotImplementedError


def write_points(path, points):
    """Write points as 'x,y,z' lines (the csv format of Neko point files)."""
    with open(path, "w") as f:
        for x, y, z in points:
            f.write(f"{x:.6f},{y:.6f},{z:.6f}\n")
    return len(points)
