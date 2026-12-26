"""
Probe points on horizontal planes, for the probes simulation component.

The points form n x n uniform grids at the given heights, inside a box
[x0, x0 + lx] x [y0, y0 + ly], with half a spacing from the sides.
"""


def plane_points(origin, domain, n_per_side, heights_m):
    """List of (x, y, z) [m]: n_per_side^2 points per height, heights in order.

    origin, domain : (x0, y0, z0), (lx, ly, lz) [m]
    """
    x0, y0 = origin[0], origin[1]
    lx, ly = domain[0], domain[1]
    dx, dy = lx / n_per_side, ly / n_per_side
    pts = []
    for z in heights_m:
        for j in range(n_per_side):
            for i in range(n_per_side):
                pts.append((x0 + (i + 0.5) * dx, y0 + (j + 0.5) * dy, float(z)))
    return pts


def write_points(path, points):
    """Write points as 'x,y,z' lines (the csv format of Neko point files)."""
    with open(path, "w") as f:
        for x, y, z in points:
            f.write(f"{x:.6f},{y:.6f},{z:.6f}\n")
    return len(points)
