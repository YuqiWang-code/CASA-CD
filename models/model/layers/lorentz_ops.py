"""Curvature -1 geometry using unconstrained spatial Lorentz coordinates."""
import torch


def lift(space):
    """The intrinsic radius is asinh(||space||); there is no radial clipping."""
    return torch.cat(((1 + space.square().sum(-1, keepdim=True)).sqrt(), space), dim=-1)


def normalize_sum(point):
    """Lorentz centroid of a positive weighted mean of unit hyperboloid points."""
    norm2 = point[..., :1].square() - point[..., 1:].square().sum(-1, keepdim=True)
    # Convex weights imply norm2 >= 1. Rebuild time to preserve the unit manifold.
    return lift(point[..., 1:] / norm2.clamp_min(1).sqrt())


def minkowski_barycenter(values, weights):
    """Weighted Minkowski centroid of lifted values, returned in tangent space.

    ``values`` is (..., tokens, dim) in Euclidean coordinates and ``weights`` is
    (..., tokens, 1) with convex weights. The centroid is formed on the lifted
    hyperboloid and mapped back to the tangent chart, so the aggregation itself
    happens in the manifold rather than in the Euclidean chart.
    """
    centroid = (weights * lift(values)).sum(dim=-2)
    norm2 = centroid[..., :1].square() - centroid[..., 1:].square().sum(-1, keepdim=True)
    # convex weights keep norm2 >= 1; re-normalising preserves the manifold
    return centroid[..., 1:] / norm2.clamp_min(1).sqrt()


def acosh1p_squared(z):
    """Squared geodesic distance with its finite analytic derivative at z=0."""
    regular_z = z.clamp_min(1e-3)
    regular = torch.log1p(regular_z + (regular_z * (regular_z + 2)).sqrt()).square()
    series = 2 * z - z.square() / 3 + 4 * z.pow(3) / 45 - z.pow(4) / 35
    return torch.where(z <= 1e-3, series, regular)


def pairwise_squared_distance(query, key):
    space_q, space_k = query[..., 1:], key[..., 1:]
    squared_chord = (space_q.square().sum(-1, keepdim=True)
                     + space_k.square().sum(-1).unsqueeze(-2)
                     - 2 * (space_q @ space_k.transpose(-1, -2)))
    time_difference = query[..., :1] - key[..., :1].transpose(-1, -2)
    z = (0.5 * (squared_chord - time_difference.square())).clamp_min(0)
    return acosh1p_squared(z)


def point_sq_distance(a, b, geometry="euclidean", ta=None, tb=None):
    """Squared distance between corresponding ``(B, C, H, W)`` points.

    ``a``/``b`` are the projected spatial coordinates ``z``.  For the Lorentz
    branch the points are lifted implicitly: ``t = sqrt(1 + ||z||^2)`` and the
    inner product is ``t_a t_b - z_a . z_b``.  The stable identity

        xi = 0.5 * (||z_a - z_b||^2 - (t_a - t_b)^2) = <L(a), L(b)>_L - 1

    gives ``acosh^2(<L(a), L(b)>_L)`` without ever forming a ``(B, HW, HW)``
    pairwise tensor.
    """
    squared_chord = (a - b).square().sum(dim=1, keepdim=True)
    if geometry == "euclidean":
        return squared_chord
    if geometry != "lorentz":
        raise ValueError(f"unknown distance geometry: {geometry!r}")
    if ta is None:
        ta = (1 + a.square().sum(dim=1, keepdim=True)).sqrt()
    if tb is None:
        tb = (1 + b.square().sum(dim=1, keepdim=True)).sqrt()
    xi = 0.5 * (squared_chord - (ta - tb).square())
    # clamp_min only absorbs rounding of the identity; the values are >= 0 in exact
    # arithmetic because the geodesic distance is non-negative.
    return acosh1p_squared(xi.clamp_min(0.0))


def point_displacement_and_sq_distance(a, b, geometry="euclidean", ta=None, tb=None):
    """Centre displacement and squared geodesic distance between point maps.

    For the Lorentz branch the displacement is the midpoint-Log difference

        V_M = log_M(Y) - log_M(X) = d_H / (2 sinh(d_H / 2)) * (Y - X)

    parallel transported to the origin, whose spatial part is

        v_H = d_H / sqrt(2 (c - 1)) * (dz - dt * (a + b) / (sqrt(4 + 2 xi) + t_a + t_b))

    with ``xi = c - 1``, ``dz = z_b - z_a`` and ``dt = t_b - t_a``.  The ratio
    ``d_H / sqrt(2 xi)`` is continuous at ``xi = 0`` (limit 1); the small-``xi``
    branch uses the ``acosh(1+xi)/sqrt(2 xi)`` expansion.  ``||v||^2 == d^2`` up
    to rounding.  Euclidean returns the plain difference and its squared norm.
    """
    dz = b - a
    chord2 = dz.square().sum(dim=1, keepdim=True)
    if geometry == "euclidean":
        return dz, chord2
    if geometry != "lorentz":
        raise ValueError(f"unknown distance geometry: {geometry!r}")
    if ta is None:
        ta = (1 + a.square().sum(dim=1, keepdim=True)).sqrt()
    if tb is None:
        tb = (1 + b.square().sum(dim=1, keepdim=True)).sqrt()
    # (t_b^2 - t_a^2) / (t_a + t_b) = t_b - t_a without subtracting close roots
    dt = (dz * (a + b)).sum(dim=1, keepdim=True) / (ta + tb)
    xi = (0.5 * (chord2 - dt.square())).clamp_min(0.0)
    squared = acosh1p_squared(xi)
    safe = xi.clamp_min(1e-3)
    regular = (acosh1p_squared(safe) / (2 * safe)).sqrt()
    # acosh(1+x)/sqrt(2x) = 1 - x/12 + 3 x^2 / 160 + O(x^3)
    factor = torch.where(xi < 1e-3, 1 - xi / 12 + 3 * xi.square() / 160, regular)
    denom = (4 + 2 * xi).sqrt() + ta + tb
    displacement = factor * (dz - dt * (a + b) / denom)
    return displacement, squared


# ---------------------------------------------------------------------------
# NCHW helpers for the Run13 local spatial decomposition.
#
# Time is channel 0 and space is channels 1:.  The inner product convention is
# ``<X, Y>_L = t_X t_Y - x . y`` with ``[X, X]_L = 1`` on the unit hyperboloid.
# These helpers only implement closed forms for convex (non-negative, sum-to-one)
# neighbourhood weights; they are not a general Lorentz convolution.
# ---------------------------------------------------------------------------


def lift_map(z):
    """Lift ``(B, d, H, W)`` spatial maps to ``(B, d+1, H, W)`` unit points."""
    return torch.cat(((1 + z.square().sum(1, keepdim=True)).sqrt(), z), 1)


def centroid_map(point):
    """Normalise a convex NCHW average of unit points back to the hyperboloid.

    ``point`` is the (possibly unnormalised) sum of unit Lorentz points with
    non-negative weights that sum to one.  In exact arithmetic its Minkowski
    norm is ``>= 1``; the clamp only absorbs roundoff.
    """
    norm2 = point[:, :1].square() - point[:, 1:].square().sum(1, keepdim=True)
    return lift_map(point[:, 1:] / norm2.clamp_min(1).sqrt())


AVG3_WEIGHTS = ((1.0, 2.0, 1.0), (2.0, 4.0, 2.0), (1.0, 2.0, 1.0))


def avg3(x):
    """Centre-weighted 3x3 stride-1 replicate-padded average (1-2-1 / 1-2-1).

    The kernel is fixed, symmetric and non-negative (weights sum to one), so it
    is still a valid convex combination for the Lorentz centroid.  Compared with
    the uniform 1/9 kernel the centre weight rises from 0.111 to 0.25, which
    keeps more of an isolated changed pixel in the regional reference while the
    local detail ``H`` removes whatever the reference still absorbs.
    """
    from torch.nn import functional as F
    weight = x.new_tensor(AVG3_WEIGHTS).div(16.0).view(1, 1, 3, 3)
    weight = weight.expand(x.shape[1], 1, 3, 3)
    padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
    return F.conv2d(padded, weight, groups=x.shape[1])


def log_map(m, p):
    """``log_m(p)`` in the tangent chart at ``m``, both NCHW unit points.

    ``xi = <m, p>_L - 1`` and ``d^2 = acosh(1 + xi)^2``.  The stabilised form
    avoids ``sqrt(d^2)`` divided by a quantity that vanishes at ``xi = 0``.
    """
    dz = p[:, 1:] - m[:, 1:]
    dt = (dz * (p[:, 1:] + m[:, 1:])).sum(1, keepdim=True) / (p[:, :1] + m[:, :1])
    xi = (0.5 * (dz.square().sum(1, keepdim=True) - dt.square())).clamp_min(0)
    safe = xi.clamp_min(1e-3)
    regular = (acosh1p_squared(safe) / (safe * (safe + 2))).sqrt()
    # acosh(1+x) / sqrt(x (x+2)) = 1 - x/3 + 2 x^2 / 15 + O(x^3)
    a = torch.where(xi < 1e-3, 1 - xi / 3 + 2 * xi.square() / 15, regular)
    return a * (torch.cat((dt, dz), 1) - xi * m)


def pt_origin_space(m, u):
    """Parallel transport of tangent ``u`` from ``m`` to the origin; spatial part."""
    return u[:, 1:] - u[:, :1] * m[:, 1:] / (1 + m[:, :1])


def spatial_change_split(a, b, geometry="lorentz"):
    """Split two co-located projected point maps into regional and local change.

    ``a``/``b`` are ``(B, d, H, W)`` spatial coordinates.  Both dates use the
    same 3x3 replicate-padded average and the same anchor, so the decomposition
    is symmetric under exchanging A and B and ``low + high`` reconstructs the
    parallel-transported centre change (up to rounding).  Euclidean geometry
    uses plain averages and differences, which is the strictly matched control.
    """
    if geometry == "euclidean":
        low = avg3(b) - avg3(a)
        return low, (b - a) - low
    if geometry != "lorentz":
        raise ValueError(f"unknown geometry: {geometry!r}")
    x, y = lift_map(a), lift_map(b)
    ca, cb = centroid_map(avg3(x)), centroid_map(avg3(y))
    m = centroid_map((ca + cb) * 0.5)
    regional = log_map(m, cb) - log_map(m, ca)
    centre = log_map(m, y) - log_map(m, x)
    low = pt_origin_space(m, regional)
    high = pt_origin_space(m, centre - regional)
    return low, high
