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
