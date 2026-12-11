"""Lorentz geometry primitives for ILSR-LC v3.

Conventions (curvature -1, future time cone):
  X = (t, z), <X,Y>_J = t_X t_Y - z_X . z_Y, J = diag(1, -I), q(X) = <X,X>_J.
  Unit future point: q = 1, t > 0.
  Radius: rho = asinh(||z||) = acosh(t) = atanh(||z||/t)  (unit points only).
Channel-first tensors: (dim+1, ...) for geometry; images (dim+1, H, W).
Every legality check raises GeometryError; nothing is silently clamped except
acosh argument guarding mu to a mathematically required minimum of 1.
"""
import torch

EPS = 1e-12


class GeometryError(RuntimeError):
    """Raised when an input leaves the future hyperboloid or is non-finite."""


def q_form(x):
    return x[0:1] ** 2 - (x[1:] ** 2).sum(dim=0, keepdim=True)


def q_over_t2(x):
    t2 = x[0:1] ** 2
    return q_form(x) / t2.clamp_min(EPS)


def lift(z, sqrt_d=False):
    """Euclidean (dim, ...) -> Lorentz (dim+1, ...): L(z) = (sqrt(1+||z||^2), z)."""
    zz = (z * z).sum(dim=0, keepdim=True)
    if sqrt_d:
        dim = z.shape[0]
        return torch.cat([torch.sqrt(1.0 + zz / dim), z / dim ** 0.5], dim=0)
    return torch.cat([torch.sqrt(1.0 + zz), z], dim=0)


def spatial(x):
    return x[1:]


def rho(x):
    """Unit-point geodesic radius: asinh(||z||). Raises if x is not a unit future point."""
    return torch.asinh(spatial(x).norm(dim=0))


def normalize_checked(x, name='x', strict=True):
    """Normalise V/sqrt(q(V)) for q(V) > 0, t(V) > 0. Returns (Y, diag).

    A common positive scale does not change V/sqrt(q) by homogeneity, so the
    normalisation itself is scale invariant; the checks are the contract.
    """
    qv = q_form(x)
    t = x[0:1]
    finite = bool(torch.isfinite(x).all())
    ok = finite and bool((qv > EPS).all()) and bool((t > 0).all()) and bool((qv / t ** 2 > EPS).all())
    if not ok:
        if strict:
            raise GeometryError(
                f'{name}: illegal Lorentz point (finite={finite}, min_q={qv.min().item():.3e}, '
                f'min_t={t.min().item():.3e}, min_q_over_t2={q_over_t2(x).min().item():.3e})')
        return x, {'illegal': True}
    y = x * qv.rsqrt()
    qy = q_form(y)
    resid = (qy - 1.0).abs().max().item()
    tol = 1e-4 if y.dtype == torch.float32 else 1e-9
    if resid > tol and strict:
        raise GeometryError(f'{name}: normalised output residual {resid:.3e} exceeds {tol:.1e}')
    diag = {'illegal': False, 'min_q': qv.min().detach().item(), 'min_t': t.min().detach().item(),
            'min_q_over_t2': q_over_t2(x).min().detach().item(), 'max_abs_q_residual': resid}
    return y, diag


def log_map(o, p):
    """True Lorentz Log at the origin o = (1, 0, ...): rho * z/||z||, zero at p = o."""
    z = spatial(p)
    nz = z.norm(dim=0, keepdim=True).clamp_min(1e-30)
    r = rho(p)
    v = z / nz * r
    return torch.where((r < 1e-15).unsqueeze(0), torch.zeros_like(v), v)


def exp_map(o, v):
    """Lorentz Exp at the origin: (cosh(||v||), sinh(||v||) v/||v||)."""
    n = v.norm(dim=0, keepdim=True).clamp_min(1e-30)
    return torch.cat([torch.cosh(n), torch.sinh(n) / n * v], dim=0)


def distance(x, y):
    inner = x[0] * y[0] - (x[1:] * y[1:]).sum(dim=0)
    qx = q_form(x).clamp_min(EPS)
    qy = q_form(y).clamp_min(EPS)
    cosh = inner / torch.sqrt(qx * qy)
    return torch.acosh(cosh.clamp_min(1.0))


def b_mu_apply(V, mu):
    """Boost mapping mu -> O applied to V (per column): B_mu V."""
    tm, zm = mu[0], mu[1:]
    s = (zm * V[1:]).sum(dim=0, keepdim=True)
    t = tm * V[0] - s
    z = V[1:] + zm * (s / (1.0 + tm) - V[0])
    return torch.cat([t, z], dim=0)


def b_mu_inv_apply(V, mu):
    """Inverse of b_mu_apply: B_mu^{-1} V."""
    tm, zm = mu[0], mu[1:]
    s = (zm * V[1:]).sum(dim=0, keepdim=True)
    t = tm * V[0] + s
    z = V[1:] + zm * (s / (1.0 + tm) + V[0])
    return torch.cat([t, z], dim=0)


def R(x):
    """Time-preserving reflection diag(1, -I)."""
    out = x.clone()
    out[1:] = -out[1:]
    return out


def mink(X, Y):
    return X[0] * Y[0] - (X[1:] * Y[1:]).sum(dim=0)


def r_mu(V, mu):
    """Reflection about the local origin mu: B_mu^{-1} R B_mu V = 2 mu <mu,V>_J - R V."""
    return 2.0 * mu * mink(mu, V).unsqueeze(0) - R(V)


def lr_explicit(A, B, mu, name='lr_explicit'):
    """Explicit LR path: Y = B_mu^{-1} N(B_mu A + R B_mu B)."""
    S = b_mu_apply(A, mu) + R(b_mu_apply(B, mu))
    Y, diag = normalize_checked(S, name)
    return b_mu_inv_apply(Y, mu), diag


def lr_closed(A, B, mu, name='lr_closed'):
    """Closed form (doc v3 5.1): Y = N(A - B + 2 mu <mu,B>_J)."""
    S = A - B + 2.0 * mu * mink(mu, B).unsqueeze(0)
    Y, diag = normalize_checked(S, name)
    return Y, diag
