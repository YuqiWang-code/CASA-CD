"""Lorentz geometry primitives (torch, float64/float32).

Convention: points on the hyperboloid q(x) = t^2 - ||z||^2 = 1, t > 0.
Feature tensors are shaped (d+1, N) internally; images (d+1, H, W).
"""
import torch

EPS = 1e-12


def lift(z: torch.Tensor) -> torch.Tensor:
    """Euclidean d x ... -> Lorentz (d+1) x ... on the hyperboloid."""
    t = torch.sqrt(1.0 + (z * z).sum(dim=0, keepdim=True))
    return torch.cat([t, z], dim=0)


def spatial(x: torch.Tensor) -> torch.Tensor:
    return x[1:]


def q_form(x: torch.Tensor) -> torch.Tensor:
    return x[0] ** 2 - (x[1:] ** 2).sum(dim=0, keepdim=True)


def normalize_checked(x: torch.Tensor, name: str = "x", strict: bool = True):
    """Lorentz normalise with legality diagnostics. Returns (y, diag dict)."""
    q = q_form(x)
    t = x[0:1]
    margin = q / (t * t + EPS)
    finite = torch.isfinite(q).all() and torch.isfinite(x).all()
    legal = bool((q > 0).all()) and bool((t > 0).all()) and bool(finite)
    if not legal and strict:
        raise FloatingPointError(
            f"{name}: illegal Lorentz point (min q={q.min().item():.3e}, min t={t.min().item():.3e})")
    y = x / torch.sqrt(q.clamp_min(EPS))
    rho = torch.atanh((y[1:] ** 2).sum(dim=0).sqrt().clamp(max=1 - 1e-12))
    diag = dict(min_q=float(q.min()), min_t=float(t.min()), min_margin=float(margin.min()),
                max_rho=float(rho.max()))
    if not torch.isfinite(y).all() and strict:
        raise FloatingPointError(f"{name}: non-finite normalised output")
    return y, diag


def log_map(o: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """Log map at origin o=(1,0,...,0): tangent vector v with p=exp_o(v)."""
    return p[1:].clone()


def exp_map(o: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    norm = (v * v).sum(dim=0, keepdim=True).sqrt().clamp_min(1e-12)
    t = torch.cosh(norm)
    z = torch.sinh(norm) / norm * v
    return torch.cat([t, z], dim=0)


def distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    ip = x[0] * y[0] - (x[1:] * y[1:]).sum(dim=0)
    qx = q_form(x)
    qy = q_form(y)
    cosh = (ip / torch.sqrt(qx * qy)).clamp_min(1.0 + 1e-15)
    return torch.acosh(cosh)


def b_mu_apply(V: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """Apply the Lorentz boost mapping mu -> O to V (per-column), broadcasting over columns."""
    tm = mu[0]  # (1, ...)
    zm = mu[1:]
    s = (zm * V[1:]).sum(dim=0, keepdim=True)
    t = tm * V[0] - s
    z = V[1:] + zm * (s / (1.0 + tm) - V[0])
    return torch.cat([t, z], dim=0)


def b_mu_inv_apply(V: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """Inverse of b_mu_apply."""
    tm = mu[0]
    zm = mu[1:]
    s = (zm * V[1:]).sum(dim=0, keepdim=True)
    t = tm * V[0] + s
    z = V[1:] + zm * (s / (1.0 + tm) + V[0])
    return torch.cat([t, z], dim=0)


def R(x: torch.Tensor) -> torch.Tensor:
    """Time-preserving reflection diag(1,-I) applied in channel dim."""
    out = x.clone()
    out[1:] = -out[1:]
    return out
