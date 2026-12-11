"""Synthetic data for LC4-R (operator learning) and LC5-R (change detection)."""
import torch
import torch.nn.functional as F

from .geometry import lift


def smooth_field(d, H, W, gen, scale=1.0, k=9):
    z = torch.randn(d, H, W, generator=gen)
    kernel = torch.ones(1, 1, k, k) / (k * k)
    z = F.conv2d(z.unsqueeze(0), kernel.repeat(d, 1, 1, 1), padding=k // 2,
                 groups=d).squeeze(0)
    z = z / z.flatten(1).norm(dim=1).view(d, 1, 1) * (d ** 0.5) * scale
    return z


def euclid_field(d, H, W, gen, radius=1.0, k=7):
    z = smooth_field(d, H, W, gen, 1.0, k)
    return z * (radius / z.flatten(1).norm(dim=1).mean().clamp_min(1e-6))


def teacher_kernel(dim, gen, scale=0.5):
    a = F.softplus(scale * torch.randn(3, 3, generator=gen))
    b = torch.zeros(3, 3)
    for (i, j) in [(0, 1), (1, 0), (1, 2), (2, 1)]:
        b[i, j] = F.softplus(torch.tensor(0.0)) * torch.rand(1, generator=gen).item() + 0.01
    a[1, 1] = a[1, 1] + b.sum()
    return a, b


def task1_batch(d, H, W, gen, radius=(0.5, 2.0)):
    r = radius[0] + (radius[1] - radius[0]) * torch.rand(1, generator=gen).item()
    z = euclid_field(d, H, W, gen, r)
    a, b = teacher_kernel(d, gen)
    return z, a, b


def structure_field(d, H, W, gen, kind="mix"):
    """Smooth background with edges / thin lines / small objects / noise."""
    z = smooth_field(d, H, W, gen, scale=0.6, k=11)
    edges = torch.zeros(1, H, W)
    yy = torch.arange(H).view(-1, 1).expand(H, W).float()
    xx = torch.arange(W).view(1, -1).expand(H, W).float()
    if kind in ("mix", "edge"):
        edges[:, H // 2:] += 1.0
    if kind in ("mix", "line"):
        edges[:, :, W // 3:W // 3 + 1] += 0.8
        edges[:, H // 3:H // 3 + 1, :] += 0.8
    if kind in ("mix", "object"):
        cy, cx = H // 3, 2 * W // 3
        mask = ((yy - cy) ** 2 + (xx - cx) ** 2) < 9.0
        edges += mask.float() * 1.0
    z = z + edges * (0.4 + 0.4 * torch.rand(1, generator=gen).item())
    z = z + 0.05 * torch.randn(d, H, W, generator=gen)
    return z


def task2_pair(d, H, W, gen):
    z = structure_field(d, H, W, gen)
    k1 = torch.tensor([0.25, 0.5, 0.25])
    k = (k1.view(3, 1) * k1.view(1, 3))
    zs = F.conv2d(F.pad(z, (1, 1, 1, 1), mode='replicate'), k.view(1, 1, 3, 3).repeat(d, 1, 1, 1),
                  groups=d)
    tgt = 0.5 * z + 0.5 * zs + 0.15 * (z - zs)
    return z, tgt, k


def change_scene(d, H, W, gen, ctype="A", radius=1.2, noise=0.15, amp=1.0):
    """Two-phase scene: shared smooth background; returns FA, FB (Lorentz), mask."""
    z = euclid_field(d, H, W, gen, radius)
    drift = 0.15 * torch.randn(d, H, W, generator=gen)
    u = torch.randn(d, generator=gen)
    u = u / u.norm() * (d ** 0.5)
    mask = torch.zeros(H, W)
    yy = torch.arange(H).view(-1, 1).expand(H, W)
    xx = torch.arange(W).view(1, -1).expand(H, W)
    if ctype in ("A", "D"):
        cy = int(torch.randint(H // 4, 3 * H // 4, (1,), generator=gen))
        cx = int(torch.randint(W // 4, 3 * W // 4, (1,), generator=gen))
        ry = int(torch.randint(H // 8, H // 3, (1,), generator=gen))
        rx = int(torch.randint(W // 8, W // 3, (1,), generator=gen))
        mask = ((((yy - cy).float() / ry) ** 2 + ((xx - cx).float() / rx) ** 2) < 1).float()
    elif ctype == "B":
        if torch.rand(1, generator=gen).item() < 0.5:
            mask[:, W // 2:W // 2 + 1] = 1.0
        cy = int(torch.randint(H // 4, 3 * H // 4, (1,), generator=gen))
        cx = int(torch.randint(W // 4, 3 * W // 4, (1,), generator=gen))
        mask[cy:cy + 3, cx:cx + 3] = 1.0
    elif ctype == "C":
        mask[:, W // 3:W // 3 + 1] = 1.0
        amp = amp * 0.5
    elif ctype == "E":
        mask = torch.zeros(H, W)
    # pseudo changes: scattered pixels with same amplitude (types D)
    pseudo = torch.zeros(H, W)
    if ctype == "D":
        n = int(0.10 * H * W)
        idx = torch.randint(0, H * W, (n,), generator=gen)
        pseudo.view(-1)[idx] = 1.0

    sig = mask.unsqueeze(0) + pseudo.unsqueeze(0)
    z_b = z + drift + amp * sig * u.view(d, 1, 1)
    z_a = z + 0.5 * drift
    n_a = noise * torch.randn(d, H, W, generator=gen)
    n_b = noise * torch.randn(d, H, W, generator=gen)
    FA = lift(z_a + n_a)
    FB = lift(z_b + n_b)
    return FA, FB, mask, pseudo


def change_set(d, H, W, n, gen, ctypes=("A", "B", "C", "D", "E"), radius=1.2, noise=0.15, amp=1.0):
    items = []
    for i in range(n):
        ct = ctypes[i % len(ctypes)]
        FA, FB, m, ps = change_scene(d, H, W, gen, ct, radius=radius, noise=noise, amp=amp)
        items.append((FA, FB, m, ps))
    return items
