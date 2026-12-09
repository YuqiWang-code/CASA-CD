"""LRepOpt: single-convolution structural re-parameterization with Grad-Mult.

Every multi-branch re-parameterized block of the CASA tree has an LRepOpt
counterpart that keeps only the deployed single convolution:

    LRepDW3          <-> RepDW3          G_w = 4, G_b = 3
    LRepPW1x1        <-> RepPW1x1        G_w = 2, G_b = 2
    LRepTemporal1x1  <-> TemporalRep1x1  G_w = 3, G_b = 3
    LRepPairFuse1x1  <-> RepPairFuse1x1  G_w = 3, G_b = 3
    LRepSPPBlock     <-> RepSPPBlock     dw: G_w = G_b = 4, pw: G_w = G_b = 1
    LRepLocalBlock   <-> RepLocalBlock   (LRepDW3 + LRepPW1x1)

Initialization.  Each single convolution starts from the *folded* equivalent
of its multi-branch block at initialization: the main branch keeps its kaiming
draw, identity/residual branches contribute the identity kernel, and auxiliary
branches that start switched off contribute zero.  Batch-normalisation running
statistics are the identity at init, so the folded multi-branch function and
the LRepOpt function agree at step 0 up to the 1/sqrt(1+eps) ~ 5e-6 correction;
with an equal seed both arms therefore start from the same function.

Training.  One SGD/Adam step on the multi-branch block moves its folded kernel
by the branch-summed gradient, so a single convolution sees a gradient
magnitude smaller by the branch multiplicity.  Following the RepOptimizer
Grad-Mult argument, every LRepOpt convolution registers the constant buffers
``grad_mult_w`` / ``grad_mult_b`` and the optimizer (``GradMultAdam`` in
train_CASA.py) multiplies the stored gradient by them before each step.
G_w is the number of structurally parallel weight branches in the
fully-opened regime (all BN scales ~ 1, residuals at alpha = 1) -- the
multiplicity RepOptimizer reads from a trained CSLA model; G_b is the exact
number of branch bias terms, because bias terms enter additively and their
multiplicity does not depend on the BN scales.

Deployment.  There is nothing to fold: the training state *is* the deployed
state, ``switch_to_deploy`` is a no-op and deployment verification reports
max_diff = 0 by construction.  Batch norm is gone entirely, so the LRepOpt arm
trains and serves at the deployment parameter count of the reparam arm.
"""
import torch
import torch.nn as nn


def _identity_dw(channels, k, device=None, dtype=torch.float32):
    kernel = torch.zeros((channels, 1, k, k), device=device, dtype=dtype)
    kernel[..., k // 2, k // 2] = 1.0
    return kernel


def _identity_pw(channels, device=None, dtype=torch.float32):
    kernel = torch.zeros((channels, channels, 1, 1), device=device, dtype=dtype)
    kernel[torch.arange(channels), torch.arange(channels), 0, 0] = 1.0
    return kernel


def register_grad_mult(conv, grad_mult_w, grad_mult_b):
    """Attach the constant Grad-Mult buffers read by GradMultAdam."""
    conv.register_buffer("grad_mult_w",
                         torch.full((conv.out_channels, 1, 1, 1), float(grad_mult_w)))
    conv.register_buffer("grad_mult_b",
                         torch.full((conv.out_channels,), float(grad_mult_b)))


class LRepDW3(nn.Module):
    """Single depthwise 3x3 in place of RepDW3 (three conv-BN branches + alpha residual).

    G_w = 4 (dw3, dw13, dw31, alpha) and G_b = 3 (bn3, bn13, bn31); the init is
    the kaiming draw of dw3 plus the identity residual.  ``use_aux`` and
    ``use_residual`` are accepted for call-site compatibility with RepDW3 and
    ignored: LRepOpt always reproduces the fully-opened block.
    """

    def __init__(self, channels, use_aux=True, use_residual=True, deploy=False):
        super().__init__()
        self.channels = channels
        self.deploy = deploy
        self.dw = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        nn.init.kaiming_normal_(self.dw.weight, mode="fan_out", nonlinearity="relu")
        self.dw.bias = nn.Parameter(torch.zeros(channels))
        with torch.no_grad():
            self.dw.weight += _identity_dw(channels, 3, device=self.dw.weight.device,
                                           dtype=self.dw.weight.dtype)
        register_grad_mult(self.dw, grad_mult_w=4, grad_mult_b=3)

    def forward(self, x):
        return self.dw(x)

    def branch_stats(self):
        return {"dw": self.dw.weight.norm().item()}

    def switch_to_deploy(self):
        return self


class LRepPW1x1(nn.Module):
    """Single pointwise 1x1 in place of RepPW1x1.

    G_w = 2 (pw_main, alpha) and G_b = 2 (bn_main, bn_lr).  The low-rank serial
    branch and the diagonal both start at zero, so the folded init is the
    kaiming draw of pw_main plus the identity residual.
    """

    def __init__(self, channels, use_aux=True, use_residual=True, deploy=False):
        super().__init__()
        self.channels = channels
        self.deploy = deploy
        self.pw = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.kaiming_normal_(self.pw.weight, mode="fan_out", nonlinearity="relu")
        self.pw.bias = nn.Parameter(torch.zeros(channels))
        with torch.no_grad():
            self.pw.weight += _identity_pw(channels, device=self.pw.weight.device,
                                           dtype=self.pw.weight.dtype)
        register_grad_mult(self.pw, grad_mult_w=2, grad_mult_b=2)

    def forward(self, x):
        return self.pw(x)

    def branch_stats(self):
        return {"pw": self.pw.weight.norm().item()}

    def switch_to_deploy(self):
        return self


class LRepTemporal1x1(nn.Module):
    """Single bi-temporal 1x1 in place of TemporalRep1x1 (concat + sum + signed-diff).

    G_w = G_b = 3; the folded init is the kaiming draw of the concat projection.
    """

    def __init__(self, in_channels, out_channels, use_aux=True, deploy=False):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.deploy = deploy
        self.proj = nn.Conv2d(2 * in_channels, out_channels, 1, bias=False)
        nn.init.kaiming_normal_(self.proj.weight, mode="fan_out", nonlinearity="relu")
        self.proj.bias = nn.Parameter(torch.zeros(out_channels))
        register_grad_mult(self.proj, grad_mult_w=3, grad_mult_b=3)

    def forward(self, P, Q):
        return self.proj(torch.cat([P, Q], dim=1))

    def branch_stats(self):
        return {"proj": self.proj.weight.norm().item()}

    def switch_to_deploy(self):
        return self


class LRepPairFuse1x1(nn.Module):
    """Single cross-scale 1x1 fusion in place of RepPairFuse1x1.

    G_w = G_b = 3; the folded init is the kaiming draw of the concat branch
    with the alpha identity added to the L block.
    """

    def __init__(self, channels, use_aux=True, use_residual=True, deploy=False):
        super().__init__()
        self.channels = channels
        self.deploy = deploy
        self.fuse = nn.Conv2d(2 * channels, channels, 1, bias=False)
        nn.init.kaiming_normal_(self.fuse.weight, mode="fan_out", nonlinearity="relu")
        self.fuse.bias = nn.Parameter(torch.zeros(channels))
        with torch.no_grad():
            self.fuse.weight[:, :channels] += _identity_pw(
                channels, device=self.fuse.weight.device, dtype=self.fuse.weight.dtype)
        register_grad_mult(self.fuse, grad_mult_w=3, grad_mult_b=3)

    def forward(self, L, H):
        return self.fuse(torch.cat([L, H], dim=1))

    def branch_stats(self):
        return {"fuse": self.fuse.weight.norm().item()}

    def switch_to_deploy(self):
        return self


class LRepSPPBlock(nn.Module):
    """One max-kernel depthwise + one 1x1 pointwise in place of RepSPPBlock.

    The depthwise kernel starts as the embedded 1x1 dirac identity (the wider
    branches of RepSPPBlock start switched off) and the pointwise starts as a
    dirac, so step 0 equals the folded RepSPPBlock.  The depthwise sees
    G_w = G_b = 4 (four parallel branches) and the pointwise G_w = G_b = 1.
    The +x residual is kept as a functional skip, exactly as in the deployed
    RepSPPBlock.
    """

    def __init__(self, dim, kernels=(1, 3, 5, 7), use_residual=True, deploy=False):
        super().__init__()
        self.dim = dim
        self.kernels = tuple(kernels)
        self.max_kernel = max(self.kernels)
        self.use_residual = use_residual
        self.deploy = deploy
        self.dw = nn.Conv2d(dim, dim, self.max_kernel, padding=self.max_kernel // 2,
                            groups=dim, bias=False)
        nn.init.zeros_(self.dw.weight)
        self.dw.bias = nn.Parameter(torch.zeros(dim))
        with torch.no_grad():
            centre = (self.max_kernel - 1) // 2
            self.dw.weight[:, :, centre, centre] = 1.0
        self.pw = nn.Conv2d(dim, dim, 1, bias=False)
        nn.init.dirac_(self.pw.weight)
        self.pw.bias = nn.Parameter(torch.zeros(dim))
        # RepSPPBlock draws dim*k*k values per depthwise branch (constructor) plus a
        # second dim*k*k per kaiming branch (k > 1); burn the excess so both arms
        # stay on one global init stream.
        stream_extra = sum(k * k for k in self.kernels) + \
            sum(k * k for k in self.kernels if k > 1) - self.max_kernel * self.max_kernel
        if stream_extra:
            torch.randn(dim * stream_extra, device=self.dw.weight.device)
        register_grad_mult(self.dw, grad_mult_w=4, grad_mult_b=4)
        register_grad_mult(self.pw, grad_mult_w=1, grad_mult_b=1)

    def forward(self, x):
        y = self.pw(self.dw(x))
        return x + y if self.use_residual else y

    def branch_stats(self):
        return {"dw": self.dw.weight.norm().item(), "pw": self.pw.weight.norm().item()}

    def switch_to_deploy(self):
        return self


class LRepLocalBlock(nn.Module):
    """Local refinement block: LRepDW3 -> SiLU -> LRepPW1x1 -> SiLU."""

    def __init__(self, dim, use_aux=True, use_residual=True, deploy=False):
        super().__init__()
        self.dim = dim
        self.dw = LRepDW3(dim, use_aux=use_aux, use_residual=use_residual, deploy=deploy)
        self.pw = LRepPW1x1(dim, use_aux=use_aux, use_residual=use_residual, deploy=deploy)
        self.act = nn.SiLU()

    def forward(self, x):
        x = self.act(self.dw(x))
        x = self.act(self.pw(x))
        return x

    def switch_to_deploy(self):
        return self
