function [dmu_eta, mu_eta] = partial_center(mu, eta, dmu)
% PARTIAL_CENTER  Value and directional derivative of mu -> mu^(eta).
%   mu^(eta) = (cosh(eta*rho), sinh(eta*rho)*u), rho = asinh(||z||), u = z/||z||.
%   At the origin the map is differentiable with d mu^(eta) = (0, eta*dz).
mu = mu(:);
dmu = dmu(:);
t = mu(1);
z = mu(2:end);
d = numel(z);
r = norm(z);
rho = asinh(double(r));
if r < 1e-14
    mu_eta = [ones(1, 'like', mu); zeros(d, 1, 'like', mu)];
    dmu_eta = [zeros(1, 'like', mu); eta * dmu(2:end)];
    return
end
u = z / r;
dz = dmu(2:end);
rho = cast(rho, 'like', mu);
eta = cast(eta, 'like', mu);
mu_eta = [cosh(eta * rho); sinh(eta * rho) * u];
du = (dz - u * (u.' * dz)) / r;
dR = eta * (z.' * dz) / r;
dte = sinh(eta * rho) * dR;
dze = cosh(eta * rho) * dR * u + sinh(eta * rho) * du;
dmu_eta = [dte; dze];
end
