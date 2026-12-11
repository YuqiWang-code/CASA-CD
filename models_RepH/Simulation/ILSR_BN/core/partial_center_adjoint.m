function [gmu, mu_eta] = partial_center_adjoint(mu, eta, gte, gze)
% PARTIAL_CENTER_ADJOINT  Backprop through mu -> mu^(eta).
%   gte : gradient with respect to the time coordinate of mu^(eta)
%   gze : gradient with respect to the spatial coordinates of mu^(eta)
%   gmu : gradient with respect to the original point mu (time part is zero:
%         mu^(eta) depends only on z through rho = asinh(||z||))
mu = mu(:);
gze = gze(:);
z = mu(2:end);
d = numel(z);
r = norm(z);
if r < 1e-14
    mu_eta = [1; zeros(d, 1)];
    gmu = [0; eta * gze];
    return
end
u = z / r;
rho = asinh(double(r));
c = cosh(eta * rho);
s = sinh(eta * rho);
mu_eta = [c; s * u];
ug = u.' * gze;
gz = gte * s * eta * (z / r) + (eta * c * ug / r) * z + (s / r) * (gze - u * ug);
gmu = [0; gz];
end
