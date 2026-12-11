function [C, mu_eta, rho] = center_boost(mu, eta)
% CENTER_BOOST  Lorentz isometry moving mu^(eta) to the origin o = (1,0,...,0).
%   mu   : legal Lorentz point (column, time first)
%   eta  : partial centering in [0,1]; eta=0 gives C=I, eta=1 gives C(mu)mu=o.
%   rho  : geodesic radius of mu, rho = asinh(||z||).
%   C(mu) = [ t, -z' ; -z, I + z*z'/(1+t) ] with (t,z) = mu^(eta).
mu = mu(:);
m = numel(mu);
t = mu(1);
z = mu(2:end);
r = norm(z);
rho = asinh(double(r));
if r == 0
    te = ones(1, 'like', mu);
    ze = zeros(m - 1, 1, 'like', mu);
else
    te = cosh(eta * rho);
    ze = (sinh(eta * rho) / r) * z;
end
mu_eta = [te; ze];
C = [te, -ze'; -ze, eye(m - 1, 'like', mu) + (ze * ze') / (1 + te)];
end
