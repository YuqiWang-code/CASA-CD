function [X, rho, u] = sample_lorentz(d, N, rmax, stream)
% SAMPLE_LORENTZ  Points with geodesic radius uniform in [0, rmax].
%   X = (cosh(rho); sinh(rho) * u), ||u|| = 1 drawn isotropically.
%   stream : RandStream (optional).  Independent streams keep data and
%   initialization reproducible and uncorrelated.
if nargin < 4 || isempty(stream)
    stream = RandStream('mt19937ar', 'Seed', 2334);
end
u = randn(stream, d, N);
u = u ./ max(sqrt(sum(u.^2, 1)), realmin);
rho = rmax * rand(stream, 1, N);
X = [cosh(rho); u .* sinh(rho)];
end
