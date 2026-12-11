function [L, gY] = pair_loss(Y, Yt, kind)
% PAIR_LOSS  Training objective on Lorentz points.
%   'lorentz_mse' : mean(-q(Y - Yt))          (squared Lorentz distance)
%                   q = t^2 - |z|^2 is +1 on the hyperboloid, so for unit
%                   future points -q(D) = |dz|^2 - dt^2 >= 0 and the objective
%                   is bounded below by zero (q itself is unbounded below).
%   'lorentz_dist': mean d_L(Y, Yt)          (geodesic distance, for reference)
if nargin < 3 || isempty(kind); kind = 'lorentz_mse'; end
m = size(Y, 1);
N = size(Y, 2);
G = diag([1, -ones(1, m - 1)]);
D = Y - Yt;
q = sum(D .* (G * D), 1);
switch kind
    case 'lorentz_mse'
        L = mean(-q);
        gY = -(2 / N) * (G * D);
    case 'lorentz_dist'
        r = sqrt(max(q, 0));
        dr = 1 ./ max(r, 1e-9);
        L = mean(asinh(r));
        gY = (2 / N) * (G * D) .* reshape(dr, 1, []);
    case 'euclid_mse'
        L = mean(sum(D .^ 2, 1));
        gY = (2 / N) * D;
    otherwise
        error('loss:kind', 'Unknown loss "%s".', kind);
end
end
