function [D2, q] = lorentz_dist2(X, Y)
% LORENTZ_DIST2  Squared geodesic distance on H^d, numerically stable near 0.
%   X : (d+1) x N, Y : (d+1) x M (default Y = X)
%   q = cosh(d) - 1 = 0.5 * <X-Y, X-Y>_L
%   D2 = arcosh(1+q)^2 = log1p(q + sqrt(q(q+2)))^2
% Computing arcosh directly loses precision when d -> 0; the log1p form keeps it.
if nargin < 2 || isempty(Y)
    Y = X;
end
N = size(X, 2);
M = size(Y, 2);
D2 = zeros(N, M, 'like', X);
q  = zeros(N, M, 'like', X);
for i = 1:N
    dZ = X(2:end, i) - Y(2:end, :);
    dT = X(1, i)    - Y(1, :);
    qi = 0.5 * (sum(dZ.^2, 1) - dT.^2);
    q(i, :) = qi;
    qi = max(qi, 0);
    D2(i, :) = log1p(qi + sqrt(qi .* (qi + 2))).^2;
end
end
