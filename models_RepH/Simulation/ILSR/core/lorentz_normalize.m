function [Y, q, ok] = lorentz_normalize(S)
% LORENTZ_NORMALIZE  Map future-cone vectors to the unit hyperboloid.
%   S  : (d+1) x N, expected in the open future cone  s0 > ||s||
%   Y  : S / sqrt(q),  q = -<S,S>_L = (t - |z|) .* (t + |z|)
%   ok : true when every column is finite, in the cone and future-pointing.
% The factored form (t-nz)(t+nz) is used instead of t^2 - |z|^2 to reduce
% cancellation; it does not rescue radii where t and |z| are indistinguishable.
t  = S(1, :);
z  = S(2:end, :);
nz = sqrt(sum(z.^2, 1));
q  = (t - nz) .* (t + nz);
ok = all(isfinite(S(:))) && all(q > 0) && all(t > 0);
if ok
    Y = S ./ sqrt(q);
else
    Y = nan(size(S), 'like', S);
end
end
